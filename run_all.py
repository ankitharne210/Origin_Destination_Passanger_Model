# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # run_all · End-to-end pipeline runner
#
# Runs every pipeline script in order, each in its own Python process (exactly as
# if you ran them one by one), stops at the first failure, and prints the final
# **W-MAPE**.
#
# ```
# python run_all.py              # full run (uses cached downloads)
# python run_all.py --refresh    # re-download all open data first
# python run_all.py --from 5     # resume from step 05 (earlier outputs reused)
# ```

# %%
import argparse
import subprocess
import sys
import time
from pathlib import Path

import config
from common import read_json

STEPS = [
    ("01", "01_population_pipeline.py", "World population"),
    ("02", "02_airports_pipeline.py", "World airports + route network"),
    ("03", "03_air_traffic_pipeline.py", "Air traffic (Eurostat O-D + World Bank)"),
    ("04", "04_integration_pipeline.py", "Integration / feature joins"),
    ("05", "05_forecast_model.py", "Time-series forecasting + W-MAPE"),
    ("06", "06_global_route_estimates.py", "Global O-D extrapolation"),
]

parser = argparse.ArgumentParser()
parser.add_argument("--refresh", action="store_true", help="re-download raw data")
parser.add_argument("--from", dest="start", type=int, default=1, help="first step to run (1-6)")
args, _ = parser.parse_known_args()

# %% [markdown]
# ## Run the steps

# %%
here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
timings = []
for num, script, label in STEPS:
    if int(num) < args.start:
        continue
    print(f"\n{'=' * 78}\n▶ STEP {num} · {label}  ({script})\n{'=' * 78}", flush=True)
    cmd = [sys.executable, str(here / script)] + (["--refresh"] if args.refresh and num in ("01", "02", "03") else [])
    t0 = time.time()
    result = subprocess.run(cmd, cwd=here)
    timings.append((num, label, time.time() - t0))
    if result.returncode != 0:
        sys.exit(f"\n✖ Step {num} ({script}) failed with exit code {result.returncode}. "
                 f"Fix the error above, then resume with:  python run_all.py --from {int(num)}")

# %% [markdown]
# ## Summary and final W-MAPE

# %%
m = read_json(config.OUTPUT_DIR / "metrics.json")
print(f"\n{'=' * 78}\nPIPELINE COMPLETE\n{'=' * 78}")
for num, label, secs in timings:
    print(f"  step {num}  {label:<45s} {secs:7.1f}s")

r = m.get("route_level") or {}
if r:
    print(f"\nRoute level (origin → destination, monthly)   test window {r['test_window']}, "
          f"{r['routes_evaluated']:,} routes")
    for model, s in r["wmape_by_model"]["test"].items():
        mark = "  ← selected on validation" if model == r["selected_model"] else ""
        print(f"    {model:<16s} valid {r['wmape_by_model']['valid'][model]:7.2%}   test {s:7.2%}{mark}")

c = m.get("country_level") or {}
if c:
    print(f"\nCountry level (annual, every country)          test years {c['test_years']}, "
          f"{c['countries_evaluated']} countries")
    print(f"    {c['selected_model']:<16s} test W-MAPE {c['test_wmape']:.2%}")

g = m.get("global_extrapolation") or {}
if g:
    cv = g["cv_wmape_unseen_country_pairs"].get(g["selected_model"])
    print(f"\nGlobal network extrapolation                   {g['routes_in_network']:,} routes, "
          f"{g['airports_covered']:,} airports, {g['countries_covered']} countries")
    print(f"    {g['selected_model']:<16s} CV W-MAPE (unseen country pairs) "
          f"{cv:.2%}" if cv is not None else "    CV not available")

print(f"\n{'*' * 78}\n  FINAL W-MAPE (route-level O-D test set, {r.get('selected_model')}): "
      f"{m.get('final_wmape', float('nan')):.2%}\n{'*' * 78}")
print(f"Outputs in: {config.OUTPUT_DIR}")
