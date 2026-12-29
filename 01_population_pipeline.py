# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # 01 · World Population Pipeline
#
# **Goal:** build a clean, gap-free population table — one row per *country × year* —
# that later scripts join to both ends of every flight route (origin country and
# destination country).
#
# | Step | What happens |
# |---|---|
# | 1. Fetch | World Bank indicator `SP.POP.TOTL` via the official API; GitHub mirror as fallback |
# | 2. Country reference | ISO-2 ↔ ISO-3 codes, region, continent (`datasets/country-codes`) |
# | 3. Clean | drop regional aggregates (World, EU, "High income"…), bad values, duplicates |
# | 4. Gap-fill | log-linear interpolation of missing years inside each country's series |
# | 5. Project | extrapolate to `config.POPULATION_PROJECT_TO` using the recent growth rate |
# | 6. Features | log population, 1-year growth, 5-year CAGR, projection flag |
#
# **Outputs** → `data/processed/country_reference.*`, `data/processed/population_clean.*`

# %%
import numpy as np
import pandas as pd

import config
from common import (download, ensure_dirs, fetch_world_bank_indicator, get_logger,
                    parse_cli, save_table)

log = get_logger("01_population")
args = parse_cli()
ensure_dirs()

# %% [markdown]
# ## 1 · Country reference table
# Different sources use different country keys: OurAirports uses **ISO-2** (`DE`),
# World Bank uses **ISO-3** (`DEU`). This reference table is the bridge.
#
# ⚠️ *Pitfall:* Namibia's ISO-2 code is **`NA`** — pandas would read it as a missing
# value, so we disable default NA parsing.

# %%
cc_path = download(config.COUNTRY_CODES_URLS, config.RAW_DIR / "country-codes.csv",
                   refresh=args.refresh, logger=log)
cc_raw = pd.read_csv(cc_path, keep_default_na=False, na_values=[""], dtype=str)

country_ref = (
    cc_raw.rename(columns={
        "ISO3166-1-Alpha-2": "iso2", "ISO3166-1-Alpha-3": "iso3",
        "CLDR display name": "country_name", "Region Name": "region",
        "Sub-region Name": "subregion", "Continent": "continent",
    })[["iso2", "iso3", "country_name", "region", "subregion", "continent"]]
    .dropna(subset=["iso2", "iso3"])
    .query("iso2.str.len() == 2 and iso3.str.len() == 3", engine="python")
)
# Kosovo has no official ISO code but is used by World Bank (XKX) and OurAirports (XK)
if "XK" not in set(country_ref["iso2"]):
    country_ref = pd.concat([country_ref, pd.DataFrame([{
        "iso2": "XK", "iso3": "XKX", "country_name": "Kosovo", "region": "Europe",
        "subregion": "Southern Europe", "continent": "EU"}])], ignore_index=True)

country_ref["region"] = country_ref["region"].fillna("Unknown")
country_ref["subregion"] = country_ref["subregion"].fillna("Unknown")
country_ref = country_ref.drop_duplicates("iso3").reset_index(drop=True)
save_table(country_ref, "country_reference")
log.info(f"country reference: {len(country_ref)} countries")
country_ref.head()

# %% [markdown]
# ## 2 · Fetch population
# Primary source is the World Bank API. If it's unreachable (firewall/proxy),
# the identical series from the `datasets/population` GitHub mirror is used.

# %%
try:
    pop_raw = fetch_world_bank_indicator(config.WB_POPULATION_INDICATOR,
                                         config.POPULATION_START_YEAR, config.CURRENT_YEAR,
                                         refresh=args.refresh, logger=log)
    source = "World Bank API"
except Exception as exc:  # noqa: BLE001
    log.warning(f"World Bank API unavailable ({exc.__class__.__name__}); using GitHub mirror")
    mirror = download(config.POPULATION_MIRROR_URLS, config.RAW_DIR / "population_mirror.csv",
                      refresh=args.refresh, logger=log)
    pop_raw = pd.read_csv(mirror).rename(columns={
        "Country Name": "country_name", "Country Code": "iso3", "Year": "year", "Value": "value"})
    source = "datasets/population mirror"

log.info(f"raw population rows: {len(pop_raw):,} (source: {source})")
pop_raw.head()

# %% [markdown]
# ## 3 · Cleaning
# * keep only real countries (drops ~50 World Bank aggregates such as `WLD`, `EUU`, `HIC`)
# * coerce types, drop non-positive / missing values and duplicates
# * restrict to the configured start year

# %%
pop = pop_raw.copy()
pop["year"] = pd.to_numeric(pop["year"], errors="coerce")
pop["value"] = pd.to_numeric(pop["value"], errors="coerce")

n0 = len(pop)
pop = pop[pop["iso3"].isin(country_ref["iso3"])]
log.info(f"dropped {n0 - len(pop):,} aggregate/unknown rows")

start_year = config.POPULATION_START_YEAR
pop = (pop.dropna(subset=["year", "value"])
          .query("value > 0 and year >= @start_year")
          .astype({"year": int})
          .drop_duplicates(["iso3", "year"], keep="last")
          .rename(columns={"value": "population"})
          [["iso3", "year", "population"]])
log.info(f"clean rows: {len(pop):,}  countries: {pop['iso3'].nunique()}  "
         f"years: {pop['year'].min()}–{pop['year'].max()}")

# %% [markdown]
# ## 4 · Gap-filling and 5 · Projection
# Population grows roughly exponentially, so we work in **log space**:
# * internal gaps → linear interpolation of `log(population)`
# * future years → continue the average log-growth of the last
#   `POPULATION_GROWTH_WINDOW` observed years (a constant-CAGR projection).
#
# The flight data runs to the latest month and we forecast up to 12 months
# ahead, so population must exist for those years too.

# %%
def complete_country(g: pd.DataFrame) -> pd.DataFrame:
    g = g.set_index("year").sort_index()
    years = pd.Index(range(g.index.min(), config.POPULATION_PROJECT_TO + 1), name="year")
    g = g.reindex(years)
    g["pop_is_projected"] = g.index > g["population"].last_valid_index()
    logp = np.log(g["population"])
    logp = logp.interpolate(method="linear", limit_area="inside")   # internal gaps

    last = logp.last_valid_index()
    window = logp.loc[:last].dropna().tail(config.POPULATION_GROWTH_WINDOW + 1)
    slope = window.diff().mean() if len(window) > 1 else 0.0
    future = logp.index > last
    logp[future] = logp.loc[last] + slope * (logp.index[future] - last)
    g["population"] = np.exp(logp)
    return g.reset_index()

# loop + concat (works on every pandas version, unlike groupby.apply variants)
pop_full = pd.concat(
    [complete_country(g.drop(columns="iso3")).assign(iso3=iso3) for iso3, g in pop.groupby("iso3")],
    ignore_index=True)

# %% [markdown]
# ## 6 · Feature engineering
# | Feature | Why it helps |
# |---|---|
# | `log_population` | gravity models of travel demand scale with log-population |
# | `pop_growth_1y` | demographic momentum |
# | `pop_cagr_5y` | smoother, longer-term growth signal |
# | `pop_is_projected` | lets the model know the value is an extrapolation |

# %%
pop_full = pop_full.sort_values(["iso3", "year"])
pop_full["log_population"] = np.log(pop_full["population"])
pop_full["pop_growth_1y"] = pop_full.groupby("iso3")["population"].pct_change()
pop_full["pop_cagr_5y"] = (pop_full.groupby("iso3")["population"]
                                     .transform(lambda s: (s / s.shift(5)) ** (1 / 5) - 1))
pop_full["pop_is_projected"] = pop_full["pop_is_projected"].astype(int)
pop_full = pop_full.merge(country_ref[["iso3", "iso2", "country_name", "region", "subregion"]],
                          on="iso3", how="left")

# %% [markdown]
# ## Quality checks & save

# %%
assert pop_full.duplicated(["iso3", "year"]).sum() == 0, "duplicate country-year rows"
assert (pop_full["population"] > 0).all(), "non-positive population"
log.info(f"final table: {len(pop_full):,} rows, {pop_full['iso3'].nunique()} countries, "
         f"{pop_full['year'].min()}–{pop_full['year'].max()} "
         f"({pop_full['pop_is_projected'].sum():,} projected rows)")
path = save_table(pop_full, "population_clean")
log.info(f"saved -> {path}")
pop_full[pop_full["iso3"].isin(["IND", "DEU", "USA"]) & (pop_full["year"] >= config.CURRENT_YEAR - 3)]
