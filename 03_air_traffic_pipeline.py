# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # 03 · Air Traffic Pipeline
#
# Two open traffic sources, cleaned into two tables:
#
# **A. Route level — Eurostat `avia_par_<country>`** (monthly, airport → airport)
# Every European reporting airport publishes passengers to/from each partner airport
# *anywhere in the world* (e.g. Frankfurt → JFK, Dublin → Dubai). We download
# `PAS_CRD_DEP` (departing) and `PAS_CRD_ARR` (arriving) so each record becomes a
# **directed origin → destination** monthly passenger count. This is the forecasting
# target for the O-D model.
#
# **B. Country level — World Bank `IS.AIR.PSGR`** (annual, every country)
# Passengers carried by each country's airlines (ICAO data). Gives coverage of
# *every country* in the world, including those with no published route data.
#
# > No open dataset publishes monthly passengers for *every* airport pair worldwide
# > (commercial sources such as OAG/Cirium/IATA do). Script 06 uses the models trained
# > here to extrapolate to the full global route network.
#
# **Outputs** → `data/processed/od_monthly_traffic.*`, `data/processed/country_air_passengers.*`

# %%
import numpy as np
import pandas as pd

import config
from common import (download, ensure_dirs, fetch_world_bank_indicator, get_logger, load_table,
                    parse_cli, read_world_bank_wide_csv, save_table)

log = get_logger("03_air_traffic")
args = parse_cli()
ensure_dirs()
country_ref = load_table("country_reference")
EUROSTAT_DIR = config.RAW_DIR / "eurostat"
EUROSTAT_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## A1 · Fetch Eurostat route data (one file per reporting country)
# Files are cached in `data/raw/eurostat/`. A country that fails to download is
# skipped with a warning — the rest of the pipeline still runs.

# %%
files = []
for cc in config.EUROSTAT_REPORTING_COUNTRIES:
    url = config.EUROSTAT_URL_TEMPLATE.format(cc=cc, start=config.TRAFFIC_START)
    try:
        path = download(url, EUROSTAT_DIR / f"avia_par_{cc}.tsv", refresh=args.refresh,
                        retries=2, logger=log)
    except Exception as exc:  # noqa: BLE001
        log.warning(f"skip {cc}: {str(exc).splitlines()[0]}")
        continue
    # Eurostat sometimes answers with an XML/JSON message (e.g. "request queued")
    # instead of data: validate the header and delete bad files so the next run retries.
    with open(path, encoding="utf-8", errors="ignore") as fh:
        header = fh.readline()
    if "airp_pr" not in header or "\t" not in header:
        log.warning(f"skip {cc}: response is not a data table ({header[:80].strip()!r}); will retry next run")
        path.unlink(missing_ok=True)
        continue
    files.append(path)
log.info(f"route files available: {len(files)} of {len(config.EUROSTAT_REPORTING_COUNTRIES)}")
if not files:
    raise SystemExit("No Eurostat route data available — cannot build the O-D target.")

# %% [markdown]
# ## A2 · Parse the Eurostat TSV format
# Layout: first column holds the comma-joined dimension keys
# (`M,PAS,PAS_CRD_DEP,LU_ELLX_DE_EDDF`), then one column per month.
# Cell values look like `12345`, `12345 p` (flag: p = provisional, e = estimated…)
# or `:` (not available). We split value and flag and melt to long format.

# %%
def parse_eurostat_tsv(path) -> pd.DataFrame:
    raw = pd.read_csv(path, sep="\t", dtype=str)
    key_col = raw.columns[0]
    key_names = key_col.split("\\")[0].split(",")              # freq,unit,tra_meas,airp_pr
    keys = raw[key_col].str.split(",", expand=True)
    keys.columns = key_names
    values = raw.drop(columns=key_col)
    values.columns = values.columns.str.strip()
    long = pd.concat([keys, values], axis=1).melt(id_vars=key_names, var_name="month",
                                                  value_name="raw_value")
    long["raw_value"] = long["raw_value"].astype("string").str.strip()
    long["flag"] = long["raw_value"].str.extract(r"\s*([a-z]+)$", expand=False)
    long["passengers"] = pd.to_numeric(long["raw_value"].str.extract(r"^([\d.]+)", expand=False),
                                       errors="coerce")
    long["source_file"] = path.name
    return long.drop(columns="raw_value")

route_long = pd.concat([parse_eurostat_tsv(f) for f in files], ignore_index=True)
log.info(f"parsed cells: {len(route_long):,}  "
         f"(missing ':' = {route_long['passengers'].isna().mean():.1%})")
route_long.head()

# %% [markdown]
# ## A3 · Decode airport pairs and build directed O-D flows
# `airp_pr = LU_ELLX_DE_EDDF` → reporting country `LU`, airport `ELLX`,
# partner country `DE`, airport `EDDF`.
#
# * `PAS_CRD_DEP` at ELLX to EDDF  → flow **ELLX → EDDF**
# * `PAS_CRD_ARR` at ELLX from EDDF → flow **EDDF → ELLX**
#
# A route between two reporting countries is published *twice* (once by each end).
# We average the two reports so the flow isn't double counted.

# %%
parts = route_long["airp_pr"].str.extract(
    r"^(?P<rep_cc>[A-Z]{2})_(?P<rep_icao>[A-Z0-9]{4})_(?P<par_cc>[A-Z]{2})_(?P<par_icao>[A-Z0-9]{4})$")
route_long = pd.concat([route_long, parts], axis=1)
valid = parts.notna().all(axis=1)
log.info(f"dropping {(~valid).sum():,} cells with non-airport partner codes (e.g. country totals)")
route_long = route_long[valid]

dep = route_long["tra_meas"].eq("PAS_CRD_DEP")
route_long["origin_icao"] = np.where(dep, route_long["rep_icao"], route_long["par_icao"])
route_long["dest_icao"] = np.where(dep, route_long["par_icao"], route_long["rep_icao"])
to_iso2 = lambda s: s.replace(config.EUROSTAT_TO_ISO2)                      # EL->GR, UK->GB
route_long["origin_cc"] = to_iso2(pd.Series(np.where(dep, route_long["rep_cc"], route_long["par_cc"]),
                                            index=route_long.index))
route_long["dest_cc"] = to_iso2(pd.Series(np.where(dep, route_long["par_cc"], route_long["rep_cc"]),
                                          index=route_long.index))
route_long["month"] = pd.to_datetime(route_long["month"], format="%Y-%m", errors="coerce")
route_long = route_long.dropna(subset=["month"])
route_long = route_long[route_long["origin_icao"] != route_long["dest_icao"]]

od = (route_long.groupby(["origin_icao", "dest_icao", "month"], observed=True)
                .agg(passengers=("passengers", "mean"),
                     n_reports=("passengers", "count"))
                .reset_index())
cc_lookup = (route_long.drop_duplicates(["origin_icao", "dest_icao"])
                       [["origin_icao", "dest_icao", "origin_cc", "dest_cc"]])
log.info(f"directed O-D pairs: {od[['origin_icao', 'dest_icao']].drop_duplicates().shape[0]:,}  "
         f"months: {od['month'].min():%Y-%m} → {od['month'].max():%Y-%m}  "
         f"double-reported cells averaged: {(od['n_reports'] > 1).sum():,}")

# %% [markdown]
# ## A4 · Cleaning the monthly series
# 1. **Negative values** → invalid, set to missing.
# 2. **Regular monthly grid** — each route gets every month from its first
#    observation to the latest month in the data. Months shown as `:` *after* a
#    route started (e.g. April–June 2020) mean no reported traffic → **0**
#    (`imputed_zero = 1` keeps track of it).
# 3. **Spike flag** — a value > 5× the route's centred 13-month median (and > 1,000
#    passengers) is flagged for inspection, not deleted: genuine events (new
#    airline, airport closure) look the same.
# 4. Drop routes whose whole history carries < 1,000 passengers (noise).

# %%
od.loc[od["passengers"] < 0, "passengers"] = np.nan
wide = od.pivot_table(index=["origin_icao", "dest_icao"], columns="month", values="passengers",
                      aggfunc="mean").astype("float64")   # plain float: avoids pandas nullable <NA> in comparisons
all_months = pd.date_range(od["month"].min(), od["month"].max(), freq="MS")
wide = wide.reindex(columns=all_months)

started = wide.notna().cumsum(axis=1) > 0                  # True from the first observation on
imputed = started & wide.isna()
wide = wide.fillna(0).where(started)                        # 0 inside the route's life, NaN before it

roll_med = wide.T.rolling(13, center=True, min_periods=6).median().T
spike = ((wide > 5 * roll_med) & (wide > 1000)).fillna(False)   # no rolling median yet -> not a spike

od_clean = pd.DataFrame({"passengers": wide.stack(),
                         "imputed_zero": imputed.stack(),
                         "spike_flag": spike.stack()})
od_clean.index.names = ["origin_icao", "dest_icao", "month"]
od_clean = od_clean.dropna(subset=["passengers"]).reset_index()   # drop months before a route existed
od_clean[["imputed_zero", "spike_flag"]] = (od_clean[["imputed_zero", "spike_flag"]]
                                            .fillna(False).astype(bool).astype(int))

totals = od_clean.groupby(["origin_icao", "dest_icao"])["passengers"].transform("sum")
od_clean = od_clean[totals >= 1000]
od_clean = od_clean.merge(cc_lookup, on=["origin_icao", "dest_icao"], how="left")
od_clean["route_id"] = od_clean["origin_icao"] + "-" + od_clean["dest_icao"]

log.info(f"clean O-D panel: {len(od_clean):,} rows, {od_clean['route_id'].nunique():,} routes, "
         f"{od_clean['imputed_zero'].sum():,} imputed zeros, {od_clean['spike_flag'].sum():,} spikes flagged")

# %% [markdown]
# ## B1 · Fetch World Bank country-level air passengers (`IS.AIR.PSGR`)
# If the API is blocked, download the indicator CSV manually from
# <https://data.worldbank.org/indicator/IS.AIR.PSGR> and save the unzipped
# `API_IS.AIR.PSGR_*.csv` as `data/raw/worldbank_IS.AIR.PSGR.csv`.

# %%
manual_file = config.RAW_DIR / "worldbank_IS.AIR.PSGR.csv"
try:
    if manual_file.exists():
        pax_raw = read_world_bank_wide_csv(manual_file)
    else:
        pax_raw = fetch_world_bank_indicator(config.WB_AIR_PASSENGER_INDICATOR, config.AIR_PAX_START_YEAR,
                                             config.CURRENT_YEAR, refresh=args.refresh, logger=log)
except Exception as exc:  # noqa: BLE001
    log.warning(f"country passenger data unavailable: {str(exc).splitlines()[0]}")
    pax_raw = pd.DataFrame(columns=["iso3", "country_name", "year", "value"])

# %% [markdown]
# ## B2 · Clean country passengers
# * drop aggregates, missing and non-positive values
# * flag implausible jumps (> 10× or < 0.1× year-on-year outside the COVID years)

# %%
pax = pax_raw.copy()
pax["year"] = pd.to_numeric(pax["year"], errors="coerce")
pax["air_passengers"] = pd.to_numeric(pax["value"], errors="coerce")
pax = (pax[pax["iso3"].isin(country_ref["iso3"])]
          .dropna(subset=["year", "air_passengers"])
          .query("air_passengers > 0")
          .astype({"year": int})
          .drop_duplicates(["iso3", "year"])
          .sort_values(["iso3", "year"])[["iso3", "year", "air_passengers"]])
ratio = pax.groupby("iso3")["air_passengers"].pct_change() + 1
pax["jump_flag"] = (((ratio > 10) | (ratio < 0.1)) & ~pax["year"].isin([2020, 2021, 2022])).astype(int)
log.info(f"country passengers: {len(pax):,} rows, {pax['iso3'].nunique()} countries, "
         f"{pax['year'].min() if len(pax) else '-'}–{pax['year'].max() if len(pax) else '-'}, "
         f"{pax['jump_flag'].sum()} jumps flagged")

# %% [markdown]
# ## Save

# %%
save_table(od_clean, "od_monthly_traffic")
save_table(pax, "country_air_passengers")
top = (od_clean[od_clean["month"] > od_clean["month"].max() - pd.DateOffset(months=12)]
       .groupby("route_id")["passengers"].sum().sort_values(ascending=False).head(10))
log.info("top routes, last 12 months:\n" + top.map("{:,.0f}".format).to_string())
