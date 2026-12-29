# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # 04 · Integration Pipeline — joining traffic, airports and population
#
# Builds the two modelling tables:
#
# **Route table** (`model_table_routes`) — one row per *origin airport × destination
# airport × month*:
#
# ```
# od_monthly_traffic ──┬── airports_clean (origin)      → o_* columns
#                      ├── airports_clean (destination) → d_* columns
#                      ├── population_clean (origin country, year)
#                      ├── population_clean (destination country, year)
#                      ├── country_air_passengers (both countries, previous year)
#                      └── openflights_routes_clean (route structure)
# ```
#
# **Country table** (`model_table_countries`) — one row per *country × year*:
# air passengers + population + airport infrastructure + region.
#
# Derived features: great-circle distance, domestic / same-region flags and a
# **gravity term** — classic transport economics: demand ∝ (Pop_o × Pop_d) / distance².

# %%
import numpy as np
import pandas as pd

import config
from common import ensure_dirs, get_logger, haversine_km, load_table, save_table

log = get_logger("04_integration")
ensure_dirs()

od = load_table("od_monthly_traffic", parse_dates=["month"])
od["month"] = pd.to_datetime(od["month"])
airports = load_table("airports_clean")
population = load_table("population_clean")
country_pax = load_table("country_air_passengers")
country_infra = load_table("country_airport_infrastructure")
of_routes = load_table("openflights_routes_clean")
country_ref = load_table("country_reference")
log.info(f"inputs: {len(od):,} traffic rows, {len(airports):,} airports, "
         f"{len(population):,} population rows, {len(country_pax):,} country-passenger rows")

# %% [markdown]
# ## 1 · Attach airport attributes to both ends of every route
# Airports missing from OurAirports (rare: renamed/closed fields) keep their
# Eurostat country code so they can still get population features.

# %%
AP_COLS = ["icao", "type_rank", "scheduled_service", "latitude", "longitude", "abs_latitude",
           "elevation_ft", "continent", "iso2", "iso3", "region", "subregion",
           "n_destinations", "n_origins", "n_airlines", "hub_score", "n_large_airports"]

def with_prefix(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    return df[AP_COLS].rename(columns={c: f"{prefix}{c}" for c in AP_COLS})

routes = (od.merge(with_prefix(airports, "o_"), left_on="origin_icao", right_on="o_icao", how="left")
            .merge(with_prefix(airports, "d_"), left_on="dest_icao", right_on="d_icao", how="left")
            .drop(columns=["o_icao", "d_icao"]))

# fallback country for unmatched airports
iso2_to_iso3 = country_ref.set_index("iso2")["iso3"]
for p, cc in (("o_", "origin_cc"), ("d_", "dest_cc")):
    routes[f"{p}iso2"] = routes[f"{p}iso2"].fillna(routes[cc])
    routes[f"{p}iso3"] = routes[f"{p}iso3"].fillna(routes[f"{p}iso2"].map(iso2_to_iso3))

unmatched = routes.loc[routes["o_latitude"].isna() | routes["d_latitude"].isna(), "route_id"].nunique()
log.info(f"routes with an airport not found in OurAirports: {unmatched} "
         f"of {routes['route_id'].nunique()} (dropped — no coordinates for distance)")
routes = routes.dropna(subset=["o_latitude", "d_latitude", "o_iso3", "d_iso3"])

# %% [markdown]
# ## 2 · Geographic features

# %%
routes["distance_km"] = haversine_km(routes["o_latitude"], routes["o_longitude"],
                                     routes["d_latitude"], routes["d_longitude"])
routes["log_distance"] = np.log1p(routes["distance_km"])
routes["is_domestic"] = (routes["o_iso3"] == routes["d_iso3"]).astype(int)
routes["same_continent"] = (routes["o_continent"] == routes["d_continent"]).astype(int)
routes["same_subregion"] = (routes["o_subregion"] == routes["d_subregion"]).astype(int)
routes["haul"] = pd.cut(routes["distance_km"], [0, 1500, 4000, 25000],
                        labels=["short", "medium", "long"]).astype(str)

# %% [markdown]
# ## 3 · Population of origin & destination country (by calendar year)
# Population was projected forward in step 01, so forecast months also get values.

# %%
routes["year"] = routes["month"].dt.year
pop_cols = ["iso3", "year", "log_population", "pop_growth_1y", "pop_cagr_5y", "pop_is_projected"]
for p in ("o_", "d_"):
    pop_p = population[pop_cols].rename(columns={c: f"{p}{c}" for c in pop_cols if c != "year"})
    routes = routes.merge(pop_p, on=[f"{p}iso3", "year"], how="left")

routes["gravity"] = routes["o_log_population"] + routes["d_log_population"] - 2 * routes["log_distance"]

# %% [markdown]
# ## 4 · Country air-passenger volume — **lagged one year**
# The World Bank figure for year *Y* is only published after *Y* ends, so a
# forecast for a month in *Y* may only use *Y-1*. Using same-year values would be
# target leakage.

# %%
cp = country_pax[["iso3", "year", "air_passengers"]].copy()
cp["year"] = cp["year"] + 1                                   # value of Y-1 attached to year Y
cp["log_country_pax_lag1y"] = np.log1p(cp["air_passengers"])
for p in ("o_", "d_"):
    routes = routes.merge(cp[["iso3", "year", "log_country_pax_lag1y"]]
                          .rename(columns={"iso3": f"{p}iso3", "log_country_pax_lag1y": f"{p}log_country_pax_lag1y"}),
                          on=[f"{p}iso3", "year"], how="left")

# %% [markdown]
# ## 5 · Route structure from OpenFlights
# How many airlines fly the route, how many aircraft types — a proxy for competition
# and capacity (static 2014 snapshot, so used as a structural feature only).

# %%
routes = routes.merge(of_routes, on=["origin_icao", "dest_icao"], how="left")
routes["in_openflights"] = routes["n_airlines_route"].notna().astype(int)
routes[["n_airlines_route", "n_equipment_route", "codeshare_share"]] = \
    routes[["n_airlines_route", "n_equipment_route", "codeshare_share"]].fillna(0)

# %% [markdown]
# ## 6 · Calendar features

# %%
routes["month_num"] = routes["month"].dt.month
routes["quarter"] = routes["month"].dt.quarter
routes["month_sin"] = np.sin(2 * np.pi * routes["month_num"] / 12)
routes["month_cos"] = np.cos(2 * np.pi * routes["month_num"] / 12)
covid = (routes["month"] >= config.COVID_START) & (routes["month"] <= config.COVID_END)
routes["covid_period"] = covid.astype(int)

routes = routes.sort_values(["route_id", "month"]).reset_index(drop=True)
save_table(routes, "model_table_routes")
log.info(f"route model table: {len(routes):,} rows × {routes.shape[1]} columns, "
         f"{routes['route_id'].nunique():,} routes, {routes['o_iso3'].nunique()} origin countries, "
         f"{routes['d_iso3'].nunique()} destination countries")

# %% [markdown]
# ## 7 · Country-level table (every country, annual)

# %%
countries = (country_pax.merge(population[["iso3", "year", "population", "log_population",
                                           "pop_growth_1y", "pop_cagr_5y"]],
                               on=["iso3", "year"], how="left")
                        .merge(country_infra, on="iso3", how="left")
                        .merge(country_ref[["iso3", "region", "subregion", "continent"]], on="iso3", how="left"))
countries["pax_per_capita"] = countries["air_passengers"] / countries["population"]
countries["covid_period"] = countries["year"].isin([2020, 2021]).astype(int)
countries = countries.sort_values(["iso3", "year"]).reset_index(drop=True)
save_table(countries, "model_table_countries")
log.info(f"country model table: {len(countries):,} rows, {countries['iso3'].nunique()} countries")
routes.head()
