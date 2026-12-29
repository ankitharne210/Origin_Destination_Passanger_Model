# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # 06 · Global O-D Extrapolation — every airport pair in the world network
#
# Eurostat gives real monthly passengers only for routes touching a European
# airport. To cover **all airports in the world** we:
#
# 1. take every directed non-stop route in the global network (OpenFlights, ~36k routes)
# 2. describe each route with the *same* structural features: distance, airport size and
#    hub-ness, country population (gravity), country air-traffic volume, number of airlines
# 3. train a **cross-sectional demand model** on routes where real traffic is known
#    (annual passengers over the last 12 months of Eurostat data)
# 4. measure how well it generalises with **grouped cross-validation** — whole
#    *country pairs* are held out, so the score reflects prediction for unseen markets
# 5. predict annual passengers for every route without published data, then project the
#    next 12 months with the country-level growth forecast from script 05
#
# Two models are compared by CV W-MAPE: a classic **log-linear gravity model** and
# **LightGBM** (L1 loss on passengers = W-MAPE objective).
#
# **Outputs** → `outputs/global_od_estimates.csv`, metrics added to `outputs/metrics.json`

# %%
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold

import config
from common import ensure_dirs, get_logger, haversine_km, load_table, read_json, wmape, write_json

log = get_logger("06_global")
ensure_dirs()

routes = load_table("model_table_routes", parse_dates=["month"])
routes["month"] = pd.to_datetime(routes["month"])
airports = load_table("airports_clean")
of_routes = load_table("openflights_routes_clean")
population = load_table("population_clean")
country_pax = load_table("country_air_passengers")
country_fc_path = config.OUTPUT_DIR / "forecast_countries.csv"
route_fc_path = config.OUTPUT_DIR / "forecast_routes_next12m.csv"

# %% [markdown]
# ## 1 · Observed annual traffic per route (training target)
# Sum of the last 12 months of Eurostat data, only for routes present all 12 months.

# %%
last_month = routes["month"].max()
ref = routes[routes["month"] > last_month - pd.DateOffset(months=12)]
ref_year = int(ref["month"].dt.year.mode()[0])
observed = (ref.groupby(["origin_icao", "dest_icao"])
               .agg(annual_passengers=("passengers", "sum"), months=("passengers", "size"))
               .query("months == 12")
               .drop(columns="months")
               .reset_index())
log.info(f"observed routes (12 full months to {last_month:%Y-%m}): {len(observed):,}, "
         f"{observed['annual_passengers'].sum():,.0f} passengers")

# %% [markdown]
# ## 2 · Global candidate network and its features
# Union of OpenFlights routes and observed Eurostat routes. Features mirror script 04,
# taken at the reference year (latest actual population / country traffic).

# %%
pairs = pd.concat([of_routes[["origin_icao", "dest_icao"]], observed[["origin_icao", "dest_icao"]]]) \
          .drop_duplicates().merge(of_routes, on=["origin_icao", "dest_icao"], how="left")
pairs["in_openflights"] = pairs["n_airlines_route"].notna().astype(int)
pairs[["n_airlines_route", "n_equipment_route", "codeshare_share"]] = \
    pairs[["n_airlines_route", "n_equipment_route", "codeshare_share"]].fillna(0)

AP = ["icao", "iata", "type_rank", "latitude", "longitude", "abs_latitude", "continent", "iso3",
      "subregion", "n_destinations", "n_origins", "n_airlines", "hub_score", "n_large_airports"]
for p in ("o_", "d_"):
    key = "origin_icao" if p == "o_" else "dest_icao"
    pairs = pairs.merge(airports[AP].rename(columns={c: f"{p}{c}" for c in AP}),
                        left_on=key, right_on=f"{p}icao", how="left").drop(columns=f"{p}icao")
pairs = pairs.dropna(subset=["o_latitude", "d_latitude", "o_iso3", "d_iso3"])

pairs["distance_km"] = haversine_km(pairs["o_latitude"], pairs["o_longitude"], pairs["d_latitude"], pairs["d_longitude"])
pairs = pairs[pairs["distance_km"] > 20]
pairs["log_distance"] = np.log1p(pairs["distance_km"])
pairs["is_domestic"] = (pairs["o_iso3"] == pairs["d_iso3"]).astype(int)
pairs["same_continent"] = (pairs["o_continent"] == pairs["d_continent"]).astype(int)
pairs["same_subregion"] = (pairs["o_subregion"] == pairs["d_subregion"]).astype(int)

pop_ref = population[population["year"] == ref_year].set_index("iso3")["log_population"]
cp_latest = (country_pax.sort_values("year").groupby("iso3").tail(1)
                        .assign(v=lambda d: np.log1p(d["air_passengers"])).set_index("iso3")["v"])
for p in ("o_", "d_"):
    pairs[f"{p}log_population"] = pairs[f"{p}iso3"].map(pop_ref)
    pairs[f"{p}log_country_pax"] = pairs[f"{p}iso3"].map(cp_latest)
pairs["gravity"] = pairs["o_log_population"] + pairs["d_log_population"] - 2 * pairs["log_distance"]
pairs["hub_product"] = pairs["o_hub_score"] * pairs["d_hub_score"]
for c in ["o_continent", "d_continent", "o_subregion", "d_subregion"]:
    pairs[c] = pairs[c].astype("string").fillna("UNK").astype("category")
log.info(f"global candidate network: {len(pairs):,} directed routes, "
         f"{pd.concat([pairs['origin_icao'], pairs['dest_icao']]).nunique():,} airports, "
         f"{pd.concat([pairs['o_iso3'], pairs['d_iso3']]).nunique()} countries")

# %% [markdown]
# ## 3 · Training set and grouped cross-validation
# Train only on observed routes that also exist in OpenFlights, so training rows look
# like the routes we predict. Groups = **unordered country pair** (A→B and B→A carry
# almost identical traffic and would leak between folds otherwise).

# %%
FEATURES = ["log_distance", "is_domestic", "same_continent", "same_subregion",
            "o_type_rank", "d_type_rank", "o_hub_score", "d_hub_score", "hub_product",
            "o_n_destinations", "d_n_destinations", "o_n_airlines", "d_n_airlines",
            "o_log_population", "d_log_population", "gravity", "o_log_country_pax", "d_log_country_pax",
            "n_airlines_route", "n_equipment_route", "codeshare_share", "o_abs_latitude", "d_abs_latitude",
            "o_continent", "d_continent", "o_subregion", "d_subregion"]
GRAVITY_FEATURES = ["o_log_population", "d_log_population", "log_distance", "o_hub_score", "d_hub_score",
                    "n_airlines_route", "is_domestic", "o_log_country_pax", "d_log_country_pax"]

train = pairs.merge(observed, on=["origin_icao", "dest_icao"], how="inner").query("in_openflights == 1").copy()
train = train.reset_index(drop=True)
groups = train.apply(lambda r: "|".join(sorted([r["o_iso3"], r["d_iso3"]])), axis=1)
n_splits = int(min(5, groups.nunique()))
log.info(f"training routes: {len(train):,} in {groups.nunique()} country pairs; {n_splits}-fold GroupKFold")

lgb_params = dict(objective="l1", learning_rate=0.03, n_estimators=800, num_leaves=31, min_child_samples=20,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=config.RANDOM_STATE, verbose=-1)


def fit_gravity(df):
    X = df[GRAVITY_FEATURES].fillna(df[GRAVITY_FEATURES].median())
    m = LinearRegression().fit(X, np.log1p(df["annual_passengers"]))
    resid = np.log1p(df["annual_passengers"]) - m.predict(X)
    return m, X.median(), np.mean(np.exp(resid))          # Duan smearing factor for log→level bias


def predict_gravity(model_tuple, df):
    m, med, smear = model_tuple
    return np.clip(np.expm1(m.predict(df[GRAVITY_FEATURES].fillna(med))) * smear, 0, None)


oof = pd.DataFrame(index=train.index, columns=["gravity", "lightgbm"], dtype=float)
if n_splits >= 2:
    for fold, (tr_idx, va_idx) in enumerate(GroupKFold(n_splits=n_splits).split(train, groups=groups)):
        tr, va = train.iloc[tr_idx], train.iloc[va_idx]
        oof.loc[va.index, "gravity"] = predict_gravity(fit_gravity(tr), va)
        m = lgb.LGBMRegressor(**lgb_params).fit(tr[FEATURES], tr["annual_passengers"])
        oof.loc[va.index, "lightgbm"] = np.clip(m.predict(va[FEATURES]), 0, None)
    cv_scores = {c: wmape(train["annual_passengers"], oof[c]) for c in oof}
else:
    cv_scores = {"gravity": np.nan, "lightgbm": np.nan}
best_global = min(cv_scores, key=lambda k: (np.inf if np.isnan(cv_scores[k]) else cv_scores[k]))
log.info(f"cross-validated W-MAPE (unseen country pairs): "
         + ", ".join(f"{k} = {v:.2%}" for k, v in cv_scores.items()) + f" → using {best_global}")

# %% [markdown]
# ## 4 · Predict every route in the world network
# * routes with published Eurostat data keep their **actual** last-12-month volume
# * all other routes get the **model estimate**

# %%
if best_global == "lightgbm":
    final = lgb.LGBMRegressor(**lgb_params).fit(train[FEATURES], train["annual_passengers"])
    pairs["model_estimate"] = np.clip(final.predict(pairs[FEATURES]), 0, None)
    imp = pd.Series(final.booster_.feature_importance("gain"), index=FEATURES).sort_values(ascending=False)
    log.info("top drivers: " + ", ".join(imp.head(6).index))
else:
    pairs["model_estimate"] = predict_gravity(fit_gravity(train), pairs)

pairs = pairs.merge(observed, on=["origin_icao", "dest_icao"], how="left")
pairs["source"] = np.where(pairs["annual_passengers"].notna(), "eurostat_actual", "model_estimate")
pairs["annual_passengers_ref"] = pairs["annual_passengers"].fillna(pairs["model_estimate"]).round()

# %% [markdown]
# ## 5 · Next-12-month projection
# * Eurostat routes → the monthly route forecast from script 05 (summed over 12 months)
# * all other routes → reference volume × geometric mean of the origin- and
#   destination-country growth forecast from script 05 (clipped to 0.7–1.5)

# %%
growth = pd.Series(dtype=float)
if country_fc_path.exists():
    cf = pd.read_csv(country_fc_path, keep_default_na=False, na_values=[""])
    first_year = cf.groupby("iso3")["year"].transform("min")
    growth = cf[cf["year"] == first_year].set_index("iso3")["growth_vs_last_actual"].clip(0.7, 1.5)
g_o = pairs["o_iso3"].map(growth).fillna(1.0)
g_d = pairs["d_iso3"].map(growth).fillna(1.0)
pairs["forecast_next12m"] = (pairs["annual_passengers_ref"] * np.sqrt(g_o * g_d)).round()

if route_fc_path.exists():
    rf = pd.read_csv(route_fc_path).groupby(["origin_icao", "dest_icao"])["forecast_passengers"].sum()
    rf.name = "route_model_fc"
    pairs = pairs.merge(rf.reset_index(), on=["origin_icao", "dest_icao"], how="left")
    use = pairs["route_model_fc"].notna()
    pairs.loc[use, "forecast_next12m"] = pairs.loc[use, "route_model_fc"]

out = pairs[["origin_icao", "o_iata", "o_iso3", "dest_icao", "d_iata", "d_iso3", "distance_km",
             "n_airlines_route", "source", "annual_passengers_ref", "forecast_next12m"]] \
        .rename(columns={"o_iata": "origin_iata", "d_iata": "dest_iata", "o_iso3": "origin_iso3",
                         "d_iso3": "dest_iso3"}) \
        .sort_values("annual_passengers_ref", ascending=False)
out["distance_km"] = out["distance_km"].round()
out.to_csv(config.OUTPUT_DIR / "global_od_estimates.csv", index=False)
log.info(f"global O-D table: {len(out):,} routes "
         f"({(out['source'] == 'eurostat_actual').sum():,} actual, {(out['source'] == 'model_estimate').sum():,} estimated)")

# %% [markdown]
# ## 6 · Sanity check against an independent source
# Sum the estimated departing passengers per country and compare with the World Bank
# country totals. They measure different things (airport departures vs. passengers
# carried by the country's airlines), so we look at **rank correlation**, not equality.

# %%
dep = out.groupby("origin_iso3")["annual_passengers_ref"].sum()
wb = country_pax.sort_values("year").groupby("iso3").tail(1).set_index("iso3")["air_passengers"]
both = pd.concat([dep.rename("est_departures"), wb.rename("wb_passengers")], axis=1).dropna()
spearman = both.corr(method="spearman").iloc[0, 1] if len(both) > 5 else np.nan
log.info(f"Spearman rank correlation (country departures vs World Bank): {spearman:.3f} over {len(both)} countries")

metrics = read_json(config.OUTPUT_DIR / "metrics.json")
metrics["global_extrapolation"] = {
    "selected_model": best_global,
    "cv_wmape_unseen_country_pairs": {k: (None if np.isnan(v) else round(float(v), 4)) for k, v in cv_scores.items()},
    "routes_in_network": int(len(out)),
    "routes_with_actual_data": int((out["source"] == "eurostat_actual").sum()),
    "airports_covered": int(pd.concat([out["origin_icao"], out["dest_icao"]]).nunique()),
    "countries_covered": int(pd.concat([out["origin_iso3"], out["dest_iso3"]]).nunique()),
    "spearman_vs_world_bank": None if np.isnan(spearman) else round(float(spearman), 3),
}
write_json(metrics, config.OUTPUT_DIR / "metrics.json")
out.head(15)
