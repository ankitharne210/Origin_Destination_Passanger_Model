# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # 05 · Time-Series Forecasting & W-MAPE Evaluation
#
# Two forecasting tracks, each evaluated with **W-MAPE**:
#
# $$\text{W-MAPE} = \frac{\sum_i |y_i - \hat y_i|}{\sum_i |y_i|}$$
#
# | Track | Target | Grain | Horizon |
# |---|---|---|---|
# | **A. Route (O-D)** | passengers origin airport → destination airport | monthly | 12 months |
# | **B. Country** | air passengers carried, every country | annual | 2 years |
#
# ### Validation design (no look-ahead)
# ```
# ───────── train ─────────┤── valid (12m) ──┤── test (12m) ──┤ → future (12m)
#                          ↑ origin_valid     ↑ origin_test     ↑ last month of data
# ```
# * **valid** window → pick the best model (and LightGBM's number of trees)
# * **test** window  → the reported, untouched **final W-MAPE**
# * every feature uses lags ≥ 12 months, so all 12 test months are forecast in
#   one shot from the forecast origin — *direct multi-horizon forecasting*.
#
# ### Models compared
# 1. **Seasonal naive** — same month last year
# 2. **Seasonal naive + drift** — last year × recent year-on-year growth
# 3. **Holt-Winters** (ETS: damped additive trend + additive seasonality on log scale), one model per route
# 4. **LightGBM global model** — one model across all routes, learns the *ratio* to
#    last year's value with an L1 loss weighted by volume (this is exactly the W-MAPE objective)
# 5. **Ensemble** — average of Holt-Winters and LightGBM

# %%
import sys
import warnings

import numpy as np
import pandas as pd
import lightgbm as lgb
from joblib import Parallel, delayed
from statsmodels.tsa.holtwinters import ExponentialSmoothing

import config
from common import ensure_dirs, get_logger, load_table, save_table, wmape, write_json

IN_NOTEBOOK = "ipykernel" in sys.modules
if not IN_NOTEBOOK:
    import matplotlib
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker

warnings.filterwarnings("ignore")
log = get_logger("05_forecast")
ensure_dirs()
H = config.FORECAST_HORIZON
MONTH = pd.DateOffset(months=1)
COVID_START, COVID_END = pd.Timestamp(config.COVID_START), pd.Timestamp(config.COVID_END)

routes = load_table("model_table_routes", parse_dates=["month"])
routes["month"] = pd.to_datetime(routes["month"])
population = load_table("population_clean")
country_pax = load_table("country_air_passengers")
countries = load_table("model_table_countries")
log.info(f"route table: {len(routes):,} rows, {routes['route_id'].nunique():,} routes; "
         f"country table: {len(countries):,} rows")

# %% [markdown]
# ---
# # Track A · Route-level (origin → destination) monthly forecast
# ## A1 · Add future months
# For the final forecast we append 12 empty future months to every route that is
# still active, so the *same* feature code serves training, testing and forecasting.
# Year-dependent features (population, country traffic) are re-attached for the
# future rows.

# %%
LAST_MONTH = routes["month"].max()
STATIC_COLS = [c for c in routes.columns if c.startswith(("o_", "d_")) and not any(
    k in c for k in ("log_population", "pop_growth", "pop_cagr", "pop_is_projected", "log_country_pax"))]
STATIC_COLS += ["origin_icao", "dest_icao", "origin_cc", "dest_cc", "route_id", "distance_km",
                "log_distance", "is_domestic", "same_continent", "same_subregion", "haul",
                "n_airlines_route", "n_equipment_route", "codeshare_share", "in_openflights"]
STATIC_COLS = list(dict.fromkeys(STATIC_COLS))


def attach_year_features(df: pd.DataFrame) -> pd.DataFrame:
    """(Re)attach calendar, population and lagged country-traffic features."""
    df = df.copy()
    df["year"] = df["month"].dt.year
    df["month_num"] = df["month"].dt.month
    df["quarter"] = df["month"].dt.quarter
    df["month_sin"] = np.sin(2 * np.pi * df["month_num"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month_num"] / 12)
    df["covid_period"] = df["month"].between(COVID_START, COVID_END).astype(int)
    pop_cols = ["log_population", "pop_growth_1y", "pop_cagr_5y", "pop_is_projected"]
    cp = country_pax.assign(year=country_pax["year"] + 1,
                            log_country_pax_lag1y=np.log1p(country_pax["air_passengers"]))
    for p in ("o_", "d_"):
        pp = population[["iso3", "year"] + pop_cols].rename(
            columns={"iso3": f"{p}iso3", **{c: f"{p}{c}" for c in pop_cols}})
        df = df.drop(columns=[f"{p}{c}" for c in pop_cols], errors="ignore").merge(pp, on=[f"{p}iso3", "year"], how="left")
        cpp = cp[["iso3", "year", "log_country_pax_lag1y"]].rename(
            columns={"iso3": f"{p}iso3", "log_country_pax_lag1y": f"{p}log_country_pax_lag1y"})
        df = df.drop(columns=[f"{p}log_country_pax_lag1y"], errors="ignore").merge(cpp, on=[f"{p}iso3", "year"], how="left")
    df["gravity"] = df["o_log_population"] + df["d_log_population"] - 2 * df["log_distance"]
    return df


last_rows = routes.sort_values("month").groupby("route_id").tail(1)
active = last_rows.loc[last_rows["month"] == LAST_MONTH, STATIC_COLS]
future_months = pd.date_range(LAST_MONTH + MONTH, periods=H, freq="MS")
future = active.merge(pd.DataFrame({"month": future_months}), how="cross")
future["passengers"] = np.nan
future = attach_year_features(future)

panel = pd.concat([routes, future], ignore_index=True).sort_values(["route_id", "month"]).reset_index(drop=True)
log.info(f"data ends {LAST_MONTH:%Y-%m}; future months {future_months[0]:%Y-%m} → {future_months[-1]:%Y-%m} "
         f"for {active.shape[0]:,} active routes")

# %% [markdown]
# ## A2 · Time-series feature engineering
# All features look back **≥ 12 months** from the target month (the forecast horizon),
# so they are known at the forecast origin for every month in the next year.
#
# | Feature | Meaning |
# |---|---|
# | `lag_12`, `lag_13`, `lag_14`, `lag_24`, `lag_36` | passengers 12/13/14/24/36 months earlier |
# | `roll3_mean_l12`, `roll12_mean_l12`, `roll12_mean_l24` | rolling means ending 12 / 24 months back |
# | `yoy_growth_l12` | growth of the trailing-12-month total, measured a year back |
# | `seasonal_index_l12` | how strong this calendar month was vs. the yearly average |
# | `zero_share_l12` | share of months with no traffic (seasonal/intermittent routes) |
# | `o_/d_airport_pax_l12`, `o_/d_airport_yoy_l12` | momentum of the whole origin/destination airport |
# | `covid_in_lag12/24` | the lag falls inside the COVID shock window |
# | `base` | reference level used for the ratio target (lag_12, falling back to rolling means) |

# %%
def add_route_ts_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["route_id", "month"]).copy()
    g = df.groupby("route_id", sort=False)["passengers"]
    for lag in (12, 13, 14, 24, 36):
        df[f"lag_{lag}"] = g.shift(lag)

    def rolling_mean(shift: int, window: int) -> pd.Series:
        shifted = g.shift(shift)
        return (shifted.groupby(df["route_id"], sort=False)
                       .rolling(window, min_periods=max(1, window // 2)).mean()
                       .reset_index(level=0, drop=True))

    df["roll3_mean_l12"] = rolling_mean(12, 3)
    df["roll12_mean_l12"] = rolling_mean(12, 12)
    df["roll12_mean_l24"] = rolling_mean(24, 12)
    df["yoy_growth_l12"] = (df["roll12_mean_l12"] / df["roll12_mean_l24"].replace(0, np.nan) - 1).clip(-1, 5)
    df["seasonal_index_l12"] = (df["lag_12"] / df["roll12_mean_l12"].replace(0, np.nan)).clip(0, 5)
    is_zero = g.shift(12).eq(0).astype(float).where(g.shift(12).notna())
    df["zero_share_l12"] = (is_zero.groupby(df["route_id"], sort=False)
                                   .rolling(12, min_periods=1).mean().reset_index(level=0, drop=True))
    df["route_age_months"] = df.groupby("route_id", sort=False).cumcount()
    df["covid_in_lag12"] = (df["month"] - pd.DateOffset(months=12)).between(COVID_START, COVID_END).astype(int)
    df["covid_in_lag24"] = (df["month"] - pd.DateOffset(months=24)).between(COVID_START, COVID_END).astype(int)

    # airport-level momentum (sum over all routes of the airport), shifted 12 months
    for side, col in (("o", "origin_icao"), ("d", "dest_icao")):
        tot = df.pivot_table(index=col, columns="month", values="passengers", aggfunc="sum", fill_value=0)
        tot = tot.reindex(columns=pd.date_range(df["month"].min(), df["month"].max(), freq="MS"), fill_value=0)
        l12, l24 = tot.shift(12, axis=1), tot.shift(24, axis=1)
        roll_l12 = l12.T.rolling(12, min_periods=6).sum().T
        roll_l24 = l24.T.rolling(12, min_periods=6).sum().T
        stacked = pd.DataFrame({f"{side}_airport_pax_l12": np.log1p(l12.stack()),
                                f"{side}_airport_yoy_l12": (roll_l12 / roll_l24.replace(0, np.nan) - 1).stack()})
        stacked.index.names = [col, "month"]
        df = df.merge(stacked.reset_index(), on=[col, "month"], how="left")
    df[["o_airport_yoy_l12", "d_airport_yoy_l12"]] = df[["o_airport_yoy_l12", "d_airport_yoy_l12"]].clip(-1, 5)

    base = df["lag_12"].where(df["lag_12"] > 0)
    base = base.fillna(df["roll3_mean_l12"].where(df["roll3_mean_l12"] > 0))
    base = base.fillna(df["roll12_mean_l12"].where(df["roll12_mean_l12"] > 0))
    df["base"] = base.fillna(1.0).clip(lower=1.0)
    return df.sort_values(["route_id", "month"]).reset_index(drop=True)


panel = add_route_ts_features(panel)

ROUTE_CAT = ["o_iso3", "d_iso3", "o_continent", "d_continent", "o_subregion", "d_subregion", "haul"]
for c in ROUTE_CAT:
    panel[c] = panel[c].astype("string").fillna("UNK").astype("category")

ROUTE_FEATURES = [
    "lag_12", "lag_13", "lag_14", "lag_24", "lag_36", "roll3_mean_l12", "roll12_mean_l12",
    "roll12_mean_l24", "yoy_growth_l12", "seasonal_index_l12", "zero_share_l12", "route_age_months",
    "o_airport_pax_l12", "d_airport_pax_l12", "o_airport_yoy_l12", "d_airport_yoy_l12",
    "covid_in_lag12", "covid_in_lag24", "month_num", "month_sin", "month_cos",
    "distance_km", "is_domestic", "same_continent", "same_subregion",
    "o_type_rank", "d_type_rank", "o_hub_score", "d_hub_score", "o_n_destinations", "d_n_destinations",
    "o_log_population", "d_log_population", "o_pop_growth_1y", "d_pop_growth_1y", "gravity",
    "o_log_country_pax_lag1y", "d_log_country_pax_lag1y",
    "n_airlines_route", "n_equipment_route", "in_openflights", "o_abs_latitude", "d_abs_latitude",
] + ROUTE_CAT
log.info(f"{len(ROUTE_FEATURES)} features engineered")
panel[["route_id", "month", "passengers", "lag_12", "roll12_mean_l12", "yoy_growth_l12", "base"]].dropna().tail()

# %% [markdown]
# ## A3 · Train / validation / test windows and route eligibility
# A route is evaluated in a window only if, at that window's forecast origin, it has
# ≥ `MIN_HISTORY_MONTHS` of history and carried passengers in the previous 12 months
# (you cannot forecast a route that doesn't exist yet). If the validation window
# overlaps COVID it is moved back to the last pre-COVID year.

# %%
test_start = LAST_MONTH - pd.DateOffset(months=config.TEST_MONTHS - 1)
valid_start = test_start - pd.DateOffset(months=config.VALID_MONTHS)
if valid_start <= COVID_END:
    valid_start = pd.Timestamp(f"{COVID_START.year - 1}-01-01")
valid_end = min(valid_start + pd.DateOffset(months=config.VALID_MONTHS - 1), test_start - MONTH)

WINDOWS = {
    "valid": dict(start=valid_start, end=valid_end),
    "test": dict(start=test_start, end=LAST_MONTH),
}


def eligible_routes(df: pd.DataFrame, origin: pd.Timestamp) -> pd.Index:
    hist = df[(df["month"] <= origin) & df["passengers"].notna()]
    n_hist = hist.groupby("route_id").size()
    recent = hist[hist["month"] > origin - pd.DateOffset(months=12)].groupby("route_id")["passengers"].sum()
    return n_hist[n_hist >= config.MIN_HISTORY_MONTHS].index.intersection(recent[recent > 0].index)


def training_rows(df: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    """Rows with a known target up to the origin, excluding COVID-distorted targets."""
    m = (df["month"] <= origin) & df["passengers"].notna() & df["lag_12"].notna()
    m &= ~df["month"].between(COVID_START, COVID_END)
    return df[m]


for name, w in WINDOWS.items():
    w["origin"] = w["start"] - MONTH
    w["routes"] = eligible_routes(panel, w["origin"])
    w["rows"] = panel[panel["month"].between(w["start"], w["end"]) & panel["route_id"].isin(w["routes"])
                      & panel["passengers"].notna()].copy()
    log.info(f"{name:5s}: {w['start']:%Y-%m} → {w['end']:%Y-%m} | origin {w['origin']:%Y-%m} | "
             f"{len(w['routes']):,} routes | {w['rows']['passengers'].sum():,.0f} passengers")

# %% [markdown]
# ## A4 · Baselines: seasonal naive and seasonal naive + drift

# %%
def predict_naive(rows: pd.DataFrame) -> pd.Series:
    return rows["lag_12"].fillna(0)


def predict_drift(rows: pd.DataFrame) -> pd.Series:
    growth = (1 + rows["yoy_growth_l12"].fillna(0)).clip(0.5, 2.0)
    # the growth window (t-35 … t-12) must not straddle COVID, or "recovery" looks like growth
    straddles = ((rows["month"] - pd.DateOffset(months=35)) <= COVID_END) & \
                ((rows["month"] - pd.DateOffset(months=12)) >= COVID_START)
    growth = growth.where(~straddles, 1.0)
    return (rows["lag_12"].fillna(rows["roll12_mean_l12"]).fillna(0) * growth)


for w in WINDOWS.values():
    w["rows"]["pred_seasonal_naive"] = predict_naive(w["rows"])
    w["rows"]["pred_naive_drift"] = predict_drift(w["rows"])

# %% [markdown]
# ## A5 · Holt-Winters (exponential smoothing) per route
# * fitted on `log1p(passengers)` → multiplicative seasonality in passenger terms
# * damped additive trend (avoids runaway growth), additive seasonality, period 12
# * **COVID bridge:** months inside the COVID window are replaced by the geometric
#   mean of the same calendar month just before and just after the shock, so the
#   model doesn't learn a fake collapse/recovery trend
# * fitted for the `HW_MAX_SERIES` biggest routes (≈ almost all passengers);
#   smaller routes fall back to seasonal-naive + drift

# %%
def bridge_covid(s: pd.Series) -> pd.Series:
    win = (s.index >= COVID_START) & (s.index <= COVID_END)
    if not win.any():
        return s
    logs = np.log1p(s.astype(float))
    pre, post = logs[s.index < COVID_START], logs[s.index > COVID_END]
    for m in s.index[win]:
        cands = [x.iloc[-1] for x in (pre[pre.index.month == m.month],) if len(x)]
        cands += [x.iloc[0] for x in (post[post.index.month == m.month],) if len(x)]
        logs[m] = np.mean(cands) if cands else np.nan
    return np.expm1(logs.interpolate(limit_direction="both"))


def holt_winters_one(series: pd.Series, horizon: int) -> np.ndarray | None:
    s = bridge_covid(series).tail(config.HW_HISTORY_MONTHS)
    if len(s) < 24 or s.isna().any():
        return None
    try:
        fit = ExponentialSmoothing(np.log1p(s.values), trend="add", damped_trend=True, seasonal="add",
                                   seasonal_periods=12, initialization_method="estimated").fit(optimized=True)
        return np.clip(np.expm1(fit.forecast(horizon)), 0, None)
    except Exception:  # noqa: BLE001
        return None


def holt_winters_window(df: pd.DataFrame, route_ids, origin, months) -> pd.DataFrame:
    hist = df[(df["month"] <= origin) & df["route_id"].isin(route_ids)]
    vol = hist[hist["month"] > origin - pd.DateOffset(months=12)].groupby("route_id")["passengers"].sum()
    top = vol.sort_values(ascending=False).head(config.HW_MAX_SERIES).index
    series = {rid: g.set_index("month")["passengers"] for rid, g in hist[hist["route_id"].isin(top)].groupby("route_id")}
    results = Parallel(n_jobs=-1, batch_size=32)(
        delayed(holt_winters_one)(s, len(months)) for s in series.values())
    out = [pd.DataFrame({"route_id": rid, "month": months, "pred_holt_winters": fc})
           for rid, fc in zip(series.keys(), results) if fc is not None]
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["route_id", "month", "pred_holt_winters"])


for name, w in WINDOWS.items():
    months = pd.date_range(w["start"], periods=H, freq="MS")
    hw = holt_winters_window(panel, w["routes"], w["origin"], months)
    w["rows"] = w["rows"].drop(columns="pred_holt_winters", errors="ignore").merge(hw, on=["route_id", "month"], how="left")
    covered = w["rows"]["pred_holt_winters"].notna()
    w["rows"]["pred_holt_winters"] = w["rows"]["pred_holt_winters"].fillna(w["rows"]["pred_naive_drift"])
    log.info(f"Holt-Winters {name}: fitted {hw['route_id'].nunique():,} routes covering "
             f"{w['rows'].loc[covered, 'passengers'].sum() / w['rows']['passengers'].sum():.1%} of passengers")

# %% [markdown]
# ## A6 · LightGBM global model
# **Ratio target:** `r = passengers / base` with sample weight `base` and L1 loss.
# Then Σ base·|r − r̂| = Σ |y − ŷ| — the model directly minimises the W-MAPE numerator,
# and one model can serve routes of 50 or 500,000 passengers a month.
#
# 1. train on rows before the validation window, early-stop on the validation window
# 2. retrain with that number of trees on everything before the test window → test forecast
# 3. retrain on all history → the real 12-month-ahead forecast (A9)

# %%
def ratio_target(df: pd.DataFrame, target: str = "passengers") -> pd.Series:
    return (df[target] / df["base"]).clip(0, 10)


def fit_lgbm(train: pd.DataFrame, features, params, n_estimators=None, valid: pd.DataFrame | None = None,
             target: str = "passengers"):
    params = {**params, **({"n_estimators": n_estimators} if n_estimators else {})}
    model = lgb.LGBMRegressor(**params)
    fit_kw = dict(sample_weight=train["base"])
    if valid is not None:
        fit_kw.update(eval_set=[(valid[features], ratio_target(valid, target))], eval_sample_weight=[valid["base"]],
                      callbacks=[lgb.early_stopping(config.EARLY_STOPPING_ROUNDS, verbose=False)])
    model.fit(train[features], ratio_target(train, target), **fit_kw)
    return model


def predict_lgbm(model, rows: pd.DataFrame, features) -> np.ndarray:
    return np.clip(model.predict(rows[features]), 0, None) * rows["base"].values


v, t = WINDOWS["valid"], WINDOWS["test"]
model_v = fit_lgbm(training_rows(panel, v["origin"]), ROUTE_FEATURES, config.LGBM_PARAMS, valid=v["rows"])
best_iter = model_v.best_iteration_ or config.LGBM_PARAMS["n_estimators"]
v["rows"]["pred_lightgbm"] = predict_lgbm(model_v, v["rows"], ROUTE_FEATURES)
log.info(f"LightGBM: best iteration on validation = {best_iter}")

model_t = fit_lgbm(training_rows(panel, t["origin"]), ROUTE_FEATURES, config.LGBM_PARAMS, n_estimators=best_iter)
t["rows"]["pred_lightgbm"] = predict_lgbm(model_t, t["rows"], ROUTE_FEATURES)

for w in WINDOWS.values():
    w["rows"]["pred_ensemble"] = 0.5 * (w["rows"]["pred_lightgbm"] + w["rows"]["pred_holt_winters"])

# %% [markdown]
# ## A7 · Model selection on validation, final W-MAPE on test

# %%
MODELS = ["seasonal_naive", "naive_drift", "holt_winters", "lightgbm", "ensemble"]
route_scores = pd.DataFrame({name: {m: wmape(w["rows"]["passengers"], w["rows"][f"pred_{m}"]) for m in MODELS}
                             for name, w in WINDOWS.items()})
best_route_model = route_scores["valid"].idxmin()
route_final_wmape = route_scores.loc[best_route_model, "test"]
log.info("Route-level W-MAPE\n" + route_scores.round(4).to_string())
log.info(f"selected on validation: {best_route_model} → TEST W-MAPE = {route_final_wmape:.4f}")
route_scores.style.format("{:.2%}") if IN_NOTEBOOK else route_scores

# %% [markdown]
# ### Error breakdown: by origin country and by distance band

# %%
tr = t["rows"].assign(pred=t["rows"][f"pred_{best_route_model}"], abs_err=lambda d: (d["passengers"] - d["pred"]).abs())
by_country = (tr.groupby("o_iso3", observed=True)
                .agg(passengers=("passengers", "sum"), abs_err=("abs_err", "sum"), routes=("route_id", "nunique"))
                .assign(wmape=lambda d: d["abs_err"] / d["passengers"])
                .sort_values("passengers", ascending=False))
by_haul = (tr.groupby("haul", observed=True).agg(passengers=("passengers", "sum"), abs_err=("abs_err", "sum"))
             .assign(wmape=lambda d: d["abs_err"] / d["passengers"]))
by_country.to_csv(config.OUTPUT_DIR / "route_wmape_by_origin_country.csv")
log.info("test W-MAPE by haul:\n" + by_haul["wmape"].round(4).to_string())
by_country.head(15)

# %% [markdown]
# ### Feature importance (gain)

# %%
importance = (pd.DataFrame({"feature": ROUTE_FEATURES,
                            "gain": model_t.booster_.feature_importance(importance_type="gain")})
                .sort_values("gain", ascending=False))
importance["share"] = importance["gain"] / importance["gain"].sum()
importance.to_csv(config.OUTPUT_DIR / "feature_importance_routes.csv", index=False)
importance.head(15)

# %% [markdown]
# ### Actual vs forecast for the biggest routes (test window)

# %%
top_routes = tr.groupby("route_id")["passengers"].sum().nlargest(6).index
fig, axes = plt.subplots(2, 3, figsize=(16, 7), sharex=True)
for ax, rid in zip(axes.flat, top_routes):
    hist = panel[(panel["route_id"] == rid) & (panel["month"] >= test_start - pd.DateOffset(months=36))
                 & (panel["month"] <= LAST_MONTH)]
    pr = tr[tr["route_id"] == rid]
    ax.plot(hist["month"], hist["passengers"], color="#4a4a4a", lw=1.5, label="actual")
    ax.plot(pr["month"], pr["pred"], color="#d1495b", lw=2, ls="--", label=f"forecast ({best_route_model})")
    ax.axvline(test_start, color="#999", lw=0.8)
    ax.set_title(f"{rid}  (W-MAPE {wmape(pr['passengers'], pr['pred']):.1%})", fontsize=10)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x / 1e3:,.0f}k"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax.tick_params(axis="x", labelsize=8, rotation=45)
axes.flat[0].legend(fontsize=8)
fig.suptitle("Origin → destination passengers: test-window forecast vs actual", fontsize=12)
fig.tight_layout()
fig.savefig(config.OUTPUT_DIR / "route_forecast_examples.png", dpi=120)
if not IN_NOTEBOOK:
    plt.close(fig)

# %% [markdown]
# ## A8 · Save test predictions

# %%
pred_cols = [f"pred_{m}" for m in MODELS]
t["rows"][["route_id", "origin_icao", "dest_icao", "o_iso3", "d_iso3", "month", "passengers"] + pred_cols] \
    .to_csv(config.OUTPUT_DIR / "route_test_predictions.csv", index=False)

# %% [markdown]
# ## A9 · Production forecast: next 12 months for every active route
# Retrain on the full history (same number of trees) and forecast the appended
# future months with the model chosen on validation.

# %%
fut_origin = LAST_MONTH
fut_routes = eligible_routes(panel, fut_origin)
fut = panel[(panel["month"] > fut_origin) & panel["route_id"].isin(fut_routes)].copy()
fut["pred_seasonal_naive"] = predict_naive(fut)
fut["pred_naive_drift"] = predict_drift(fut)
if best_route_model in ("lightgbm", "ensemble"):
    model_f = fit_lgbm(training_rows(panel, fut_origin), ROUTE_FEATURES, config.LGBM_PARAMS, n_estimators=best_iter)
    fut["pred_lightgbm"] = predict_lgbm(model_f, fut, ROUTE_FEATURES)
if best_route_model in ("holt_winters", "ensemble"):
    hw = holt_winters_window(panel, fut_routes, fut_origin, future_months)
    fut = fut.merge(hw, on=["route_id", "month"], how="left")
    fut["pred_holt_winters"] = fut["pred_holt_winters"].fillna(fut["pred_naive_drift"])
if best_route_model == "ensemble":
    fut["pred_ensemble"] = 0.5 * (fut["pred_lightgbm"] + fut["pred_holt_winters"])
fut["forecast_passengers"] = fut[f"pred_{best_route_model}"].round()
fut["model"] = best_route_model
route_forecast = fut[["route_id", "origin_icao", "dest_icao", "o_iso3", "d_iso3", "month", "forecast_passengers", "model"]]
route_forecast.to_csv(config.OUTPUT_DIR / "forecast_routes_next12m.csv", index=False)
log.info(f"future forecast: {route_forecast['route_id'].nunique():,} routes × {H} months, "
         f"{route_forecast['forecast_passengers'].sum():,.0f} passengers in total")
route_forecast.head()

# %% [markdown]
# ---
# # Track B · Country-level annual forecast (every country)
# Same recipe at yearly grain: lags ≥ 2 years (the horizon), ratio target,
# COVID years (2020–21) removed from training targets and bridged for Holt.

# %%
HC = config.COUNTRY_HORIZON
COVID_YEARS = {2020, 2021}
ct = countries.copy()
full_years = (ct.groupby("iso3")["year"].agg(["min", "max"]).reset_index()
                .apply(lambda r: pd.DataFrame({"iso3": r["iso3"], "year": range(r["min"], r["max"] + 1)}), axis=1))
grid = pd.concat(list(full_years), ignore_index=True) if len(ct) else pd.DataFrame(columns=["iso3", "year"])
ct = grid.merge(ct, on=["iso3", "year"], how="left")
for c in ["region", "subregion", "continent", "n_large_airports", "n_medium_airports", "n_scheduled_airports"]:
    ct[c] = ct.groupby("iso3")[c].transform(lambda s: s.ffill().bfill())

LAST_YEAR = int(ct["year"].max()) if len(ct) else None
COUNTRY_ENABLED = LAST_YEAR is not None and ct["iso3"].nunique() > 20
if not COUNTRY_ENABLED:
    log.warning("country-level data unavailable — Track B skipped")

# %% [markdown]
# ## B1 · Features (lags ≥ horizon) and future years

# %%
def add_country_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["iso3", "year"]).copy()
    g = df.groupby("iso3")["air_passengers"]
    for lag in (HC, HC + 1, HC + 2, HC + 3):
        df[f"lag_{lag}"] = g.shift(lag)
    df["growth_l2"] = (df[f"lag_{HC}"] / df[f"lag_{HC + 1}"] - 1).clip(-1, 5)
    df["cagr3_l2"] = ((df[f"lag_{HC}"] / df[f"lag_{HC + 3}"]) ** (1 / 3) - 1).clip(-1, 2)
    df["log_lag_2"] = np.log1p(df[f"lag_{HC}"])
    df["pax_per_capita_l2"] = df[f"lag_{HC}"] / df["population"]
    df["covid_in_lag"] = df["year"].sub(HC).isin(COVID_YEARS).astype(int) | df["year"].sub(HC + 1).isin(COVID_YEARS).astype(int)
    df["base"] = df[f"lag_{HC}"].fillna(df[f"lag_{HC + 1}"]).fillna(1.0).clip(lower=1.0)
    return df


if COUNTRY_ENABLED:
    fut_years = pd.DataFrame({"year": range(LAST_YEAR + 1, LAST_YEAR + HC + 1)})
    active_c = ct.loc[(ct["year"] == LAST_YEAR) & ct["air_passengers"].notna(),
                      ["iso3", "region", "subregion", "continent", "n_large_airports", "n_medium_airports",
                       "n_scheduled_airports"]]
    ct_future = active_c.merge(fut_years, how="cross").merge(
        population[["iso3", "year", "population", "log_population", "pop_growth_1y", "pop_cagr_5y"]],
        on=["iso3", "year"], how="left")
    ct = add_country_features(pd.concat([ct, ct_future], ignore_index=True))
    for c in ["region", "subregion", "continent"]:
        ct[c] = ct[c].astype("string").fillna("UNK").astype("category")
    COUNTRY_FEATURES = [f"lag_{HC}", f"lag_{HC + 1}", f"lag_{HC + 2}", "growth_l2", "cagr3_l2", "log_lag_2",
                        "pax_per_capita_l2", "covid_in_lag", "log_population", "pop_growth_1y", "pop_cagr_5y",
                        "n_large_airports", "n_medium_airports", "n_scheduled_airports",
                        "region", "subregion", "continent"]

# %% [markdown]
# ## B2 · Windows, models and W-MAPE

# %%
def bridge_covid_years(s: pd.Series) -> pd.Series:
    s = s.copy().astype(float)
    s[s.index.isin(COVID_YEARS)] = np.nan
    return np.expm1(np.log1p(s).interpolate(limit_area="inside")).dropna()


def holt_country(s: pd.Series, horizon: int):
    s = bridge_covid_years(s).tail(25)
    if len(s) < 8:
        return None
    try:
        fit = ExponentialSmoothing(np.log1p(s.values), trend="add", damped_trend=True,
                                   initialization_method="estimated").fit()
        return np.expm1(fit.forecast(horizon))
    except Exception:  # noqa: BLE001
        return None


country_scores, country_final_wmape, best_country_model = None, None, None
if COUNTRY_ENABLED:
    c_test_start = LAST_YEAR - config.COUNTRY_TEST_YEARS + 1
    c_valid_start = c_test_start - config.COUNTRY_VALID_YEARS
    if set(range(c_valid_start, c_test_start)) & COVID_YEARS:
        c_valid_start = min(COVID_YEARS) - config.COUNTRY_VALID_YEARS
    c_windows = {"valid": (c_valid_start, c_valid_start + config.COUNTRY_VALID_YEARS - 1),
                 "test": (c_test_start, LAST_YEAR)}
    c_rows, c_best_iter = {}, None
    c_params = {**config.LGBM_PARAMS, "num_leaves": 15, "min_child_samples": 20, "learning_rate": 0.03}

    for name, (y0, y1) in c_windows.items():
        origin = y0 - 1
        known = ct[(ct["year"] <= origin) & ct["air_passengers"].notna()]
        n_hist = known.groupby("iso3").size()
        last_known = known[known["year"] == origin].set_index("iso3")["air_passengers"]
        ok = n_hist[n_hist >= 8].index.intersection(last_known.index)
        rows = ct[ct["year"].between(y0, y1) & ct["iso3"].isin(ok) & ct["air_passengers"].notna()].copy()
        rows["pred_naive"] = rows["iso3"].map(last_known)
        hc = {iso: holt_country(g.set_index("year")["air_passengers"], y1 - origin)
              for iso, g in known[known["iso3"].isin(ok)].groupby("iso3")}
        rows["pred_holt"] = [hc[i][y - origin - 1] if hc.get(i) is not None else np.nan
                             for i, y in zip(rows["iso3"], rows["year"])]
        rows["pred_holt"] = rows["pred_holt"].fillna(rows["pred_naive"])
        train = ct[(ct["year"] <= origin) & ct["air_passengers"].notna() & ct[f"lag_{HC}"].notna()
                   & ~ct["year"].isin(COVID_YEARS)]
        if name == "valid":
            m = fit_lgbm(train, COUNTRY_FEATURES, c_params, valid=rows, target="air_passengers")
            c_best_iter = m.best_iteration_ or c_params["n_estimators"]
        else:
            m = fit_lgbm(train, COUNTRY_FEATURES, c_params, n_estimators=c_best_iter, target="air_passengers")
        rows["pred_lightgbm"] = predict_lgbm(m, rows, COUNTRY_FEATURES)
        rows["pred_ensemble"] = 0.5 * (rows["pred_lightgbm"] + rows["pred_holt"])
        c_rows[name] = rows
        log.info(f"country {name}: {y0}–{y1}, {rows['iso3'].nunique()} countries")

    C_MODELS = ["naive", "holt", "lightgbm", "ensemble"]
    country_scores = pd.DataFrame({n: {m: wmape(r["air_passengers"], r[f"pred_{m}"]) for m in C_MODELS}
                                   for n, r in c_rows.items()})
    best_country_model = country_scores["valid"].idxmin()
    country_final_wmape = country_scores.loc[best_country_model, "test"]
    log.info("Country-level W-MAPE\n" + country_scores.round(4).to_string())
    log.info(f"selected on validation: {best_country_model} → TEST W-MAPE = {country_final_wmape:.4f}")
    c_rows["test"][["iso3", "year", "air_passengers"] + [f"pred_{m}" for m in C_MODELS]] \
        .to_csv(config.OUTPUT_DIR / "country_test_predictions.csv", index=False)
country_scores

# %% [markdown]
# ## B3 · Country forecast for the next years (used by script 06 for growth)

# %%
if COUNTRY_ENABLED:
    known = ct[ct["air_passengers"].notna()]
    last_known = known[known["year"] == LAST_YEAR].set_index("iso3")["air_passengers"]
    cf = ct[ct["year"] > LAST_YEAR].copy()
    full_train = known[known[f"lag_{HC}"].notna() & ~known["year"].isin(COVID_YEARS)]
    m = fit_lgbm(full_train, COUNTRY_FEATURES, c_params, n_estimators=c_best_iter, target="air_passengers")
    cf["pred_lightgbm"] = predict_lgbm(m, cf, COUNTRY_FEATURES)
    hc = {iso: holt_country(g.set_index("year")["air_passengers"], HC) for iso, g in known.groupby("iso3")}
    cf["pred_holt"] = [hc[i][y - LAST_YEAR - 1] if hc.get(i) is not None else np.nan
                       for i, y in zip(cf["iso3"], cf["year"])]
    cf["pred_naive"] = cf["iso3"].map(last_known)
    cf["pred_holt"] = cf["pred_holt"].fillna(cf["pred_naive"])
    cf["pred_ensemble"] = 0.5 * (cf["pred_lightgbm"] + cf["pred_holt"])
    cf["forecast_air_passengers"] = cf[f"pred_{best_country_model}"].round()
    cf["growth_vs_last_actual"] = cf["forecast_air_passengers"] / cf["iso3"].map(last_known)
    cf["last_actual_year"] = LAST_YEAR
    cf[["iso3", "year", "forecast_air_passengers", "growth_vs_last_actual", "last_actual_year"]] \
        .to_csv(config.OUTPUT_DIR / "forecast_countries.csv", index=False)
    log.info(f"country forecast written for {cf['iso3'].nunique()} countries, years {LAST_YEAR + 1}–{LAST_YEAR + HC}")

# %% [markdown]
# ---
# # Final metrics

# %%
metrics = {
    "final_wmape": round(float(route_final_wmape), 4),
    "final_wmape_definition": "Route-level (origin->destination) monthly passengers, test window, "
                              "model chosen on validation",
    "route_level": {
        "selected_model": best_route_model,
        "test_wmape": round(float(route_final_wmape), 4),
        "test_window": f"{test_start:%Y-%m} to {LAST_MONTH:%Y-%m}",
        "valid_window": f"{valid_start:%Y-%m} to {valid_end:%Y-%m}",
        "routes_evaluated": int(len(t["routes"])),
        "test_passengers": float(t["rows"]["passengers"].sum()),
        "wmape_by_model": route_scores.round(4).to_dict(),
        "lightgbm_trees": int(best_iter),
    },
    "country_level": None if not COUNTRY_ENABLED else {
        "selected_model": best_country_model,
        "test_wmape": round(float(country_final_wmape), 4),
        "test_years": f"{c_windows['test'][0]}-{c_windows['test'][1]}",
        "valid_years": f"{c_windows['valid'][0]}-{c_windows['valid'][1]}",
        "countries_evaluated": int(c_rows["test"]["iso3"].nunique()),
        "wmape_by_model": country_scores.round(4).to_dict(),
    },
}
write_json(metrics, config.OUTPUT_DIR / "metrics.json")
log.info(f"FINAL route-level TEST W-MAPE = {route_final_wmape:.2%}  ({best_route_model})")
if COUNTRY_ENABLED:
    log.info(f"country-level TEST W-MAPE  = {country_final_wmape:.2%}  ({best_country_model})")
