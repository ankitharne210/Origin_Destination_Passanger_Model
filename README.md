# Flight Passenger Traffic Forecasting — Origin → Destination, every airport & country

A modular pipeline built only on **open data**. Each dataset has its own pipeline script,
the scripts are integrated step by step, and a time-series model forecasts passenger
traffic. Everything is evaluated with **W-MAPE**.

```
01_population_pipeline.py      World Bank population            → data/processed/population_clean
02_airports_pipeline.py        OurAirports + OpenFlights        → data/processed/airports_clean, openflights_routes_clean
03_air_traffic_pipeline.py     Eurostat O-D + World Bank pax    → data/processed/od_monthly_traffic, country_air_passengers
04_integration_pipeline.py     joins + gravity/geo features     → data/processed/model_table_routes, model_table_countries
05_forecast_model.py           time-series models + W-MAPE      → outputs/metrics.json, forecasts, plots
06_global_route_estimates.py   extend to every world route      → outputs/global_od_estimates.csv
run_all.py                     runs 01→06 and prints the FINAL W-MAPE
```

Every `.py` file is written in Jupyter "percent" format (`# %%` code cells, `# %% [markdown]`
explanation cells). Matching `.ipynb` notebooks are included. Open either one in Jupyter,
VS Code or PyCharm. Notebook and script give the same results.

## Quick start

```bash
pip install -r requirements.txt
python run_all.py                 # full pipeline → prints the final W-MAPE
# or one at a time:
python 01_population_pipeline.py
python 02_airports_pipeline.py
python 03_air_traffic_pipeline.py
python 04_integration_pipeline.py
python 05_forecast_model.py
python 06_global_route_estimates.py
```

Options: `python run_all.py --refresh` re-downloads all data. `python run_all.py --from 5` resumes from a step.
For a quick trial run with a few countries: `EUROSTAT_COUNTRIES=de,fr,ie python run_all.py`.

The first full run downloads about 35 Eurostat files plus the reference data. Downloads are cached in `data/raw/`,
so later runs reuse them. Expect roughly 10–20 minutes on a laptop for all European reporting countries.
Most of that time goes to step 05.

## Data sources (all open)

| Dataset | Source | Grain | Used for |
|---|---|---|---|
| Population | World Bank `SP.POP.TOTL` (API), GitHub `datasets/population` mirror as fallback | country × year | gravity features, growth |
| Country codes | GitHub `datasets/country-codes` | country | ISO-2 ↔ ISO-3, region |
| Airports | OurAirports `airports.csv` (public domain) | airport | coordinates, size, ICAO/IATA |
| Route network | OpenFlights `routes.dat` (2014 snapshot) | airline route | hub-ness, competition, global network |
| **O-D traffic** | **Eurostat `avia_par_<cc>`** (`PAS_CRD_DEP` + `PAS_CRD_ARR`) | **airport pair × month** | **forecast target** |
| Country traffic | World Bank `IS.AIR.PSGR` (ICAO) | country × year | every-country forecast, features |

**About global coverage:** no open dataset publishes monthly passengers for every airport
pair in the world. Commercial sources such as OAG, Cirium and IATA do.
Eurostat is the richest open O-D source. It covers every route that touches a European
reporting airport, and those routes reach partner airports on every continent.
To cover the rest of the world, the pipeline does two more things.
World Bank data gives a forecast for **every country**. Script 06 then trains a demand
model on the routes with observed traffic and applies it to all ~37k routes in the global
network, so every airport pair gets an estimate. Every row in `global_od_estimates.csv`
is labelled either `eurostat_actual` or `model_estimate`.

## How the model works

**Target:** monthly passengers from an origin airport to a destination airport.

**Validation, with no look-ahead:**
```
──── train ────┤── valid (12 m) ──┤── test (12 m) ──┤→ future 12 m
```
The validation window is used to choose the model and the number of LightGBM trees.
The test window is never used for any choice, and its score is the reported **final W-MAPE**.
Every feature looks back at least 12 months, so all 12 test months are forecast directly from one origin.

**Models compared:** seasonal naive · seasonal naive + drift · Holt-Winters (ETS, per route,
with a COVID-bridged history) · LightGBM global model · ensemble.

**LightGBM objective:** the model predicts the ratio `passengers / last-year level`. It uses an L1 loss
weighted by that level. The sum of weight × |ratio error| then equals Σ|y − ŷ|, the W-MAPE
numerator, so the model directly minimises the metric.

**Main engineered features:**
- lags 12/13/14/24/36 and rolling means
- year-on-year growth and seasonal index
- airport-level momentum
- great-circle distance
- gravity term: log Pop_o + log Pop_d − 2·log distance
- airport size and hub score
- airlines on the route
- country air traffic, lagged one year to avoid leakage
- COVID flags

**COVID handling:** target months from 2020-03 to 2022-03 are left out of training.
Lags that fall in that window are flagged. Holt-Winters gets a history where those months are
rebuilt from the same calendar months just before and just after the shock.
If the validation window overlaps COVID, it is moved back to 2019.

## Outputs

| File | Content |
|---|---|
| `outputs/metrics.json` | final W-MAPE, W-MAPE of every model on valid/test, country-level and global CV scores |
| `outputs/route_test_predictions.csv` | test-window actuals and the predictions of every model |
| `outputs/route_wmape_by_origin_country.csv` | error breakdown |
| `outputs/feature_importance_routes.csv` | LightGBM gain importance |
| `outputs/route_forecast_examples.png` | actual vs forecast for the biggest routes |
| `outputs/forecast_routes_next12m.csv` | next 12 months, every active O-D route |
| `outputs/forecast_countries.csv` | next 2 years, every country |
| `outputs/global_od_estimates.csv` | every route in the world network: actual or estimated annual passengers + next-12-month projection |

## Notes

- **Behind a corporate proxy:** set `HTTPS_PROXY`, or download a file manually. The error message names
  the exact path to save it to. For the World Bank air-passenger series, save the
  unzipped CSV from https://data.worldbank.org/indicator/IS.AIR.PSGR as
  `data/raw/worldbank_IS.AIR.PSGR.csv`.
- **Country-level score:** it depends on how recent the World Bank series is. If the latest
  years still reflect the post-COVID recovery, expect a higher W-MAPE there than at route level.
- **Parameters:** all windows, thresholds and LightGBM settings are in `config.py`.
- **Adding another dataset** (e.g. GDP): copy `01_population_pipeline.py` and change the
  indicator to `NY.GDP.MKTP.KD`. Then join it in `04_integration_pipeline.py` the same way
  population is joined, and add the new column names to `ROUTE_FEATURES` in `05_forecast_model.py`.
