"""
config.py — single place for every path, data-source URL and model parameter.

Every pipeline script imports this module, so changing a value here
(e.g. the test window or the list of Eurostat reporting countries)
changes it for the whole project.
"""
import os
from datetime import date
from pathlib import Path

# ---------------------------------------------------------------------------
# Folder layout (created automatically by common.ensure_dirs)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"              # untouched downloads (cache)
PROCESSED_DIR = DATA_DIR / "processed"  # cleaned, feature-engineered tables
OUTPUT_DIR = BASE_DIR / "outputs"       # metrics, forecasts, plots

# ---------------------------------------------------------------------------
# Open data sources.  Each entry is a list: the first URL is the official
# source, later URLs are mirrors tried if the first one fails.
# ---------------------------------------------------------------------------
CURRENT_YEAR = date.today().year

# World Bank Indicators API (JSON, paginated)
WB_API_TEMPLATE = (
    "https://api.worldbank.org/v2/country/all/indicator/{indicator}"
    "?format=json&per_page=20000&date={start}:{end}&page={page}"
)
WB_POPULATION_INDICATOR = "SP.POP.TOTL"      # total population
WB_AIR_PASSENGER_INDICATOR = "IS.AIR.PSGR"   # air passengers carried (ICAO, via World Bank)

# Mirror of the same World Bank population series (used if the API is unreachable)
POPULATION_MIRROR_URLS = [
    "https://raw.githubusercontent.com/datasets/population/main/data/population.csv",
]

# ISO-3166 country reference (ISO2 <-> ISO3, region, continent)
COUNTRY_CODES_URLS = [
    "https://raw.githubusercontent.com/datasets/country-codes/main/data/country-codes.csv",
]

# OurAirports — every airport in the world (public domain)
OURAIRPORTS_AIRPORTS_URLS = [
    "https://davidmegginson.github.io/ourairports-data/airports.csv",
    "https://raw.githubusercontent.com/davidmegginson/ourairports-data/main/airports.csv",
]

# OpenFlights — global airline route network (ODbL; snapshot, last updated 2014)
OPENFLIGHTS_ROUTES_URLS = [
    "https://raw.githubusercontent.com/jpatokal/openflights/master/data/routes.dat",
]

# Eurostat — monthly passengers between each reporting airport and its partner
# airports (dataset family avia_par_<country>).  We request only:
#   freq=M (monthly), unit=PAS (passengers),
#   tra_meas=PAS_CRD_DEP (departing) + PAS_CRD_ARR (arriving)
# which gives a DIRECTED origin -> destination flow.
EUROSTAT_URL_TEMPLATE = (
    "https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data/avia_par_{cc}/"
    "M.PAS.PAS_CRD_DEP+PAS_CRD_ARR.?format=TSV&compressed=false&startPeriod={start}"
)
# Eurostat reporting countries (Eurostat 2-letter codes; EL = Greece, UK = United Kingdom)
EUROSTAT_REPORTING_COUNTRIES = [
    "at", "be", "bg", "ch", "cy", "cz", "de", "dk", "ee", "el", "es", "fi", "fr",
    "hr", "hu", "ie", "is", "it", "lt", "lu", "lv", "me", "mk", "mt", "nl", "no",
    "pl", "pt", "ro", "rs", "se", "si", "sk", "tr", "uk",
]
# Quick runs / debugging: override the list, e.g.  EUROSTAT_COUNTRIES=de,fr,ie python 03_...py
if os.getenv("EUROSTAT_COUNTRIES"):
    EUROSTAT_REPORTING_COUNTRIES = [c.strip().lower() for c in os.environ["EUROSTAT_COUNTRIES"].split(",")]
EUROSTAT_TO_ISO2 = {"EL": "GR", "UK": "GB"}   # the only codes that differ from ISO

# ---------------------------------------------------------------------------
# Time windows
# ---------------------------------------------------------------------------
POPULATION_START_YEAR = 1990
POPULATION_PROJECT_TO = CURRENT_YEAR + 2       # extrapolate population up to here
POPULATION_GROWTH_WINDOW = 5                   # years used for the extrapolation trend

TRAFFIC_START = "2012-01"                      # first month of route traffic to fetch
AIR_PAX_START_YEAR = 1990

# COVID-19 shock window — used for flags and to drop distorted training targets
COVID_START = "2020-03"
COVID_END = "2022-03"

# ---------------------------------------------------------------------------
# Route-level (origin -> destination, monthly) forecasting
# ---------------------------------------------------------------------------
FORECAST_HORIZON = 12        # months ahead; every lag feature is >= this, so the
                             # model forecasts all 12 months directly (no recursion)
TEST_MONTHS = 12             # final hold-out = last 12 months of data
VALID_MONTHS = 12            # model selection window = the 12 months before test
MIN_HISTORY_MONTHS = 36      # a route needs this much history to be evaluated
HW_MAX_SERIES = 1500         # Holt-Winters fitted on the N biggest routes; the rest
                             # fall back to seasonal-naive-with-drift
HW_HISTORY_MONTHS = 60       # history window given to Holt-Winters

# ---------------------------------------------------------------------------
# Country-level (annual) forecasting
# ---------------------------------------------------------------------------
COUNTRY_HORIZON = 2          # years ahead
COUNTRY_TEST_YEARS = 2
COUNTRY_VALID_YEARS = 2

# ---------------------------------------------------------------------------
# LightGBM
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
LGBM_PARAMS = dict(
    objective="l1",          # L1 on the ratio target, weighted by volume == WMAPE
    learning_rate=0.05,
    num_leaves=63,
    min_child_samples=50,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    n_estimators=3000,
    random_state=RANDOM_STATE,
    verbose=-1,
)
EARLY_STOPPING_ROUNDS = 100
