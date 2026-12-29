# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # 02 · World Airports Pipeline
#
# **Goal:** one clean master record per airport (keyed by **ICAO code**, the key
# used in the traffic data) enriched with size, location and network-connectivity
# features, plus a cleaned global route list used later to extrapolate to every
# airport pair in the world.
#
# | Step | What happens |
# |---|---|
# | 1. Fetch | OurAirports `airports.csv` (~86k facilities, public domain) and OpenFlights `routes.dat` (~67k airline routes) |
# | 2. Clean airports | keep real airports, fix codes, validate coordinates, de-duplicate ICAO codes |
# | 3. Join countries | ISO-2 → ISO-3, region (from step 01) |
# | 4. Network features | route degree, number of airlines, hub score from OpenFlights |
# | 5. Country features | how many large/medium airports each country has |
#
# **Outputs** → `data/processed/airports_clean.*`, `data/processed/openflights_routes_clean.*`

# %%
import numpy as np
import pandas as pd

import config
from common import download, ensure_dirs, get_logger, load_table, parse_cli, save_table

log = get_logger("02_airports")
args = parse_cli()
ensure_dirs()
country_ref = load_table("country_reference")

# %% [markdown]
# ## 1 · Fetch
# ⚠️ *Pitfall:* the `continent` column uses **`NA`** for North America and
# `iso_country` uses **`NA`** for Namibia — read with `keep_default_na=False`
# or ~40k airports silently lose their continent/country.

# %%
ap_path = download(config.OURAIRPORTS_AIRPORTS_URLS, config.RAW_DIR / "ourairports_airports.csv",
                   refresh=args.refresh, logger=log)
rt_path = download(config.OPENFLIGHTS_ROUTES_URLS, config.RAW_DIR / "openflights_routes.dat",
                   refresh=args.refresh, logger=log)

airports_raw = pd.read_csv(ap_path, keep_default_na=False, na_values=[""], low_memory=False)
log.info(f"raw airports: {len(airports_raw):,}")
airports_raw["type"].value_counts()

# %% [markdown]
# ## 2 · Clean airports
# * **Type filter** — keep `large_airport`, `medium_airport`, `small_airport`;
#   heliports, seaplane bases, balloon ports and closed fields carry no airline passengers.
# * **ICAO code** — prefer `icao_code`; otherwise use `gps_code` / `ident` if it is a
#   valid 4-letter ICAO pattern. Eurostat identifies airports by ICAO.
# * **IATA code** — validated 3-letter code (OpenFlights uses IATA).
# * **Coordinates** — must be inside valid lat/lon ranges.
# * **Duplicates** — if two rows claim the same ICAO code, keep the bigger / scheduled one.

# %%
KEEP_TYPES = {"large_airport": 3, "medium_airport": 2, "small_airport": 1}
ap = airports_raw[airports_raw["type"].isin(KEEP_TYPES)].copy()

def valid_code(s: pd.Series, n: int) -> pd.Series:
    s = s.astype("string").str.strip().str.upper()
    return s.where(s.str.fullmatch(rf"[A-Z]{{{n}}}", na=False))

icao = valid_code(ap["icao_code"], 4) if "icao_code" in ap else pd.Series(pd.NA, index=ap.index)
icao = icao.fillna(valid_code(ap["gps_code"], 4)).fillna(valid_code(ap["ident"], 4))
# airports with airline service but no ICAO code (some regional fields) keep their
# OurAirports `ident` as key, so no passenger airport is lost
has_service = ap["iata_code"].notna() | (ap["scheduled_service"] == "yes")
icao = icao.fillna(ap["ident"].astype("string").str.upper().where(has_service))
ap["icao"] = icao
ap["iata"] = valid_code(ap["iata_code"], 3)

ap["latitude"] = pd.to_numeric(ap["latitude_deg"], errors="coerce")
ap["longitude"] = pd.to_numeric(ap["longitude_deg"], errors="coerce")
ap = ap[ap["latitude"].between(-90, 90) & ap["longitude"].between(-180, 180)]
ap = ap.dropna(subset=["icao"])

ap["type_rank"] = ap["type"].map(KEEP_TYPES)
ap["scheduled_service"] = (ap["scheduled_service"] == "yes").astype(int)
ap = (ap.sort_values(["icao", "scheduled_service", "type_rank"], ascending=[True, False, False])
        .drop_duplicates("icao", keep="first"))

# elevation: fill gaps with the country median (then global median)
ap["elevation_ft"] = pd.to_numeric(ap["elevation_ft"], errors="coerce")
ap["elevation_ft"] = (ap["elevation_ft"]
                      .fillna(ap.groupby("iso_country")["elevation_ft"].transform("median"))
                      .fillna(ap["elevation_ft"].median()))
log.info(f"airports with valid ICAO after cleaning: {len(ap):,}")

# %% [markdown]
# ## 3 · Join country reference (ISO-2 → ISO-3 + region)

# %%
ap = ap.rename(columns={"iso_country": "iso2"}).merge(
    country_ref[["iso2", "iso3", "region", "subregion"]], on="iso2", how="left")
missing = ap["iso3"].isna().sum()
log.info(f"airports without an ISO-3 match: {missing} (dropped)")
ap = ap.dropna(subset=["iso3"])

# %% [markdown]
# ## 4 · Network features from OpenFlights
# OpenFlights is a static snapshot (last updated 2014) — it's not used as a
# traffic target, but it tells us how *connected* an airport is:
#
# | Feature | Meaning |
# |---|---|
# | `n_destinations` | distinct airports served non-stop (out-degree) |
# | `n_origins` | distinct airports with flights in (in-degree) |
# | `n_airlines` | distinct airlines operating there |
# | `hub_score` | `log1p(n_destinations × n_airlines)` — a simple hub-ness index |
#
# Route codes can be IATA (3 letters) or ICAO (4 letters); both are mapped to ICAO.

# %%
routes_raw = pd.read_csv(rt_path, header=None, na_values=["\\N"], keep_default_na=False,
                         names=["airline", "airline_id", "src", "src_id", "dst", "dst_id",
                                "codeshare", "stops", "equipment"])
iata_to_icao = ap.dropna(subset=["iata"]).drop_duplicates("iata").set_index("iata")["icao"]
icao_set = set(ap["icao"])

def to_icao(code: pd.Series) -> pd.Series:
    code = code.astype("string").str.upper()
    out = code.map(iata_to_icao)
    is_icao = code.str.len().eq(4) & code.isin(icao_set)
    return out.where(~is_icao, code)

routes = routes_raw.assign(origin_icao=to_icao(routes_raw["src"]), dest_icao=to_icao(routes_raw["dst"]))
routes = routes[(routes["stops"] == 0) & routes["origin_icao"].notna() & routes["dest_icao"].notna()
                & (routes["origin_icao"] != routes["dest_icao"])]
routes["n_equipment"] = routes["equipment"].fillna("").str.split().str.len()

route_tbl = (routes.groupby(["origin_icao", "dest_icao"])
                   .agg(n_airlines_route=("airline", "nunique"),
                        n_equipment_route=("n_equipment", "max"),
                        codeshare_share=("codeshare", lambda s: (s == "Y").mean()))
                   .reset_index())
log.info(f"OpenFlights directed non-stop routes mapped to ICAO: {len(route_tbl):,}")

out_deg = routes.groupby("origin_icao").agg(n_destinations=("dest_icao", "nunique"),
                                            n_airlines=("airline", "nunique"))
in_deg = routes.groupby("dest_icao").agg(n_origins=("origin_icao", "nunique"))
ap = (ap.merge(out_deg, left_on="icao", right_index=True, how="left")
        .merge(in_deg, left_on="icao", right_index=True, how="left"))
for c in ["n_destinations", "n_airlines", "n_origins"]:
    ap[c] = ap[c].fillna(0).astype(int)
ap["hub_score"] = np.log1p(ap["n_destinations"] * ap["n_airlines"])

# %% [markdown]
# ## 5 · Country-level airport infrastructure features
# Countries with more large airports generate more traffic; these counts are
# reused by the country-level model in step 05.

# %%
country_infra = (ap.groupby("iso3")
                   .agg(n_large_airports=("type_rank", lambda s: (s == 3).sum()),
                        n_medium_airports=("type_rank", lambda s: (s == 2).sum()),
                        n_scheduled_airports=("scheduled_service", "sum"),
                        country_total_destinations=("n_destinations", "sum"))
                   .reset_index())
ap = ap.merge(country_infra[["iso3", "n_large_airports"]], on="iso3", how="left")
ap["abs_latitude"] = ap["latitude"].abs()

# %% [markdown]
# ## Save

# %%
cols = ["icao", "iata", "name", "type", "type_rank", "scheduled_service", "latitude", "longitude",
        "abs_latitude", "elevation_ft", "continent", "iso2", "iso3", "region", "subregion",
        "municipality", "n_destinations", "n_origins", "n_airlines", "hub_score", "n_large_airports"]
airports_clean = ap[cols].reset_index(drop=True)
assert airports_clean["icao"].is_unique

save_table(airports_clean, "airports_clean")
save_table(route_tbl, "openflights_routes_clean")
save_table(country_infra, "country_airport_infrastructure")
log.info(f"saved {len(airports_clean):,} airports "
         f"({(airports_clean.type_rank == 3).sum()} large, {(airports_clean.type_rank == 2).sum()} medium, "
         f"{airports_clean.scheduled_service.sum()} with scheduled service) in "
         f"{airports_clean.iso3.nunique()} countries")
airports_clean.sort_values("hub_score", ascending=False).head(10)[
    ["icao", "iata", "name", "iso3", "n_destinations", "n_airlines", "hub_score"]]
