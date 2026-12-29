"""
common.py — helpers shared by every pipeline script:
downloading with cache + mirror fallback, table I/O, the W-MAPE metric
and great-circle distance.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import requests

import config


# ---------------------------------------------------------------------------
# Logging / folders / CLI
# ---------------------------------------------------------------------------
def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(asctime)s | %(name)s | %(message)s", "%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def ensure_dirs() -> None:
    for d in (config.RAW_DIR, config.PROCESSED_DIR, config.OUTPUT_DIR):
        d.mkdir(parents=True, exist_ok=True)


def parse_cli() -> argparse.Namespace:
    """`--refresh` forces re-download.  parse_known_args ignores the extra
    arguments Jupyter passes, so the same code runs inside a notebook."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true", help="re-download raw data")
    args, _ = parser.parse_known_args()
    return args


# ---------------------------------------------------------------------------
# Downloading
# ---------------------------------------------------------------------------
HEADERS = {"User-Agent": "flight-traffic-forecast/1.0 (research; python-requests)"}


def download(urls: str | Iterable[str], dest: Path, refresh: bool = False,
             timeout: int = 180, retries: int = 3, logger: logging.Logger | None = None) -> Path:
    """Download the first URL that works into `dest` (skipped if cached).

    If every URL fails, a clear error tells the user which file to place
    manually — so the pipeline also works behind a corporate proxy.
    """
    logger = logger or get_logger("download")
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0 and not refresh:
        logger.info(f"cache hit  -> {dest.relative_to(config.BASE_DIR)}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    urls = [urls] if isinstance(urls, str) else list(urls)
    errors = []
    for url in urls:
        for attempt in range(1, retries + 1):
            try:
                logger.info(f"downloading {url} (attempt {attempt})")
                with requests.get(url, headers=HEADERS, timeout=timeout, stream=True) as r:
                    r.raise_for_status()
                    tmp = dest.with_suffix(dest.suffix + ".part")
                    with open(tmp, "wb") as fh:
                        for chunk in r.iter_content(chunk_size=1 << 20):
                            fh.write(chunk)
                    tmp.replace(dest)
                return dest
            except Exception as exc:  # noqa: BLE001 — report and try the next option
                errors.append(f"{url}: {exc}")
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if status in (400, 404):      # not retryable
                    break
                time.sleep(2 * attempt)
    raise RuntimeError(
        f"Could not download {dest.name}. Tried:\n  " + "\n  ".join(errors)
        + f"\nDownload it manually and save it as: {dest}"
    )


def fetch_world_bank_indicator(indicator: str, start: int, end: int, refresh: bool = False,
                               logger: logging.Logger | None = None) -> pd.DataFrame:
    """Fetch one World Bank indicator for all countries/years (handles pagination).
    Raw JSON pages are cached in data/raw/worldbank_<indicator>_p<n>.json."""
    logger = logger or get_logger("worldbank")
    records, page, pages = [], 1, 1
    while page <= pages:
        dest = config.RAW_DIR / f"worldbank_{indicator}_p{page}.json"
        url = config.WB_API_TEMPLATE.format(indicator=indicator, start=start, end=end, page=page)
        download(url, dest, refresh=refresh, logger=logger)
        payload = json.loads(dest.read_text(encoding="utf-8"))
        if not isinstance(payload, list) or len(payload) < 2 or payload[1] is None:
            raise RuntimeError(f"Unexpected World Bank response in {dest}: {str(payload)[:300]}")
        pages = int(payload[0].get("pages", 1))
        for rec in payload[1]:
            records.append({
                "iso3": rec.get("countryiso3code") or "",
                "country_name": (rec.get("country") or {}).get("value"),
                "year": rec.get("date"),
                "value": rec.get("value"),
            })
        page += 1
    return pd.DataFrame.from_records(records)


def read_world_bank_wide_csv(path: Path) -> pd.DataFrame:
    """Parse the World Bank 'Download CSV' format (4 metadata lines, one column
    per year) into the same long format as fetch_world_bank_indicator."""
    wide = pd.read_csv(path, skiprows=4)
    year_cols = [c for c in wide.columns if str(c).strip().isdigit()]
    long = wide.melt(id_vars=["Country Name", "Country Code"], value_vars=year_cols,
                     var_name="year", value_name="value")
    return long.rename(columns={"Country Name": "country_name", "Country Code": "iso3"})


# ---------------------------------------------------------------------------
# Table I/O — parquet when pyarrow is installed, gzipped CSV otherwise
# ---------------------------------------------------------------------------
def _has_parquet() -> bool:
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        return False


def save_table(df: pd.DataFrame, name: str, folder: Path | None = None) -> Path:
    folder = folder or config.PROCESSED_DIR
    folder.mkdir(parents=True, exist_ok=True)
    if _has_parquet():
        path = folder / f"{name}.parquet"
        df.to_parquet(path, index=False)
    else:
        path = folder / f"{name}.csv.gz"
        df.to_csv(path, index=False)
    return path


def load_table(name: str, folder: Path | None = None, parse_dates: list[str] | None = None) -> pd.DataFrame:
    folder = folder or config.PROCESSED_DIR
    pq, csv = folder / f"{name}.parquet", folder / f"{name}.csv.gz"
    if pq.exists():
        return pd.read_parquet(pq)
    if csv.exists():
        return pd.read_csv(csv, parse_dates=parse_dates, keep_default_na=False,
                           na_values=[""])
    raise FileNotFoundError(f"{name} not found in {folder} — run the earlier pipeline step first.")


# ---------------------------------------------------------------------------
# Metric and geometry
# ---------------------------------------------------------------------------
def wmape(y_true, y_pred) -> float:
    """Weighted MAPE = sum(|actual - forecast|) / sum(|actual|).

    Unlike plain MAPE it does not explode on small routes; every passenger
    counts equally, so big routes weigh more — the business-relevant view."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.abs(y_true).sum()
    return float(np.abs(y_true - y_pred).sum() / denom) if denom > 0 else float("nan")


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km (vectorised)."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0088 * np.arcsin(np.sqrt(a))


def write_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else {}
