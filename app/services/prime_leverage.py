"""Dated Goldman Sachs Marquee observations for the configured Prime Services series."""

from dataclasses import dataclass, field
from datetime import date, datetime, timezone
import json
import os
from pathlib import Path
import re

from dotenv import dotenv_values
import numpy as np
import pandas as pd
import requests


TOKEN_URL = "https://idfs.gs.com/as/token.oauth2"
DATA_URL = "https://api.gs.com/v1/data"
START_DATE = date(2022, 1, 1)
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"
SETTINGS = ("GS_CLIENT_ID", "GS_CLIENT_SECRET", "GS_PRIME_DATASET", "GS_PRIME_FIELD",
            "GS_PRIME_UNITS", "GS_PRIME_WHERE")


class MarqueeError(Exception):
    def __init__(self, message, *, temporary=False):
        super().__init__(message)
        self.temporary = temporary


@dataclass(frozen=True)
class PrimeSeries:
    client_id: str
    client_secret: str = field(repr=False)
    dataset: str
    measure: str
    units: str
    filters_json: str


def configured_series():
    local = dotenv_values(ENV_FILE, interpolate=False)
    settings = {key: (os.environ.get(key, local.get(key)) or "").strip() for key in SETTINGS}
    if not any(settings.values()):
        return None
    missing = [key for key, value in settings.items() if not value]
    if missing:
        raise MarqueeError("Marquee setup is incomplete. Missing " + ", ".join(missing) + ".")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", settings["GS_PRIME_DATASET"]):
        raise MarqueeError("Check GS_PRIME_DATASET against the Marquee catalog.")
    if settings["GS_PRIME_UNITS"] not in {"percent", "fraction"}:
        raise MarqueeError("Set GS_PRIME_UNITS to the catalog unit, percent or fraction.")
    try:
        filters = json.loads(settings["GS_PRIME_WHERE"])
    except ValueError:
        filters = None
    if not isinstance(filters, dict):
        raise MarqueeError("Set GS_PRIME_WHERE to the JSON filters for the global fundamental L/S series.")
    return PrimeSeries(settings["GS_CLIENT_ID"], settings["GS_CLIENT_SECRET"],
                       settings["GS_PRIME_DATASET"], settings["GS_PRIME_FIELD"],
                       settings["GS_PRIME_UNITS"], json.dumps(filters, sort_keys=True))


def dated_percentages(dates, values):
    if dates.empty:
        raise ValueError("Include at least one dated observation.")
    dates = dates.astype("string").str.strip()
    parsed = pd.to_datetime(dates, format="%Y-%m-%d", errors="coerce")
    if not dates.str.fullmatch(r"\d{4}-\d{2}-\d{2}", na=False).all() or parsed.isna().any():
        raise ValueError("Use a valid YYYY-MM-DD date for each observation.")
    if parsed.duplicated().any():
        raise ValueError("Supply one reading per date. The series contains duplicate dates.")
    values = pd.to_numeric(values.astype("string").str.strip(), errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(values).all():
        raise ValueError("Enter a finite percentage for each observation.")
    return pd.Series(values, index=parsed, name="net_exposure_pct").sort_index()


def _post_json(url, **kwargs):
    try:
        response = requests.post(url, timeout=(4, 12), allow_redirects=False, **kwargs)
    except requests.RequestException:
        raise MarqueeError("Marquee could not be reached.", temporary=True) from None
    if response.status_code in (401, 403):
        raise MarqueeError("Marquee denied access. Check the API credentials and dataset entitlement.")
    if response.status_code != 200:
        raise MarqueeError(f"Marquee returned HTTP {response.status_code}.",
                           temporary=response.status_code == 429 or response.status_code >= 500)
    try:
        payload = response.json()
    except ValueError:
        payload = None
    if not isinstance(payload, dict):
        raise MarqueeError("Marquee returned an unreadable response.", temporary=True)
    return payload


def fetch_leverage(config):
    auth = _post_json(TOKEN_URL, data={
        "grant_type": "client_credentials", "client_id": config.client_id,
        "client_secret": config.client_secret, "scope": "read_product_data",
    })
    token = auth.get("access_token")
    if not isinstance(token, str) or not token:
        raise MarqueeError("Marquee did not issue an access token.")
    end = datetime.now(timezone.utc).date()
    url = f"{DATA_URL}/{config.dataset}/query"
    query = {"startDate": START_DATE.isoformat(), "endDate": end.isoformat(),
             "where": json.loads(config.filters_json), "fields": ["date", config.measure]}
    headers = {"Authorization": f"Bearer {token}"}
    rows = []
    page = 0
    pages = 1
    while page < pages:
        payload = _post_json(url, headers=headers, json={**query, "page": page})
        batch = payload.get("data")
        if not isinstance(batch, list) or not batch:
            raise MarqueeError("Marquee returned no dated observations for the configured query.")
        rows.extend(batch)
        reported_pages = payload.get("totalPages", pages)
        if type(reported_pages) is not int or not 0 <= reported_pages <= (end - START_DATE).days + 1:
            raise MarqueeError("Marquee returned invalid pagination.")
        if page and reported_pages != pages:
            raise MarqueeError("Marquee pagination changed during the refresh.", temporary=True)
        pages = reported_pages
        page += 1
    if not all(isinstance(row, dict) and "date" in row and config.measure in row for row in rows):
        raise MarqueeError("The Marquee response is missing the configured date or measure.")
    frame = pd.DataFrame(rows)
    try:
        series = dated_percentages(frame["date"], frame[config.measure])
    except ValueError as exc:
        raise MarqueeError(f"Check the Marquee field and fund-group filters. {exc}") from None
    if series.index[0].date() < START_DATE or series.index[-1].date() > end:
        raise MarqueeError("Marquee returned dates outside the requested history.")
    return series * 100 if config.units == "fraction" else series
