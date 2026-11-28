"""Equity-market sensitivity implied by OFR's two median Form PF stress scenarios."""

from math import isfinite
import re

import pandas as pd
import requests


API_URL = "https://data.financialresearch.gov/hf/v1/series/multifull"
SOURCE_URL = "https://www.financialresearch.gov/hedge-fund-monitor/categories/risk-management/chart-58/"
UP_SERIES = "FPF-ALLQHF_EQUP20P_P50"
DOWN_SERIES = "FPF-ALLQHF_EQDOWN20P_P50"


def _quarterly_median(payload, mnemonic):
    rows = payload[mnemonic]["timeseries"]["aggregation"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("OFR returned an empty scenario history.")
    values = {}
    for row in rows:
        if not isinstance(row, list) or len(row) != 2:
            raise ValueError("OFR returned an unreadable observation.")
        date, value = row
        if not isinstance(date, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date) or date in values:
            raise ValueError("OFR returned an invalid or duplicate quarter.")
        if value is not None and (type(value) not in (int, float) or not isfinite(value)):
            raise ValueError("OFR returned an invalid scenario value.")
        values[date] = value
    series = pd.Series(values, dtype=float)
    series.index = pd.to_datetime(series.index, format="%Y-%m-%d")
    if not series.index.is_quarter_end.all():
        raise ValueError("OFR returned a date other than quarter end.")
    return series


def fetch_equity_sensitivity():
    response = requests.get(API_URL, params={"mnemonics": f"{UP_SERIES},{DOWN_SERIES}"}, timeout=(4, 10))
    response.raise_for_status()
    try:
        payload = response.json()
        frame = pd.DataFrame({
            "up": _quarterly_median(payload, UP_SERIES),
            "down": _quarterly_median(payload, DOWN_SERIES),
        }).sort_index().asfreq("QE-DEC")
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("OFR returned an unreadable quarterly series.") from exc
    # Both responses are % of NAV. The two equity shocks are 40 percentage points apart.
    frame["sensitivity_pct"] = (frame["up"] - frame["down"]) / 40 * 100
    if frame["sensitivity_pct"].dropna().empty:
        raise ValueError("OFR has no quarter with both scenario medians.")
    return frame
