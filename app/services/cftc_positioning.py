"""Weekly leveraged-fund positioning in the CFTC Nasdaq-100 consolidated futures market."""

import pandas as pd
import requests


API_URL = "https://publicreporting.cftc.gov/resource/gpe5-46if.json"
SOURCE_URL = "https://publicreporting.cftc.gov/Commitments-of-Traders/TFF-Futures-Only/gpe5-46if"
SCHEDULE_URL = "https://www.cftc.gov/MarketReports/CommitmentsofTraders/ReleaseSchedule/index.htm"
MARKET_CODE = "20974+"
DATE_FIELD = "report_date_as_yyyy_mm_dd"
COUNTS = {"lev_money_positions_long": "longs", "lev_money_positions_short": "shorts",
          "open_interest_all": "open_interest"}


def fetch_weekly_positioning():
    fields = [DATE_FIELD, "cftc_contract_market_code", "futonly_or_combined", *COUNTS]
    response = requests.get(API_URL, params={
        "cftc_contract_market_code": MARKET_CODE, "$select": ",".join(fields),
        "$order": f"{DATE_FIELD} DESC", "$limit": 104,
    }, timeout=(4, 10))
    response.raise_for_status()
    try:
        rows = response.json()
        if not isinstance(rows, list) or not rows:
            raise ValueError
        table = pd.DataFrame(rows)
        if not (table["cftc_contract_market_code"].eq(MARKET_CODE).all()
                and table["futonly_or_combined"].eq("FutOnly").all()):
            raise ValueError
        dates = pd.DatetimeIndex(pd.to_datetime(table[DATE_FIELD], format="ISO8601")).normalize()
        if dates.hasnans or dates.to_period("W-SUN").has_duplicates:
            raise ValueError
        counts = table[list(COUNTS)].rename(columns=COUNTS)
        for col in counts:
            if not counts[col].astype("string").str.fullmatch(r"[0-9]+", na=False).all():
                raise ValueError
            counts[col] = counts[col].astype("int64")
        if (counts.open_interest <= 0).any() or (counts[["longs", "shorts"]].max(axis=1) > counts.open_interest).any():
            raise ValueError
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("CFTC returned an incomplete or invalid weekly series.") from exc
    counts.index = dates
    counts["net"] = counts.longs - counts.shorts
    counts["net_pct"] = 100 * counts.net / counts.open_interest
    return counts.sort_index()
