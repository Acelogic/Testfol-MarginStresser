"""Recover delisted NDX members' daily closes from archived Yahoo pages.

Several 2000-2006 constituents have no free price history: Yahoo dropped
them, or serves an acquirer's history under the old symbol, and the WIKI,
CMU and Stooq archives skip them. The Internet Archive kept Yahoo's
historical-price pages (about three months of daily rows each) and quote
pages from while these symbols traded, so the pages identify the security
by construction.

Pipeline, per ticker:

1. List captures of each page layout whose ``s=`` parameter is exactly the
   symbol (prefix searches also return USAIX, USAIP.OB, ...).
2. Parse daily rows and split notes from the tables; quote pages add one
   close each.
3. Put every capture on one split basis by matching its overlapping dates
   to the series already assembled (Yahoo applied splits days late on some
   pages, so the capture date is not enough), snapping the ratio to split
   factors.
4. Check the series against SEC value/share prices; mismatches are refused.
   Long gaps between pages take month-end closes implied by mutual-fund
   reports on EDGAR (value / shares, the median of several funds).
5. Fill sessions without an observation by a geometric bridge between the
   closes on either side, shaped by a market series (QQQ, or the deal value
   for a stock pinned to an acquisition). The last session before an
   acquisition closes at the deal value. Bridged rows are marked in the
   ``Source`` column.

The result is written to ``data/assets/wayback_prices/{TICKER}.csv`` and
merged by ``price_manager.merge_wayback_prices``.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import os
import re
import time
from datetime import date, datetime
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pandas as pd

import config
from free_price_history import SPLIT_FACTORS, _holding_anchors
from price_aliases import PRICE_HISTORY_ALIASES
from sec_index_fund_holdings import SEC_HEADERS

CDX_URL = "http://web.archive.org/cdx/search/cdx"
EDGAR_SEARCH_URL = "https://efts.sec.gov/LATEST/search-index"
EDGAR_DOC_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{filename}"
EDGAR_FORMS = "N-30D,N-CSR,N-CSRS,N-Q"
PAGE_URL = "http://web.archive.org/web/{timestamp}id_/{original}"
CACHE_DIR = os.path.join(config.CACHE_DIR, "wayback_yahoo")
OUTPUT_DIR = os.path.join(config.ASSETS_DIR, "wayback_prices")
TABLE_PAGES = (
    "chart.yahoo.com/d?s={symbol}",
    "table.finance.yahoo.com/k?s={symbol}",
    "table.finance.yahoo.com/d?s={symbol}",
    "finance.yahoo.com/q/hp?s={symbol}",
)
QUOTE_PAGES = (
    "finance.yahoo.com/q?s={symbol}",
    "quote.yahoo.com/q?s={symbol}",
)

# Constituents without another free daily history. ``last_session`` is the
# last close as an NDX member (or the last archived close, where the archives
# end earlier; each such entry says so); ``deal`` prices that close when an
# acquisition pinned the stock to the acquirer (Yahoo symbol, shares, cash;
# ``shares=None`` keeps the value ratio seen at the last archived close).
# ``holder_names`` matches the company in SEC index-fund schedules and
# ``edgar_query`` is the name searched in EDGAR fund reports. Optional:
# ``other_symbols`` (other symbols the security traded under),
# ``capture_window`` (capture dates to use when another company reused the
# symbol), ``splits`` (splits no archived page spans, with their source) and
# ``max_bridge_sessions``.
SECURITIES = {
    "SDLI": {
        "name": "SDL Inc.",
        "holder_names": r"^SDL\b",
        "edgar_query": "SDL, Inc",
        "last_session": "2001-02-12",
        # VIAV is JDS Uniphase's continuing listing, but Yahoo's adjusted
        # level is not the 2001 price, so the 3.8-share exchange is applied
        # as the SDL/JDSU ratio of the last archived close.
        "deal": {"symbol": "VIAV", "shares": None, "cash": 0.0,
                 "source": "JDS Uniphase 8-K: 3.8 JDSU shares per SDL share, effective 2001-02-13"},
    },
    "VSTR": {
        "name": "VoiceStream Wireless",
        "holder_names": r"VoiceStream",
        "edgar_query": "VoiceStream Wireless",
        "last_session": "2001-05-30",
        "deal": {"symbol": "DTEGY", "shares": 3.6693, "cash": 15.7262,
                 "source": "Deutsche Telekom release 2001-05-31: 3.6693 DT shares plus $15.7262 (mixed election)"},
    },
    "IMNX": {
        "name": "Immunex",
        "holder_names": r"Immunex",
        "edgar_query": "Immunex",
        "last_session": "2002-07-15",
        "deal": {"symbol": "AMGN", "shares": 0.44, "cash": 4.50,
                 "source": "Amgen release 2002-07-16: 0.44 AMGN shares plus $4.50"},
    },
    "CEFT": {
        "name": "Concord EFS",
        "holder_names": r"Concord EFS",
        "edgar_query": "Concord EFS",
        "last_session": "2002-11-06",
        "deal": None,  # moved to the NYSE (CE); not pinned to a deal
    },
    "PSFT": {
        "name": "PeopleSoft",
        "holder_names": r"(?i)PeopleSoft",
        "edgar_query": "PeopleSoft",
        "last_session": "2004-12-28",
        "deal": {"symbol": None, "shares": 0.0, "cash": 26.50,
                 "source": "Oracle tender offer at $26.50 cash, completed December 2004"},
    },
    "VRTS": {
        "name": "VERITAS Software",
        "holder_names": r"(?i)VERITAS Software",
        "edgar_query": "VERITAS Software",
        "last_session": "2005-07-01",
        "deal": {"symbol": "GEN", "shares": 1.1242, "cash": 0.0,
                 "source": "Symantec merger: 1.1242 SYMC shares per VERITAS share, closed 2005-07-02"},
    },
    "SEBL": {
        "name": "Siebel Systems",
        "holder_names": r"Siebel Systems",
        "edgar_query": "Siebel Systems",
        "last_session": "2006-01-30",
        "deal": {"symbol": None, "shares": 0.0, "cash": 10.66,
                 "source": "Oracle merger at $10.66 cash, closed 2006-01-31"},
    },
    "BGEN": {
        "name": "Biogen, Inc.",
        "holder_names": r"(?i)^Biogen\b(?!\s*Idec)",
        "edgar_query": "Biogen",
        "last_session": "2003-11-12",
        "deal": {"symbol": "BIIB", "shares": 1.15, "cash": 0.0,
                 "source": "Biogen Idec merger: 1.15 IDEC shares per Biogen share, effective 2003-11-12"},
    },
    "ATYT": {
        "name": "ATI Technologies",
        "holder_names": r"(?i)ATI Technologies",
        "edgar_query": "ATI Technologies",
        "last_session": "2006-10-23",
        "deal": {"symbol": "AMD", "shares": 0.2304, "cash": 16.70,
                 "source": "AMD acquisition: $16.70 cash plus 0.2304 AMD shares per ATI share, completed 2006-10-25"},
    },
    "MCLD": {
        "name": "McLeodUSA",
        "holder_names": r"(?i)McLeod",
        "edgar_query": "McLeodUSA",
        # Pages end 2001-12-21 and fund reports give 2002-02-28 ($0.18); it
        # stayed a member, at about 0.05% of the index, to the 2002-03-18 event.
        "last_session": "2002-02-28",
        "deal": None,
    },
    "QTRN": {
        "name": "Quintiles Transnational",
        "holder_names": r"(?i)Quintiles",
        "edgar_query": "Quintiles Transnational",
        # Pages end 2000-12-15 and fund reports give month-ends to
        # 2001-02-28; it stayed a member to the 2001-03-19 event.
        "last_session": "2001-02-28",
        "deal": None,
    },
    "SPOT": {
        "name": "PanAmSat",
        "holder_names": r"(?i)PanAmSat",
        "edgar_query": "PanAmSat",
        "last_session": "2004-08-18",
        "deal": {"symbol": None, "shares": 0.0, "cash": 23.50,
                 "source": "KKR-led acquisition at $23.50 cash, completed 2004-08-20"},
    },
    "MCIP": {
        "name": "MCI, Inc.",
        "holder_names": r"(?i)^MCI,? Inc",
        "edgar_query": "MCI, Inc",
        "last_session": "2006-01-06",
        "deal": {"symbol": "VZ", "shares": None, "cash": 0.0,
                 "source": "Verizon acquisition of MCI (Verizon shares plus cash), completed 2006-01-06"},
    },
    "NTLI": {
        "name": "NTL Incorporated (before its 2002 reorganization)",
        "holder_names": r"(?i)^NTL\b",
        "edgar_query": "NTL Incorporated",
        "last_session": "2001-03-16",
        "deal": None,
        # Nasdaq pages end 2000-10-18; NTL then traded on the NYSE as NLI
        # (pages from 2001-01-22). NTLI was reissued to the reorganized NTL
        # in 2003.
        "other_symbols": ("NLI",),
        "capture_window": ("1998-01-01", "2002-12-31"),
    },
    "MFNX": {
        "name": "Metromedia Fiber Network",
        "holder_names": r"(?i)Metromedia Fiber",
        "edgar_query": "Metromedia Fiber Network",
        "last_session": "2001-12-21",
        "deal": None,
    },
    "ADLAC": {
        "name": "Adelphia Communications (Class A)",
        "holder_names": r"(?i)Adelphia Comm",
        "edgar_query": "Adelphia Communications",
        # Renamed ADLAE (late filings) in May 2002; its quote pages give the
        # last Nasdaq trade, 2002-05-31, before the 2002-06-03 delisting.
        "last_session": "2002-05-31",
        "deal": None,
        "other_symbols": ("ADLAE",),
    },
    "EXDS": {
        "name": "Exodus Communications",
        "holder_names": r"(?i)Exodus Comm",
        "edgar_query": "Exodus Communications",
        # Chapter 11 on 2001-09-26; the 2001-09-30 fund schedules value it at
        # that week's last close.
        "last_session": "2001-09-28",
        "deal": None,
    },
    "XOXO": {
        "name": "XO Communications (Nextlink until October 2000)",
        "holder_names": r"(?i)XO Communications|Nextlink",
        "edgar_query": "XO Communications",
        # Pages end here (at $0.08); XO stayed a member, at about 0.02% of
        # the index, until the 2002-03-18 event.
        "last_session": "2002-02-13",
        "deal": None,
        "other_symbols": ("NXLK",),
        # No page covers June-September 2000; the bridge runs from the
        # 2000-06-06 page close to the 2000-09-29 SEC close.
        "max_bridge_sessions": 85,
        # XOXO was reissued to XO Group in 2011.
        "capture_window": ("1998-01-01", "2002-12-31"),
    },
    "ADRX": {
        "name": "Andrx Group",
        "holder_names": r"(?i)Andrx",
        "edgar_query": "Andrx",
        "last_session": "2003-03-21",
        "deal": None,
    },
    "MERQ": {
        "name": "Mercury Interactive",
        "holder_names": r"(?i)Mercury Interactive",
        "edgar_query": "Mercury Interactive",
        # Delisted from Nasdaq for late filings after 2006-01-03; the pages
        # end on 2005-12-30, one session earlier.
        "last_session": "2005-12-30",
        "deal": None,
    },
    "RATL": {
        "name": "Rational Software",
        "holder_names": r"(?i)Rational Software",
        "edgar_query": "Rational Software",
        "last_session": "2003-02-20",
        "deal": {"symbol": None, "shares": 0.0, "cash": 10.50,
                 "source": "IBM acquisition at $10.50 cash, completed 2003-02-21"},
    },
    "BVSN": {
        "name": "BroadVision",
        "holder_names": r"(?i)BroadVision",
        "edgar_query": "BroadVision",
        "last_session": "2002-03-15",
        "deal": None,
        "capture_window": ("1998-01-01", "2003-12-31"),
    },
    "FHCC": {
        "name": "First Health Group",
        "holder_names": r"(?i)First Health Group",
        "edgar_query": "First Health Group",
        "last_session": "2004-12-17",
        "deal": None,
    },
    "PIXR": {
        "name": "Pixar",
        "holder_names": r"(?i)^Pixar",
        "edgar_query": "Pixar",
        "last_session": "2006-05-05",
        # No archived page spans the split: Pixar 8-K exhibit 99.2 (filed
        # 2005-04-05), split-adjusted trading from 2005-04-19.
        "splits": {"2005-04-19": 2.0},
        "deal": {"symbol": "DIS", "shares": 2.3, "cash": 0.0,
                 "source": "Disney acquisition: 2.3 DIS shares per Pixar share, completed 2006-05-05"},
    },
    "ATHM": {
        "name": "At Home Corporation (Excite@Home)",
        "holder_names": r"(?i)At Home Corp|Excite\s*@\s*Home",
        "edgar_query": "At Home Corp",
        "last_session": "2001-09-28",
        "deal": None,
        # ATHM was reissued to Autohome in 2013.
        "capture_window": ("1998-01-01", "2002-12-31"),
    },
    "NETA": {
        "name": "Networks Associates",
        "holder_names": r"(?i)Networks? Associates",
        "edgar_query": "Networks Associates",
        "last_session": "2001-03-16",
        "deal": None,
    },
    "ABGX": {
        "name": "Abgenix",
        "holder_names": r"(?i)Abgenix",
        "edgar_query": "Abgenix",
        "last_session": "2003-03-21",
        "deal": None,
    },
    "INKT": {
        "name": "Inktomi",
        "holder_names": r"(?i)Inktomi",
        "edgar_query": "Inktomi",
        "last_session": "2002-03-15",
        "deal": None,
    },
    "PHSY": {
        "name": "PacifiCare Health Systems",
        "holder_names": r"(?i)PacifiCare",
        "edgar_query": "PacifiCare Health Systems",
        "last_session": "2001-03-16",
        "deal": None,
    },
}

# Bridges longer than this many sessions are left empty (and reported).
MAX_BRIDGE_SESSIONS = 70
MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1
)}


# --- Archive access ---------------------------------------------------------

def _session():
    import requests

    session = requests.Session()
    session.headers["User-Agent"] = "Mozilla/5.0 (research; NDX price reconstruction)"
    return session


def _symbol_matches(original, symbol):
    query = parse_qs(urlsplit(original).query)
    values = [value.strip().upper() for value in query.get("s", [])]
    return values == [symbol.upper()]


def list_captures(symbol, refresh=False, session=None):
    """Return archived Yahoo page captures for exactly ``symbol``."""
    path = os.path.join(CACHE_DIR, symbol, "captures.json")
    if os.path.exists(path) and not refresh:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    session = session or _session()
    captures = []
    for kind, layouts in (("table", TABLE_PAGES), ("quote", QUOTE_PAGES)):
        for layout in layouts:
            prefix = layout.format(symbol=symbol.lower())
            for attempt in range(4):
                try:
                    response = session.get(
                        CDX_URL,
                        params=[
                            ("url", prefix), ("matchType", "prefix"),
                            ("fl", "timestamp,original"), ("filter", "statuscode:200"),
                            ("limit", "5000"),
                        ],
                        timeout=120,
                    )
                    response.raise_for_status()
                    break
                except Exception:
                    if attempt == 3:
                        raise
                    time.sleep(10)
            for line in response.text.splitlines():
                parts = line.split()
                if len(parts) == 2 and _symbol_matches(parts[1], symbol):
                    captures.append({"kind": kind, "timestamp": parts[0], "original": parts[1]})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(captures, handle, indent=1)
    return captures


def _page_path(symbol, capture):
    digest = hashlib.md5(capture["original"].encode()).hexdigest()[:8]
    return os.path.join(CACHE_DIR, symbol, "pages", f"{capture['kind']}_{capture['timestamp']}_{digest}.html")


def fetch_pages(symbol, captures, session=None, pause=0.5):
    """Download (or reuse) each capture's raw page; return {path: capture}."""
    pages = {}
    session = None if session is False else session
    for capture in captures:
        path = _page_path(symbol, capture)
        if not (os.path.exists(path) and os.path.getsize(path) > 200):
            session = session or _session()
            url = PAGE_URL.format(**capture)
            for attempt in range(3):
                try:
                    response = session.get(url, timeout=60)
                    if response.status_code == 200:
                        os.makedirs(os.path.dirname(path), exist_ok=True)
                        with open(path, "w", encoding="utf-8", errors="replace") as handle:
                            handle.write(response.text)
                        break
                except Exception:
                    pass
                time.sleep(3)
            time.sleep(pause)
        if os.path.exists(path):
            pages[path] = capture
    return pages


# --- Page parsing -----------------------------------------------------------

def _text(fragment):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", fragment))).strip()


def parse_date(token):
    """Parse the date layouts Yahoo used from 1999 to 2006."""
    token = token.strip().replace(",", "")
    patterns = (
        (r"^(\d{1,2})-([A-Za-z]{3})-(\d{2,4})$", ("day", "month", "year")),   # 9-Jun-00
        (r"^([A-Za-z]{3})-(\d{1,2})-(\d{2,4})$", ("month", "day", "year")),   # Jan-21-03
        (r"^([A-Za-z]{3}) (\d{1,2}) (\d{4})$", ("month", "day", "year")),     # Jan 21 2004
    )
    for pattern, fields in patterns:
        match = re.match(pattern, token)
        if not match:
            continue
        parts = dict(zip(fields, match.groups()))
        month = MONTHS.get(parts["month"].lower())
        year = int(parts["year"])
        if year < 100:
            year += 2000 if year < 50 else 1900
        try:
            return date(year, month, int(parts["day"])) if month else None
        except ValueError:
            return None
    return None


def _number(token):
    try:
        return float(token.replace(",", "").replace("$", ""))
    except ValueError:
        return None


def parse_table_page(text):
    """Return ``(rows, splits)``: daily OHLCV rows and {date: ratio} split notes."""
    rows, splits = [], {}
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", text, flags=re.I | re.S):
        cells = [_text(cell) for cell in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row, flags=re.I | re.S)]
        cells = [cell for cell in cells if cell]
        if len(cells) < 2:
            continue
        day = parse_date(cells[0])
        if day is None:
            continue
        rest = " ".join(cells[1:])
        split = re.search(r"([\d.]+)\s*:\s*([\d.]+)\s*Stock Split", rest, re.I)
        if split:
            splits[day] = float(split.group(1)) / float(split.group(2))
            continue
        if re.search(r"dividend", rest, re.I):
            continue
        values = [_number(cell) for cell in cells[1:]]
        if len(values) >= 5 and all(value is not None for value in values[:5]):
            open_, high, low, close, volume = values[:5]
            adjusted = values[5] if len(values) > 5 and values[5] else close
            if close > 0 and adjusted > 0 and high >= low:
                rows.append({"Date": day, "Open": open_, "High": high, "Low": low,
                             "Close": close, "Volume": volume, "AdjClose": adjusted})
    return rows, splits


def parse_quote_page(text, symbol, captured_at):
    """Return ``(date, close)`` from a quote page, or None.

    Only a dated last trade ("Jun 8 48.61") or a 4:00pm print is a close;
    intraday prints are ignored.
    """
    flat = _text(re.sub(r"<script.*?</script>|<style.*?</style>", " ", text, flags=re.S | re.I))
    match = re.search(
        rf"\b{re.escape(symbol)}\b\s+(?:([A-Z][a-z]{{2}}) (\d{{1,2}})|(4:0\dpm))\s+([\d,]*\.?\d+)",
        flat,
    )
    if not match:
        return None
    close = _number(match.group(4))
    if not close or close <= 0:
        return None
    if match.group(3):
        # Wayback timestamps are UTC. Before 4pm ET the 4:00pm print is the
        # previous session's close (holidays fall off the session calendar).
        eastern = pd.Timestamp(captured_at, tz="UTC").tz_convert("America/New_York")
        if eastern.hour >= 16:
            return eastern.date(), close
        return (eastern.normalize().tz_localize(None) - pd.offsets.BDay(1)).date(), close
    month = MONTHS.get(match.group(1).lower())
    if not month:
        return None
    year = captured_at.year - (1 if month > captured_at.month else 0)
    try:
        return date(year, month, int(match.group(2))), close
    except ValueError:
        return None


# --- Assembly ---------------------------------------------------------------

def _snap(ratio, tolerance=0.02):
    """Snap a basis ratio to 1 or a product of standard split factors."""
    candidates = [1.0]
    for first in SPLIT_FACTORS:
        candidates.append(first)
        for second in SPLIT_FACTORS:
            candidates.append(first * second)
    best = min(candidates, key=lambda value: abs(math.log(ratio / value)))
    return best if abs(math.log(ratio / best)) <= math.log1p(tolerance) else None


def _later_splits(splits, when):
    """Product of split ratios effective after ``when``."""
    when = pd.Timestamp(when)
    return float(np.prod([ratio for day, ratio in splits.items() if pd.Timestamp(day) > when] or [1.0]))


def assemble(captures, splits, *, min_overlap=3):
    """Put captures on the final split basis and merge them.

    ``captures`` is a list of ``(captured_at, {date: close})``. A page shows
    closes adjusted for the splits before its capture, so dividing by the
    later splits gives the final basis. Yahoo applied some splits days late,
    so a capture that overlaps the assembled series is scaled by the
    measured ratio instead, snapped to split factors. Returns
    ``(series, rejected_captures, unchained_captures)``.
    """
    pending = sorted((item for item in captures if item[1]), key=lambda item: item[0], reverse=True)
    if not pending:
        return pd.Series(dtype=float), [], []
    captured_at, rows = pending.pop(0)
    prior = _later_splits(splits, captured_at)
    assembled = {day: close / prior for day, close in rows.items()}
    rejected, unchained = [], []
    while pending:
        best = None
        for index, (_, candidate) in enumerate(pending):
            overlap = sum(day in assembled for day in candidate)
            if overlap >= min_overlap and (best is None or overlap > best[1]):
                best = (index, overlap)
        if best is None:
            # No overlap: rely on the capture date (newest first).
            captured_at, rows = pending.pop(0)
            factor = 1.0 / _later_splits(splits, captured_at)
            unchained.append(captured_at)
        else:
            captured_at, rows = pending.pop(best[0])
            overlap = [day for day in rows if day in assembled]
            factor = _snap(float(np.median([assembled[day] / rows[day] for day in overlap])))
            if factor is None:
                rejected.append(captured_at)
                continue
            disagree = [day for day in overlap if abs(rows[day] * factor / assembled[day] - 1) > 0.01]
            if len(disagree) > max(1, len(overlap) // 10):
                rejected.append(captured_at)
                continue
        for day, close in rows.items():
            assembled.setdefault(day, close * factor)
    return pd.Series(assembled, dtype=float).sort_index(), rejected, unchained


def validate(series, anchors, splits, *, tolerance=0.05):
    """Compare a final-basis series with SEC value/share prices.

    The SEC price is the raw close on the report date, so its ratio to the
    series is the product of splits after that date. A fund that carried a
    halted or stale price matches an earlier close in the window (XO's
    2001-11-30 report holds the 11-28 close), so the closest close counts.
    Returns a frame of anchor checks.
    """
    checks = []
    for row in anchors.drop_duplicates("Date").sort_values("Date").itertuples():
        window = series.loc[(series.index <= row.Date) & (series.index >= row.Date - pd.Timedelta(days=5))]
        if window.empty:
            continue
        expected = _later_splits(splits, row.Date)
        candidates = []
        for close in window.iloc[::-1]:
            observed = float(row.ImpliedPrice) / float(close)
            unit = min((0.001, 1.0, 1000.0), key=lambda value: abs(math.log(observed / (expected * value))))
            candidates.append((observed / (expected * unit) - 1.0, float(close)))
        # The last close wins ties; an earlier one only when it fits better.
        error, close = min(candidates, key=lambda item: abs(item[0]) if abs(item[0]) > tolerance else -1.0)
        checks.append({"Date": row.Date.date(), "SECPrice": float(row.ImpliedPrice),
                       "ArchiveClose": close, "ExpectedRatio": expected,
                       "Error": error, "Ok": abs(error) <= tolerance})
    return pd.DataFrame(checks)


def sec_observations(series, anchors, splits, sessions, *, min_gap_sessions=5, max_jump=20.0):
    """SEC value/share closes for report dates far from any page close.

    Each report values the holding at the last close on or before its date.
    Values reported in thousands are rescaled toward the nearest page close;
    one still more than ``max_jump`` times away is skipped.
    """
    sessions = pd.DatetimeIndex(sessions)
    observed = series.dropna()
    positions = sessions.get_indexer(observed.index)
    positions = positions[positions >= 0]
    result = {}
    for row in anchors.drop_duplicates("Date").sort_values("Date").itertuples():
        index = sessions.searchsorted(row.Date, side="right") - 1
        if index < 0 or row.Date > sessions[-1] + pd.Timedelta(days=5):
            continue
        if len(positions) and np.min(np.abs(positions - index)) < min_gap_sessions:
            continue
        day = sessions[index]
        close = float(row.ImpliedPrice) / _later_splits(splits, day)
        nearest = observed.iloc[int(np.argmin(np.abs(observed.index - day)))] if len(observed) else None
        if nearest is not None:
            close *= min((0.001, 1.0, 1000.0), key=lambda unit: abs(math.log(close * unit / nearest)))
            if abs(math.log(close / nearest)) > math.log(max_jump):
                continue
        result[day] = close
    return result


# --- EDGAR fund reports ------------------------------------------------------

EDGAR_GAP_SESSIONS = 10
EDGAR_MIN_FUNDS = 3
EDGAR_FUNDS_PER_DATE = 10
TAIL_MAX_RATIO = 20.0
NUMBER_TOKEN = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")


def holding_prices_in_text(text, name):
    """Return value/shares for each schedule line naming the company.

    Schedules list a holding as name, share count, market value. The first
    two whole numbers of at least 100 after the name are taken; decimals
    (percentages, per-share prices) are skipped.
    """
    flat = html.unescape(re.sub(r"<[^>]+>", " ", text))
    prices = []
    for match in re.finditer(re.escape(name), flat, flags=re.I):
        window = flat[match.end(): match.end() + 240]
        numbers = []
        for token in NUMBER_TOKEN.findall(window):
            if "." in token and "," not in token:
                continue
            value = float(token.replace(",", ""))
            if value >= 100:
                numbers.append(value)
            if len(numbers) == 2:
                break
        if len(numbers) == 2:
            prices.append(numbers[1] / numbers[0])
    return prices


def _edgar_get(session, url, **kwargs):
    for attempt in range(4):
        try:
            response = session.get(url, timeout=60, **kwargs)
            if response.status_code == 200:
                return response
        except Exception:
            pass
        time.sleep(2 + 3 * attempt)
    return None


def _search_reports(session, query, start, end):
    hits, offset = [], 0
    while offset < 1000:
        response = _edgar_get(session, EDGAR_SEARCH_URL, params={
            "q": f'"{query}"', "forms": EDGAR_FORMS, "dateRange": "custom",
            "startdt": str(start.date()), "enddt": str((end + pd.Timedelta(days=120)).date()),
            "from": offset,
        })
        page = response.json().get("hits", {}).get("hits", []) if response is not None else []
        if not page:
            break
        hits.extend(page)
        offset += len(page)
        time.sleep(0.2)
    return hits


def edgar_month_end_prices(symbol, query, gaps, *, refresh=False):
    """Median value/share close per fund-report date inside each gap.

    ``gaps`` holds ``(start, end, reference_price[, max_ratio])``. Reports
    come from EDGAR full-text search (filings from 2001 on). A date is kept
    when at least ``EDGAR_MIN_FUNDS`` funds agree within 2%; values reported
    in thousands are rescaled toward the reference price, and values more
    than ``max_ratio`` (default 2.5) times away from it are dropped. Returns
    ``{report_date: (close, funds)}``.
    """
    import requests

    path = os.path.join(CACHE_DIR, symbol, "edgar_month_end.json")
    cached = {}
    if os.path.exists(path) and not refresh:
        with open(path, encoding="utf-8") as handle:
            cached = json.load(handle)
    session = requests.Session()
    session.headers.update(SEC_HEADERS)
    results = {}
    for start, end, reference, *limit in gaps:
        max_ratio = limit[0] if limit else 2.5
        key = f"{start.date()}_{end.date()}"
        if key not in cached:
            by_date = {}
            for hit in _search_reports(session, query, start, end):
                period = hit["_source"].get("period_ending")
                if period and start < pd.Timestamp(period) < end:
                    by_date.setdefault(period, []).append(hit)
            observations = {}
            for period, period_hits in sorted(by_date.items()):
                prices = []
                for hit in period_hits[:EDGAR_FUNDS_PER_DATE]:
                    accession, filename = hit["_id"].split(":", 1)
                    cik = hit["_source"]["ciks"][0].lstrip("0")
                    response = _edgar_get(session, EDGAR_DOC_URL.format(
                        cik=cik, accession=accession.replace("-", ""), filename=filename))
                    time.sleep(0.15)
                    if response is not None:
                        prices.extend(holding_prices_in_text(response.text, query))
                observations[period] = prices
            cached[key] = observations
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(cached, handle, indent=1)
        # Reports dated a weekend or holiday (12/30, 12/31) value the same close.
        by_session = {}
        for period, prices in cached[key].items():
            day = pd.Timestamp(period)
            day = day - pd.offsets.BDay(1) if day.weekday() >= 5 else day
            by_session.setdefault(day, []).extend(prices)
        for day, prices in sorted(by_session.items()):
            scaled = []
            for price in prices:
                if price <= 0:
                    continue
                unit = min((1.0, 1000.0), key=lambda value: abs(math.log(price * value / reference)))
                if abs(math.log(price * unit / reference)) <= math.log(max_ratio):
                    scaled.append(price * unit)
            if len(scaled) < EDGAR_MIN_FUNDS:
                continue
            median = float(np.median(scaled))
            agreeing = [price for price in scaled if abs(price / median - 1) <= 0.02]
            if len(agreeing) >= EDGAR_MIN_FUNDS:
                results[day] = (float(np.median(agreeing)), len(agreeing))
    return results


def observation_gaps(series, sessions, *, min_sessions=EDGAR_GAP_SESSIONS, after=None, until=None):
    """``(start, end, reference[, max_ratio])`` for runs of ``min_sessions`` or more without a close.

    With ``until``, the sessions after the last close up to ``until`` count
    as one more gap (a delisted stock's last weeks). Only its start is
    known, and stocks collapsed in such weeks, so fund values up to
    ``TAIL_MAX_RATIO`` times away from the last close are accepted there.
    """
    observed = series.dropna()
    positions = sessions.get_indexer(observed.index)
    items = list(observed.items())
    gaps = []
    for (left, left_value), (right, right_value), a, b in zip(items, items[1:], positions, positions[1:]):
        if b - a - 1 >= min_sessions and (after is None or right > after):
            gaps.append((left, right, math.sqrt(left_value * right_value)))
    if until is not None and items:
        last, last_value = items[-1]
        remaining = int(((sessions > last) & (sessions <= until)).sum())
        if remaining >= min_sessions and (after is None or until > after):
            gaps.append((last, pd.Timestamp(until) + pd.Timedelta(days=1), last_value, TAIL_MAX_RATIO))
    return gaps


def bridge(observed, sessions, shape, *, max_sessions=MAX_BRIDGE_SESSIONS):
    """Fill sessions between observations with a shape-following bridge.

    Between closes ``a`` and ``b`` each missing session gets
    ``a * shape(t)/shape(a) * k**(n/N)``, with ``k`` chosen so the bridge
    lands on ``b`` (``n`` of ``N`` sessions elapsed). Without a shape value
    the bridge is geometric. Gaps longer than ``max_sessions`` stay empty.
    Returns ``(values, bridged_mask)``.
    """
    sessions = pd.DatetimeIndex(sessions)
    values = observed.reindex(sessions)
    known = np.flatnonzero(values.notna().to_numpy())
    shape = shape.reindex(sessions).ffill() if shape is not None else None
    bridged = pd.Series(False, index=sessions)
    for left, right in zip(known[:-1], known[1:]):
        steps = right - left
        if steps <= 1 or steps - 1 > max_sessions:
            continue
        start, end = values.iloc[left], values.iloc[right]
        use_shape = shape is not None and shape.iloc[left:right + 1].notna().all()
        base = shape.iloc[left:right + 1].to_numpy() / shape.iloc[left] if use_shape else np.ones(steps + 1)
        drift = (end / start) / base[-1]
        for offset in range(1, steps):
            values.iloc[left + offset] = start * base[offset] * drift ** (offset / steps)
            bridged.iloc[left + offset] = True
    return values, bridged


def sec_anchors(symbol, holder_names=None):
    """SEC value/share prices: canonical snapshots plus name-matched fund rows.

    The canonical snapshots map holdings to the dated official ticker, so a
    name such as VERITAS can sit under another symbol (VRTSE) for a quarter;
    matching the index-fund schedules by company name recovers those dates.
    """
    anchors = _holding_anchors()
    # Schedules may label the security with an alias (Exodus as SLDC).
    labels = {symbol, *(label for label, column in PRICE_HISTORY_ALIASES.items() if column == symbol)}
    frames = [anchors.loc[anchors["Ticker"].isin(labels), ["Date", "ImpliedPrice"]]]
    if holder_names and os.path.exists(config.INDEX_FUND_POSITIONS_FILE):
        positions = pd.read_csv(
            config.INDEX_FUND_POSITIONS_FILE,
            usecols=["Date", "Company", "Shares", "Value"],
            parse_dates=["Date"],
        )
        positions = positions[
            positions["Company"].astype(str).str.contains(holder_names, regex=True)
            & (pd.to_numeric(positions["Shares"], errors="coerce") > 0)
            & (pd.to_numeric(positions["Value"], errors="coerce") > 0)
        ]
        frames.append(
            positions.assign(ImpliedPrice=positions["Value"] / positions["Shares"])[["Date", "ImpliedPrice"]]
        )
    combined = pd.concat(frames, ignore_index=True)
    combined["Ticker"] = symbol
    return combined.drop_duplicates("Date", keep="first").sort_values("Date").reset_index(drop=True)


def _sessions(start, end):
    import exchange_calendars as xcals

    calendar = xcals.get_calendar("XNYS", start=pd.Timestamp(start) - pd.Timedelta(days=7),
                                  end=pd.Timestamp(end) + pd.Timedelta(days=7))
    sessions = calendar.sessions_in_range(pd.Timestamp(start), pd.Timestamp(end))
    return sessions.tz_localize(None) if sessions.tz is not None else sessions


def _yahoo_close(symbol, start, end):
    import yfinance as yf

    frame = yf.download(symbol, start=start, end=pd.Timestamp(end) + pd.Timedelta(days=5),
                        auto_adjust=False, progress=False)
    if frame is None or frame.empty:
        return pd.Series(dtype=float)
    close = frame["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    close.index = pd.to_datetime(close.index).tz_localize(None)
    return close.astype(float)


def _market_shape(start, end):
    """QQQ raw closes from the price-return cache (or Yahoo)."""
    path = config.PRICE_CACHE_FILE.replace(".pkl", "_price_return.pkl")
    if os.path.exists(path):
        cached = pd.read_pickle(path)
        if "QQQ" in cached and cached["QQQ"].loc[start:end].notna().any():
            return cached["QQQ"].loc[start:end].dropna()
    return _yahoo_close("QQQ", start, end)


def _in_window(capture, window):
    if not window:
        return True
    stamp = capture["timestamp"][:8]
    return window[0].replace("-", "") <= stamp <= window[1].replace("-", "")


def build(symbol, *, refresh=False, offline=False):
    """Build one ticker's archived daily history; return (frame, report)."""
    spec = SECURITIES[symbol]
    last_session = pd.Timestamp(spec["last_session"])
    pages = {}
    # A renamed security's pages sit under each symbol it traded as; a reused
    # symbol's captures from another company's era are skipped.
    for page_symbol in [symbol, *spec.get("other_symbols", ())]:
        captures = list_captures(page_symbol, refresh=refresh) if not offline else json.load(
            open(os.path.join(CACHE_DIR, page_symbol, "captures.json"), encoding="utf-8")
        )
        captures = [capture for capture in captures if _in_window(capture, spec.get("capture_window"))]
        for path, capture in fetch_pages(page_symbol, captures, session=False if offline else None).items():
            pages[path] = (page_symbol, capture)

    table_captures, splits, quotes = [], {}, {}
    for path, (page_symbol, capture) in pages.items():
        with open(path, encoding="utf-8", errors="replace") as handle:
            text = handle.read()
        captured_at = datetime.strptime(capture["timestamp"][:14], "%Y%m%d%H%M%S")
        if capture["kind"] == "table":
            rows, page_splits = parse_table_page(text)
            splits.update(page_splits)
            # "Close" was the raw print; "Adj. Close" carries the splits
            # applied by the capture date (none of these names paid dividends).
            closes = {pd.Timestamp(row["Date"]): row["AdjClose"] for row in rows
                      if pd.Timestamp(row["Date"]) <= last_session}
            table_captures.append((captured_at, closes))
        else:
            quote = parse_quote_page(text, page_symbol, captured_at)
            if quote and pd.Timestamp(quote[0]) <= last_session:
                quotes[pd.Timestamp(quote[0])] = (captured_at, quote[1])

    # Splits no page announces (none was captured across them), from filings.
    splits.update({pd.Timestamp(day).date(): ratio for day, ratio in spec.get("splits", {}).items()})

    # Earlier scrapes in wayback_prices count as one more capture.
    existing_path = os.path.join(OUTPUT_DIR, f"{symbol}.csv")
    if os.path.exists(existing_path):
        existing = pd.read_csv(existing_path, parse_dates=["Date"])
        if "Source" in existing:
            existing = existing[existing["Source"].eq("yahoo-table")]
            basis = {}
        else:
            # The older scraper kept each page's raw closes, so every row is
            # on the split basis of its own date.
            basis = {day: _later_splits(splits, day) for day in existing["Date"]}
        closes = {day: close / basis.get(day, 1.0) for day, close in zip(existing["Date"], existing["Close"])
                  if day <= last_session and close > 0}
        if closes:
            table_captures.append((max(closes).to_pydatetime(), closes))

    series, rejected, unchained = assemble(table_captures, splits)
    observed_source = pd.Series("yahoo-table", index=series.index)

    # Quote-page closes join on the assembled basis via their capture date.
    for day, (captured_at, close) in sorted(quotes.items()):
        if day in series.index:
            continue
        series.loc[day] = close / _later_splits(splits, captured_at.date())
        observed_source.loc[day] = "yahoo-quote"
    series = series.sort_index()
    observed_source = observed_source.reindex(series.index)

    symbol_anchors = sec_anchors(symbol, spec.get("holder_names"))
    checks = validate(series, symbol_anchors, splits)

    sessions = _sessions(series.index.min(), last_session)
    series = series[series.index.isin(sessions)]
    observed_source = observed_source.reindex(series.index)
    # Fund valuations are closes too: they fill long gaps between pages.
    for day, close in sec_observations(series, symbol_anchors, splits, sessions).items():
        series.loc[day] = close
        observed_source.loc[day] = "sec-holdings"
    series = series.sort_index()
    observed_source = observed_source.reindex(series.index)
    edgar = {}
    # Without a deal value to land on, fund reports also cover the last weeks.
    tail_until = None if spec.get("deal") else last_session
    if spec.get("edgar_query") and not offline:
        # Full-text search covers filings from 2001, i.e. reports from late 2000.
        gaps = observation_gaps(series, sessions, after=pd.Timestamp("2000-10-31"), until=tail_until)
        edgar = edgar_month_end_prices(symbol, spec["edgar_query"], gaps, refresh=refresh)
    elif spec.get("edgar_query"):
        gaps = observation_gaps(series, sessions, after=pd.Timestamp("2000-10-31"), until=tail_until)
        cache = os.path.join(CACHE_DIR, symbol, "edgar_month_end.json")
        edgar = edgar_month_end_prices(symbol, spec["edgar_query"], gaps) if os.path.exists(cache) else {}
    for period, (close, funds) in edgar.items():
        index = sessions.searchsorted(period, side="right") - 1
        if index >= 0 and sessions[index] not in series.index:
            series.loc[sessions[index]] = close / _later_splits(splits, sessions[index])
            observed_source.loc[sessions[index]] = "sec-filing"
    series = series.sort_index()
    observed_source = observed_source.reindex(series.index)
    deal = spec.get("deal")
    shape = _market_shape(sessions.min(), sessions.max())
    deal_value = None
    if deal:
        acquirer = _yahoo_close(deal["symbol"], sessions.min(), last_session) if deal["symbol"] else None
        if acquirer is not None and not acquirer.empty and deal["shares"] is None:
            last_page = series.index.max()
            acquirer = acquirer.reindex(sessions).ffill()
            deal_value = acquirer * float(series.loc[last_page] / acquirer.loc[last_page])
        elif acquirer is not None and not acquirer.empty:
            deal_value = deal["shares"] * acquirer + deal["cash"]
        elif not deal["symbol"]:
            deal_value = pd.Series(deal["cash"], index=sessions)
        if deal_value is not None and last_session not in series.index:
            series.loc[last_session] = float(deal_value.reindex(sessions).ffill().loc[last_session])
            observed_source.loc[last_session] = "deal-value"
            series = series.sort_index()

    values, bridged = bridge(series, sessions, shape,
                             max_sessions=spec.get("max_bridge_sessions", MAX_BRIDGE_SESSIONS))
    # The last gap before a deal closes follows the deal value, not the market.
    if deal_value is not None and deal["symbol"]:
        last_observed = series[observed_source.reindex(series.index) != "deal-value"].index.max()
        tail = sessions[(sessions >= last_observed) & (sessions <= last_session)]
        tail_values, tail_bridged = bridge(series.reindex(tail), tail, deal_value)
        values.loc[tail] = tail_values
        bridged.loc[tail] = tail_bridged

    frame = pd.DataFrame({"Date": sessions, "Close": values.to_numpy()})
    source = observed_source.reindex(sessions)
    source[bridged.to_numpy()] = "bridge"
    frame["Source"] = source.to_numpy()
    frame = frame.dropna(subset=["Close"])
    frame["Adj Close"] = frame["Close"]

    gaps = int((values.isna()).sum())
    report = {
        "name": spec["name"],
        "rows": int(len(frame)),
        "start": str(frame["Date"].min().date()),
        "end": str(frame["Date"].max().date()),
        "observed_table_rows": int((frame["Source"] == "yahoo-table").sum()),
        "observed_quote_rows": int((frame["Source"] == "yahoo-quote").sum()),
        "sec_holdings_rows": int((frame["Source"] == "sec-holdings").sum()),
        "sec_filing_rows": int((frame["Source"] == "sec-filing").sum()),
        "bridged_rows": int((frame["Source"] == "bridge").sum()),
        "deal_value_rows": int((frame["Source"] == "deal-value").sum()),
        "unfilled_sessions": gaps,
        "captures": len(pages),
        "rejected_captures": len(rejected),
        "unchained_captures": len(unchained),
        "splits": {str(day): ratio for day, ratio in sorted(splits.items())},
        "sec_anchor_checks": int(len(checks)),
        "sec_anchor_failures": int((~checks["Ok"]).sum()) if len(checks) else 0,
        "sec_median_abs_error": float(checks["Error"].abs().median()) if len(checks) else None,
        "deal": deal,
        "source": "Internet Archive captures of Yahoo! Finance historical-price and quote pages; "
                  "SEC fund schedules for closes in long gaps",
    }
    return frame, report, checks


def write(symbol, frame, report):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, f"{symbol}.csv")
    output = frame[["Date", "Close", "Adj Close", "Source"]]
    if os.path.exists(path):
        # Rows after the last session belong to a later security on the same
        # symbol (NTL after its 2003 reorganization); keep them.
        existing = pd.read_csv(path, parse_dates=["Date"])
        later = existing[existing["Date"] > output["Date"].max()].copy()
        if not later.empty:
            if "Adj Close" not in later:
                later["Adj Close"] = later["Close"]
            if "Source" not in later:
                later["Source"] = "earlier-scrape"
            output = pd.concat([output, later[output.columns]], ignore_index=True)
    output.to_csv(path, index=False, date_format="%Y-%m-%d")
    manifest_path = os.path.join(OUTPUT_DIR, "manifest.json")
    manifest = {}
    if os.path.exists(manifest_path):
        with open(manifest_path, encoding="utf-8") as handle:
            manifest = json.load(handle)
    manifest[symbol] = {**report, "columns": ["Date", "Close", "Adj Close", "Source"],
                        "file": f"{symbol}.csv"}
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("tickers", nargs="*", default=sorted(SECURITIES))
    parser.add_argument("--refresh", action="store_true", help="Re-list captures from the CDX index.")
    parser.add_argument("--offline", action="store_true", help="Use cached captures and pages only.")
    parser.add_argument("--max-sec-failure-rate", type=float, default=0.2)
    args = parser.parse_args()
    for symbol in args.tickers:
        frame, report, checks = build(symbol, refresh=args.refresh, offline=args.offline)
        failures = report["sec_anchor_failures"]
        rate = failures / report["sec_anchor_checks"] if report["sec_anchor_checks"] else 1.0
        status = "REJECTED" if rate > args.max_sec_failure_rate else "ok"
        print(f"{symbol}: {report['rows']} rows {report['start']}..{report['end']} "
              f"(table {report['observed_table_rows']}, quote {report['observed_quote_rows']}, "
              f"bridge {report['bridged_rows']}, deal {report['deal_value_rows']}); "
              f"SEC anchors {report['sec_anchor_checks']} failures {failures} -> {status}")
        if len(checks):
            print(checks.to_string(index=False))
        if status == "ok":
            write(symbol, frame, report)


if __name__ == "__main__":
    main()
