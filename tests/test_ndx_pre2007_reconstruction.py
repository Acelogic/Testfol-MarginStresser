"""Checks for the 2000-2006 NDX reconstruction: deletions, stand-ins and archives."""

from datetime import datetime
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).parents[1]
NDX_ROOT = ROOT / "data" / "ndx_simulation"
sys.path.insert(0, str(NDX_ROOT / "src"))

import changes_parser  # noqa: E402
import config  # noqa: E402
import free_price_history  # noqa: E402
import wayback_yahoo_history  # noqa: E402

RESULTS = NDX_ROOT / "data" / "results"
ARCHIVED = tuple(wayback_yahoo_history.SECURITIES)


def _pre2007_changes():
    changes = pd.read_csv(config.PRE2007_CHANGES_FILE)
    changes["Date"] = pd.to_datetime(changes["Date"], format="mixed")
    return changes


def _events(name):
    history = pd.read_csv(RESULTS / name, parse_dates=["Date"])
    return history[history["Date"] < "2007-01-01"]


# --- Pre-2007 corporate-action deletions -------------------------------------

@pytest.mark.parametrize(
    "removed, effective",
    [("VSTR", "2001-05-31"), ("IMNX", "2002-07-16"), ("NXTL", "2005-08-15")],
)
def test_pre2007_deletions_are_loaded_with_confirmed_dates(removed, effective):
    changes = changes_parser.load_changes()

    rows = changes[changes["Removed Ticker"] == removed]

    assert rows["Date"].tolist() == [pd.Timestamp(effective)]


def test_pre2007_deletions_precede_the_2007_changes_file_and_cite_a_source():
    changes = _pre2007_changes()
    later = pd.read_csv(config.CHANGES_FILE)
    later_dates = pd.to_datetime(later["Date"], format="mixed")

    assert changes["Date"].max() < later_dates.min()
    assert changes["Source"].fillna("").str.len().gt(0).all()
    assert not changes["Removed Ticker"].duplicated().any()


def test_post_2003_deletion_dates_match_nasdaq_daily_membership():
    daily = pd.read_csv(
        NDX_ROOT / "data" / "assets" / "official_membership" / "ndx_official_membership_daily.csv",
        parse_dates=["Date"],
    ).set_index("Date")["Tickers"].str.split("|").map(set)

    for _, row in _pre2007_changes().iterrows():
        if row["Date"] < daily.index.min():
            continue
        before = daily[daily.index < row["Date"]].iloc[-1]
        on = daily.loc[row["Date"]]
        removed, added = row["Removed Ticker"], row["Added Ticker"]
        assert removed in before and removed not in on, removed
        assert added in on, added


def test_announced_changes_move_a_past_roster_forward():
    changes = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2001-05-31"]),
            "Added Ticker": ["NVDA"],
            "Removed Ticker": ["VSTR"],
        }
    )

    members, added = changes_parser.membership_after_changes(
        ["MSFT", "VSTR", "CSCO"], "2001-06-18", "2001-03-31", changes
    )

    assert members == ["MSFT", "CSCO", "NVDA"]
    assert added == ["NVDA"]


def test_roster_from_a_future_anchor_drops_not_yet_added_members():
    changes = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2002-07-16"]),
            "Added Ticker": ["SIAL"],
            "Removed Ticker": ["IMNX"],
        }
    )

    members, added = changes_parser.membership_after_changes(
        ["MSFT", "SIAL"], "2002-06-24", "2002-09-30", changes
    )

    assert members == ["MSFT"]
    assert added == []


def test_announced_changes_leave_rosters_before_them_untouched():
    changes = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2001-05-31"]),
            "Added Ticker": ["NVDA"],
            "Removed Ticker": ["VSTR"],
        }
    )

    members, added = changes_parser.membership_after_changes(
        ["MSFT", "VSTR"], "2001-03-19", "2001-03-31", changes
    )

    assert members == ["MSFT", "VSTR"]
    assert added == []


@pytest.mark.parametrize(
    "name", ["ndx_mega_constituents.csv", "ndx_mega2_constituents.csv", "ndx30_constituents.csv"]
)
def test_no_event_holds_a_member_after_its_deletion(name):
    events = _events(name)
    deleted = _pre2007_changes().set_index("Removed Ticker")["Date"]

    for row in events.itertuples():
        held = set(row.Tickers.split("|"))
        late = [ticker for ticker in held if ticker in deleted and row.Date >= deleted[ticker]]
        assert not late, (row.Date.date(), late)


# --- Pricing of 2000-2006 members -------------------------------------------

@pytest.mark.parametrize("name", ["ndx_mega_constituents.csv", "ndx30_constituents.csv"])
def test_no_pre2007_member_is_priced_with_the_qqq_stand_in(name):
    weights = pd.read_csv(RESULTS / "nasdaq_quarterly_weights.csv", parse_dates=["Date"])
    price_ticker = weights.set_index(["Date", "Ticker"])["PriceTicker"]

    stand_ins = []
    for row in _events(name).itertuples():
        for ticker in row.Tickers.split("|"):
            if price_ticker.get((row.Date, ticker)) == "QQQ":
                stand_ins.append((row.Date.date(), ticker))

    assert stand_ins == []


@pytest.mark.parametrize("symbol", ARCHIVED)
def test_archived_histories_match_sec_value_per_share(symbol):
    frame = pd.read_csv(NDX_ROOT / "data" / "assets" / "wayback_prices" / f"{symbol}.csv", parse_dates=["Date"])
    pages = frame[frame["Source"] == "yahoo-table"].set_index("Date")["Close"]
    manifest = pd.read_json(NDX_ROOT / "data" / "assets" / "wayback_prices" / "manifest.json")
    splits = {pd.Timestamp(day): ratio for day, ratio in manifest[symbol]["splits"].items()}
    anchors = wayback_yahoo_history.sec_anchors(
        symbol, wayback_yahoo_history.SECURITIES[symbol].get("holder_names")
    )

    checks = wayback_yahoo_history.validate(pages, anchors, splits)

    assert len(checks) >= 1
    assert checks["Ok"].all(), checks[~checks["Ok"]]


@pytest.mark.parametrize("symbol", ARCHIVED)
def test_archived_histories_cover_every_session_to_the_deletion(symbol):
    import exchange_calendars as xcals

    frame = pd.read_csv(NDX_ROOT / "data" / "assets" / "wayback_prices" / f"{symbol}.csv", parse_dates=["Date"])
    last = pd.Timestamp(wayback_yahoo_history.SECURITIES[symbol]["last_session"])
    # Later rows belong to another security that reused the symbol.
    assert frame.loc[frame["Date"] > last, "Source"].eq("earlier-scrape").all()
    frame = frame[frame["Date"] <= last]
    start = max(frame["Date"].min(), pd.Timestamp("2000-06-30"))
    sessions = xcals.get_calendar("XNYS", start="1999-01-01").sessions_in_range(start, last)
    sessions = sessions.tz_localize(None) if sessions.tz is not None else sessions

    assert frame["Date"].max() == last
    assert sessions.difference(frame["Date"]).empty
    assert frame["Close"].gt(0).all()


# --- SEC identity arbitration ------------------------------------------------

def _anchors(dates, prices):
    return pd.DataFrame({"Date": pd.to_datetime(dates), "ImpliedPrice": prices})


def test_identity_mismatch_rate_tolerates_splits_and_flags_other_securities():
    dates = pd.bdate_range("2001-01-01", "2002-12-31")
    own = pd.Series(np.linspace(40, 80, len(dates)), index=dates)
    reports = ["2001-03-30", "2001-06-29", "2001-09-28", "2001-12-31", "2002-03-28", "2002-06-28", "2002-09-30"]
    # Raw SEC prices: twice the split-adjusted close before a mid-2001 split.
    raw = [2 * own[d] if d < "2001-07-01" else own[d] for d in reports]
    rng = np.random.default_rng(3)
    other = pd.Series(50 * np.exp(np.cumsum(rng.normal(0, 0.04, len(dates)))), index=dates)

    own_rate, count = free_price_history.identity_mismatch_rate(own, _anchors(reports, raw))
    other_rate, _ = free_price_history.identity_mismatch_rate(other, _anchors(reports, raw))

    assert count == 7
    assert own_rate == 0.0
    assert other_rate >= 0.3


def test_acquirer_history_is_replaced_by_the_identity_checked_archive():
    dates = pd.bdate_range("2000-01-03", periods=400)
    rng = np.random.default_rng(7)
    real = pd.Series(30 * np.exp(np.cumsum(rng.normal(0, 0.03, len(dates)))), index=dates)
    acquirer = pd.Series(60 * np.exp(np.cumsum(rng.normal(0, 0.02, len(dates)))), index=dates)
    archive = real.iloc[50:300] / 7.0  # an index level, not a price
    reports = dates[[60, 120, 180, 240, 290]]
    anchors = _anchors(reports, real[reports].to_numpy())

    assert free_price_history.is_other_security(acquirer, archive, anchors)
    assert not free_price_history.is_other_security(real, archive, anchors)

    repaired = free_price_history.replace_with_archive(acquirer, archive)

    assert repaired.iloc[:50].isna().all()
    assert repaired.iloc[50:300].equals(archive.reindex(dates[50:300]))
    # The later acquirer fill continues from the archive's last close.
    assert repaired.iloc[300] == pytest.approx(archive.iloc[-1] * acquirer.iloc[300] / acquirer.iloc[299])


# --- Archived Yahoo pages ----------------------------------------------------

@pytest.mark.parametrize(
    "token, expected",
    [("9-Jun-00", "2000-06-09"), ("Jan-21-03", "2003-01-21"), ("Jan 21, 2004", "2004-01-21")],
)
def test_yahoo_date_layouts(token, expected):
    assert wayback_yahoo_history.parse_date(token).isoformat() == expected


def test_table_page_uses_adjusted_close_and_reads_split_notes():
    page = """
    <table><tr><th>Date</th><th>Open</th><th>High</th><th>Low</th><th>Close</th><th>Volume</th><th>Adj. Close*</th></tr>
    <tr><td>1-Oct-01</td><td>27.00</td><td>28.00</td><td>26.50</td><td>27.50</td><td>1,000</td><td>27.50</td></tr>
    <tr><td>1-Oct-01</td><td colspan=6>2:1 Stock Split (before market open)</td></tr>
    <tr><td>28-Sep-01</td><td>52.00</td><td>53.00</td><td>51.00</td><td>52.40</td><td>2,000</td><td>26.20</td></tr>
    </table>
    """

    rows, splits = wayback_yahoo_history.parse_table_page(page)

    assert [row["AdjClose"] for row in rows] == [27.5, 26.2]
    assert splits == {datetime(2001, 10, 1).date(): 2.0}


def test_assembly_rescales_a_page_that_missed_a_split():
    day = pd.Timestamp
    splits = {day("2000-02-25"): 2.0}
    late = (
        datetime(2000, 5, 1),
        {day("2000-02-22"): 19.0, day("2000-02-23"): 20.0, day("2000-02-24"): 21.0, day("2000-03-01"): 22.0},
    )
    # Captured after the split but still on the pre-split basis.
    stale = (
        datetime(2000, 2, 26),
        {day("2000-02-18"): 36.0, day("2000-02-22"): 38.0, day("2000-02-23"): 40.0, day("2000-02-24"): 42.0},
    )

    series, rejected, unchained = wayback_yahoo_history.assemble([late, stale], splits)

    assert series[day("2000-02-18")] == pytest.approx(18.0)
    assert rejected == [] and unchained == []


def test_quote_page_print_before_the_close_belongs_to_the_prior_session():
    page = "<td>VRTS</td><td>4:00pm</td><td>17.44</td>"

    # 13:50 UTC on Monday 2003-02-10 is 8:50am ET: the print is Friday's close.
    observed = wayback_yahoo_history.parse_quote_page(page, "VRTS", datetime(2003, 2, 10, 13, 50))

    assert observed == (datetime(2003, 2, 7).date(), 17.44)


def test_bridge_lands_on_both_observed_closes():
    sessions = pd.bdate_range("2001-01-01", periods=6)
    observed = pd.Series([10.0, 12.0], index=sessions[[0, 5]])
    shape = pd.Series([100, 90, 95, 105, 110, 108], index=sessions, dtype=float)

    values, bridged = wayback_yahoo_history.bridge(observed, sessions, shape)

    assert values.iloc[0] == 10.0 and values.iloc[-1] == 12.0
    assert bridged.tolist() == [False, True, True, True, True, False]
    # The bridge follows the shape's day-to-day moves plus a constant drift.
    drift = np.log(values / shape).diff().iloc[1:]
    assert np.allclose(drift, drift.iloc[0])


def test_fund_schedule_lines_give_value_per_share():
    text = "Veritas Software Corp.* ........ 17,500 $ 1,531,250  0.8%\nOther Co 100 200"

    prices = wayback_yahoo_history.holding_prices_in_text(text, "Veritas Software")

    assert prices == [pytest.approx(87.5)]
