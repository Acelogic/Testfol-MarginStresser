"""Price identity of 2000-2006 NDX members: aliases, reused symbols, archives."""

from pathlib import Path
import importlib.util
import sys

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).parents[1]
NDX_ROOT = ROOT / "data" / "ndx_simulation"
NDX_SRC = NDX_ROOT / "src"
sys.path.insert(0, str(NDX_SRC))
sys.path.insert(0, str(NDX_ROOT / "scripts"))

# The ETF X-Ray package also has a top-level ``config``; load the NDX one for
# this script stack and restore the prior module afterwards.
_prior_config = sys.modules.get("config")
_config_spec = importlib.util.spec_from_file_location("config", NDX_SRC / "config.py")
_ndx_config = importlib.util.module_from_spec(_config_spec)
sys.modules["config"] = _ndx_config
_config_spec.loader.exec_module(_ndx_config)
try:
    import free_price_history  # noqa: E402
    import holdings_snapshots  # noqa: E402
    import price_aliases  # noqa: E402
    import price_manager  # noqa: E402
    import reconstruct_weights  # noqa: E402
    import wayback_yahoo_history  # noqa: E402
finally:
    if _prior_config is None:
        sys.modules.pop("config", None)
    else:
        sys.modules["config"] = _prior_config

RESULTS = NDX_ROOT / "data" / "results"
PRICES = NDX_ROOT / "data" / "cache" / "prices_cache.pkl"
# Pre-2007 parent members that stay on the QQQ stand-in, with the reason.
QQQ_PRICED = {}


@pytest.fixture(scope="module")
def weights():
    return pd.read_csv(RESULTS / "nasdaq_quarterly_weights.csv", parse_dates=["Date"])


@pytest.fixture(scope="module")
def prices():
    return pd.read_pickle(PRICES)


@pytest.fixture(scope="module")
def anchors():
    return free_price_history._holding_anchors()


# --- Aliases ------------------------------------------------------------------

def test_monster_worldwide_dates_use_mww_and_never_monster_beverage():
    assert price_aliases.price_history_alias("MNST", "2005-06-30") == ("MWW", True)
    assert price_aliases.price_history_alias("MNST", "2012-03-19") == (None, False)
    assert price_aliases.price_history_alias("TMPW", "2002-03-18") == ("MWW", False)

    dates = pd.to_datetime(["2005-06-20", "2005-09-30", "2013-03-18", "2013-06-28"])
    frame = pd.DataFrame({"MNST": [1.0, 1.1, 2.0, 2.1], "QQQ": [3.0, 3.1, 4.0, 4.1]}, index=dates)

    # Without MWW prices the 2005 holding falls back to QQQ, not Monster Beverage.
    assert reconstruct_weights._price_history_ticker("MNST", frame, dates[0], dates[1]) == "QQQ"
    frame["MWW"] = [5.0, 5.1, np.nan, np.nan]
    assert reconstruct_weights._price_history_ticker("MNST", frame, dates[0], dates[1]) == "MWW"
    assert reconstruct_weights._price_history_ticker("MNST", frame, dates[2], dates[3]) == "MNST"


def test_reused_symbol_anchors_move_to_the_earlier_company():
    frame = pd.DataFrame({
        "Date": pd.to_datetime(["2005-03-31", "2013-03-31", "2001-03-31"]),
        "Ticker": ["MNST", "MNST", "ZM"],
        "ImpliedPrice": [20.0, 50.0, 3.0],
    })

    relabeled = price_aliases.relabel_dated_anchors(frame)

    assert relabeled["Ticker"].tolist() == ["MWW", "MNST", "XOXO"]


def test_renamed_member_keeps_its_observed_value_under_the_official_symbol():
    rows = [
        {"Ticker": "VRTS", "IsMapped": True, "Value": 7.0e9, "PriceTicker": "VRTS"},
        {"Ticker": "MSFT", "IsMapped": True, "Value": 2.5e11, "PriceTicker": "MSFT"},
    ]

    assert reconstruct_weights._official_renames(rows, ["MSFT", "VRTSE"]) == {"VRTS": "VRTSE"}
    # No rename when the official symbol is already present.
    rows.append({"Ticker": "VRTSE", "IsMapped": True, "Value": 1.0, "PriceTicker": "VRTS"})
    assert reconstruct_weights._official_renames(rows, ["MSFT", "VRTSE"]) == {}


def test_schedule_symbol_maps_to_the_rosters_temporary_fifth_letter():
    membership = pd.DataFrame({
        "Date": pd.to_datetime(["2004-03-19"]),
        "Tickers": ["MSFT|VRTSE"],
        "Names": ["|"],
    })
    positions = [
        {"Company": "Veritas Software Corp.*+", "Title": "", "Ticker": ""},
        {"Company": "Microsoft Corp", "Title": "", "Ticker": ""},
    ]
    mapping = {"Veritas Software Corp.*+": "VRTS", "Microsoft Corp": "MSFT"}

    matched, _ = holdings_snapshots.match_positions_to_official(positions, "2004-03-31", mapping, membership)

    assert [row["Ticker"] for row in matched] == ["VRTSE", "MSFT"]
    assert all(row["MappingMethod"] == "dated-direct" for row in matched)


def test_fallback_rows_use_the_alias_column():
    frame = pd.DataFrame({"VRTS": [1.0], "QQQ": [2.0]}, index=pd.to_datetime(["2004-03-22"]))

    assert reconstruct_weights._fallback_price_ticker("VRTSE", frame, frame.index[0]) == "VRTS"
    assert reconstruct_weights._fallback_price_ticker("ABCD", frame, frame.index[0]) == "QQQ"


# --- Free-archive eras ----------------------------------------------------------

def test_an_anchored_earlier_era_survives_a_higher_priority_source():
    old = pd.bdate_range("1999-01-04", "2006-12-29")
    mid = pd.bdate_range("2009-12-02", "2017-11-10")
    new = pd.bdate_range("2010-01-05", "2018-03-27")
    cmu = {"CHTR": pd.Series(1.0, old), "TEAM": pd.Series(2.0, old)}
    stooq = {"CHTR": pd.Series(3.0, mid), "TEAM": pd.Series(4.0, mid)}
    wiki = {"CHTR": pd.Series(5.0, new)}
    anchors = pd.DataFrame({"Ticker": ["CHTR"], "Date": pd.to_datetime(["2002-03-31"])})

    combined = free_price_history.combine_sources([cmu, stooq, wiki], anchors)

    # Old Charter is kept ahead of the WIKI series; the Stooq copy is not.
    assert combined["CHTR"].loc[:"2006-12-29"].eq(1.0).all()
    assert combined["CHTR"].loc["2010-01-05":].eq(5.0).all()
    assert combined["CHTR"].loc["2007-01-01":"2010-01-04"].empty
    # An era no SEC holding confirms (another company on the symbol) is dropped.
    assert combined["TEAM"].index.min() == mid.min()


def test_cache_merge_scales_each_era_and_skips_an_unscalable_touching_era(monkeypatch):
    dates = pd.bdate_range("2002-01-01", "2016-12-30")
    cache = pd.DataFrame({"NIHD": np.nan}, index=dates)
    cache.loc["2004-08-23":"2006-06-23", "NIHD"] = 40.0
    archive = pd.Series(np.nan, index=dates)
    archive.loc["2002-11-22":"2006-12-29"] = 4.0  # same company, another level
    archive.loc["2015-07-09":] = 0.5
    monkeypatch.setattr(free_price_history, "load_free_history", lambda adjust_prices=True: archive.to_frame("NIHD"))
    monkeypatch.setattr(free_price_history, "_holding_anchors", lambda: pd.DataFrame(columns=["Date", "Ticker", "ImpliedPrice"]))

    merged = free_price_history.merge_free_history_prices(cache)["NIHD"]

    # The early era joins the existing prices at their level.
    assert merged.loc["2002-11-22":"2006-12-29"].eq(40.0).all()
    # The later era has no overlap but touches nothing, so it fills as is.
    assert merged.loc["2015-07-09":].eq(0.5).all()

    touching = cache.copy()
    touching.loc["2015-06-01":"2015-07-08", "NIHD"] = 9.0
    merged = free_price_history.merge_free_history_prices(touching)["NIHD"]
    assert merged.loc["2015-07-09":].isna().all()


# --- Wayback builder ------------------------------------------------------------

def test_rewriting_an_archive_keeps_a_later_security_on_the_symbol(tmp_path, monkeypatch):
    monkeypatch.setattr(wayback_yahoo_history, "OUTPUT_DIR", str(tmp_path))
    pd.DataFrame({
        "Date": ["2000-12-28", "2004-05-13", "2004-05-14"],
        "Close": [40.0, 58.07, 55.28],
        "Adj Close": [40.0, 58.07, 55.28],
    }).to_csv(tmp_path / "NTLI.csv", index=False)
    frame = pd.DataFrame({
        "Date": pd.to_datetime(["2000-12-28", "2000-12-29"]),
        "Close": [41.0, 42.0],
        "Adj Close": [41.0, 42.0],
        "Source": ["yahoo-table", "bridge"],
    })

    wayback_yahoo_history.write("NTLI", frame, {"rows": 2})

    written = pd.read_csv(tmp_path / "NTLI.csv")
    assert written["Date"].tolist() == ["2000-12-28", "2000-12-29", "2004-05-13", "2004-05-14"]
    assert written["Close"].tolist()[:2] == [41.0, 42.0]
    assert written["Source"].tolist()[2:] == ["earlier-scrape", "earlier-scrape"]


def test_a_cached_scrape_that_missed_a_split_gives_way_to_the_rebuilt_archive():
    dates = pd.bdate_range("2005-01-03", periods=120)
    observed = pd.Series(np.linspace(45.0, 55.0, len(dates)), index=dates)
    cached = observed.copy()
    cached.iloc[:60] *= 2.0  # raw closes before a 2-for-1 split

    assert price_manager._mixes_bases(cached, observed)
    # A constant level difference is the same basis.
    assert not price_manager._mixes_bases(observed * 3.0, observed)
    assert not price_manager._mixes_bases(cached, None)


def test_capture_window_skips_another_companys_pages():
    capture = {"timestamp": "20180405120000"}

    assert wayback_yahoo_history._in_window(capture, None)
    assert not wayback_yahoo_history._in_window(capture, ("1998-01-01", "2002-12-31"))
    assert wayback_yahoo_history._in_window({"timestamp": "20010105"}, ("1998-01-01", "2002-12-31"))


# --- Results --------------------------------------------------------------------

def test_monster_worldwide_rows_follow_monster_worldwide(weights, prices, anchors):
    worldwide = weights[weights["Ticker"].isin(["MNST", "TMPW"]) & (weights["Date"] < "2009-01-01")]
    beverage = weights[weights["Ticker"].eq("MNST") & (weights["Date"] >= "2012-01-01")]

    assert len(worldwide) >= 20
    assert worldwide["PriceTicker"].eq("MWW").all()
    assert beverage["PriceTicker"].eq("MNST").all()

    mww = anchors[anchors["Ticker"] == "MWW"]
    rate, count = free_price_history.identity_mismatch_rate(prices["MWW"], mww)
    assert count >= 20 and rate <= 0.05
    # Yahoo's MNST column is Monster Beverage (Hansen) before 2012.
    wrong, _ = free_price_history.identity_mismatch_rate(prices["MNST"], mww)
    assert wrong >= 0.3
    rate, _ = free_price_history.identity_mismatch_rate(prices["MNST"], anchors[anchors["Ticker"] == "MNST"])
    assert rate <= 0.05


@pytest.mark.parametrize("column", ["IACI", "IAC"])
def test_interactivecorp_columns_follow_iac(column, prices, anchors):
    # The IACI -> IAC alias is the same company in 2003-2009: SEC prices keep
    # a constant ratio to both columns apart from the 2005 and 2008 spin-offs.
    iac = anchors[(anchors["Ticker"] == "IACI") & (anchors["Date"] < "2010-01-01")]

    rate, count = free_price_history.identity_mismatch_rate(prices[column], iac)

    assert count >= 30 and rate <= 0.10


def test_iaci_rows_are_priced_with_iac_history(weights):
    rows = weights[weights["Ticker"].isin(["IACI", "USAI"]) & (weights["Date"] < "2010-01-01")]

    assert len(rows) >= 30
    assert rows["PriceTicker"].isin(["IACI", "IAC"]).all()


def test_no_large_pre2007_parent_member_is_priced_with_qqq(weights):
    pre = weights[(weights["Date"] < "2007-01-01") & weights["PriceTicker"].eq("QQQ")]
    large = pre[pre["Weight"] > 0.003]

    unexplained = sorted(set(large["Ticker"]) - set(QQQ_PRICED))
    assert unexplained == [], large[large["Ticker"].isin(unexplained)][["Date", "Ticker", "Weight"]]


def test_veritas_keeps_its_sec_value_while_listed_as_vrtse(weights):
    rows = weights[weights["Date"].between("2003-12-01", "2004-07-01") & weights["Ticker"].isin(["VRTS", "VRTSE"])]
    march = rows[rows["Date"] == "2004-03-22"]

    assert march["Ticker"].tolist() == ["VRTSE"]
    assert march["PriceTicker"].iloc[0] == "VRTS"
    assert march["ValueSource"].iloc[0] != "current-market-cap-fallback"
    # Its weight is in line with the quarters around it, not a median fill-in.
    assert rows["Weight"].min() > 0.5 * rows["Weight"].max()


@pytest.mark.parametrize(
    "ticker, column",
    [("ERICY", "ERIC"), ("MCHPP", "MCHP"), ("KMRT", "SHLD"), ("AMWL", "APCC")],
)
def test_alias_columns_match_the_constituent_sec_prices(ticker, column, prices, anchors):
    own = anchors[anchors["Ticker"] == ticker]
    series = prices[column].dropna()
    ratios = []
    for row in own.itertuples():
        window = series.loc[row.Date - pd.Timedelta(days=5): row.Date]
        if len(window):
            ratios.append(row.ImpliedPrice / window.iloc[-1])

    assert ratios
    # Each ratio is the product of later splits (and dividends for total return).
    steps = np.abs(np.diff(np.log(ratios))) if len(ratios) > 1 else np.array([0.0])
    allowed = np.log(np.append(free_price_history.SPLIT_FACTORS, 1.0))
    residuals = [np.min(np.abs(step - np.abs(allowed))) for step in steps]
    assert max(residuals) <= np.log(1.10)
