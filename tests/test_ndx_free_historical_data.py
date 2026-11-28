from pathlib import Path
import sys

import pandas as pd


NDX_SRC = Path(__file__).parents[1] / "data" / "ndx_simulation" / "src"
sys.path.insert(0, str(NDX_SRC))

import free_price_history  # noqa: E402
import sec_index_fund_holdings  # noqa: E402


def test_rydex_parser_handles_schedule_before_fund_name():
    filing = b"""
    <html><body><pre>
    SCHEDULE OF INVESTMENTS March 31, 2005
    OTC FUND
    COMMON STOCKS 99.5%
    Microsoft Corp........ 2,000 $ 50,000
    Oracle Corp.* 1,000 12,000
    SCHEDULE OF INVESTMENTS
    NOVA FUND
    Microsoft Corp........ 9,000 $ 999,000
    </pre></body></html>
    """

    rows = sec_index_fund_holdings.parse_filing(filing, "SEC-RYDEX-NDX")

    assert {(row["Company"], row["Shares"], row["Value"]) for row in rows} == {
        ("Microsoft Corp", 2000.0, 50000.0),
        ("Oracle Corp", 1000.0, 12000.0),
    }


def test_token_parser_handles_one_html_cell_per_value():
    lines = [
        "Microsoft Corp.",
        "2,000",
        "$",
        "50,000",
        "Veritas Software",
        "Corp.*",
        "1,000",
        "12,000",
    ]

    rows = sec_index_fund_holdings._parse_token_rows(lines)

    assert [row["Company"] for row in rows] == [
        "Microsoft Corp",
        "Veritas Software Corp",
    ]


def test_complete_html_table_wins_over_flattened_subtotal_tokens():
    rows = []
    for number in range(20):
        rows.append(
            f"<tr><td>{1000 + number}</td><td>Company {number} Inc.</td>"
            f"<td>{20000 + number}</td></tr>"
        )
        rows.append(f"<tr><td></td><td></td><td>{900000 + number}</td></tr>")
    filing = ("<html><body><table>" + "".join(rows) + "</table></body></html>").encode()

    parsed = sec_index_fund_holdings.parse_filing(filing, "SEC-MORGAN-NDX")

    first = next(row for row in parsed if row["Company"] == "Company 0 Inc")
    assert len(parsed) == 20
    assert first["Shares"] == 1000.0
    assert first["Value"] == 20000.0


def test_reused_symbol_requires_sec_identity_anchor():
    raw = pd.Series(
        [20.0, 21.0],
        index=pd.to_datetime(["2004-03-30", "2004-03-31"]),
    )
    empty = pd.DataFrame(columns=["Date", "Ticker", "ImpliedPrice"])

    accepted, count, _, _ = free_price_history._identity_status(
        "VRTS", raw, empty
    )

    assert accepted is False
    assert count == 0


def test_matching_sec_anchor_validates_reused_symbol():
    raw = pd.Series(
        [20.0, 21.0],
        index=pd.to_datetime(["2004-03-30", "2004-03-31"]),
    )
    anchors = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2004-03-31"]),
            "Ticker": ["VRTS"],
            "ImpliedPrice": [21.0],
        }
    )

    accepted, count, median, _ = free_price_history._identity_status(
        "VRTS", raw, anchors
    )

    assert accepted is True
    assert count == 1
    assert median == 0.0


def test_cmu_split_normalization_removes_two_for_one_jump():
    raw = pd.Series(
        [100.0, 51.0, 52.0],
        index=pd.to_datetime(["2004-01-02", "2004-01-05", "2004-01-06"]),
    )

    normalized, corrections = free_price_history._conservative_split_adjust(raw)

    assert corrections == 1
    assert abs(normalized.iloc[1] / normalized.iloc[0] - 1.02) < 1e-12


def test_free_history_merge_never_adds_dates(monkeypatch):
    sessions = pd.to_datetime(["2001-01-05", "2001-01-08"])
    prices = pd.DataFrame({"MSFT": [50.0, 51.0]}, index=sessions)
    # Monthly histories are interpolated onto every calendar day.
    archive = pd.DataFrame(
        {"WCOM": [10.0, 9.9, 9.8, 9.7]},
        index=pd.date_range("2001-01-05", "2001-01-08", freq="D"),
    )
    monkeypatch.setattr(free_price_history, "load_free_history", lambda adjust_prices=True: archive)

    merged = free_price_history.merge_free_history_prices(prices)

    assert merged.index.equals(sessions)
    assert merged.loc["2001-01-08", "WCOM"] == 9.7


def test_drop_non_market_dates_removes_weekends_holidays_and_closures():
    index = pd.to_datetime(
        [
            "2001-09-10",  # Monday session
            "2001-09-12",  # market closed after 9/11, with a stray vendor print
            "2001-09-15",  # Saturday
            "2001-09-17",  # reopening session
            "2017-04-14",  # Good Friday, with a stray vendor print
        ]
    )
    frame = pd.DataFrame(
        {
            "MSFT": [30.0, 29.0, None, 28.0, 65.0],
            "WCOM": [10.0, 9.9, 9.8, 9.7, None],
        },
        index=index,
    )

    result = free_price_history.drop_non_market_dates(frame)

    assert list(result.index) == [pd.Timestamp("2001-09-10"), pd.Timestamp("2001-09-17")]


def test_drop_non_market_dates_without_calendar_keeps_daily_market_rows(monkeypatch):
    monkeypatch.setattr(free_price_history, "_xnys_session_mask", lambda index: None)
    index = pd.to_datetime(["2001-01-05", "2001-01-06", "2001-01-08"])
    frame = pd.DataFrame({"MSFT": [50.0, None, 51.0], "WCOM": [10.0, 9.9, 9.8]}, index=index)

    result = free_price_history.drop_non_market_dates(frame)

    assert list(result.index) == [pd.Timestamp("2001-01-05"), pd.Timestamp("2001-01-08")]


def test_drop_non_market_dates_handles_timezone_aware_indexes():
    index = pd.DatetimeIndex(["2001-09-10", "2001-09-12", "2001-09-17"]).tz_localize("America/New_York")
    frame = pd.DataFrame({"MSFT": [30.0, 29.0, 28.0]}, index=index)

    result = free_price_history.drop_non_market_dates(frame)

    assert [ts.date().isoformat() for ts in result.index] == ["2001-09-10", "2001-09-17"]


def test_rydex_parser_reads_split_heading_footnotes_and_share_class_names():
    filing = """
    <html><body>
    <p>NASDAQ-100</p><p>®</p><p>FUND</p><p>SCHEDULE OF INVESTMENTS</p>
    <p>(Unaudited)</p><p>December 31, 2015</p><p>Shares</p><p>Value</p>
    <p>Apple, Inc.</p><p>100</p><p>10,000</p>
    <p>Alphabet, Inc.</p><p>—</p><p>Class</p><p>C</p><p>*</p><p>10</p><p>7,000</p>
    <p>Amazon.com, Inc.</p><p>*</p><p>20</p><p>13,000</p>
    <p>Nova Fund</p><p>SCHEDULE OF INVESTMENTS</p>
    <p>Other Co.</p><p>5</p><p>500</p>
    </body></html>
    """.encode("utf-8")

    rows = sec_index_fund_holdings.parse_filing(filing, "SEC-RYDEX-NDX")

    parsed = {(row["Company"], row["Shares"], row["Value"]) for row in rows}
    assert {
        ("Apple, Inc", 100.0, 10000.0),
        ("Alphabet, Inc. — Class C", 10.0, 7000.0),
        ("Amazon.com, Inc", 20.0, 13000.0),
    } <= parsed
    # Headers must not merge into an issuer name or swallow its row, and the
    # next fund's schedule is excluded.
    assert not any("Shares" in name or "Other Co" in name for name, _, _ in parsed)
