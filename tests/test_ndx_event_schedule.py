from pathlib import Path
import sys

import pandas as pd


NDX_SRC = Path(__file__).parents[1] / "data" / "ndx_simulation" / "src"
sys.path.insert(0, str(NDX_SRC))

import event_schedule  # noqa: E402


def _sessions(*dates):
    return pd.DatetimeIndex(pd.to_datetime(list(dates)))


def test_events_trade_at_the_close_before_their_effective_date():
    sessions = _sessions("2024-09-19", "2024-09-20", "2024-09-23", "2024-12-20", "2024-12-23", "2024-12-24")

    periods = event_schedule.holding_periods(
        sessions, pd.to_datetime(["2024-09-20", "2024-12-23"])
    )

    # Inception trades at its own close; the December event at the 12-20 close
    # and is held through the last session.
    assert periods == [
        (pd.Timestamp("2024-09-20"), pd.Timestamp("2024-12-23"), pd.Timestamp("2024-09-20"), pd.Timestamp("2024-12-20")),
        (pd.Timestamp("2024-12-23"), None, pd.Timestamp("2024-12-20"), pd.Timestamp("2024-12-24")),
    ]


def test_newest_event_is_simulated_when_data_ends_on_its_effective_date():
    sessions = _sessions("2024-12-19", "2024-12-20", "2024-12-23")

    periods = event_schedule.holding_periods(
        sessions, pd.to_datetime(["2024-12-19", "2024-12-23"])
    )

    # The 12-23 weights apply from the 12-20 close, so the 12-23 session uses them.
    assert periods[-1][2:] == (pd.Timestamp("2024-12-20"), pd.Timestamp("2024-12-23"))


def test_change_effective_after_a_holiday_dated_event_applies_before_the_first_trade():
    # The June 2023 event is stored on Juneteenth (a holiday); RIVN's deletion
    # takes effect the next session, so both act after the 06-16 close.
    sessions = _sessions("2023-06-15", "2023-06-16", "2023-06-20", "2023-06-21", "2023-09-15", "2023-09-18")
    changes = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2023-06-20", "2023-06-21", "2023-09-18"]),
            "Removed Ticker": ["RIVN", "XYZ", "ABC"],
        }
    )

    opening, interior = event_schedule.period_changes(
        changes, sessions, pd.Timestamp("2023-06-16"), pd.Timestamp("2023-09-15")
    )

    assert opening["Removed Ticker"].tolist() == ["RIVN"]
    assert interior["Removed Ticker"].tolist() == ["XYZ"]
    assert interior["Session"].tolist() == [pd.Timestamp("2023-06-20")]
    # ABC takes effect with the next event, whose weights already exclude it.


def test_period_without_changes_returns_empty_frames():
    sessions = _sessions("2024-09-20", "2024-09-23")
    empty = pd.DataFrame({"Date": pd.Series(dtype=object), "Removed Ticker": pd.Series(dtype=object)})

    opening, interior = event_schedule.period_changes(
        empty, sessions, pd.Timestamp("2024-09-20"), pd.Timestamp("2024-09-23")
    )

    assert opening.empty and interior.empty
