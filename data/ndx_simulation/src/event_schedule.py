"""Session timing for index events in the reconstruction backtests.

Nasdaq rebalances and deletions take effect before the open of their effective
date, so a simulated index trades at the close of the session before it.
"""

from __future__ import annotations

import pandas as pd


def close_before(sessions: pd.DatetimeIndex, date) -> pd.Timestamp:
    """Return the last session strictly before ``date`` (or ``date`` if none)."""
    date = pd.Timestamp(date)
    prior = sessions[sessions < date]
    return prior[-1] if len(prior) else date


def holding_periods(sessions: pd.DatetimeIndex, event_dates) -> list[tuple]:
    """Return ``(event, next_event, trade_close, last_close)`` for each event.

    The first event is the strategy inception and trades at the first session
    on or after it. Every later event trades at the close before its effective
    date and is held until the close before the next event; the newest event is
    held through the last available session (``next_event`` is None).
    """
    sessions = pd.DatetimeIndex(sessions).sort_values()
    events = sorted(pd.Timestamp(date) for date in event_dates)
    if sessions.empty or not events:
        return []
    data_end = sessions[-1]
    periods = []
    for index, event in enumerate(events):
        if index == 0:
            on_or_after = sessions[sessions >= event]
            if on_or_after.empty:
                break
            trade_close = on_or_after[0]
        else:
            trade_close = close_before(sessions, event)
        if trade_close > data_end:
            break
        next_event = events[index + 1] if index + 1 < len(events) else None
        last_close = close_before(sessions, next_event) if next_event is not None else data_end
        periods.append((event, next_event, trade_close, max(last_close, trade_close)))
    return periods


def period_changes(changes: pd.DataFrame, sessions: pd.DatetimeIndex, trade_close, last_close):
    """Split a period's membership changes by the close they take effect after.

    Returns ``(opening, interior)``: changes effective by the period's first
    trade (applied before it is simulated) and changes inside the period, each
    with a ``Session`` column. Changes taking effect at ``last_close`` belong
    to the next event, whose weights already reflect them.
    """
    changes = changes.copy()
    changes["Session"] = pd.to_datetime(
        [close_before(sessions, date) for date in changes["Date"]]
    )
    opening = changes[changes["Session"] <= trade_close]
    interior = changes[(changes["Session"] > trade_close) & (changes["Session"] < last_close)]
    return opening, interior
