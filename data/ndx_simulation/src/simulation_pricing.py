"""Pricing helpers that keep constituent identity separate from price symbols."""

from __future__ import annotations

import numpy as np
import pandas as pd


def ensure_price_tickers(weights: pd.DataFrame) -> pd.DataFrame:
    """Return weights with a normalized PriceTicker column."""
    result = weights.copy()
    result["Ticker"] = result["Ticker"].astype(str).str.strip().str.upper()
    if "PriceTicker" not in result:
        result["PriceTicker"] = result["Ticker"]
    else:
        result["PriceTicker"] = (
            result["PriceTicker"]
            .where(result["PriceTicker"].notna(), result["Ticker"])
            .astype(str)
            .str.strip()
            .str.upper()
        )
        result.loc[result["PriceTicker"].eq(""), "PriceTicker"] = result["Ticker"]
    return result


def price_ticker_map(rows: pd.DataFrame) -> pd.Series:
    """Map audited membership symbols to their identity-safe pricing symbols."""
    if rows.empty:
        return pd.Series(dtype=str)
    normalized = ensure_price_tickers(rows)
    return (
        normalized.drop_duplicates("Ticker", keep="first")
        .set_index("Ticker")["PriceTicker"]
    )


def collapse_to_pricing_weights(
    security_weights: pd.Series,
    ticker_map: pd.Series,
    available_tickers=None,
) -> pd.Series:
    """Collapse membership weights onto available pricing series and normalize."""
    if security_weights is None or security_weights.empty:
        return pd.Series(dtype=float)

    frame = security_weights.rename("Weight").to_frame()
    frame["PriceTicker"] = frame.index.to_series().map(ticker_map).fillna(
        frame.index.to_series()
    )
    if available_tickers is not None:
        available = set(available_tickers)
        frame = frame[frame["PriceTicker"].isin(available)]
    if frame.empty:
        return pd.Series(dtype=float)

    result = frame.groupby("PriceTicker")["Weight"].sum().astype(float)
    total = float(result.sum())
    return result / total if total > 0 else pd.Series(dtype=float)


def _valid_ratio(values: pd.Series) -> pd.Series:
    values = pd.to_numeric(values, errors="coerce")
    return values.where((values > 0) & np.isfinite(values))


def reprice_weights_to_reference_dates(
    weights: pd.DataFrame,
    raw_prices: pd.DataFrame,
    adjusted_prices: pd.DataFrame | None = None,
    *,
    is_reference_valued=lambda effective_date: False,
    split_tolerance: float = 0.15,
    stale_sessions: int = 5,
) -> pd.DataFrame:
    """Value each event's base-universe weights at its Rebalance Reference Date.

    Nasdaq selects and weights derived indexes from the parent's new weights
    "set as of the Rebalance Reference Date" (the prior month-end), while the
    reconstructed parent weights are valued at the effective-date close. Each
    row is scaled by P_ref / P_eff from price-return closes.

    ``DriftRatio`` is P_prior / P_ref, where P_prior is the last close before
    the effective date: the event takes effect at that close, so reference-date
    index weights drift with fixed shares up to it and no further (drifting to
    the effective-date close would size the portfolio on a future price).

    The valuation ratio forward-fills prices without limit, matching how the
    parent weights were valued, so it undoes that valuation exactly. The drift
    ratio is an estimate of each security's move, so a price older than
    ``stale_sessions`` rows counts as missing.

    Raw and adjusted closes should move together over a few weeks. When either
    ratio disagrees between them by more than ``split_tolerance`` (a missed
    split in an archival raw series, or a broken adjusted series), neither is
    trusted and both ratios take the event's median (a market-like move), as do
    securities with no usable price. Events for which ``is_reference_valued``
    is true already carry reference-date weights and only receive a
    ``DriftRatio``.
    """
    result = ensure_price_tickers(weights)
    result["DriftRatio"] = 1.0
    if result.empty or raw_prices is None or raw_prices.empty:
        return result

    def _filled(frame):
        frame = frame.sort_index()
        return frame.ffill(), frame.ffill(limit=stale_sessions)

    raw, raw_recent = _filled(raw_prices)
    adjusted, adjusted_recent = _filled(adjusted_prices) if adjusted_prices is not None else (None, None)

    def _close(frame, date, *, strictly_before=False):
        window = frame.loc[frame.index < date] if strictly_before else frame.loc[:date]
        return window.iloc[-1] if not window.empty else None

    def _ratio(symbols, numerator_close, reference_close):
        if numerator_close is None or reference_close is None:
            return pd.Series(np.nan, index=symbols.index)
        return _valid_ratio(
            symbols.map(lambda symbol: numerator_close.get(symbol, np.nan) / reference_close.get(symbol, np.nan))
        )

    def _event_ratios(frame, recent, symbols, effective_date, reference_date):
        valuation = _ratio(symbols, _close(frame, effective_date), _close(frame, reference_date))
        drift = _ratio(
            symbols,
            _close(recent, effective_date, strictly_before=True),
            _close(recent, reference_date),
        )
        return valuation, drift

    tolerance = np.log1p(split_tolerance)
    for effective_date, rows in result.groupby("Date"):
        effective_date = pd.Timestamp(effective_date)
        reference_date = pd.to_datetime(rows["ReferenceDate"]).dropna()
        if reference_date.empty or reference_date.iloc[0] >= effective_date:
            continue
        reference_date = reference_date.iloc[0]

        symbols = rows["PriceTicker"]
        valuation, drift = _event_ratios(raw, raw_recent, symbols, effective_date, reference_date)
        if adjusted is not None:
            adjusted_valuation, adjusted_drift = _event_ratios(
                adjusted, adjusted_recent, symbols, effective_date, reference_date
            )
            disagree = (np.log(valuation / adjusted_valuation).abs() > tolerance) | (
                np.log(drift / adjusted_drift).abs() > tolerance
            )
            valuation = valuation.mask(disagree).fillna(adjusted_valuation.mask(disagree))
            drift = drift.mask(disagree).fillna(adjusted_drift.mask(disagree))
        valuation = valuation.fillna(float(valuation.median()) if valuation.notna().any() else 1.0)
        drift = drift.fillna(float(drift.median()) if drift.notna().any() else 1.0)

        result.loc[rows.index, "DriftRatio"] = drift
        if not is_reference_valued(effective_date):
            reference_weights = result.loc[rows.index, "Weight"] / valuation
            result.loc[rows.index, "Weight"] = reference_weights / float(reference_weights.sum())
    return result


def drift_reference_weights(index_weights: pd.Series, drift_ratio: pd.Series) -> pd.Series:
    """Drift reference-date index weights to the close an event takes effect at."""
    if index_weights.empty:
        return index_weights
    growth = _valid_ratio(drift_ratio.reindex(index_weights.index)).fillna(1.0)
    drifted = index_weights * growth
    return drifted / float(drifted.sum())


def drift_weights(
    security_weights: pd.Series,
    ticker_map: pd.Series,
    start_prices: pd.Series,
    end_prices: pd.Series,
) -> pd.Series:
    """Let index weights float with prices between rebalances.

    A market-cap index holds fixed index shares between scheduled events, so a
    constituent's weight moves with its price. Securities without a valid start
    and end price keep their weight unchanged relative to the others.
    """
    if security_weights.empty:
        return security_weights
    symbols = security_weights.index.to_series().map(ticker_map).fillna(security_weights.index.to_series())
    growth = _valid_ratio(symbols.map(lambda symbol: end_prices.get(symbol, np.nan) / start_prices.get(symbol, np.nan)))
    drifted = security_weights * growth.fillna(1.0).to_numpy()
    total = float(drifted.sum())
    return drifted / total if total > 0 else security_weights


def adjust_special_cash_dividends(prices: pd.DataFrame, special_dividends) -> pd.DataFrame:
    """Back-adjust raw closes for special cash dividends.

    Nasdaq price-return indexes adjust a special cash dividend out of the
    security's price (with a divisor change), so the index does not fall on
    the ex-date. Regular dividends are left in raw closes.
    """
    adjusted = prices.copy()
    for ticker, ex_date, amount in special_dividends:
        if ticker not in adjusted.columns:
            continue
        ex_date = pd.Timestamp(ex_date)
        prior = adjusted.loc[adjusted.index < ex_date, ticker].dropna()
        if prior.empty:
            continue
        factor = 1.0 - float(amount) / float(prior.iloc[-1])
        if not 0.0 < factor < 1.0:
            continue
        before_ex = adjusted.index < ex_date
        adjusted.loc[before_ex, ticker] = adjusted.loc[before_ex, ticker] * factor
    return adjusted
