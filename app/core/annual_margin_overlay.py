"""Annual, equity-targeted margin overlay backtests.

This module models the specific workflow where a base portfolio is rebalanced
once per year, its outstanding margin balance is reset to a percentage of net
equity, and the borrowed proceeds are invested in one overlay asset.  It uses
the calculator's FIFO tax lots, tax library, and Actual/360 USD margin ledger.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd

from app.core import tax_library
from app.core.margin_interest import UsdMarginInterestLedger
from app.core.shadow_backtest import TaxLot, get_tax_treatment


@dataclass
class AnnualMarginOverlayResult:
    """Structured output from :func:`run_annual_margin_overlay_backtest`."""

    asset_series: pd.Series
    loan_series: pd.Series
    equity_series: pd.Series
    tax_payment_series: pd.Series
    interest_series: pd.Series
    effective_rate_series: pd.Series
    margin_usage_series: pd.Series
    trades: pd.DataFrame
    pl_by_year: pd.DataFrame
    federal_tax_by_year: pd.Series
    state_tax_by_year: pd.Series
    annual_resets: pd.DataFrame
    paid_tax_years: tuple[int, ...]

    @property
    def total_tax_paid(self) -> float:
        return float(self.tax_payment_series.sum())

    @property
    def total_interest(self) -> float:
        return float(self.interest_series.sum())


def _normalize_weights(allocation: Mapping[str, float]) -> dict[str, float]:
    weights = {str(ticker): float(weight) for ticker, weight in allocation.items()}
    total = sum(weights.values())
    if total <= 0:
        raise ValueError("Base allocation weights must sum to a positive value")
    return {ticker: weight / total for ticker, weight in weights.items()}


def _pl_by_year(trades: list[dict]) -> pd.DataFrame:
    columns = [
        "Realized ST P&L",
        "Realized LT P&L",
        "Realized LT (Collectible)",
    ]
    if not trades:
        return pd.DataFrame(columns=columns, dtype=float)
    frame = pd.DataFrame(trades)
    if frame.empty:
        return pd.DataFrame(columns=columns, dtype=float)
    frame["Year"] = pd.to_datetime(frame["Date"]).dt.year
    for column in columns:
        if column not in frame:
            frame[column] = 0.0
    result = frame.groupby("Year")[columns].sum().sort_index()
    result["Realized P&L"] = result.sum(axis=1)
    return result


def _tax_series(
    pl_by_year: pd.DataFrame,
    *,
    other_income: float,
    filing_status: str,
    tax_method: str,
    state_code: str,
    use_standard_deduction: bool,
) -> tuple[pd.Series, pd.Series]:
    if pl_by_year.empty:
        empty = pd.Series(dtype=float)
        return empty, empty.copy()

    federal = tax_library.calculate_tax_series_with_carryforward(
        pl_by_year,
        other_income,
        filing_status=filing_status,
        method=tax_method,
        use_standard_deduction=use_standard_deduction,
    ).fillna(0.0)

    if state_code:
        state = tax_library.calculate_state_tax_series_with_carryforward(
            pl_by_year,
            other_income,
            state_code,
            filing_status=filing_status,
            use_standard_deduction=use_standard_deduction,
        ).fillna(0.0)
    else:
        state = pd.Series(0.0, index=federal.index, dtype=float)
    return federal, state


def run_annual_margin_overlay_backtest(
    returns: pd.DataFrame,
    base_allocation: Mapping[str, float],
    *,
    start_value: float = 100_000.0,
    overlay_ticker: str | None = None,
    debt_pct: float = 0.10,
    overlay_start_year: int | None = None,
    margin_rate_config: float | dict = 8.0,
    maintenance_requirements: Mapping[str, float] | None = None,
    tax_payment_mode: str = "cash",
    other_income: float = 100_000.0,
    filing_status: str = "Single",
    tax_method: str = "historical_smart",
    state_code: str = "",
    use_standard_deduction: bool = True,
) -> AnnualMarginOverlayResult:
    """Run an annually reset margin-overlay strategy.

    ``returns`` must contain daily decimal returns for every base ticker and,
    when configured, the overlay ticker.  The first calendar year is held as
    the unlevered base portfolio by default; ``overlay_start_year`` controls the
    first January reset that draws the margin loan.

    Tax payment modes mirror the calculator:

    * ``"cash"`` sells all active sleeves proportionally on the first trading
      day on or after April 15.
    * ``"margin"`` borrows the payment, with that extra debt folded back into
      the next annual 10% reset.
    * ``"none"`` records tax liability but does not pay it during the run.
    """

    if start_value <= 0:
        raise ValueError("start_value must be positive")
    if debt_pct < 0:
        raise ValueError("debt_pct cannot be negative")
    if tax_payment_mode not in {"cash", "margin", "none"}:
        raise ValueError("tax_payment_mode must be 'cash', 'margin', or 'none'")

    base_weights = _normalize_weights(base_allocation)
    base_tickers = list(base_weights)
    all_tickers = list(base_tickers)
    if overlay_ticker and overlay_ticker not in all_tickers:
        all_tickers.append(overlay_ticker)

    missing = [ticker for ticker in all_tickers if ticker not in returns.columns]
    if missing:
        raise ValueError(f"Missing return columns: {', '.join(missing)}")

    frame = returns[all_tickers].copy()
    frame.index = pd.DatetimeIndex(pd.to_datetime(frame.index)).tz_localize(None)
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    frame = frame.replace([np.inf, -np.inf], np.nan)
    frame = frame.loc[frame[base_tickers].notna().all(axis=1)]
    if frame.empty:
        raise ValueError("No common daily returns for the base allocation")

    first_year = int(frame.index[0].year)
    if overlay_start_year is None:
        overlay_start_year = first_year + 1
    if overlay_ticker:
        active_overlay = frame.index.year >= int(overlay_start_year)
        if frame.loc[active_overlay, overlay_ticker].isna().any():
            first_missing = frame.loc[active_overlay & frame[overlay_ticker].isna()].index[0]
            raise ValueError(f"Overlay return is missing on {first_missing.date()}")
        frame.loc[~active_overlay, overlay_ticker] = frame.loc[
            ~active_overlay, overlay_ticker
        ].fillna(0.0)

    # The user starts invested immediately before the first observed return.
    seed_date = pd.Timestamp(frame.index[0]) - pd.Timedelta(days=1)
    prices = {ticker: 1.0 for ticker in all_tickers}
    quantities = {ticker: 0.0 for ticker in all_tickers}
    lots: dict[str, deque[TaxLot]] = {ticker: deque() for ticker in all_tickers}
    trades: list[dict] = []

    for ticker, weight in base_weights.items():
        value = start_value * weight
        quantities[ticker] = value
        lots[ticker].append(
            TaxLot(
                ticker=ticker,
                date_acquired=seed_date,
                quantity=value,
                cost_basis_per_share=1.0,
                total_cost_basis=value,
            )
        )

    def current_values() -> dict[str, float]:
        return {ticker: quantities[ticker] * prices[ticker] for ticker in all_tickers}

    def sell(ticker: str, amount: float, date: pd.Timestamp, reason: str) -> float:
        value = quantities[ticker] * prices[ticker]
        amount = min(max(float(amount), 0.0), max(value, 0.0))
        if amount <= 1e-9 or prices[ticker] <= 0:
            return 0.0

        shares_remaining = amount / prices[ticker]
        st_gain = 0.0
        lt_gain = 0.0
        collectible_gain = 0.0
        treatment = get_tax_treatment(ticker)

        while shares_remaining > 1e-12 and lots[ticker]:
            lot = lots[ticker][0]
            sold_qty, basis, remaining = lot.sell_shares(shares_remaining)
            gain = sold_qty * prices[ticker] - basis
            is_long_term = (date - lot.date_acquired).days > 365
            if treatment == "Section1256":
                lt_gain += gain * 0.60
                st_gain += gain * 0.40
            elif treatment == "Collectible" and is_long_term:
                collectible_gain += gain
            elif is_long_term:
                lt_gain += gain
            else:
                st_gain += gain

            quantities[ticker] -= sold_qty
            if remaining is None:
                lots[ticker].popleft()
                shares_remaining -= sold_qty
            else:
                lots[ticker][0] = remaining
                shares_remaining = 0.0

        if abs(quantities[ticker]) < 1e-12:
            quantities[ticker] = 0.0
        trades.append(
            {
                "Date": date,
                "Ticker": ticker,
                "Reason": reason,
                "Trade Amount": -amount,
                "Realized ST P&L": st_gain,
                "Realized LT P&L": lt_gain,
                "Realized LT (Collectible)": collectible_gain,
                "Realized P&L": st_gain + lt_gain + collectible_gain,
            }
        )
        return amount

    def buy(ticker: str, amount: float, date: pd.Timestamp, reason: str) -> float:
        amount = max(float(amount), 0.0)
        if amount <= 1e-9 or prices[ticker] <= 0:
            return 0.0
        shares = amount / prices[ticker]
        quantities[ticker] += shares
        lots[ticker].append(
            TaxLot(
                ticker=ticker,
                date_acquired=date,
                quantity=shares,
                cost_basis_per_share=prices[ticker],
                total_cost_basis=amount,
            )
        )
        trades.append(
            {
                "Date": date,
                "Ticker": ticker,
                "Reason": reason,
                "Trade Amount": amount,
                "Realized ST P&L": 0.0,
                "Realized LT P&L": 0.0,
                "Realized LT (Collectible)": 0.0,
                "Realized P&L": 0.0,
            }
        )
        return amount

    def trade_to_targets(targets: Mapping[str, float], date: pd.Timestamp, reason: str) -> None:
        values = current_values()
        for ticker in all_tickers:
            excess = values[ticker] - float(targets.get(ticker, 0.0))
            if excess > 0.005:
                sell(ticker, excess, date, reason)
        values = current_values()
        for ticker in all_tickers:
            shortfall = float(targets.get(ticker, 0.0)) - values[ticker]
            if shortfall > 0.005:
                buy(ticker, shortfall, date, reason)

    maintenance = {ticker: 0.25 for ticker in all_tickers}
    if maintenance_requirements:
        for ticker, requirement in maintenance_requirements.items():
            value = float(requirement)
            maintenance[str(ticker)] = value / 100.0 if value > 1.0 else value

    first_dates_by_year = frame.groupby(frame.index.year).apply(lambda group: group.index[0])
    annual_rebalance_dates = {
        pd.Timestamp(date) for _, date in first_dates_by_year.items()
    }
    tax_payment_dates: dict[pd.Timestamp, int] = {}
    for year in sorted(set(frame.index.year)):
        candidates = frame.index[
            (frame.index.year == year)
            & (
                (frame.index.month > 4)
                | ((frame.index.month == 4) & (frame.index.day >= 15))
            )
        ]
        if len(candidates):
            tax_payment_dates[pd.Timestamp(candidates[0])] = int(year) - 1

    ledger_dates = pd.DatetimeIndex([seed_date]).append(frame.index).unique().sort_values()
    ledger = UsdMarginInterestLedger(ledger_dates, 0.0, margin_rate_config)
    ledger.advance(seed_date)

    history: list[dict] = []
    reset_rows: list[dict] = []
    paid_tax_years: set[int] = set()

    for date, row in frame.iterrows():
        date = pd.Timestamp(date)
        for ticker in all_tickers:
            ret = float(row[ticker])
            prices[ticker] *= max(0.0, 1.0 + ret)

        tax_payment = 0.0
        loan_change = 0.0
        tax_year = tax_payment_dates.get(date)
        if tax_year is not None and tax_year not in paid_tax_years and tax_payment_mode != "none":
            current_pl = _pl_by_year(trades)
            federal, state = _tax_series(
                current_pl.loc[current_pl.index <= tax_year],
                other_income=other_income,
                filing_status=filing_status,
                tax_method=tax_method,
                state_code=state_code,
                use_standard_deduction=use_standard_deduction,
            )
            tax_payment = max(
                0.0,
                float(federal.get(tax_year, 0.0)) + float(state.get(tax_year, 0.0)),
            )
            if tax_payment > 0 and tax_payment_mode == "cash":
                values = current_values()
                assets = sum(values.values())
                actual_payment = min(tax_payment, assets)
                scale = max(0.0, (assets - actual_payment) / assets) if assets > 0 else 0.0
                targets = {ticker: value * scale for ticker, value in values.items()}
                trade_to_targets(targets, date, f"Tax payment for {tax_year}")
                tax_payment = actual_payment
            elif tax_payment > 0 and tax_payment_mode == "margin":
                loan_change += tax_payment
            paid_tax_years.add(tax_year)

        loan_before = ledger.total_liability
        snapshot = ledger.advance(date, loan_change=loan_change)
        interest = snapshot.total_liability - loan_before - loan_change

        is_reset = date in annual_rebalance_dates
        if is_reset:
            values = current_values()
            assets_before = sum(values.values())
            debt_before_reset = snapshot.total_liability
            equity_before_reset = assets_before - debt_before_reset
            if equity_before_reset <= 0:
                raise RuntimeError(f"Portfolio equity was exhausted on {date.date()}")

            overlay_active = bool(
                overlay_ticker
                and debt_pct > 0
                and date.year >= int(overlay_start_year)
            )
            target_debt = debt_pct * equity_before_reset if overlay_active else 0.0
            refinance_change = target_debt - debt_before_reset

            targets = {
                ticker: equity_before_reset * weight
                for ticker, weight in base_weights.items()
            }
            if overlay_ticker:
                targets[overlay_ticker] = target_debt
            trade_to_targets(targets, date, "Annual reset")
            snapshot = ledger.refinance(target_debt)

            reset_rows.append(
                {
                    "Date": date,
                    "Equity Before Reset": equity_before_reset,
                    "Debt Before Reset": debt_before_reset,
                    "Target Debt": target_debt,
                    "Debt Change": refinance_change,
                    "Target Overlay Value": target_debt,
                }
            )

        values = current_values()
        assets = sum(values.values())
        equity = assets - snapshot.total_liability
        capacity = sum(
            value * max(0.0, 1.0 - maintenance.get(ticker, 0.25))
            for ticker, value in values.items()
        )
        usage = snapshot.total_liability / capacity if capacity > 0 else np.nan

        history.append(
            {
                "Date": date,
                "Assets": assets,
                "Loan": snapshot.total_liability,
                "Equity": equity,
                "Tax Payment": tax_payment,
                "Interest": interest,
                "Effective Rate %": snapshot.effective_rate_pct,
                "Margin Usage %": usage,
            }
        )

    history_frame = pd.DataFrame(history).set_index("Date")
    final_pl = _pl_by_year(trades)
    federal_tax, state_tax = _tax_series(
        final_pl,
        other_income=other_income,
        filing_status=filing_status,
        tax_method=tax_method,
        state_code=state_code,
        use_standard_deduction=use_standard_deduction,
    )
    trades_frame = pd.DataFrame(trades)
    if not trades_frame.empty:
        trades_frame = trades_frame.sort_values(["Date", "Ticker"]).reset_index(drop=True)

    return AnnualMarginOverlayResult(
        asset_series=history_frame["Assets"].rename("Assets"),
        loan_series=history_frame["Loan"].rename("Loan"),
        equity_series=history_frame["Equity"].rename("Equity"),
        tax_payment_series=history_frame["Tax Payment"].rename("Tax Payment"),
        interest_series=history_frame["Interest"].rename("Interest"),
        effective_rate_series=history_frame["Effective Rate %"].rename("Effective Rate %"),
        margin_usage_series=history_frame["Margin Usage %"].rename("Margin Usage %"),
        trades=trades_frame,
        pl_by_year=final_pl,
        federal_tax_by_year=federal_tax,
        state_tax_by_year=state_tax,
        annual_resets=pd.DataFrame(reset_rows),
        paid_tax_years=tuple(sorted(paid_tax_years)),
    )
