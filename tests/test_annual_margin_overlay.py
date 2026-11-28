import pandas as pd
import pytest

from app.core.annual_margin_overlay import run_annual_margin_overlay_backtest


def _business_returns(start="2020-01-02", end="2022-12-30", **columns):
    index = pd.bdate_range(start, end)
    return pd.DataFrame(
        {name: [value] * len(index) for name, value in columns.items()},
        index=index,
    )


def test_unlevered_flat_baseline_stays_at_start_value():
    returns = _business_returns(BASE=0.0)
    result = run_annual_margin_overlay_backtest(
        returns,
        {"BASE": 100.0},
        debt_pct=0.0,
        tax_payment_mode="none",
    )

    assert result.equity_series.iloc[-1] == pytest.approx(100_000.0)
    assert result.loan_series.max() == pytest.approx(0.0)
    assert result.total_interest == pytest.approx(0.0)


def test_overlay_starts_after_first_year_and_resets_to_ten_percent():
    returns = _business_returns(BASE=0.0, OVERLAY=0.0)
    result = run_annual_margin_overlay_backtest(
        returns,
        {"BASE": 100.0},
        overlay_ticker="OVERLAY",
        debt_pct=0.10,
        overlay_start_year=2021,
        margin_rate_config=0.0,
        tax_payment_mode="none",
    )

    first_reset = result.annual_resets.loc[
        result.annual_resets["Target Debt"] > 0
    ].iloc[0]
    assert first_reset["Date"].year == 2021
    assert first_reset["Equity Before Reset"] == pytest.approx(100_000.0)
    assert first_reset["Target Debt"] == pytest.approx(10_000.0)
    assert result.loan_series.loc[:"2020-12-31"].max() == pytest.approx(0.0)
    assert result.loan_series.iloc[-1] == pytest.approx(10_000.0)
    assert result.equity_series.iloc[-1] == pytest.approx(100_000.0)


def test_overlay_profit_is_folded_into_equity_at_next_reset():
    returns = _business_returns(BASE=0.0, OVERLAY=0.001)
    result = run_annual_margin_overlay_backtest(
        returns,
        {"BASE": 100.0},
        overlay_ticker="OVERLAY",
        debt_pct=0.10,
        overlay_start_year=2021,
        margin_rate_config=0.0,
        tax_payment_mode="none",
    )

    resets = result.annual_resets.set_index(pd.to_datetime(result.annual_resets["Date"]).dt.year)
    assert resets.loc[2022, "Equity Before Reset"] > 100_000.0
    assert resets.loc[2022, "Target Debt"] == pytest.approx(
        resets.loc[2022, "Equity Before Reset"] * 0.10
    )


def test_actual_360_margin_interest_reduces_equity():
    returns = _business_returns(BASE=0.0, OVERLAY=0.0)
    result = run_annual_margin_overlay_backtest(
        returns,
        {"BASE": 100.0},
        overlay_ticker="OVERLAY",
        debt_pct=0.10,
        overlay_start_year=2021,
        margin_rate_config=10.0,
        tax_payment_mode="none",
    )

    assert result.total_interest > 0
    assert result.equity_series.iloc[-1] < 100_000.0


def test_annual_refinance_pays_accrued_interest_before_resetting_debt():
    returns = _business_returns(BASE=0.0, OVERLAY=0.0)
    result = run_annual_margin_overlay_backtest(
        returns,
        {"BASE": 100.0},
        overlay_ticker="OVERLAY",
        debt_pct=0.10,
        overlay_start_year=2021,
        margin_rate_config=10.0,
        tax_payment_mode="none",
    )

    second_reset = result.annual_resets.loc[
        result.annual_resets["Target Debt"] > 0
    ].iloc[1]
    reset_date = pd.Timestamp(second_reset["Date"])
    assert second_reset["Debt Before Reset"] > 10_000.0
    assert result.loan_series.loc[reset_date] == pytest.approx(second_reset["Target Debt"])
