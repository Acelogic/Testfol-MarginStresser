#!/usr/bin/env python3
"""Benchmark NDXMEGASPLIT against an annual 10% TQQQ/NDXSIM margin overlay."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.annual_margin_overlay import run_annual_margin_overlay_backtest
from app.core.shadow_backtest import run_shadow_backtest
from app.services import data_service


DEFAULT_PRESET = "NDXMEGASPLIT (w/ ERs)"
TQQQ = "TQQQ"
NDX_3X = "NDXSIM?L=3"


def _load_preset(name: str) -> tuple[dict[str, float], dict[str, float], dict]:
    raw = (ROOT / "data" / "presets.json").read_text(encoding="utf-8")
    presets = json.loads(raw.replace("NaN", "null"))
    preset = next(item for item in presets if item["name"] == name)
    allocation = {row["Ticker"]: float(row["Weight %"]) for row in preset["allocation"]}
    maintenance = {row["Ticker"]: float(row["Maint %"]) for row in preset["allocation"]}
    return allocation, maintenance, preset["rebalance"]


def _processed_ticker_returns(
    ticker: str,
    prices: pd.DataFrame,
    start_date: str,
    end_date: str,
) -> pd.Series:
    result = run_shadow_backtest(
        allocation={ticker: 100.0},
        start_val=1.0,
        start_date=start_date,
        end_date=end_date,
        prices_df=prices,
        rebalance_freq="None",
        invest_dividends=True,
    )
    series = result[5]
    if series.empty:
        raise RuntimeError(f"No processed return series for {ticker}")
    returns = series.pct_change(fill_method=None).dropna()
    returns.name = ticker
    return returns.loc[pd.Timestamp(start_date):pd.Timestamp(end_date)]


def _metrics(name: str, result, start_value: float) -> dict[str, float | str]:
    equity = result.equity_series.dropna()
    daily = equity.pct_change(fill_method=None).dropna()
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    cagr = (equity.iloc[-1] / start_value) ** (1 / years) - 1 if years > 0 else 0.0
    drawdown = equity / equity.cummax() - 1.0
    annual = equity.resample("YE").last().pct_change(fill_method=None).dropna()
    volatility = daily.std(ddof=1) * np.sqrt(252) if len(daily) > 1 else 0.0
    sharpe = daily.mean() / daily.std(ddof=1) * np.sqrt(252) if daily.std(ddof=1) > 0 else 0.0
    total_tax_liability = float(
        result.federal_tax_by_year.add(result.state_tax_by_year, fill_value=0.0).clip(lower=0.0).sum()
    )
    unpaid_tax = float(
        result.federal_tax_by_year.add(result.state_tax_by_year, fill_value=0.0)
        .drop(index=list(result.paid_tax_years), errors="ignore")
        .clip(lower=0.0)
        .sum()
    )
    positive_equity = equity[equity > 0]
    debt_to_equity = result.loan_series.reindex(positive_equity.index) / positive_equity
    return {
        "Scenario": name,
        "Start": equity.index[0].date().isoformat(),
        "End": equity.index[-1].date().isoformat(),
        "Ending Equity": float(equity.iloc[-1]),
        "Ending Equity Net Unpaid Tax": float(equity.iloc[-1] - unpaid_tax),
        "Total Return": float(equity.iloc[-1] / start_value - 1.0),
        "CAGR": float(cagr),
        "Max Drawdown": float(drawdown.min()),
        "Volatility": float(volatility),
        "Sharpe (0% RF)": float(sharpe),
        "Worst Calendar Year": float(annual.min()) if not annual.empty else 0.0,
        "Taxes Paid": float(result.total_tax_paid),
        "Total Tax Liability": total_tax_liability,
        "Unpaid Accrued Tax": unpaid_tax,
        "Margin Interest": float(result.total_interest),
        "Ending Loan": float(result.loan_series.iloc[-1]),
        "Max Debt / Equity": float(debt_to_equity.max()) if not debt_to_equity.empty else 0.0,
        "Max Margin Capacity Used": float(result.margin_usage_series.max()),
    }


def _pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def _money(value: float) -> str:
    return f"${value:,.0f}"


def _write_report(
    path: Path,
    summary: pd.DataFrame,
    allocation: dict[str, float],
    rebalance: dict,
    start_value: float,
    margin_rate_config: dict,
) -> None:
    primary_names = ["Baseline - after tax cash", "TQQQ overlay - after tax cash"]
    primary = summary.set_index("Scenario").loc[primary_names]
    base = primary.iloc[0]
    overlay = primary.iloc[1]
    lines = [
        "# NDXMEGASPLIT annual 10% margin-overlay benchmark",
        "",
        "## Headline comparison",
        "",
        "| Metric | Baseline | 10% TQQQ overlay | Difference |",
        "|---|---:|---:|---:|",
        f"| Ending equity | {_money(base['Ending Equity'])} | {_money(overlay['Ending Equity'])} | {_money(overlay['Ending Equity'] - base['Ending Equity'])} |",
        f"| CAGR | {_pct(base['CAGR'])} | {_pct(overlay['CAGR'])} | {(overlay['CAGR'] - base['CAGR']) * 100:+.2f} pp |",
        f"| Max drawdown | {_pct(base['Max Drawdown'])} | {_pct(overlay['Max Drawdown'])} | {(overlay['Max Drawdown'] - base['Max Drawdown']) * 100:+.2f} pp |",
        f"| Taxes paid | {_money(base['Taxes Paid'])} | {_money(overlay['Taxes Paid'])} | {_money(overlay['Taxes Paid'] - base['Taxes Paid'])} |",
        f"| Margin interest | {_money(base['Margin Interest'])} | {_money(overlay['Margin Interest'])} | {_money(overlay['Margin Interest'] - base['Margin Interest'])} |",
        f"| Max debt/equity | {_pct(base['Max Debt / Equity'])} | {_pct(overlay['Max Debt / Equity'])} | {(overlay['Max Debt / Equity'] - base['Max Debt / Equity']) * 100:+.2f} pp |",
        "",
        "## All scenarios",
        "",
        summary.to_markdown(index=False, floatfmt=".6f"),
        "",
        "## Method",
        "",
        f"- Starting value: {_money(start_value)}.",
        f"- Base allocation: {', '.join(f'{ticker} {weight:g}%' for ticker, weight in allocation.items())}.",
        f"- Base rebalance rule: {rebalance}.",
        "- The first year is unlevered. Beginning with the first January reset after that year, the old overlay is sold/rebalanced, old debt plus accrued interest is refinanced, and the new loan is set to 10% of net equity.",
        "- TQQQ is the primary overlay; NDXSIM?L=3 is included as a synthetic sensitivity test.",
        "- Margin uses the calculator's USD Actual/360 ledger with daily DFF plus the default IBKR-style tier spreads.",
        "- Taxes use FIFO lots, historical federal brackets, Single filing status, $100,000 other annual income, the standard deduction, and no state income tax.",
        "- Cash-tax scenarios sell every active sleeve proportionally on the first trading day on or after April 15. Those tax-payment sales create new realized gains/losses for the following tax cycle.",
        "- Margin-tax scenarios borrow the April payment and fold the extra tax debt back into the following January's 10% reset.",
        "- Synthetic/adjusted total-return series include distributions in returns; the current calculator does not separately tax dividend distributions before sale.",
        "- The final-year accrued liability is reported separately because it is not due until the following April.",
        "",
        f"Margin configuration: `{margin_rate_config}`",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2010-01-01")
    parser.add_argument("--end", default=pd.Timestamp.today().date().isoformat())
    parser.add_argument("--start-value", type=float, default=100_000.0)
    parser.add_argument("--preset", default=DEFAULT_PRESET)
    parser.add_argument("--output-prefix", default="exports/ndxmegasplit_annual_10pct_margin_overlay")
    args = parser.parse_args()

    allocation, maintenance, rebalance = _load_preset(args.preset)
    maintenance[TQQQ] = 75.0
    maintenance[NDX_3X] = 75.0
    tickers = list(allocation) + [TQQQ, NDX_3X]
    prices = data_service.fetch_component_data(
        tickers,
        (pd.Timestamp(args.start) - pd.Timedelta(days=20)).date().isoformat(),
        args.end,
        sync_end=True,
    )
    if prices.empty:
        raise RuntimeError("Component price fetch returned no data")

    processed = {
        ticker: _processed_ticker_returns(ticker, prices, args.start, args.end)
        for ticker in tickers
    }
    returns = pd.concat(processed.values(), axis=1).sort_index()
    common_base = returns[list(allocation)].dropna().index
    returns = returns.loc[common_base.min():common_base.max()]

    fed = data_service.get_fed_funds_rate()
    margin_rate_config = {
        "type": "Tiered",
        "base_series": fed,
        "tiers": [(0, 1.5), (100_000, 1.0), (1_000_000, 0.75), (50_000_000, 0.5)],
    }
    common = dict(
        returns=returns,
        base_allocation=allocation,
        start_value=args.start_value,
        margin_rate_config=margin_rate_config,
        maintenance_requirements=maintenance,
        other_income=100_000.0,
        filing_status="Single",
        tax_method="historical_smart",
        state_code="",
        use_standard_deduction=True,
    )

    scenarios = {
        "Baseline - gross": run_annual_margin_overlay_backtest(
            **common, debt_pct=0.0, tax_payment_mode="none"
        ),
        "Baseline - after tax cash": run_annual_margin_overlay_backtest(
            **common, debt_pct=0.0, tax_payment_mode="cash"
        ),
        "TQQQ overlay - gross": run_annual_margin_overlay_backtest(
            **common,
            overlay_ticker=TQQQ,
            debt_pct=0.10,
            overlay_start_year=pd.Timestamp(args.start).year + 1,
            tax_payment_mode="none",
        ),
        "TQQQ overlay - after tax cash": run_annual_margin_overlay_backtest(
            **common,
            overlay_ticker=TQQQ,
            debt_pct=0.10,
            overlay_start_year=pd.Timestamp(args.start).year + 1,
            tax_payment_mode="cash",
        ),
        "TQQQ overlay - after tax margin": run_annual_margin_overlay_backtest(
            **common,
            overlay_ticker=TQQQ,
            debt_pct=0.10,
            overlay_start_year=pd.Timestamp(args.start).year + 1,
            tax_payment_mode="margin",
        ),
        "NDXSIM 3x overlay - after tax cash": run_annual_margin_overlay_backtest(
            **common,
            overlay_ticker=NDX_3X,
            debt_pct=0.10,
            overlay_start_year=pd.Timestamp(args.start).year + 1,
            tax_payment_mode="cash",
        ),
    }

    summary = pd.DataFrame(
        [_metrics(name, result, args.start_value) for name, result in scenarios.items()]
    )
    output_prefix = ROOT / args.output_prefix
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    summary_path = output_prefix.with_name(output_prefix.name + "_summary.csv")
    annual_path = output_prefix.with_name(output_prefix.name + "_annual.csv")
    daily_path = output_prefix.with_name(output_prefix.name + "_daily.csv")
    report_path = output_prefix.with_name(output_prefix.name + "_report.md")

    summary.to_csv(summary_path, index=False)
    annual = pd.concat(
        {name: result.equity_series.resample("YE").last() for name, result in scenarios.items()},
        axis=1,
    )
    annual.to_csv(annual_path, index_label="Date")
    daily = pd.concat(
        {
            name: pd.DataFrame(
                {
                    "Equity": result.equity_series,
                    "Assets": result.asset_series,
                    "Loan": result.loan_series,
                    "Tax Payment": result.tax_payment_series,
                    "Interest": result.interest_series,
                    "Margin Usage %": result.margin_usage_series,
                }
            )
            for name, result in scenarios.items()
        },
        axis=1,
    )
    daily.to_csv(daily_path, index_label="Date")
    _write_report(
        report_path,
        summary,
        allocation,
        rebalance,
        args.start_value,
        {key: value for key, value in margin_rate_config.items() if key != "base_series"},
    )

    print(summary.to_string(index=False))
    print(f"REPORT={report_path}")
    print(f"SUMMARY={summary_path}")
    print(f"ANNUAL={annual_path}")
    print(f"DAILY={daily_path}")


if __name__ == "__main__":
    main()
