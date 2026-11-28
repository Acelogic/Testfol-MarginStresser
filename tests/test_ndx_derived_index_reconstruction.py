"""Regression checks for the NDXMEGA2SIM and NDX30SIM reconstructions."""

from pathlib import Path
import importlib.util
import json
import sys

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).parents[1]
NDX_ROOT = ROOT / "data" / "ndx_simulation"
sys.path.insert(0, str(NDX_ROOT / "src"))
sys.path.insert(0, str(NDX_ROOT / "scripts"))

import methodology_utils  # noqa: E402

try:
    import chart_style  # noqa: E402,F401
except ImportError:
    # Plot styling needs seaborn, which the app environment does not install;
    # these checks never draw charts.
    class _NoCharts:
        def __getattr__(self, _name):
            return lambda *args, **kwargs: None

    sys.modules["chart_style"] = _NoCharts()

SPEC = importlib.util.spec_from_file_location(
    "backtest_ndx_mega2", NDX_ROOT / "scripts" / "backtest_ndx_mega2.py"
)
mega2 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mega2)


def _level(name):
    return pd.read_csv(ROOT / "data" / f"{name}.csv", parse_dates=["Date"]).set_index("Date")["Close"]


def _history(name):
    return pd.read_csv(NDX_ROOT / "data" / "results" / name, parse_dates=["Date"]).set_index("Date")


def _row_weights(row):
    return pd.Series(
        [float(w) for w in row["Weights"].split("|")],
        index=row["Tickers"].split("|"),
    )


def test_ndxmega2_reconstruction_replicates_official_index():
    local = _level("NDXMEGA2SIM")
    official = pd.read_csv(
        ROOT / "data" / "NASDAQNDXMEGA2T.csv", parse_dates=["observation_date"]
    ).set_index("observation_date")["NASDAQNDXMEGA2T"]
    official = pd.to_numeric(official, errors="coerce").dropna()

    common = local.index.intersection(official.index)
    assert len(common) > 350
    tracking = (local.loc[common].pct_change() - official.loc[common].pct_change()).dropna()
    assert tracking.std() * np.sqrt(252) < 0.001
    assert tracking.abs().max() < 0.0005


def test_ndxmega2_membership_matches_published_constituents():
    cache = json.loads((NDX_ROOT / "data" / "cache" / "official_constituents.json").read_text())
    official = {
        pd.Timestamp(key.split("|")[1]): set(tickers)
        for key, tickers in cache.items()
        if key.startswith("NDXMEGA2|") and tickers
    }
    history = _history("ndx_mega2_constituents.csv")

    assert len(official) >= 7
    for date, tickers in official.items():
        assert set(history.loc[date, "Tickers"].split("|")) == tickers, date


def test_ndxmega2_minimum_security_additions_share_one_percent():
    history = _history("ndx_mega2_constituents.csv")
    since_launch = history.loc["2024-12-01":]
    triggered = since_launch[since_launch["BufferRule"]]

    # META (Dec 2025, Mar 2026) and MU (Jun 2026) entered via the Minimum
    # Security Rule; the official index confirms they carry ~1%, not cap weight.
    assert len(triggered) >= 3
    for _, row in triggered.iterrows():
        weights = _row_weights(row).sort_values()
        assert 0.008 < weights.iloc[0] < 0.013
        assert weights.iloc[1] > 0.04
        assert weights.max() <= 0.30 * 1.15  # 30% cap at the reference date, then price drift


def test_ndx30_membership_matches_official_daily_file():
    daily = pd.read_csv(
        NDX_ROOT / "data" / "assets" / "official_membership" / "ndx30_official_membership_daily.csv",
        parse_dates=["Date"],
    ).set_index("Date")
    history = _history("ndx30_constituents.csv")

    matched = [date for date in history.index if date in daily.index]
    assert len(matched) >= 8
    for date in matched:
        assert set(history.loc[date, "Tickers"].split("|")) == set(daily.loc[date, "Tickers"].split("|")), date


def test_ndx30_reconstruction_tracks_qtop_net_of_fees():
    # The cache is written by price_manager from Yahoo closes.
    qtop = pd.read_pickle(NDX_ROOT / "data" / "cache" / "prices_cache.pkl")["QTOP"].dropna()
    local = _level("NDX30SIM")
    common = local.index.intersection(qtop.index)
    assert len(common) > 300

    # Daily ETF closes carry premium/discount noise; month-end returns do not.
    monthly = pd.concat([local.loc[common], qtop.loc[common]], axis=1, keys=["sim", "etf"]).resample("ME").last()
    monthly_gap = monthly.pct_change().dropna()
    assert (monthly_gap["sim"] - monthly_gap["etf"]).std() * np.sqrt(12) < 0.005

    years = (common[-1] - common[0]).days / 365.25
    growth = monthly.iloc[-1] / monthly.iloc[0]
    cagr_gap = growth["sim"] ** (1 / years) - growth["etf"] ** (1 / years)
    assert 0.0 < cagr_gap < 0.006  # QTOP's 0.20% expense ratio plus cash drag


@pytest.mark.parametrize("name", ["ndx_mega2_constituents.csv", "ndx30_constituents.csv"])
def test_constituent_weights_are_complete(name):
    for _, row in _history(name).iterrows():
        assert _row_weights(row).sum() == pytest.approx(1.0, abs=1e-4)


def test_mega2_minimum_security_weighting_scales_capped_standard_group():
    subset = pd.DataFrame(
        {
            "Ticker": ["AAPL", "MSFT", "NVDA", "GOOGL", "GOOG", "TSLA", "NFLX"],
            "Weight": [0.10, 0.09, 0.08, 0.03, 0.02, 0.025, 0.024],
        }
    )

    weights = mega2.weight_constituents(subset, ["AAPL", "MSFT", "NVDA", "GOOGL", "GOOG"])

    assert weights.sum() == pytest.approx(1.0)
    assert weights["TSLA"] == pytest.approx(0.005)
    assert weights["NFLX"] == pytest.approx(0.005)
    assert weights["AAPL"] == pytest.approx(0.30 * 0.99)
    assert weights["MSFT"] / weights["NVDA"] == pytest.approx(0.09 / 0.08)
    assert weights["GOOGL"] / weights["GOOG"] == pytest.approx(0.03 / 0.02)


def test_mega2_without_additions_uses_the_standard_weighting():
    tickers = ["AAPL", "MSFT", "NVDA", "AMZN", "META"]
    subset = pd.DataFrame({"Ticker": tickers, "Weight": [0.10, 0.10, 0.08, 0.06, 0.06]})

    weights = mega2.weight_constituents(subset, tickers)

    assert weights.to_dict() == pytest.approx(
        {"AAPL": 0.25, "MSFT": 0.25, "NVDA": 0.20, "AMZN": 0.15, "META": 0.15}
    )


def test_ndx30_aggregate_rule_redistributes_pro_rata_by_weight():
    large = {"A": 0.20, "B": 0.15, "C": 0.10, "D": 0.08, "E": 0.06, "F": 0.05}
    small = np.linspace(0.024, 0.006, 24)
    small = small / small.sum() * 0.36
    subset = pd.DataFrame(
        {
            "Ticker": list(large) + [f"S{i}" for i in range(24)],
            "Weight": list(large.values()) + list(small),
        }
    )

    weights = methodology_utils.apply_ndx30_company_cap(subset)

    # F, E then D are set to 4.5%; A+B+C = 45% satisfies the 48% limit.
    assert weights[["A", "B", "C"]].to_dict() == pytest.approx({"A": 0.20, "B": 0.15, "C": 0.10})
    assert weights[["D", "E", "F"]].to_list() == pytest.approx([0.045] * 3)
    scale = (1.0 - 0.45 - 3 * 0.045) / 0.36
    assert weights[[f"S{i}" for i in range(24)]].to_list() == pytest.approx(list(small * scale))


def test_ndx30_caps_hold_when_recipients_reach_the_soft_cap():
    rng = np.random.default_rng(7)
    raw = np.sort(rng.pareto(1.2, 30))[::-1] + 0.01
    subset = pd.DataFrame(
        {
            "Ticker": ["GOOGL", "GOOG"] + [f"C{i}" for i in range(28)],
            "Weight": raw / raw.sum(),
        }
    )

    weights = methodology_utils.apply_ndx30_company_cap(subset)
    company = weights.groupby(lambda t: methodology_utils.canonical_company(t)).sum()

    assert company.sum() == pytest.approx(1.0)
    assert company.max() <= 0.225 + 1e-9
    assert company[company > 0.045 + 1e-9].sum() <= 0.48 + 1e-9
    assert weights["GOOGL"] / weights["GOOG"] == pytest.approx(raw[0] / raw[1])
