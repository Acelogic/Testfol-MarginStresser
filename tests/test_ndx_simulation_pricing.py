from pathlib import Path
import importlib.util

import pandas as pd
import pytest


MODULE_PATH = (
    Path(__file__).parents[1]
    / "data"
    / "ndx_simulation"
    / "src"
    / "simulation_pricing.py"
)
SPEC = importlib.util.spec_from_file_location("ndx_simulation_pricing", MODULE_PATH)
simulation_pricing = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(simulation_pricing)


def test_pricing_weights_use_aliases_and_preserve_missing_company_weight():
    rows = pd.DataFrame(
        {
            "Ticker": ["FB", "META", "OLD"],
            "PriceTicker": ["META", "META", "QQQ"],
        }
    )
    security_weights = pd.Series({"FB": 0.30, "META": 0.20, "OLD": 0.50})

    result = simulation_pricing.collapse_to_pricing_weights(
        security_weights,
        simulation_pricing.price_ticker_map(rows),
        available_tickers=["META", "QQQ"],
    )

    assert result.to_dict() == {"META": 0.5, "QQQ": 0.5}


def _event_weights(effective, reference, weights):
    return pd.DataFrame(
        {
            "Date": pd.Timestamp(effective),
            "ReferenceDate": pd.Timestamp(reference),
            "Ticker": list(weights),
            "Weight": list(weights.values()),
        }
    )


def test_weights_are_repriced_to_reference_date_and_drift_only_to_prior_close():
    weights = _event_weights("2024-12-23", "2024-11-29", {"A": 0.5, "B": 0.5})
    prices = pd.DataFrame(
        {"A": [100.0, 110.0, 120.0], "B": [100.0, 100.0, 100.0]},
        index=pd.to_datetime(["2024-11-29", "2024-12-20", "2024-12-23"]),
    )

    result = simulation_pricing.reprice_weights_to_reference_dates(weights, prices).set_index("Ticker")

    # Effective-date values divided by P_eff / P_ref, then renormalized.
    a_ref, b_ref = 0.5 / 1.2, 0.5
    assert result.loc["A", "Weight"] == pytest.approx(a_ref / (a_ref + b_ref))
    assert result.loc["B", "Weight"] == pytest.approx(b_ref / (a_ref + b_ref))
    # The event takes effect at the 12-20 close: drifting to 12-23 would use a future price.
    assert result["DriftRatio"].to_dict() == pytest.approx({"A": 1.1, "B": 1.0})


def test_reference_repricing_ignores_unadjusted_archival_split():
    weights = _event_weights("2004-06-21", "2004-05-28", {"YHOO": 0.5, "MSFT": 0.5})
    dates = pd.to_datetime(["2004-05-28", "2004-06-18", "2004-06-21"])
    raw = pd.DataFrame({"YHOO": [60.0, 30.0, 30.0], "MSFT": [26.0, 26.0, 26.0]}, index=dates)
    adjusted = pd.DataFrame({"YHOO": [30.0, 30.0, 30.0], "MSFT": [26.0, 26.0, 26.0]}, index=dates)

    result = simulation_pricing.reprice_weights_to_reference_dates(weights, raw, adjusted).set_index("Ticker")

    assert result["Weight"].to_dict() == pytest.approx({"YHOO": 0.5, "MSFT": 0.5})
    assert result["DriftRatio"].to_dict() == pytest.approx({"YHOO": 1.0, "MSFT": 1.0})


def test_reference_valued_events_keep_weights_and_still_drift():
    weights = _event_weights("2026-06-22", "2026-05-29", {"A": 0.6, "B": 0.4})
    prices = pd.DataFrame(
        {"A": [100.0, 150.0, 160.0], "B": [100.0, 100.0, 100.0]},
        index=pd.to_datetime(["2026-05-29", "2026-06-19", "2026-06-22"]),
    )

    result = simulation_pricing.reprice_weights_to_reference_dates(
        weights, prices, is_reference_valued=lambda effective: True
    ).set_index("Ticker")

    assert result["Weight"].to_dict() == pytest.approx({"A": 0.6, "B": 0.4})
    assert result["DriftRatio"].to_dict() == pytest.approx({"A": 1.5, "B": 1.0})
    drifted = simulation_pricing.drift_reference_weights(result["Weight"], result["DriftRatio"])
    assert drifted.to_dict() == pytest.approx({"A": 0.9 / 1.3, "B": 0.4 / 1.3})


def test_weights_drift_with_prices_between_events():
    weights = pd.Series({"GOOGL": 0.25, "GOOG": 0.25, "MSFT": 0.25, "OLD": 0.25})
    ticker_map = pd.Series({"GOOGL": "GOOGL", "GOOG": "GOOG", "MSFT": "MSFT", "OLD": "OLD"})
    start = pd.Series({"GOOGL": 100.0, "GOOG": 100.0, "MSFT": 100.0})
    end = pd.Series({"GOOGL": 200.0, "GOOG": 200.0, "MSFT": 100.0})

    result = simulation_pricing.drift_weights(weights, ticker_map, start, end)

    # Unpriced OLD keeps its weight relative to the others (growth 1.0).
    assert result.to_dict() == pytest.approx(
        {"GOOGL": 0.5 / 1.5, "GOOG": 0.5 / 1.5, "MSFT": 0.25 / 1.5, "OLD": 0.25 / 1.5}
    )
    # A deletion now redistributes in proportion to drifted, not target, weights.
    remaining = result.drop("GOOG")
    remaining = remaining / remaining.sum()
    assert remaining["GOOGL"] / remaining["MSFT"] == pytest.approx(2.0)


def test_special_cash_dividend_is_adjusted_out_of_price_returns():
    prices = pd.DataFrame(
        {"MSFT": [29.0, 30.0, 27.3], "AAPL": [1.0, 1.1, 1.2]},
        index=pd.to_datetime(["2004-11-11", "2004-11-12", "2004-11-15"]),
    )

    result = simulation_pricing.adjust_special_cash_dividends(prices, [("MSFT", "2004-11-15", 3.00)])

    returns = result.pct_change().dropna()
    assert returns.loc["2004-11-15", "MSFT"] == pytest.approx(27.3 / 27.0 - 1)
    assert returns.loc["2004-11-12", "MSFT"] == pytest.approx(30.0 / 29.0 - 1)
    assert result["AAPL"].equals(prices["AAPL"])
    assert result.loc["2004-11-15", "MSFT"] == 27.3


def test_conflicting_raw_and_adjusted_ratios_fall_back_to_the_event_median():
    weights = _event_weights("2012-06-18", "2012-05-31", {"BMC": 0.2, "A": 0.4, "B": 0.4})
    dates = pd.to_datetime(["2012-05-31", "2012-06-15", "2012-06-18"])
    raw = pd.DataFrame({"BMC": [40.0, 40.0, 40.0], "A": [100.0, 110.0, 110.0], "B": [100.0, 110.0, 110.0]}, index=dates)
    adjusted = raw.copy()
    adjusted["BMC"] = [0.4, 40.0, 46.0]  # a broken adjusted series

    result = simulation_pricing.reprice_weights_to_reference_dates(weights, raw, adjusted).set_index("Ticker")

    # Neither source is trusted for BMC: both ratios take the median (1.1).
    assert result.loc["BMC", "DriftRatio"] == pytest.approx(1.1)
    assert result["Weight"].to_dict() == pytest.approx({"BMC": 0.2, "A": 0.4, "B": 0.4})


def test_stale_price_drift_uses_event_median_but_valuation_is_undone_exactly():
    weights = _event_weights("2010-03-22", "2010-02-26", {"STALE": 0.5, "A": 0.5})
    dates = pd.bdate_range("2010-02-26", "2010-03-22")
    stale = pd.Series(float("nan"), index=dates)
    stale.iloc[0] = 50.0  # no print after the reference date
    prices = pd.DataFrame({"STALE": stale, "A": [100.0] * (len(dates) - 1) + [120.0]}, index=dates)
    prices.loc[dates[-2], "A"] = 110.0

    result = simulation_pricing.reprice_weights_to_reference_dates(weights, prices).set_index("Ticker")

    assert result.loc["STALE", "DriftRatio"] == pytest.approx(1.1)
    # Effective-date values used the same stale close, so only A is repriced.
    assert result["Weight"].to_dict() == pytest.approx({"STALE": 0.5 / (0.5 + 0.5 / 1.2), "A": (0.5 / 1.2) / (0.5 + 0.5 / 1.2)})
