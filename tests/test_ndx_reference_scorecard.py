from pathlib import Path
import importlib.util
import sys

import pandas as pd


ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "data" / "ndx_simulation" / "src"))


def _load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


scorecard = _load("score_ndxmega_reference", "data/ndx_simulation/scripts/score_ndxmega_reference.py")
reconstruct_weights = _load("reconstruct_weights", "data/ndx_simulation/scripts/reconstruct_weights.py")


def test_events_past_the_price_history_are_not_reconstructed():
    pairs = [
        (pd.Timestamp("2026-06-22"), pd.Timestamp("2026-05-29")),
        (pd.Timestamp("2026-09-21"), pd.Timestamp("2026-08-31")),
    ]

    kept = reconstruct_weights.priceable_rebalance_pairs(pairs, "2026-08-06")

    assert kept == pairs[:1]


def test_reconstruction_stays_close_to_nasdaqs_published_backtest():
    """Nasdaq's back-test is a reference for scoring, never an input."""
    levels = pd.read_csv(ROOT / "data" / "NDXMEGASIM.csv", parse_dates=["Date"]).set_index("Date")["Close"]
    constituents = pd.read_csv(ROOT / "data/ndx_simulation/data/results/ndx_mega_constituents.csv")

    card = scorecard.score(levels, constituents)

    full_period = card["total_return"][0]
    assert (full_period["start"], full_period["end"]) == ("2007-12-21", "2024-08-30")
    assert abs(full_period["cagr_gap_pp"]) < 0.45
    for year, drawdown in card["max_drawdown"].items():
        assert abs(drawdown["ours_pct"] - drawdown["nasdaq_pct"]) < 1.5, year
    matches = sum(v["match"] for v in card["december_issuers"].values())
    assert matches >= 12
