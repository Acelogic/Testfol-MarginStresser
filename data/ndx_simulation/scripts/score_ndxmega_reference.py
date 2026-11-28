"""Score the NDXMEGA reconstruction against Nasdaq's published back-test.

Nasdaq's figures are a reference only; the reconstruction never reads them.
Usage: python score_ndxmega_reference.py [NDXMEGASIM.csv] [ndx_mega_constituents.csv]
"""

from __future__ import annotations

import json
import os
import sys

import pandas as pd

sys.path.append(os.path.join(os.path.dirname(__file__), "../src"))
import config  # noqa: E402

REPO_DATA = os.path.join(config.BASE_DIR, "..")
REFERENCE_FILE = os.path.join(config.ASSETS_DIR, "nasdaq_ndxmega_backtest_reference.json")
# Successor and share-class symbols map to the issuer names Nasdaq charts.
ISSUER_ALIASES = {"CMCSK": "CMCSA", "GOOGL": "GOOG", "FB": "META", "BB": "RIMM"}


def load_reference():
    with open(REFERENCE_FILE, encoding="utf-8") as handle:
        return json.load(handle)


def _total_return_pct(levels, start, end):
    window = levels.loc[start:end]
    return float(window.iloc[-1] / window.iloc[0] - 1.0) * 100.0


def _cagr_pct(total_return_pct, start, end):
    years = (pd.Timestamp(end) - pd.Timestamp(start)).days / 365.25
    return ((1.0 + total_return_pct / 100.0) ** (1.0 / years) - 1.0) * 100.0


def score(levels: pd.Series, constituents: pd.DataFrame, reference=None) -> dict:
    """Return the reconstruction's scorecard against the published back-test."""
    reference = reference or load_reference()
    levels = levels.sort_index()
    result = {"total_return": [], "max_drawdown": {}, "december_issuers": {}}

    for row in reference["total_return_pct"]:
        ours = _total_return_pct(levels, row["start"], row["end"])
        result["total_return"].append(
            {
                "start": row["start"],
                "end": row["end"],
                "ours_pct": ours,
                "nasdaq_pct": row["NDXMEGAT"],
                "cagr_gap_pp": _cagr_pct(ours, row["start"], row["end"])
                - _cagr_pct(row["NDXMEGAT"], row["start"], row["end"]),
            }
        )

    window = levels.loc[reference["max_drawdown_pct"]["window_start"]:]
    drawdown = window / window.cummax() - 1.0
    for year, nasdaq in reference["max_drawdown_pct"]["NDXMEGAT"].items():
        ours = float(drawdown.loc[year].min()) * 100.0
        result["max_drawdown"][year] = {"ours_pct": ours, "nasdaq_pct": nasdaq}

    constituents = constituents.copy()
    constituents["Date"] = pd.to_datetime(constituents["Date"])
    for year, issuers in reference["december_issuers"].items():
        if not year.isdigit():
            continue
        rows = constituents[
            (constituents["Date"].dt.year == int(year)) & (constituents["Date"].dt.month == 12)
        ]
        if rows.empty:
            continue
        ours = {ISSUER_ALIASES.get(t, t) for t in str(rows.iloc[0]["Tickers"]).split("|")}
        theirs = set(issuers)
        result["december_issuers"][year] = {
            "match": ours == theirs,
            "ours_only": sorted(ours - theirs),
            "nasdaq_only": sorted(theirs - ours),
        }
    return result


def format_scorecard(card: dict) -> str:
    lines = []
    for row in card["total_return"]:
        lines.append(
            f"Total return {row['start']}→{row['end']}: ours {row['ours_pct']:.1f}% "
            f"vs Nasdaq {row['nasdaq_pct']:.1f}% (CAGR gap {row['cagr_gap_pp']:+.2f}pp/yr)"
        )
    drawdowns = ", ".join(
        f"{year} {v['ours_pct']:.1f}/{v['nasdaq_pct']:.1f}" for year, v in card["max_drawdown"].items()
    )
    lines.append(f"Max drawdown ours/Nasdaq: {drawdowns}")
    matches = card["december_issuers"]
    lines.append(
        f"December issuers matching Nasdaq: {sum(v['match'] for v in matches.values())}/{len(matches)}"
    )
    for year, v in matches.items():
        if not v["match"]:
            lines.append(f"  {year}: ours-only {v['ours_only']} Nasdaq-only {v['nasdaq_only']}")
    return "\n".join(lines)


def main():
    levels_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO_DATA, "NDXMEGASIM.csv")
    constituents_path = (
        sys.argv[2] if len(sys.argv) > 2 else os.path.join(config.RESULTS_DIR, "ndx_mega_constituents.csv")
    )
    levels = pd.read_csv(levels_path, parse_dates=["Date"]).set_index("Date")["Close"]
    constituents = pd.read_csv(constituents_path)
    print(format_scorecard(score(levels, constituents)))


if __name__ == "__main__":
    main()
