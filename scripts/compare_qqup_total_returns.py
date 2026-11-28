"""Compare the app's QQUP returns on common trading dates with distributions reinvested."""
import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.services import data_service, price_providers
from app.services.price_providers import ChainedProvider, PolygonProvider, YFinanceProvider

START = price_providers.QQUP_INCEPTION


def issuer_inputs(end):
    nav = pd.read_csv("https://accounts.profunds.com/etfdata/ByFund/QQUP-historical_nav.csv")
    nav = nav.set_index(pd.to_datetime(nav.Date, format="%m/%d/%Y")).NAV.sort_index().loc[START:end]
    cash = pd.Series(0.0, index=nav.index)
    for year in range(pd.Timestamp(START).year, pd.Timestamp(end).year + 1):
        response = requests.get("https://www.proshares.com/api/distributionsummary/",
                                params={"fund": "QQUP", "year": year}, timeout=30)
        response.raise_for_status()
        for row in response.json():
            date = pd.Timestamp(row["ExDate"])
            if date > pd.Timestamp(end):
                continue
            amount = sum(float(row.get(field) or 0) for field in
                         ("CashDividendPerShare", "ShortTermCapGains", "LongTermCapGains",
                          "ReturnOfCapital", "SpecialPerShare", "OtherPerShare"))
            if amount and date not in nav.index:
                raise ValueError(f"Missing issuer NAV on {date.date()}")
            if amount:
                cash.at[date] += amount
    return nav, cash


def nasdaq_closes(end):
    response = requests.get(
        "https://api.nasdaq.com/api/quote/QQUP/historical",
        params={"assetclass": "etf", "fromdate": START, "todate": end, "limit": 9999},
        headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                 "AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36",
                 "Accept": "application/json, text/plain, */*", "Referer": "https://www.nasdaq.com/"},
        timeout=30,
    )
    response.raise_for_status()
    result = response.json()["data"]
    rows = pd.DataFrame(result["tradesTable"]["rows"])
    if len(rows) != int(result["totalRecords"]):
        raise ValueError("Incomplete Nasdaq close history")
    return rows.set_index(pd.to_datetime(rows.date, format="%m/%d/%Y")).close.astype(float).sort_index()


def through_app(provider, end):
    # Use the app's local index and funding inputs. Once QQUP has a market
    # quote, re-anchoring the series cancels the synthetic level.
    def frozen_fred(series_id, filename, **kwargs):
        return pd.read_csv(ROOT / "data" / filename, index_col=0, parse_dates=True).iloc[:, 0].dropna()

    fetch = provider.fetch_prices
    quoted = []

    def record_quotes(*args, **kwargs):
        data = fetch(*args, **kwargs)
        if "QQUP" in data.columns:
            quoted.append(data.QQUP.dropna().loc[START:end])
        return data

    with patch.object(price_providers, "cache_get", return_value=None), patch.object(price_providers, "cache_set"), \
         patch.object(provider, "fetch_prices", record_quotes), \
         patch.object(data_service, "get_price_provider", return_value=ChainedProvider([provider])), \
         patch.object(data_service, "cache_get", return_value=None), patch.object(data_service, "cache_set"), \
         patch.object(data_service, "_get_fred_series", frozen_fred), \
         patch.object(data_service, "get_fed_funds_rate", return_value=frozen_fred("DFF", "DFF.csv")):
        result = data_service.fetch_component_data(["QQUPSIM"], START, end, sync_end=False).QQUPSIM.dropna()
    if len(quoted) != 1 or quoted[0].empty:
        raise RuntimeError(f"No verified adjusted QQUP closes from {provider.name}")
    closes = quoted[0]
    np.testing.assert_allclose(result.reindex(closes.index) / result.loc[closes.index[0]],
                               closes / closes.iloc[0], rtol=1e-11)
    # Only a directly observed market close qualifies for this comparison.
    return result.reindex(closes.index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--end", default=pd.Timestamp.now("America/New_York").date().isoformat())
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--replay", action="store_true",
                        help="Exercise the Polygon code with public Nasdaq closes and ProShares distributions")
    args = parser.parse_args()
    os.chdir(ROOT)
    polygon = PolygonProvider(api_key="replay" if args.replay else None)
    if not polygon.is_available():
        parser.error("Live Polygon data requires POLYGON_API_KEY in the environment or project .env")
    mode = "replay" if args.replay else "live"
    nav, cash = issuer_inputs(args.end)
    # Include each ex-date distribution even if another source lacks that day's close.
    nav_level = nav.iloc[0] * ((nav + cash) / nav.shift()).fillna(1.0).cumprod()
    yahoo = YFinanceProvider()
    yf_raw = yahoo.fetch_prices(["QQUP"], START, args.end, adjusted=False)["QQUP"].dropna()
    yfinance_level = through_app(yahoo, args.end)
    if args.replay:
        replay_close = nasdaq_closes(args.end)
        stamps = replay_close.index.tz_localize("America/New_York").as_unit("ms").asi8
        bars = [SimpleNamespace(timestamp=int(t), close=v) for t, v in zip(stamps, replay_close)]
        actions = [{"ex_dividend_date": d.date().isoformat(), "currency": "USD",
                    "split_adjusted_cash_amount": float(a)} for d, a in cash.items()
                   if a and replay_close.index.min() < d <= replay_close.index.max()]
        transport = Mock()
        transport.json.return_value = {"status": "OK", "results": actions}
        client = Mock()
        client.get_aggs.return_value = bars
        with patch("polygon.RESTClient", return_value=client), \
             patch.object(requests, "get", return_value=transport) as fetch_dividends:
            result = through_app(polygon, args.end)
            fetch_dividends.assert_called_once()
            client.get_aggs.assert_called_once()
        first_close = replay_close.index.min()
        raw_closes = replay_close
        expected = ((raw_closes + cash.reindex(raw_closes.index)) / raw_closes.shift()).fillna(1.0).cumprod()
        observed = result.reindex(raw_closes.index) / result.loc[first_close]
        np.testing.assert_allclose(observed, expected, rtol=1e-11)
    else:
        raw = polygon.fetch_prices(["QQUP"], START, args.end, adjusted=False)
        if raw.empty:
            raise RuntimeError("Polygon did not return live QQUP closes. Check the key and plan.")
        raw_closes = raw.QQUP.dropna()
        first_close = raw_closes.index.min()
        result = through_app(polygon, args.end)

    name = "Polygon replay" if args.replay else "Polygon live"
    inputs = pd.concat([raw_closes.rename("Market close"), yf_raw.rename("Yahoo close"),
                        nav.rename("ProShares NAV"), cash.rename("ProShares cash per share")], axis=1)
    sources = pd.concat([result.rename(name), yfinance_level.rename("yfinance"),
                         nav_level.rename("ProShares NAV")], axis=1)
    first = max(first_close, yf_raw.index.min())
    last = min(raw_closes.index.max(), yf_raw.index.max(), nav.index.max())
    common = sources.loc[first:last].dropna()
    sessions = data_service._xnys_sessions(first, last)
    if not common.index.equals(sessions):
        raise RuntimeError(f"Missing common sessions: {sessions.difference(common.index).tolist()}")
    normalized = 100 * common / common.iloc[0]
    daily = normalized.pct_change().dropna()
    daily_gap_bps = daily.sub(daily[name], axis=0).abs() * 10000
    summary = {"mode": mode, "first_common_close": str(first.date()), "last_common_close": str(last.date()),
               "common_closes": len(common), "distributions": int(cash.loc[first:last].gt(0).sum()),
               "cash_per_share": float(cash.loc[first:last].sum()),
               "price_only_return_pct": float(100*(raw_closes.loc[last]/raw_closes.loc[first]-1)),
               "total_return_pct": (normalized.iloc[-1]-100).to_dict(),
               "mean_absolute_daily_gap_bps_vs_polygon": daily_gap_bps.mean().to_dict(),
               "largest_absolute_daily_gap_bps_vs_polygon": daily_gap_bps.max().to_dict(),
               "annualized_daily_tracking_error_pct_vs_nav": (daily.sub(daily["ProShares NAV"],axis=0).std()*np.sqrt(252)*100).to_dict()}
    out = args.output_dir / mode
    out.mkdir(parents=True, exist_ok=True)
    inputs.to_csv(out/"inputs.csv", index_label="Date")
    normalized.to_csv(out/"total_return_levels.csv", index_label="Date")
    (out/"comparison.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    main()
