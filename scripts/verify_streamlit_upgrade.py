#!/usr/bin/env python3
"""Exercise the complete Streamlit app and write a repeatable JSON smoke artifact.

Failure modes considered before implementing this harness:
* App imports, widget creation, or a rerun fail under the installed Streamlit.
* Date/segmented-control edits disappear or fail to reach the real backtest.
* Run succeeds visually but returns empty, non-finite, or non-local results.
* A results view throws, emits st.error, or destroys the computed result.
* Cache reuse hides a failure, or verification modifies the user's data caches.
* An unintended API/auth/provider request makes the check depend on live data.
* A failed check exits successfully or leaves no inspectable evidence.
* The Indicators tab confuses a chart estimate with an uploaded observation,
  sorts dates incorrectly, or retains the previous reading after an invalid upload.
* Marquee refresh can select the wrong fund group, scale ratios incorrectly, drop
  later pages, accept conflicting dates, or present old data as a successful refresh.
* Loss of dataset entitlement can leave a protected reading on screen.
* The free OFR indicator could pair different quarters, treat suppressed values
  as zero, reverse a shock's sign, or display a stale response as a new release.
* Weekly CFTC positioning could mix contract markets, reverse long and short,
  confuse a change in open interest with selling, or label a gap as a weekly change.
* Market context could use a different index, include an unfinished daily bar,
  use the other panel's baseline, or extend a fund observation up to the latest close.
* Correlation could use rising price levels, skip missing periods, use a future close
  after a holiday, or display a coefficient for constant inputs or a partial window.

Qualification: this is an app-level AppTest check, not browser pixel/layout or
live-service verification. The entry point, widgets, orchestration, local engine,
and result renderers are real. The portfolio uses the existing NDXMEGASIM CSV.
Ancillary asset-explorer/scanner/rolling-benchmark inputs use that same explicitly
synthetic fixture. FRED reads are local-only, credentials are disabled, and disk caches are
temporary. No Testfol request is permitted. Run from any working directory:

    .venv/bin/python scripts/verify_streamlit_upgrade.py --output path/report.json
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import socket
import sys
import tempfile
import traceback
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "artifacts/streamlit-upgrade/app-smoke.json",
    )
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    report = {
        "schema_version": 1,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "entry_point": "testfol_charting.py",
        "harness_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "qualification": "Full-entry AppTest with real local engine; no browser pixels or live API proof",
        "fixtures": [
            "Local NDXMEGASIM CSV for portfolio and ancillary market panels/rolling benchmark",
            "Local-only FRED CSV reads; synthetic one-member scanner universe",
            "No authentication; backend health unavailable; isolated temporary disk cache",
            "Synthetic Marquee OAuth and paginated responses with a simulated hourly clock",
            "Synthetic OFR quarterly stress data with one initially suppressed observation",
            "Synthetic CFTC futures-only positions with a missing week and a subsequent release",
            "Synthetic S&P 500 index closes over both panels' differing date ranges",
        ],
        "assertions": [],
        "views": [],
        "network": {"blocked_requests": [], "testfol_calls": 0},
        "passed": False,
    }

    def check(name, condition, detail=None):
        record = {"name": name, "passed": bool(condition)}
        if detail is not None:
            record["detail"] = detail
        report["assertions"].append(record)
        if not condition:
            raise AssertionError(f"{name}: {detail}")

    try:
        import numpy as np
        import pandas as pd
        import requests
        import streamlit as st
        from streamlit.testing.v1 import AppTest
        from app.common import cache
        from app.services import data_service, prime_leverage, testfol_api, testfol_auth
        from app.services import cftc_positioning as cftc, ofr_equity_sensitivity as ofr
        from app.ui import asset_explorer, market_indicators, ndx_scanner
        from streamlit.testing.v1 import local_script_runner
        from app.ui.charts import rolling

        report["streamlit"] = st.__version__
        source = ROOT / "data/NDXMEGASIM.csv"
        source_bytes = source.read_bytes()
        local = pd.read_csv(source, parse_dates=["Date"]).set_index("Date")["Close"].sort_index()
        fixture = local.loc["2018-01-01":"2021-12-31"]
        report["input"] = {
            "path": str(source.relative_to(ROOT)),
            "sha256": hashlib.sha256(source_bytes).hexdigest(),
            "fixture_start": fixture.index[0].isoformat(),
            "fixture_end": fixture.index[-1].isoformat(),
            "fixture_rows": len(fixture),
            "allocation": {"NDXMEGASIM": 100.0},
            "start_date": "2020-01-02",
            "end_date": "2020-12-31",
            "starting_value": 10000.0,
            "cashflow": 0.0,
        }
        check("local_fixture_available", len(fixture) > 500 and fixture.notna().all())

        def blocked_request(_session, method, url, *a, **kw):
            from urllib.parse import urlsplit
            parsed = urlsplit(str(url))
            target = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
            report["network"]["blocked_requests"].append(target)
            raise requests.ConnectionError("Network disabled by Streamlit smoke harness")

        def blocked_socket(*a, **kw):
            raise OSError("Network disabled by Streamlit smoke harness")

        ofr_calls = []
        ofr_up = [["2025-06-30", 8.0], ["2025-03-31", 7.5]]
        ofr_down = [["2025-03-31", -4.5], ["2025-06-30", None]]
        ofr_status = 200
        cftc_calls = []
        cftc_status = 200
        cftc_rows = [("2025-05-20", 125, 105, 300), ("2025-05-06", 110, 100, 200)]

        def fixture_request(session, method, url, *args, **kwargs):
            if url == cftc.API_URL:
                assert method.lower() == "get" and kwargs["params"]["cftc_contract_market_code"] == "20974+"
                cftc_calls.append(cftc_status)
                response = requests.Response()
                response.status_code = cftc_status
                response.url = url
                response._content = json.dumps([{
                    "cftc_contract_market_code": "20974+", "futonly_or_combined": "FutOnly",
                    "report_date_as_yyyy_mm_dd": day + "T00:00:00.000",
                    "lev_money_positions_long": str(longs), "lev_money_positions_short": str(shorts),
                    "open_interest_all": str(oi),
                } for day, longs, shorts, oi in cftc_rows]).encode()
                return response
            if url != ofr.API_URL:
                return blocked_request(session, method, url, *args, **kwargs)
            assert method.lower() == "get"
            assert kwargs["params"] == {"mnemonics": "FPF-ALLQHF_EQUP20P_P50,FPF-ALLQHF_EQDOWN20P_P50"}
            ofr_calls.append(ofr_status)
            response = requests.Response()
            response.status_code = ofr_status
            response.url = url
            response._content = json.dumps({
                ofr.UP_SERIES: {"timeseries": {"aggregation": ofr_up}},
                ofr.DOWN_SERIES: {"timeseries": {"aggregation": ofr_down}},
            }).encode()
            return response

        def forbidden_testfol(*a, **kw):
            report["network"]["testfol_calls"] += 1
            report["network"].setdefault("testfol_callers", []).append([
                f"{Path(frame.filename).name}:{frame.lineno}:{frame.name}"
                for frame in traceback.extract_stack(limit=10)
            ])
            raise AssertionError("Unexpected Testfol request during local-only smoke")

        def local_fred(series_id, filename, **kw):
            path = ROOT / "data" / filename
            if not path.is_file():
                return None
            table = pd.read_csv(path)
            values = pd.to_numeric(table.iloc[:, 1], errors="coerce")
            return pd.Series(values.to_numpy(), index=pd.to_datetime(table.iloc[:, 0])).dropna()

        def scanner_download(tickers, *a, **kw):
            tickers = [tickers] if isinstance(tickers, str) else list(tickers)
            frame = pd.DataFrame({ticker: fixture for ticker in tickers})
            return pd.concat({"Close": frame}, axis=1)

        def check_render(app, phase):
            exceptions = [str(item.message) for item in app.exception]
            errors = [str(item.value) for item in app.error]
            check(f"{phase}_no_exceptions", not exceptions, exceptions)
            check(f"{phase}_no_errors", not errors, errors)

        with tempfile.TemporaryDirectory(prefix="testfol-streamlit-smoke-") as temp, ExitStack() as stack:
            original_cwd = Path.cwd()
            os.chdir(ROOT)
            stack.callback(os.chdir, original_cwd)
            stack.enter_context(patch.object(cache, "CACHE_DIR", temp))
            stack.enter_context(patch.object(testfol_auth, "get_token", return_value=None))
            stack.enter_context(patch.object(testfol_api, "fetch_backtest", side_effect=forbidden_testfol))
            stack.enter_context(patch.object(data_service, "_get_fred_series", side_effect=local_fred))
            stack.enter_context(patch.object(requests.sessions.Session, "request", fixture_request))
            stack.enter_context(patch.object(socket.socket, "connect", blocked_socket))
            stack.enter_context(patch.object(socket.socket, "connect_ex", blocked_socket))
            stack.enter_context(patch.object(ndx_scanner.yf, "download", side_effect=scanner_download))
            index_closes = pd.DataFrame({"^GSPC": [90, 100, 110, 115, 120, 132, 999]},
                                        index=pd.to_datetime(["2025-03-28", "2025-03-31", "2025-05-06", "2025-05-20",
                                                              "2025-05-27", "2025-07-01", "2099-01-01"]))
            index_provider = stack.enter_context(patch.object(market_indicators, "YFinanceProvider", autospec=True))
            index_fetch = index_provider.return_value.fetch_prices
            index_fetch.return_value = index_closes
            stack.enter_context(patch.object(rolling, "_fetch_spysim_series", return_value=fixture.copy()))
            stack.enter_context(patch.object(ndx_scanner, "get_current_ndx_components", return_value=(
                pd.DataFrame({"Ticker": ["NDXMEGASIM"], "Name": ["Local smoke fixture"], "Weight": [100.0]}),
                pd.Timestamp("2020-12-31"), "Smoke fixture", "One local series", None,
            )))
            # yfinance can use curl directly, bypassing Python sockets.
            import curl_cffi.requests
            stack.enter_context(patch.object(curl_cffi.requests.Session, "request", blocked_request))
            stack.enter_context(patch.dict(os.environ, {
                **dict.fromkeys(prime_leverage.SETTINGS, ""),
                "TESTFOL_EMAIL": "", "TESTFOL_PASSWORD": "", "TESTFOL_API_KEY": "",
                "POLYGON_API_KEY": "", "TESTFOL_ORCHESTRATOR_WORKERS": "1",
            }))
            st.cache_data.clear()
            st.cache_resource.clear()
            app = AppTest.from_file(str(ROOT / "testfol_charting.py"), default_timeout=args.timeout)
            app.session_state["margin_rate_model"] = "Fixed"
            app.session_state["ae_cache"] = {ticker: fixture.copy() for ticker in asset_explorer.ASSET_CLASSES.values()}
            app.session_state["portfolios"] = [{
                "id": "smoke", "name": "Local smoke portfolio",
                "alloc_df": pd.DataFrame([{
                    "Ticker": "NDXMEGASIM", "Weight %": 100.0,
                    "Maint %": 25.0, "PM Maint %": 15.0,
                }]),
                "rebalance": {"mode": "None", "freq": "Yearly", "compare_std": False},
                "dca": {"mode": "Proportional", "target_ticker": ""},
            }]
            with patch.object(local_script_runner, "parse_tree_from_messages",
                              wraps=local_script_runner.parse_tree_from_messages) as parse:
                app.run()
                intervals = [m.auto_rerun.interval for m in parse.call_args.args[0] if m.HasField("auto_rerun")]
                check("indicator_hourly_streamlit_timer", 3600 in intervals, intervals)
            check_render(app, "initial_render")
            report["configuration_tabs"] = [tab.label for tab in app.tabs]
            check("indicators_next_to_asset_explorer", report["configuration_tabs"][:6] == [
                "💼 Portfolio", "🏦 Margin & Financing", "🧩 Asset Explorer",
                "📉 Indicators", "📊 NDX Scanner", "⚙️ Settings",
            ], report["configuration_tabs"])
            def readings():
                return [w.value for w in app.metric if w.label in (
                    "Last chart reading", "Latest uploaded reading", "Latest Marquee reading",
                    "Last available Marquee reading",
                )]

            def ofr_metric():
                return next(w.value for w in app.metric if w.label == "Implied equity sensitivity")

            def futures_metric():
                return next(w for w in app.metric if w.label == "Net futures contracts")

            check("ofr_default_without_credentials", ofr_metric() == "30.0%" and not readings())
            check("weekly_futures_alongside_ofr", futures_metric().value == "+20" and not futures_metric().delta)
            check("weekly_gap_labelled", any("preceding week" in w.value for w in app.caption))
            check("weekly_explanation_with_missing_week", any(
                "20 more longs than shorts" in w.value and "A week earlier" not in w.value for w in app.markdown))
            def overlays():
                charts = []
                for element in app.get("plotly_chart"):
                    spec = json.loads(element.proto.spec)
                    if len(spec["data"]) >= 2 and spec["data"][1].get("name") == "S&P 500":
                        charts.append(spec)
                return charts

            benchmark_charts = overlays()
            check("sp500_overlays_both_indicators", len(benchmark_charts) == 2 and all(
                chart["layout"]["yaxis2"]["overlaying"] == "y" and chart["layout"]["yaxis2"]["side"] == "right"
                and chart["data"][1]["yaxis"] == "y2" and "xaxis2" not in chart["layout"]
                for chart in benchmark_charts))
            returns = {}
            for chart in benchmark_charts:
                indicator, index = chart["data"]
                check("benchmark_uses_actual_closes_" + index["x"][0][:10],
                      index["y"][0] == 0 and index["x"][-1][:10] == "2025-07-01"
                      and indicator["x"][-1] < index["x"][-1])
                start, end = (pd.Timestamp(index["x"][i]) for i in (0, -1))
                check("benchmark_range_on_chart_" + index["x"][0][:10],
                      chart["layout"]["title"]["text"] == f"S&P 500 · {start:%b %d, %Y} – {end:%b %d, %Y}")
                returns[index["x"][0][:10]] = round(index["y"][-1], 8)
            check("benchmark_rebased_per_panel", returns == {"2025-05-06": 20.0, "2025-03-31": 32.0}, returns)
            check("both_panels_share_sp500_download", index_fetch.call_count == 1
                  and index_fetch.call_args.args[0] == ["^GSPC"] and index_fetch.call_args.kwargs == {"adjusted": False})
            check("ofr_uses_latest_complete_quarter", any("Quarter ended March 31, 2025" in w.value for w in app.caption)
                  and any("incomplete scenario pair" in w.value for w in app.caption))
            with patch.object(market_indicators, "datetime", wraps=datetime) as clock:
                clock.now.return_value = app.session_state["ofr_last_success"][1]
                app.run()
                check("public_feeds_share_hourly_checks", ofr_calls == [200] and cftc_calls == [200])
                clock.now.return_value += timedelta(hours=1)
                ofr_down[-1][1] = -6.0
                cftc_rows.insert(0, ("2025-05-27", 100, 110, 400))
                app.run()
                check("ofr_picks_up_release", ofr_metric() == "35.0%" and ofr_calls == [200, 200]
                      and any("Quarter ended June 30, 2025" in w.value for w in app.caption), ofr_metric())
                check("weekly_futures_refresh_and_delta", futures_metric().value == "-10"
                      and futures_metric().delta == "-30 contracts in one week" and cftc_calls == [200, 200])
                check("dated_takeaways_lead_panels", all(
                    column.subheader[0].value == title and date in column.caption[0].value
                    and [element.type for element in column if element.type in ("subheader", "caption", "metric")][:3]
                    == ["subheader", "caption", "metric"]
                    for column, title, date in zip(
                        [c for c in app.columns if c.metric and c.metric[0].label in
                         ("Net futures contracts", "Implied equity sensitivity")],
                        ["Funds flipped from net long to net short", "A 20% stock drop implied a 6% fund loss"],
                        ["May 27, 2025", "June 30, 2025"], strict=True)))
                check("weekly_explanation_follows_change_of_sign", any(
                    "10 more shorts than longs" in w.value and "20 more longs than shorts" in w.value
                    for w in app.markdown))
                check("ofr_example_uses_published_pair", any(
                    "$108.00" in w.value and "$94.00" in w.value and "35.0%" in w.value for w in app.markdown))
                check("weekly_futures_denominator_and_breakdown", any(
                    "-2.50% of open interest" in w.value and "longs changed by -25 and shorts by +5" in w.value
                    for w in app.caption))
                clock.now.return_value += timedelta(hours=1)
                ofr_status = 503
                cftc_status = 503
                index_fetch.return_value = pd.DataFrame()
                app.run()
                check("ofr_outage_retains_dated_reading", ofr_metric() == "35.0%"
                      and any("OFR data request failed" in w.value for w in app.warning))
                check("weekly_futures_outage_preserves_dated_reading", futures_metric().value == "-10"
                      and any("CFTC data request failed" in w.value for w in app.warning)
                      and any("Positions as of May 27, 2025" in w.value for w in app.caption))
                check("benchmark_outage_preserves_source_date", any("S&P 500 closing prices are unavailable" in w.value
                      for w in app.warning) and len(overlays()) == 2
                      and all(chart["layout"]["title"]["text"].endswith("Jul 01, 2025") for chart in overlays()))

                # The first pair has the opposite sign. Once it rolls out, the two
                # fixtures have known correlations of +1 (weekly) and -1 (quarterly).
                ofr_status = cftc_status = 200
                cftc_rows.clear()
                ofr_up.clear()
                ofr_down.clear()
                closes = {}
                for freq, start, count, sign in [("W-TUE", "2025-01-07", 28, 1), ("QE-DEC", "2021-03-31", 14, -1)]:
                    level, price = 10, 100.0
                    for i, day in enumerate(pd.date_range(start, periods=count, freq=freq)):
                        step = (-2, 3, 1, -1)[i % 4] if i else 0
                        level += step
                        price *= 1 + sign * (-step if i == 1 else step) / 100
                        date_text = day.strftime("%Y-%m-%d")
                        close_day = pd.offsets.BDay().rollback(day)
                        if date_text == "2024-03-31":  # Sunday following Good Friday
                            close_day = pd.Timestamp("2024-03-28")
                        closes[close_day] = price
                        if freq == "W-TUE":
                            cftc_rows.append((date_text, 100 + level, 100, 1000))
                        else:
                            ofr_up.append([date_text, level])
                            ofr_down.append([date_text, -5])
                closes[pd.Timestamp("2024-04-01")] = 999.0  # After the observation date.
                index_fetch.return_value = pd.Series(closes, name="^GSPC").to_frame()
                clock.now.return_value += timedelta(hours=1)
                app.run()
                check_render(app, "correlation_history")
                for chart, window, expected in zip(overlays(), (26, 12), (1, -1), strict=True):
                    line = chart["data"][2]
                    values = line["y"]
                    check(f"rolling_correlation_{window}_periods",
                          line["yaxis"] == "y3" and line["connectgaps"] is False
                          and all(value is None for value in values[:window])
                          and abs(values[-2]) < 0.999 and np.isclose(values[-1], expected),
                          {"final": values[-1], "first_window": values[-2], "pairs": window})

                # A missing mid-window report and a missing exact session close
                # must each break the rolling window, even with adjacent prices.
                cftc_rows.pop(10)
                del closes[pd.Timestamp("2024-03-28")]
                closes[pd.Timestamp("2024-03-27")] = 98.0
                index_fetch.return_value = pd.Series(closes, name="^GSPC").to_frame()
                clock.now.return_value += timedelta(hours=1)
                app.run()
                check("correlation_gaps_withhold_readings", sum("rolling correlation is unavailable" in w.value.lower()
                      for w in app.caption) == 2 and all(len(chart["data"]) == 2 for chart in overlays()))

                closes[pd.Timestamp("2024-03-28")] = 100.0
                for row in ofr_up:
                    row[1] = 10
                index_fetch.return_value = pd.Series(closes, name="^GSPC").to_frame()
                clock.now.return_value += timedelta(hours=1)
                app.run()
                check("constant_indicator_has_undefined_correlation", any(
                    "12-quarter rolling correlation is unavailable" in w.value.lower() for w in app.caption))
            app.radio(key="market_indicator_source").set_value(market_indicators.GOLDMAN_INDICATOR).run()
            check("indicator_chart_estimate", readings() == ["≈48%"], readings())
            uploader_key = "fundamental_ls_history"
            app.file_uploader(key=uploader_key).set_value((
                "exposure.csv", b"date,net_exposure_pct\n2025-02-04,-6.25\n2025-01-08,112.5%\n", "text/csv"
            )).run()
            check_render(app, "indicator_upload")
            check("indicator_latest_dated_observation", readings() == ["-6.25%"], readings())
            check("negative_exposure_example_uses_uploaded_reading", any(
                "lose about" in w.value and "$0.06" in w.value for w in app.markdown))
            app.file_uploader(key=uploader_key).set_value((
                "duplicate.csv", b"date,net_exposure_pct\n2025-01-08,20\n2025-01-08,25\n", "text/csv"
            )).run()
            check("indicator_rejects_ambiguous_dates", not readings() and any(
                "one reading per date" in w.value for w in app.error
            ))
            app.file_uploader(key=uploader_key).clear().run()
            check_render(app, "indicator_reset")
            check("indicator_restores_snapshot", readings() == ["≈48%"], readings())

            prime_settings = {
                "GS_CLIENT_ID": "fixture-client", "GS_CLIENT_SECRET": "fixture-secret",
                "GS_PRIME_DATASET": "SMOKE", "GS_PRIME_FIELD": "fixtureMeasure",
                "GS_PRIME_UNITS": "fraction", "GS_PRIME_WHERE": '{"book":"fixture-global-ls"}',
            }
            checked_at = datetime(2026, 1, 10, 12, 15, tzinfo=timezone.utc)
            next_value = 0.51
            service_status = 200
            query_pages = []

            def prime_request(session, method, url, *args, **kwargs):
                def response(status, body):
                    return Mock(status_code=status, json=lambda: body)

                if url == prime_leverage.TOKEN_URL:
                    assert method.lower() == "post" and kwargs["data"] == {
                        "client_id": "fixture-client", "client_secret": "fixture-secret",
                        "scope": "read_product_data", "grant_type": "client_credentials",
                    }
                    return response(200, {"access_token": "fixture-token"})
                if url == f"{prime_leverage.DATA_URL}/SMOKE/query":
                    query = kwargs["json"]
                    assert kwargs["headers"]["Authorization"] == "Bearer fixture-token"
                    assert query["where"] == {"book": "fixture-global-ls"}
                    assert query["fields"] == ["date", "fixtureMeasure"] and query["startDate"] == "2022-01-01"
                    page = query["page"]
                    query_pages.append(page)
                    if service_status != 200:
                        return response(service_status, {})
                    row = {"date": f"2025-01-{8 + page:02d}",
                           "fixtureMeasure": [0.47, 0.49, next_value][page]}
                    body = {"data": [row]}
                    if page == 0:
                        body["totalPages"] = 3
                    return response(200, body)
                return blocked_request(session, method, url, *args, **kwargs)

            with patch.dict(os.environ, prime_settings), patch.object(market_indicators, "datetime") as clock, \
                    patch.object(requests.sessions.Session, "request", prime_request):
                clock.now.return_value = checked_at
                app.run()
                check("marquee_history_percent_and_paging", readings() == ["51.00%"] and query_pages == [0, 1, 2],
                      {"reading": readings(), "pages": query_pages.copy()})
                check("marquee_observation_date", any("Latest observation 2025-01-10" in c.value for c in app.caption))
                app.run()
                check("marquee_reuses_hourly_check", query_pages == [0, 1, 2])
                clock.now.return_value += timedelta(hours=1)
                next_value = 0.53
                app.run()
                check("marquee_hourly_update", readings() == ["53.00%"] and query_pages == [0, 1, 2] * 2, readings())
                clock.now.return_value += timedelta(hours=1)
                service_status = 503
                app.run()
                check("marquee_outage_marks_last_good", readings() == ["53.00%"]
                      and any(w.label == "Last available Marquee reading" for w in app.metric)
                      and any("HTTP 503" in w.value for w in app.warning))
                clock.now.return_value += timedelta(hours=1)
                service_status = 403
                app.run()
                check("marquee_entitlement_failure_restores_estimate", readings() == ["≈48%"]
                      and any("denied access" in w.value for w in app.warning))

            next(w for w in app.date_input if w.label == "Start Date").set_value(date(2020, 1, 2))
            next(w for w in app.date_input if w.label == "End Date").set_value(date(2020, 12, 31))
            app.radio(key="p_rmode_smoke").set_value("None")
            app.run()
            check_render(app, "configuration_rerun")
            check("date_widgets_preserved", [w.value for w in app.date_input if w.label in {"Start Date", "End Date"}] == [date(2020, 1, 2), date(2020, 12, 31)])
            next(w for w in app.button if w.label == "🚀 Run Backtest").click().run()
            check_render(app, "run_backtest")
            results = app.session_state["results_list"]
            check("one_result", len(results) == 1)
            result = results[0]
            series = result["series"]
            check("real_local_engine", result["is_local"] and not result["api_failover"])
            check("finite_result", len(series) > 200 and np.isfinite(series).all())
            check("requested_end_date", series.index[-1].date() == date(2020, 12, 31))
            check("requested_start_date", result["effective_start_date"].date() == date(2020, 1, 2))
            # Independent buy-and-hold oracle for this single-asset, no-flow case.
            anchor = local.loc[:"2020-01-01"].iloc[-1]
            expected_end = 10000.0 * local.loc["2020-12-31"] / anchor
            check("buy_and_hold_value", np.isclose(series.iloc[-1], expected_end, rtol=1e-8), {
                "actual": float(series.iloc[-1]), "expected": float(expected_end),
            })
            initial_fingerprint = hashlib.sha256(series.to_json(date_format="iso").encode()).hexdigest()
            report["result"] = {
                "first_date": series.index[0].isoformat(), "last_date": series.index[-1].isoformat(),
                "rows": len(series), "first_value": float(series.iloc[0]),
                "last_value": float(series.iloc[-1]), "sha256": initial_fingerprint,
                "metrics": [{"label": metric.label, "value": metric.value} for metric in app.metric],
            }
            key = "results_view_Local smoke portfolio"
            views = ["📈 Chart", "📊 Returns Analysis", "⚖️ Rebalancing", "💸 Tax Analysis", "🔍 X-Ray", "🔮 Monte Carlo", "🔧 Debug", "💰 Withdrawals"]
            for view in views:
                app.button_group(key=key).set_value(view).run()
                check_render(app, f"view_{view}")
                check(f"selected_{view}", app.button_group(key=key).value == view)
                report["views"].append({
                    "name": view, "plotly_charts": len(app.get("plotly_chart")),
                    "dataframes": len(app.dataframe), "metrics": len(app.metric),
                })
            app.run()
            check_render(app, "final_rerender")
            final_series = app.session_state["results_list"][0]["series"]
            check("result_persists_across_views", hashlib.sha256(final_series.to_json(date_format="iso").encode()).hexdigest() == initial_fingerprint)
            check("no_testfol_calls", report["network"]["testfol_calls"] == 0)
            unexpected = [url for url in report["network"]["blocked_requests"] if url != "http://localhost:8100/api/health"]
            check("no_unexpected_network_attempts", not unexpected, unexpected)
            report["passed"] = True
    except Exception as exc:
        report["failure"] = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
    finally:
        report["finished_at"] = datetime.now(timezone.utc).isoformat()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"{'PASS' if report['passed'] else 'FAIL'}: {output}")
    if not report["passed"]:
        print(report.get("failure", {}).get("message", "Unknown failure"))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
