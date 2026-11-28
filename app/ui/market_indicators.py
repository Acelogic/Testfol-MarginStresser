from datetime import datetime, timezone
from pathlib import Path

import exchange_calendars as xcals
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import streamlit as st

from app.services import cftc_positioning as cftc, ofr_equity_sensitivity as ofr, prime_leverage
from app.services.price_providers import YFinanceProvider


CHART_SNAPSHOT = Path(__file__).resolve().parents[2] / "data/indicators/fundamental_ls_chart_2026-11-28.csv"
PUBLIC_INDICATORS = "CFTC weekly & OFR quarterly"
GOLDMAN_INDICATOR = "Goldman net leverage"


def _sp500_closes(checked):
    # OFR's quarterly history starts in March 2013. Both panels share this index download.
    end = xcals.get_calendar("XNYS").previous_close(pd.Timestamp(checked).floor("min")).date()
    prices = YFinanceProvider().fetch_prices(["^GSPC"], "2013-01-01", end.isoformat(), adjusted=False)
    if "^GSPC" not in prices:
        raise ValueError("S&P 500 closing prices are unavailable.")
    closes = prices["^GSPC"].sort_index().loc[:end.isoformat()].dropna()
    if closes.empty or closes.index.has_duplicates or not (np.isfinite(closes) & (closes > 0)).all():
        raise ValueError("S&P 500 closing prices are incomplete.")
    return closes


@st.cache_data(max_entries=24, show_spinner=False)
def _check_public_feed(provider, utc_hour):
    checked = datetime.now(timezone.utc)
    try:
        if provider == "S&P 500":
            data = _sp500_closes(checked)
        else:
            fetch = {"OFR": ofr.fetch_equity_sensitivity, "CFTC": cftc.fetch_weekly_positioning}[provider]
            data = fetch()
        return data, checked, None
    except requests.RequestException:
        return None, checked, f"The {provider} data request failed."
    except ValueError as exc:
        return None, checked, str(exc)


def _public_history(provider):
    utc_hour = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    frame, checked, issue = _check_public_feed(provider, utc_hour)
    history_key = f"{provider.lower()}_last_success"
    if issue:
        st.warning(f"{issue} Last attempt {checked:%Y-%m-%d %H:%M} UTC. The app retries hourly.")
        return st.session_state.get(history_key)
    st.session_state[history_key] = (frame, checked)
    return frame, checked


def _plot_with_sp500(trace, first_observation, benchmark, y_title, key, explanation):
    prices = benchmark.loc[first_observation:] if benchmark is not None else pd.Series(dtype=float)
    if prices.empty:
        fig = go.Figure(trace)
        fig.update_yaxes(title_text=y_title, ticksuffix="%")
        height = 320
    else:
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.65, 0.35],
                            vertical_spacing=0.16, subplot_titles=("", "S&P 500 price return"))
        fig.add_trace(trace, row=1, col=1)
        fig.add_trace(go.Scatter(
            x=prices.index, y=(prices / prices.iloc[0] - 1) * 100, customdata=prices,
            mode="lines", line=dict(color="#d6a552", width=1.6),
            hovertemplate=("%{x|%Y-%m-%d}<br>S&P 500 close %{customdata:,.2f}"
                           "<br>Price return %{y:+.2f}%<extra></extra>"),
        ), row=2, col=1)
        fig.update_yaxes(title_text=y_title, ticksuffix="%", row=1, col=1)
        fig.update_yaxes(title_text="Return", ticksuffix="%", row=2, col=1)
        fig.update_annotations(font_size=13)
        height = 440
    fig.update_layout(height=height, margin=dict(l=0, r=16, t=12, b=10), showlegend=False)
    st.plotly_chart(fig, width="stretch", key=key)
    st.markdown(explanation)
    if not prices.empty:
        st.caption("The gold line tracks the S&P 500. It starts at 0%, so +10% means stock prices were "
                   "10% higher than at the start of this chart. Compare the two lines by date. "
                   f"Prices run from {prices.index[0]:%b %d, %Y} through {prices.index[-1]:%b %d, %Y} "
                   "and exclude dividends. Fund reports arrive after the dates shown. "
                   "[Index closes](https://finance.yahoo.com/quote/%5EGSPC/history/)")


def _futures_balance(net):
    if net > 0:
        return f"{net:,.0f} more longs than shorts"
    if net < 0:
        return f"{abs(net):,.0f} more shorts than longs"
    return "equal numbers of longs and shorts"


def _render_weekly_positioning(benchmark):
    st.subheader("Nasdaq-100 futures positioning")
    st.write("Each week, the CFTC counts leveraged funds’ Nasdaq-100 futures. A long contract gains "
             "when the Nasdaq-100 rises. A short contract gains when it falls.")
    history = _public_history("CFTC")
    if history is None:
        return
    frame, checked = history
    last = frame.iloc[-1]
    date = frame.index[-1]
    weeks = frame.index.to_period("W-SUN")
    delta = None
    explanation = f"In the report for {date:%b %d}, funds held **{_futures_balance(last.net)}**."
    if len(frame) >= 2 and weeks[-2] == weeks[-1] - 1:
        changes = last - frame.iloc[-2]
        delta = f"{changes.net:+,.0f} contracts in one week"
        detail = (f"Since {frame.index[-2]:%b %d}, longs changed by {changes.longs:+,.0f} "
                  f"and shorts by {changes.shorts:+,.0f}.")
        explanation += f" A week earlier, they held {_futures_balance(frame.net.iloc[-2])}."
    else:
        detail = "The preceding week’s observation is unavailable."
    st.metric("Net futures contracts", f"{last.net:+,.0f}", delta=delta, delta_color="off")
    st.caption(f"Positions as of {date:%B %d, %Y} · {last.net_pct:+.2f}% of open interest. {detail}")
    # Preserve actual observation dates, including holiday weeks, and break the line at missing reports.
    chart = frame.assign(date=frame.index).set_index(weeks)
    chart = chart.reindex(pd.period_range(weeks[0], weeks[-1], freq="W-SUN"))
    trace = go.Scatter(
        x=chart.date.fillna(chart.index.start_time.to_series(index=chart.index)), y=chart.net_pct,
        mode="lines", line=dict(color="#4c94e8", width=2), connectgaps=False,
        customdata=chart[["net", "longs", "shorts"]].to_numpy(),
        hovertemplate=("%{x|%Y-%m-%d}<br>Net %{y:+.2f}% of open interest"
                       "<br>Net contracts %{customdata[0]:+,.0f}<br>Long %{customdata[1]:,.0f}"
                       " · Short %{customdata[2]:,.0f}<extra></extra>"),
    )
    explanation += (" The blue line shows that balance as a share of all open contracts. "
                    "Funds sometimes hold shorts to protect stocks they already own.")
    _plot_with_sp500(trace, frame.index[0], benchmark, "Net % of open interest",
                     "cftc_weekly_positioning_chart", explanation)
    st.caption(f"CFTC publishes weekly · Last successful check {checked:%Y-%m-%d %H:%M} UTC · "
               f"[Positions]({cftc.SOURCE_URL}) · [Release schedule]({cftc.SCHEDULE_URL})")
    with st.expander("How to read futures positioning"):
        st.write("Net contracts equal longs minus shorts. A weekly decline means funds cut longs, "
                 "added shorts, or both on net. The chart divides net contracts by total market open "
                 "interest so changes in market size also affect the percentage.")
        st.write("Reports usually cover Tuesday’s positions and arrive Friday, with delays around holidays.")


def _render_equity_sensitivity(benchmark):
    st.subheader("Hedge fund equity sensitivity")
    st.write("Each quarter, hedge funds estimate how much they would gain or lose if stock prices "
             "rose or fell by 20%. This chart compares the middle estimate from each test.")
    history = _public_history("OFR")
    if history is None:
        return
    frame, checked = history
    date = frame["sensitivity_pct"].last_valid_index()
    last = frame.loc[date]
    st.metric("Implied equity sensitivity", f"{last.sensitivity_pct:.1f}%")
    st.caption(f"Quarter ended {date:%B %d, %Y} · Middle estimate for the change in fund value: "
               f"{last.up:+.1f}% with equities up 20%, {last.down:+.1f}% with equities down 20%.")
    if date < frame.index[-1]:
        st.caption(f"The quarter ended {frame.index[-1]:%B %d, %Y} has an incomplete scenario pair.")
    trace = go.Scatter(
        x=frame.index, y=frame["sensitivity_pct"], mode="lines+markers", connectgaps=False,
        line=dict(color="#4c94e8", width=2), marker_size=4,
        customdata=frame[["up", "down"]].to_numpy(),
        hovertemplate=("%{x|%Y-%m-%d}<br>Sensitivity %{y:.1f}%"
                       "<br>Equities +20%: NAV %{customdata[0]:+.1f}%"
                       "<br>Equities −20%: NAV %{customdata[1]:+.1f}%<extra></extra>"),
    )
    explanation = (f"Start with **\\$100**. In this quarter’s tests, the middle estimate was "
                   f"**\\${100 + last.up:,.2f}** if stocks rose 20% and **\\${100 + last.down:,.2f}** "
                   f"if stocks fell 20%. That gap is {abs(last.sensitivity_pct):.1f}% of the "
                   "\\$40 difference between the two stock scenarios.")
    if last.sensitivity_pct < 0:
        explanation += " The fund estimates went in the opposite direction from stocks."
    _plot_with_sp500(trace, frame.index[0], benchmark, "Implied sensitivity (%)",
                     "ofr_equity_sensitivity_chart", explanation)
    st.caption(f"OFR publishes quarterly · Last successful check {checked:%Y-%m-%d %H:%M} UTC · "
               f"[OFR data and methodology]({ofr.SOURCE_URL})")
    with st.expander("How the proxy is calculated"):
        st.write("Subtract the median NAV change for a 20% equity decline from the median change "
                 "for a 20% rise, then divide by the 40-percentage-point span. The result is "
                 "expressed as a percentage. The two medians can come from different funds.")
        st.write("Goldman measures beta-adjusted positions in its fundamental long/short book. "
                 "This proxy measures the response across two large shocks for a broader fund sample. "
                 "Quarter-end observations become available with a reporting lag.")


def read_exposure_csv(upload):
    upload.seek(0)
    frame = pd.read_csv(upload, dtype=str, encoding="utf-8-sig", keep_default_na=False)
    if not {"date", "net_exposure_pct"}.issubset(frame.columns):
        raise ValueError("Include both columns: date and net_exposure_pct.")
    values = frame["net_exposure_pct"].str.strip().str.removesuffix("%")
    return prime_leverage.dated_percentages(frame["date"], values)


@st.cache_data(max_entries=24, show_spinner=False)
def _check_marquee(config, utc_hour):
    # The hour is part of the cache key so all sessions share this hour's check.
    checked = datetime.now(timezone.utc)
    try:
        return prime_leverage.fetch_leverage(config), checked, None, False
    except prime_leverage.MarqueeError as exc:
        return None, checked, str(exc), exc.temporary


def _provider_reading():
    history_key = "fundamental_ls_last_marquee"
    try:
        config = prime_leverage.configured_series()
    except prime_leverage.MarqueeError as exc:
        st.session_state.pop(history_key, None)
        st.warning(str(exc))
        return None
    if config is None:
        st.session_state.pop(history_key, None)
        st.caption("Official feed offline · Goldman Sachs Marquee Prime Services access is required.")
        return None
    utc_hour = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    series, checked, issue, temporary = _check_marquee(config, utc_hour)
    previous = st.session_state.get(history_key)
    if issue:
        st.warning(f"{issue} Last checked {checked:%Y-%m-%d %H:%M} UTC. Checks run hourly.")
        if temporary and previous and previous[0] == hash(config):
            return previous[1], "Last available Marquee reading", f"Last successful check {previous[2]:%Y-%m-%d %H:%M} UTC"
        st.session_state.pop(history_key, None)
        return None
    st.session_state[history_key] = (hash(config), series, checked)
    return series, "Latest Marquee reading", f"Checked {checked:%Y-%m-%d %H:%M} UTC · Hourly while open"


@st.fragment(run_every="1h")
def render_market_indicators():
    selected = st.radio("Indicator", (PUBLIC_INDICATORS, GOLDMAN_INDICATOR), horizontal=True,
                        key="market_indicator_source")
    if selected == PUBLIC_INDICATORS:
        index_history = _public_history("S&P 500")
        benchmark = index_history[0] if index_history is not None else None
        weekly, quarterly = st.columns(2, gap="large")
        with weekly:
            _render_weekly_positioning(benchmark)
        with quarterly:
            _render_equity_sensitivity(benchmark)
        return
    st.subheader("Fundamental long/short net leverage (beta-adjusted)")
    st.write("These funds hold positions that can gain when stocks rise and others that can gain when "
             "stocks fall. The blue line estimates how much a market move would affect the funds overall.")

    results = st.container()
    with st.expander("Use a dated exposure series"):
        st.write("Upload observations for this indicator from the same fund sample and benchmark. "
                 "Use columns `date` (YYYY-MM-DD) and `net_exposure_pct`. Enter 48 for 48%.")
        upload = st.file_uploader("Exposure history (CSV)", type="csv", key="fundamental_ls_history")

    with results:
        fig = go.Figure()
        if upload is not None:
            try:
                series = read_exposure_csv(upload)
            except (ValueError, UnicodeError) as exc:
                st.error(f"Could not display the exposure CSV. {exc}")
                return
            reading = series, "Latest uploaded reading", "Uploaded CSV"
        else:
            reading = _provider_reading()
        if reading is None:
            monthly = pd.read_csv(CHART_SNAPSHOT)
            last = monthly.iloc[-1]
            exposure = last.last_pct
            st.metric("Last chart reading", f"≈{last.last_pct:.0f}%")
            st.caption("November 2026 · Approximate history digitized from the chart posted by "
                       "@TheRonnieVShow on November 28, 2026. Each point is the last visible reading "
                       "in that month. Hover to see the approximate monthly range.")
            fig.add_scatter(
                x=monthly["month"], y=monthly["last_pct"], mode="lines+markers",
                customdata=monthly[["low_pct", "high_pct"]].to_numpy(),
                hovertemplate="%{x}<br>Last ≈%{y}%<br>Range ≈%{customdata[0]}–%{customdata[1]}%<extra></extra>",
            )
            fig.update_xaxes(type="category", dtick=12)
        else:
            series, label, source = reading
            exposure = series.iloc[-1]
            st.metric(label, f"{series.iloc[-1]:,.2f}%")
            st.caption(f"{source} · Latest observation {series.index[-1]:%Y-%m-%d} · "
                       f"{len(series):,} observations")
            fig.add_scatter(x=series.index, y=series, mode="lines+markers",
                            hovertemplate="%{x|%Y-%m-%d}<br>Net exposure %{y:.2f}%<extra></extra>")
        fig.update_traces(line=dict(color="#4c94e8", width=2), marker_size=4)
        fig.update_yaxes(title_text="% of fund equity", ticksuffix="%")
        fig.update_layout(height=320, margin=dict(l=0, r=16, t=12, b=10), showlegend=False)
        st.plotly_chart(fig, width="stretch", key="fundamental_ls_chart")
        if exposure == 0:
            st.markdown("At this reading, gains and losses from a small market move would roughly "
                        "balance out if the funds kept the same positions.")
        else:
            direction = "gain" if exposure > 0 else "lose"
            amount = f"about \\${abs(exposure) / 100:,.2f}" if abs(exposure) >= 1 else "less than one cent"
            st.markdown(f"At the last point on the chart, **\\$100** in fund value would be expected "
                        f"to **{direction} {amount}** from a 1% market rise if everything else stayed the same.")
        st.caption("The closest documented source is Goldman Sachs Prime Services’ global fundamental "
                   "long/short book. Its reported beta-adjusted net leverage was 48.2% on November 19, 2026. "
                   "[Reported observation](https://www.gmt8press.com/content/detail/455028) · "
                   "[Marquee data catalog](https://marquee.gs.com/s/developer/datasets)")
    with st.expander("How to interpret net leverage"):
        st.write("Multiply each position's signed weight in fund equity by its beta to the benchmark, "
                 "then sum the results. Short positions have negative weights. A fund can hold large "
                 "long and short books while having relatively little net market exposure.")
        st.caption("A decline can reflect smaller longs, larger hedges, or changes in beta. "
                   "A low reading alone does not establish the direction of the next market move. "
                   "[AIMA long/short equity methodology](https://www.aima.org/static/aa720944-a22d-4206-96a2ae35bf6ea170/Long-Short-Equity-Strategy-AIMA-Canada.pdf)")
