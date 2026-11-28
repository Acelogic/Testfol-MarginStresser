from datetime import datetime, timezone
from pathlib import Path

import exchange_calendars as xcals
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

from app.services import cftc_positioning as cftc, ofr_equity_sensitivity as ofr, prime_leverage
from app.services.data_service import _xnys_sessions
from app.services.price_providers import YFinanceProvider


CHART_SNAPSHOT = Path(__file__).resolve().parents[2] / "data/indicators/fundamental_ls_chart_2026-11-28.csv"
PUBLIC_INDICATORS = "CFTC weekly & OFR quarterly"
GOLDMAN_INDICATOR = "Goldman net leverage"
INDICATOR_BLUE = "#4c94e8"
BENCHMARK_GOLD = "#d6a552"
CORRELATION_GREEN = "#74c6b0"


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


def _rolling_market_correlation(indicator, benchmark, window):
    """The input has one slot per reporting period, with gaps represented by NaN."""
    sessions = _xnys_sessions(indicator.index[0] - pd.Timedelta(days=7), indicator.index[-1])
    closing_dates = pd.Series(sessions, index=sessions).reindex(indicator.index, method="ffill")
    closes = benchmark.reindex(closing_dates).set_axis(indicator.index)
    changes = indicator.diff()
    returns = closes.pct_change(fill_method=None)
    exposure_window = changes.rolling(window, min_periods=window)
    return_window = returns.rolling(window, min_periods=window)
    varies = (exposure_window.max() > exposure_window.min()) & (return_window.max() > return_window.min())
    r = exposure_window.corr(returns)
    return r.where(varies & np.isfinite(r)).clip(-1, 1)


def _plot_with_sp500(trace, indicator, benchmark, y_title, key, explanation, *, window, period):
    prices = benchmark.loc[indicator.index[0]:] if benchmark is not None else pd.Series(dtype=float)
    label = f"{window}-{period} rolling correlation"
    reading = None
    fig = go.Figure(trace)
    fig.update_layout(
        height=340, margin=dict(l=0, r=0, t=12, b=8),
        yaxis=dict(title=dict(text=y_title, font=dict(color=INDICATOR_BLUE)),
                   tickfont=dict(color=INDICATOR_BLUE), ticksuffix="%", automargin=True),
        xaxis=dict(automargin=True), showlegend=False,
    )
    if not prices.empty:
        date_range = f"{prices.index[0]:%b %d, %Y} – {prices.index[-1]:%b %d, %Y}"
        fig.add_trace(go.Scatter(
            x=prices.index, y=(prices / prices.iloc[0] - 1) * 100, customdata=prices,
            name="S&P 500", yaxis="y2", mode="lines", line=dict(color=BENCHMARK_GOLD, width=1.6),
            hovertemplate=("%{x|%Y-%m-%d}<br>S&P 500 close %{customdata:,.2f}"
                           "<br>Price return %{y:+.2f}%<extra></extra>"),
        ))
        fig.update_layout(
            title=dict(text=f"S&P 500 · {date_range}", x=0, xanchor="left", xref="container", font=dict(size=14)),
            margin=dict(t=48), showlegend=True,
            legend=dict(orientation="h", x=0, y=-0.2, yanchor="top"),
            yaxis2=dict(title=dict(text="S&P 500 return", font=dict(color=BENCHMARK_GOLD)),
                        tickfont=dict(color=BENCHMARK_GOLD), ticksuffix="%", overlaying="y", side="right",
                        showgrid=False, zeroline=False, automargin=True),
        )
        correlation = _rolling_market_correlation(indicator, benchmark, window)
        if correlation.notna().any():
            fig.add_trace(go.Scatter(
                x=correlation.index, y=correlation, yaxis="y3", name=label,
                mode="lines+markers", line=dict(color=CORRELATION_GREEN, width=2), marker_size=3,
                connectgaps=False, showlegend=False,
                hovertemplate="%{x|%Y-%m-%d}<br>Correlation %{y:+.2f}<extra></extra>",
            ))
            fig.update_layout(
                height=490, xaxis_anchor="y3", yaxis_domain=[0.36, 1],
                yaxis3=dict(domain=[0, 0.22], anchor="x", range=[-1.06, 1.06], fixedrange=True,
                            tickvals=[-1, 0, 1], zeroline=True, zerolinewidth=1.5, automargin=True),
            )
            fig.add_annotation(x=0, y=0.265, xref="paper", yref="paper", xanchor="left",
                               text=label, showarrow=False, font=dict(size=13, color=CORRELATION_GREEN))
            if pd.notna(correlation.iloc[-1]):
                reading = float(correlation.iloc[-1])
    st.plotly_chart(fig, width="stretch", key=key)
    st.markdown(explanation)
    if reading is None:
        st.caption(f"{label.capitalize()} is unavailable for {indicator.index[-1]:%b %d, %Y}. "
                   f"It needs {window} consecutive paired changes with variation in both series.")
    else:
        if abs(reading) < 0.2:
            meaning = "There was little consistent linear relationship in this window."
        else:
            direction = "higher" if reading > 0 else "lower"
            meaning = (f"Larger increases in the indicator tended to coincide with {direction} "
                       f"S&P 500 returns in the same {period}s.")
        st.markdown(f"**{label.capitalize()} {reading:+.2f}** · Through {indicator.index[-1]:%b %d, %Y}. {meaning}")


def _futures_balance(net):
    if net > 0:
        return f"{net:,.0f} more longs than shorts"
    if net < 0:
        return f"{abs(net):,.0f} more shorts than longs"
    return "equal numbers of longs and shorts"


def _positioning_takeaway(net, prior):
    if net == 0:
        return "Funds held equal long and short positions"
    side = "long" if net > 0 else "short"
    if prior is None or prior == 0:
        return f"Funds were net {side}"
    if (net > 0) != (prior > 0):
        old_side = "long" if prior > 0 else "short"
        return f"Funds flipped from net {old_side} to net {side}"
    if net == prior:
        return f"Funds held their net {side} position steady"
    verb = "increased" if abs(net) > abs(prior) else "trimmed"
    return f"Funds {verb} their net {side} position"


def _render_weekly_positioning(benchmark):
    history = _public_history("CFTC")
    if history is None:
        return
    frame, checked = history
    last = frame.iloc[-1]
    date = frame.index[-1]
    weeks = frame.index.to_period("W-SUN")
    delta = None
    prior_net = None
    explanation = f"In the report for {date:%b %d}, funds held **{_futures_balance(last.net)}**."
    if len(frame) >= 2 and weeks[-2] == weeks[-1] - 1:
        prior_net = frame.net.iloc[-2]
        changes = last - frame.iloc[-2]
        delta = f"{changes.net:+,.0f} contracts in one week"
        detail = (f"Since {frame.index[-2]:%b %d}, longs changed by {changes.longs:+,.0f} "
                  f"and shorts by {changes.shorts:+,.0f}.")
        explanation += f" A week earlier, they held {_futures_balance(prior_net)}."
    else:
        detail = "The preceding week’s observation is unavailable."
    st.subheader(_positioning_takeaway(last.net, prior_net))
    st.caption(f"**Positions as of {date:%B %d, %Y}** · CFTC weekly Nasdaq-100 futures")
    st.metric("Net futures contracts", f"{last.net:+,.0f}", delta=delta, delta_color="off")
    st.caption(f"{last.net_pct:+.2f}% of open interest. {detail}")
    # Preserve actual observation dates, including holiday weeks, and break the line at missing reports.
    chart = frame.assign(date=frame.index).set_index(weeks)
    chart = chart.reindex(pd.period_range(weeks[0], weeks[-1], freq="W-SUN"))
    dates = chart.date.fillna(chart.index.start_time.to_series(index=chart.index))
    positioning = chart.net_pct.set_axis(pd.DatetimeIndex(dates))
    trace = go.Scatter(
        x=positioning.index, y=positioning,
        name="Net positioning", mode="lines", line=dict(color=INDICATOR_BLUE, width=2), connectgaps=False,
        customdata=chart[["net", "longs", "shorts"]].to_numpy(),
        hovertemplate=("%{x|%Y-%m-%d}<br>Net %{y:+.2f}% of open interest"
                       "<br>Net contracts %{customdata[0]:+,.0f}<br>Long %{customdata[1]:,.0f}"
                       " · Short %{customdata[2]:,.0f}<extra></extra>"),
    )
    explanation += (" The blue line shows that balance as a share of all open contracts. "
                    "Funds sometimes hold shorts to protect stocks they already own.")
    _plot_with_sp500(trace, positioning, benchmark, "Net % of open interest",
                     "cftc_weekly_positioning_chart", explanation, window=26, period="week")
    with st.expander("How to read futures positioning"):
        st.write("A long contract gains when the Nasdaq-100 rises. A short contract gains when it falls.")
        st.write("Net contracts equal longs minus shorts. A weekly decline means funds cut longs, "
                 "added shorts, or both on net. The chart divides net contracts by total market open "
                 "interest so changes in market size also affect the percentage.")
        st.write("Reports usually cover Tuesday’s positions and arrive Friday, with delays around holidays.")
        st.caption(f"Last successful check {checked:%Y-%m-%d %H:%M} UTC · "
                   f"[CFTC positions]({cftc.SOURCE_URL}) · [Release schedule]({cftc.SCHEDULE_URL})")


def _render_equity_sensitivity(benchmark):
    history = _public_history("OFR")
    if history is None:
        return
    frame, checked = history
    date = frame["sensitivity_pct"].last_valid_index()
    last = frame.loc[date]
    if last.down == 0:
        st.subheader("The median fund broke even in the 20% stock-drop scenario")
    else:
        outcome = "loss" if last.down < 0 else "gain"
        st.subheader(f"A 20% stock drop implied a {abs(last.down):g}% fund {outcome}")
    st.caption(f"**Quarter ended {date:%B %d, %Y}** · OFR quarterly hedge fund sensitivity")
    st.metric("Implied equity sensitivity", f"{last.sensitivity_pct:.1f}%")
    st.caption("Middle estimate for the change in fund value: "
               f"{last.up:+.1f}% with equities up 20%, {last.down:+.1f}% with equities down 20%.")
    if date < frame.index[-1]:
        st.caption(f"The quarter ended {frame.index[-1]:%B %d, %Y} has an incomplete scenario pair.")
    trace = go.Scatter(
        x=frame.index, y=frame["sensitivity_pct"], mode="lines+markers", connectgaps=False,
        name="Fund sensitivity", line=dict(color=INDICATOR_BLUE, width=2), marker_size=4,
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
    _plot_with_sp500(trace, frame["sensitivity_pct"], benchmark, "Fund sensitivity",
                     "ofr_equity_sensitivity_chart", explanation, window=12, period="quarter")
    with st.expander("How the proxy is calculated"):
        st.write("Subtract the median NAV change for a 20% equity decline from the median change "
                 "for a 20% rise, then divide by the 40-percentage-point span. The result is "
                 "expressed as a percentage. The two medians can come from different funds.")
        st.write("Goldman measures beta-adjusted positions in its fundamental long/short book. "
                 "This proxy measures the response across two large shocks for a broader fund sample. "
                 "Quarter-end observations become available with a reporting lag.")
        st.caption(f"Last successful check {checked:%Y-%m-%d %H:%M} UTC · "
                   f"[OFR data and methodology]({ofr.SOURCE_URL})")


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
        st.html("""
            <style>
            .st-key-public_indicator_panels [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
                flex: 1 1 400px;
                min-width: 0;
            }
            </style>
        """)
        with st.container(key="public_indicator_panels"):
            weekly, quarterly = st.columns(2, gap="medium")
            with weekly:
                _render_weekly_positioning(benchmark)
            with quarterly:
                _render_equity_sensitivity(benchmark)
        if benchmark is not None:
            st.caption("Compare the direction of the lines over the same dates. Read the blue fund indicator "
                       "on the left scale and the gold S&P 500 return on the right. Each gold line starts "
                       "at 0% on its first close and excludes dividends. Fund reports arrive after "
                       "the dates shown. [Index closes](https://finance.yahoo.com/quote/%5EGSPC/history/)")
            st.caption("The green line compares changes in the fund indicator with S&P 500 price returns "
                       "over the same periods. Near +1 they tended to move together, near −1 they tended "
                       "to move in opposite directions, and near 0 there was little linear relationship. "
                       "It describes the window ending on each date.")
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
