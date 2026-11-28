import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import numpy as np
import os
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), "../src"))
import config
import chart_style
import price_manager
import changes_parser
from official_index_data import get_official_constituents
from methodology_utils import (
    apply_company_cap,
    build_company_views,
    canonical_company,
    expand_companies_to_tickers,
    pick_unique_fillers,
    quarterly_company_selection,
    select_companies_up_to_threshold,
)
from event_schedule import holding_periods, period_changes
from ndx_methodology import uses_2026_methodology
from simulation_pricing import (
    collapse_to_pricing_weights,
    drift_reference_weights,
    drift_weights,
    ensure_price_tickers,
    price_ticker_map,
    reprice_weights_to_reference_dates,
)

# Configuration (Loaded from config.py)

# Iterative Capping
def apply_caps(w_series, cap, total_target=1.0):
    w = w_series.copy()
    if w.sum() == 0: return w
    
    # Normalize to total_target first
    w = (w / w.sum()) * total_target
    
    for _ in range(config.MAX_CAP_ITERATIONS):
        excess = w[w > cap]
        if excess.empty: break
        
        surplus = (excess - cap).sum()
        w[w > cap] = cap
        
        others = w[w < cap]
        if others.empty: break
        
        # Redistribute surplus
        w[w < cap] = others + (surplus * others / others.sum())
    
    # Validation Check
    if (w > cap + 0.001).any():
        print(f"Warning: Capping failed to converge for some stocks > {cap}")
    if abs(w.sum() - total_target) > 0.001:
         print(f"Warning: Weights sum to {w.sum():.4f}, expected {total_target}")
         
    return w


def select_standard_companies(company_weights, company_cum_weights, current_companies, is_annual_recon):
    """Constituent Selection Process: 47% at the December reconstitution, 50% buffer otherwise."""
    if is_annual_recon or not current_companies:
        selected = select_companies_up_to_threshold(company_weights, config.MEGA2_TARGET_THRESHOLD)
        if not selected and not company_weights.empty:
            selected = [company_weights.index[0]]
        return selected
    return quarterly_company_selection(
        company_weights,
        company_cum_weights,
        current_companies,
        config.MEGA2_BUFFER_THRESHOLD,
    )


def add_minimum_securities(universe, selected_tickers):
    """Minimum Security Rule: highest-weighted remaining securities, one per issuer, up to nine."""
    needed = config.MEGA2_MIN_CONSTITUENTS - len(selected_tickers)
    selected_companies = list(dict.fromkeys(canonical_company(t) for t in selected_tickers))
    return pick_unique_fillers(universe, selected_tickers, selected_companies, needed)


def weight_constituents(subset, standard_tickers):
    """Constituent Weighting Process plus the Minimum Security Weighting Process.

    Standard constituents are company-weighted under the 30% cap. When the
    Minimum Security Rule added securities, the standard group is allocated 99%
    and the additions share the remaining 1% equally.
    """
    standard = subset[subset["Ticker"].isin(standard_tickers)]
    additions = subset[~subset["Ticker"].isin(standard_tickers)]["Ticker"].tolist()
    weights = apply_company_cap(standard, config.MEGA2_SINGLE_STOCK_CAP, total_target=1.0)
    if not additions:
        return weights
    if weights.empty:
        return pd.Series(1.0 / len(additions), index=additions)
    addition_weight = config.MEGA2_MIN_SECURITY_WEIGHT
    return pd.concat([
        weights * (1.0 - addition_weight),
        pd.Series(addition_weight / len(additions), index=additions),
    ])


def backtest():
    print("Loading data...")
    if not os.path.exists(config.WEIGHTS_FILE):
        print(f"Error: {config.WEIGHTS_FILE} not found.")
        return
        
    weights_df = ensure_price_tickers(pd.read_csv(config.WEIGHTS_FILE))
    weights_df['Date'] = pd.to_datetime(weights_df['Date'])
    
    # Get all tickers needed
    tickers = weights_df[weights_df['IsMapped'] == True]['PriceTicker'].unique().tolist()
    
    # Add Tickers from Changes File
    changes_df = changes_parser.load_changes()
    if not changes_df.empty:
        added_tickers = changes_df['Added Ticker'].dropna().unique().tolist()
        tickers.extend(added_tickers)
        
    tickers = list(set(tickers))
    
    if config.BENCHMARK_TICKER not in tickers:
        tickers.append(config.BENCHMARK_TICKER)
        
    print(f"Fetching prices for {len(tickers)} tickers...")
    start_date = weights_df['Date'].min().strftime('%Y-%m-%d')
    
    data = price_manager.get_price_data(tickers, start_date)
    
    if data is None or data.empty:
        print("Data fetch failed.")
        return
        
    data.index = pd.to_datetime(data.index)
    print(f"Data Shape: {data.shape}")

    # Selection and weighting use the parent's new weights as of the Rebalance
    # Reference Date, repriced from raw closes.
    raw_prices = price_manager.get_price_data(tickers, start_date, adjust_prices=False)
    raw_prices.index = pd.to_datetime(raw_prices.index)
    weights_df = reprice_weights_to_reference_dates(
        weights_df,
        raw_prices,
        data,
        is_reference_valued=uses_2026_methodology,
    )

    # Simulation Variables
    sessions = data.index
    periods = holding_periods(sessions, weights_df['Date'].unique())
    closes = data.ffill()

    def prior_month_end(date):
        """Replacement Policy reference date: the prior month-end session."""
        month_start = pd.Timestamp(date).to_period("M").start_time
        prior = sessions[sessions < month_start]
        return prior[-1] if len(prior) else sessions[0]

    def close_at(date):
        return closes.loc[:date].iloc[-1]

    def replace_to_minimum(q_weights, standard_tickers, removed, effective_date, change_session):
        """Replacement Policy after a deletion leaves fewer than nine securities.

        The standard constituents are kept and the Minimum Security Rule refills
        the index, both from base-universe weights as of the prior month-end.
        NDX additions since the rebalance have no reconstructed weight and are
        not considered.
        """
        reference = prior_month_end(effective_date)
        rebalance_reference = pd.to_datetime(q_weights["ReferenceDate"]).dropna()
        rebalance_reference = (
            rebalance_reference.iloc[0] if not rebalance_reference.empty else q_weights["Date"].iloc[0]
        )
        universe = q_weights[~q_weights["Ticker"].isin(removed)]
        universe = universe[universe["PriceTicker"].isin(data.columns)]
        universe_map = price_ticker_map(universe)
        reference_weights = drift_weights(
            universe.set_index("Ticker")["Weight"],
            universe_map,
            close_at(rebalance_reference),
            close_at(reference),
        )
        universe = universe.assign(Weight=universe["Ticker"].map(reference_weights))
        kept = [t for t in standard_tickers if t in reference_weights.index]
        additions = add_minimum_securities(universe, kept)
        for t in additions:
            print(f"      Minimum Security addition: {t}")
        subset = universe[universe["Ticker"].isin(kept + additions)]
        weights = weight_constituents(subset, kept)
        # Set at the reference date, then drifted with fixed shares to the
        # close the replacement takes effect at.
        weights = drift_weights(weights, universe_map, close_at(reference), close_at(change_session))
        return weights, price_ticker_map(subset)

    mega_values = pd.Series(index=data.index, dtype=float)
    sim_start = periods[0][2]  # First trading day on or after first weights date
    mega_values.loc[sim_start] = 100.0  # Index base 100
    current_value = 100.0
    
    # Store constituents count
    constituents_history = []
    current_companies = []  # Standard selection at the company level
    standard_tickers = []  # Standard constituents; the rest are Minimum Security additions
    
    print("Simulating NDX Mega 2.0 strategy...")

    held_w = None  # Drifted portfolio at the end of the previous period (carry-forward)
    held_price_tickers = None
    prev_top5 = None  # Track last known good top-5 for composition quality gate

    for i, (start_dt, end_dt, sim_from, sim_to) in enumerate(periods):
        # The first event is the strategy inception close; every later event
        # trades at the close before its effective date. The newest event is
        # held through the last available session (end_dt is None).

        # 1. Selection Phase (At rebalance date start_dt)
        q_weights = weights_df[weights_df['Date'] == start_dt].copy()

        # Sort by Weight Descending
        q_weights = q_weights.sort_values(by='Weight', ascending=False)
        q_weights['CumWeight'] = q_weights['Weight'].cumsum()

        is_annual_recon = (start_dt.month == 12)

        # Data quality gate: flag quarters where top-5 changed too drastically
        # compared to last known good quarter (catches stale/distorted filing data).
        current_top5 = set(q_weights.head(5)['Ticker'].tolist())
        carry_forward = prev_top5 is not None and len(current_top5 & prev_top5) < 2

        if carry_forward:
            overlap = len(current_top5 & prev_top5)
            if held_w is None:
                print(f"  Q {start_dt.date()}: DISTORTED weights (overlap={overlap}/5) — no previous portfolio, skipping")
                continue
            print(f"  Q {start_dt.date()}: DISTORTED weights (overlap={overlap}/5 with prev) — carrying forward")
            # Keep holding the drifted portfolio: no rebalance this quarter.
            final_weights = held_w.copy()
            current_price_tickers = held_price_tickers.copy()
            is_min_security_triggered = False
            entry_type = "CarryFwd"
        else:
            official_tickers = get_official_constituents("NDXMEGA2", start_dt)
            _, company_weights, company_cum_weights, company_tickers = build_company_views(q_weights)
            standard_companies = select_standard_companies(
                company_weights,
                company_cum_weights,
                current_companies,
                is_annual_recon,
            )
            priced = q_weights[q_weights['PriceTicker'].isin(data.columns)]
            priced_tickers = set(priced['Ticker'])

            if official_tickers:
                # Official membership fixes the constituents. The selection rules
                # still identify Minimum Security additions, which share 1%.
                official_set = set(official_tickers)
                standard_companies = [
                    company for company in standard_companies
                    if official_set.intersection(company_tickers.get(company, []))
                ]
                ranked = priced[priced['Ticker'].isin(official_set)]
                selected_tickers = ranked['Ticker'].tolist()
            else:
                selected_tickers = None

            standard_tickers = [
                t for t in expand_companies_to_tickers(standard_companies, company_tickers)
                if t in priced_tickers and (selected_tickers is None or t in selected_tickers)
            ]
            if selected_tickers is None:
                selected_tickers = standard_tickers + add_minimum_securities(priced, standard_tickers)

            # Update current standard constituents
            current_companies = standard_companies.copy()

            mega_subset = q_weights[q_weights['Ticker'].isin(selected_tickers)].copy()
            if mega_subset.empty:
                print(f"Warning: No selection for {start_dt}")
                continue

            is_min_security_triggered = len(mega_subset) > len(standard_tickers)
            final_weights = weight_constituents(mega_subset, standard_tickers)

            # Validation of Final Weights
            if abs(final_weights.sum() - 1.0) > 0.001:
                print(f"CRITICAL: Final weights for {start_dt} sum to {final_weights.sum():.4f}")

            # Weights are set at the Reference Date; the fixed index shares then
            # drift with prices until the rebalance takes effect.
            final_weights = drift_reference_weights(
                final_weights,
                mega_subset.drop_duplicates("Ticker").set_index("Ticker")["DriftRatio"],
            )
            current_price_tickers = price_ticker_map(mega_subset)
            if i == 0:
                # Inception trades at its own close, one session after the close
                # the reference weights were drifted to.
                inception_closes = data.loc[:sim_from].ffill()
                if len(inception_closes) >= 2:
                    final_weights = drift_weights(
                        final_weights,
                        current_price_tickers,
                        inception_closes.iloc[-2],
                        inception_closes.iloc[-1],
                    )
            prev_top5 = current_top5
            entry_type = "Recon" if is_annual_recon else "Rebal"

        # Stats Log
        constituents_history.append({
            "Date": start_dt,
            "Count": len(final_weights),
            "Top": final_weights.idxmax() if not final_weights.empty else "N/A",
            "BufferRule": is_min_security_triggered,
            "Type": entry_type,
            "Tickers": "|".join(final_weights.index),
            "Weights": "|".join([f"{w:.6f}" for w in final_weights]),
            "PriceTickers": "|".join(
                collapse_to_pricing_weights(
                    final_weights,
                    current_price_tickers,
                    data.columns,
                ).index
            ),
        })

        # 3. Perf Simulation (Event-Driven)
        # Change dates are effective dates: each applies after the prior close.
        opening_changes, quarter_changes = period_changes(
            changes_parser.get_changes_between(start_dt, end_dt if end_dt is not None else sim_to),
            sessions,
            sim_from,
            sim_to,
        )

        removed_this_quarter = set()

        def apply_changes(curr_w, current_price_tickers, standard_tickers, changes, session):
            # Deletions are not replaced unless the count falls below the
            # minimum, when the Replacement Policy refills the index.
            dropped_any = False
            for _, row in changes.iterrows():
                removed = row.get('Removed Ticker')
                if pd.notna(removed):
                    removed_this_quarter.add(removed)
                if pd.notna(removed) and removed in curr_w.index:
                    print(f"  [Event {session.date()}] Dropping {removed}")
                    curr_w = curr_w.drop(removed)
                    dropped_any = True

            if dropped_any:
                standard_tickers = [t for t in standard_tickers if t in curr_w.index]
                if len(curr_w) < config.MEGA2_MIN_CONSTITUENTS and entry_type != "CarryFwd":
                    print(f"    Count fell to {len(curr_w)}. Applying the Replacement Policy...")
                    curr_w, current_price_tickers = replace_to_minimum(
                        q_weights,
                        standard_tickers,
                        removed_this_quarter,
                        changes['Date'].iloc[0],
                        session,
                    )

            if curr_w.sum() > 0:
                curr_w = curr_w / curr_w.sum()
            else:
                print(f"  Warning: Portfolio empty after drops on {session.date()}")
            return curr_w, current_price_tickers, standard_tickers

        curr_w, current_price_tickers, standard_tickers = apply_changes(
            final_weights.copy(), current_price_tickers, standard_tickers, opening_changes, sim_from
        )

        # Build timeline
        timeline = sorted({sim_from, sim_to, *quarter_changes['Session']})
        
        for k in range(len(timeline) - 1):
            sub_start = timeline[k]
            sub_end = timeline[k+1]
            
            if sub_start >= sub_end: continue
            
            try:
                pricing_w = collapse_to_pricing_weights(
                    curr_w,
                    current_price_tickers,
                    data.columns,
                )
                if pricing_w.empty:
                    continue
                # Slice logic [sub_start, sub_end]
                price_slice = data.loc[sub_start:sub_end, pricing_w.index]
                if price_slice.empty: continue
                
                price_slice = price_slice.ffill()
                
                p_start = price_slice.iloc[0]
                valid_mask = (p_start > 0) & (p_start.notna())
                
                if not valid_mask.all():
                    valid_tkrs = valid_mask.index[valid_mask].tolist()
                    pricing_w = pricing_w[valid_tkrs]
                    if pricing_w.sum() > 0:
                        pricing_w = pricing_w / pricing_w.sum()
                    p_start = p_start[valid_tkrs]
                    price_slice = price_slice[valid_tkrs]
                
                if pricing_w.empty: continue
                
                shares = (pricing_w * current_value) / p_start
                daily_vals = price_slice.dot(shares)
                
                mega_values.loc[daily_vals.index] = daily_vals
                current_value = daily_vals.iloc[-1]

                # Index shares are fixed between events, so weights drift with
                # prices instead of resetting to the quarter's targets.
                curr_w = drift_weights(
                    curr_w,
                    current_price_tickers,
                    price_slice.iloc[0],
                    price_slice.iloc[-1],
                )
                
            except Exception as e:
                print(f"Error simulating sub-period {sub_start} to {sub_end}: {e}")

            # --- Handle Logic at Event Date (sub_end) ---
            if sub_end != sim_to:
                curr_w, current_price_tickers, standard_tickers = apply_changes(
                    curr_w,
                    current_price_tickers,
                    standard_tickers,
                    quarter_changes[quarter_changes['Session'] == sub_end],
                    sub_end,
                )

        held_w = curr_w
        held_price_tickers = current_price_tickers

    mega_values = mega_values.dropna()
    
    plot_year_range = f"{mega_values.index.min().year}-{mega_values.index.max().year}"

    # Comparison
    if config.BENCHMARK_TICKER in data.columns:
        benchmark_data = data[config.BENCHMARK_TICKER].reindex(mega_values.index)
        
        # Determine first valid index for scaling
        first_valid_idx = benchmark_data.first_valid_index()
        if first_valid_idx:
            initial_val = benchmark_data.loc[first_valid_idx]
            if pd.notna(initial_val) and initial_val != 0:
                benchmark_curve = (benchmark_data / initial_val) * 100
                
                # Fill NaNs before the first valid index with 100 (flat start)
                benchmark_curve = benchmark_curve.fillna(100)
                
                # Apply Styling
                chart_style.apply_style()
                
                plt.figure(figsize=(14, 8))
                ax = plt.gca()
                
                plt.plot(mega_values.index, (mega_values / mega_values.iloc[0]) * 100, label='NDX Mega 2.0 (Simulated)', linewidth=2.5)
                plt.plot(benchmark_curve.index, benchmark_curve, label=f"{config.BENCHMARK_TICKER} (Total Return)", color='black', alpha=0.6, linestyle='--')
                
                plt.title(f'NDX Mega 2.0 Strategy vs Nasdaq-100 ({plot_year_range})')
                plt.yscale('log')
                plt.legend()
                
                chart_style.format_date_axis(ax)
                chart_style.format_y_axis(ax, log=True)
                chart_style.add_watermark(ax, "NDX Mega 2.0")
                
                out_img = os.path.join(config.RESULTS_DIR, "charts", "ndx_mega2_backtest.png")
                plt.savefig(out_img, dpi=300, bbox_inches='tight')
                print(f"Chart saved to {out_img}")
                
                tot_ret_mega = (mega_values.iloc[-1] / mega_values.iloc[0]) - 1
                final_bench = benchmark_curve.iloc[-1]
                print(f"Total Return Mega 2.0: {tot_ret_mega:.2%}")
                print(f"Total Return {config.BENCHMARK_TICKER}: {final_bench - 100:.2f}%")
            else:
                 print(f"Warning: Benchmark {config.BENCHMARK_TICKER} has 0 or NaN initial value.")
        else:
            print(f"Warning: Benchmark {config.BENCHMARK_TICKER} has NO valid data.")
    else:
        print(f"Warning: Benchmark ticker {config.BENCHMARK_TICKER} not found in price data.")
        
        # If no benchmark, still plot the mega_values
        chart_style.apply_style()
        plt.figure(figsize=(14, 8))
        ax = plt.gca()
        plt.plot(mega_values.index, (mega_values / mega_values.iloc[0]) * 100, label='NDX Mega 2.0 (Simulated)', linewidth=2.5)
        plt.title(f'NDX Mega 2.0 Strategy ({plot_year_range})')
        plt.yscale('log')
        plt.legend()
        
        chart_style.format_date_axis(ax)
        chart_style.format_y_axis(ax, log=True)
        chart_style.add_watermark(ax, "NDX Mega 2.0")
        
        out_img = os.path.join(config.RESULTS_DIR, "charts", "ndx_mega2_backtest.png")
        plt.savefig(out_img, dpi=300, bbox_inches='tight')
        print(f"Chart saved to {out_img}")
        
        tot_ret_mega = mega_values.iloc[-1] / mega_values.iloc[0] - 1
        tot_ret_ndx = ndx.iloc[-1] / ndx.iloc[0] - 1
        print(f"Total Return Mega 2.0: {tot_ret_mega:.2%}")
        print(f"Total Return NDX:      {tot_ret_ndx:.2%}")
        
    # Save Constituents History
    pd.DataFrame(constituents_history).to_csv(os.path.join(config.RESULTS_DIR, "ndx_mega2_constituents.csv"), index=False)
        
    # Save Daily Data for Testfol
    output_path = os.path.join(config.BASE_DIR, "..", "NDXMEGA2SIM.csv")
    mega_values.name = "Close"
    mega_values.to_csv(output_path, header=True, index_label="Date")
    print(f"Saved NDXMEGA2SIM data to {output_path}")

if __name__ == "__main__":
    backtest()
