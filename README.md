# Testfol Margin Stresser

[Open the live Streamlit app](https://testfol-marginstresser.streamlit.app/)

Testfol Margin Stresser is a portfolio research workbench for leveraged backtests, margin stress testing, tax-aware rebalancing, Nasdaq index reconstruction, and long-horizon risk analysis. It combines Testfol-compatible return conventions with a local daily engine so portfolios can still run when the remote API is unavailable.

> This project is for research and education. It is not investment, tax, accounting, or legal advice.

## Highlights

- **Hybrid execution:** use the Testfol API when available, with automatic failover to the local shadow engine.
- **Multi-provider prices:** Polygon.io when configured, then per-ticker yfinance fallback.
- **Leveraged ticker modeling:** daily-reset leverage, historical Fed Funds financing, implementation spreads, expenses, caps, and funding-reference overrides.
- **Margin stress testing:** fixed, variable, and tiered rates; Actual/360 interest; maintenance requirements; portfolio-margin comparisons; withdrawals; and margin calls.
- **Tax-aware simulation:** FIFO tax lots, proportional basis recovery, short- versus long-term gains, federal and state taxes, Section 1256 treatment, and collectibles treatment.
- **Nasdaq research:** reconstructed NDX, NDXMEGA, NDXMEGA2, and NDX30 histories; dynamic annual constituent strategies; and the QQUP realized-tracker simulation.
- **Analysis tools:** benchmark-relative metrics, drawdowns, rolling statistics, return heatmaps, rebalancing analysis, Monte Carlo paths, portfolio X-Ray, moving averages, and Weinstein stages.
- **Research utilities:** an asset-class periodic table and an NDX-100 scanner for 200-day SMA and 200-week WMA breaches.
- **Preset catalog:** 28 categorized portfolios spanning core NDXMEGA, diversified, leveraged, single-asset, and experimental strategies.

## Quick Start

```bash
git clone https://github.com/Acelogic/Testfol-MarginStresser.git
cd Testfol-MarginStresser

python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python -m streamlit run testfol_charting.py --server.port 8501
```

The Streamlit app will be available at `http://localhost:8501`. The requirements pin
Streamlit 1.64.0; use the activated project environment so an older global install
does not launch the app. The local upgrade was verified with Python 3.12.

To launch both the optional FastAPI backend and Streamlit frontend:

```bash
python run.py
```

This starts FastAPI on port `8100` and Streamlit on port `8501`.

To verify the Streamlit interface after dependency updates:

```bash
python scripts/verify_streamlit_upgrade.py --output artifacts/streamlit-upgrade/app-smoke.json
```

This runs the full app with local fixture data, checks a real local backtest and
all eight result views, and saves repeatable JSON evidence. It does not replace
browser layout checks or live API verification.

### Optional Credentials

The local engine and yfinance fallback work without Testfol or Polygon credentials. Export only the services you want to use:

```bash
export POLYGON_API_KEY="..."
export TESTFOL_API_KEY="..."

# Alternatively, allow the app to obtain a Testfol session:
export TESTFOL_EMAIL="..."
export TESTFOL_PASSWORD="..."
```

| Variable | Purpose |
|---|---|
| `POLYGON_API_KEY` | Enables Polygon (Massive) as the first standard-price provider. The price provider also reads this key from a project-root `.env` file, which Git ignores. Restart the app after adding the key. |
| `TESTFOL_API_KEY` | Supplies an existing Testfol bearer token. |
| `TESTFOL_EMAIL` / `TESTFOL_PASSWORD` | Optional Testfol sign-in credentials when no token is supplied. |
| `TESTFOL_DEBUG` | Enables additional local-engine diagnostic output. |
| `NDX_DATA_SOURCE` | Selects the NDX reconstruction provider (`yfinance`, `stooq`, or `polygon`). Prefer the rebuild CLI flags below. |

## Using the App

The primary entry point is [`testfol_charting.py`](testfol_charting.py). The sidebar exposes the Simulator, documentation, and changelog. Inside the simulator, strategy configuration is divided into six tabs:

| Tab | What it controls |
|---|---|
| **Portfolio** | One or more portfolios, allocations, presets, cash flows, comparisons, and rebalance rules. |
| **Margin & Financing** | Starting debt or cash, borrowing-rate model, withdrawals, maintenance requirements, and tax-payment funding. |
| **Asset Explorer** | Annual asset-class performance rankings and filters. |
| **Indicators** | Weekly Nasdaq-100 leveraged-fund futures positioning from CFTC alongside quarterly hedge fund equity sensitivity from OFR. A second view supports Goldman Sachs net leverage via Marquee, dated CSV or an estimated chart history. |
| **NDX Scanner** | Current Nasdaq-100 moving-average scans, breach history, rankings, and quick loading into a portfolio. |
| **Settings** | Tax assumptions, chart behavior, portfolio margin, and advanced simulation options. |

Completed backtests expose these result views:

- Chart and margin/equity overlays
- Returns analysis and fresh-start calendar returns
- Rebalancing trades and composition
- Federal and state tax analysis
- Portfolio X-Ray
- Historical-bootstrap Monte Carlo
- Debug and provider logs
- Withdrawal history

Standalone HTML reports can be downloaded from the app after a run.

### Indicators data source

The default view checks two public feeds hourly while the app is open. Both work without credentials.

Each panel leads with the takeaway and report date. The panels stack weekly first when there is less than 400 pixels per chart. Each chart overlays the blue fund indicator (left scale) and the gold S&P 500 price return (right scale) on the same dates and labels its benchmark window. The benchmark uses daily index closes (`^GSPC`), rebased to 0% at the first available close in that window. It extends to the latest available completed session. The indicator ends at its latest reported observation. The overlay shows when the series moved together or apart. [Index price history](https://finance.yahoo.com/quote/%5EGSPC/history/)

The green line beneath each overlay shows rolling Pearson correlation. It pairs the change in the blue indicator, in percentage points, with the S&P 500 price return between the same two report dates. Each endpoint uses the last NYSE trading session on or before the observation date. The weekly window requires 26 consecutive pairs and the quarterly window requires 12. Missing observations or required closes break the window. A constant input leaves the coefficient undefined. A positive reading means larger indicator changes tended to coincide with higher returns. A negative reading means they tended to coincide with lower returns. Readings near zero indicate little linear relationship over that window.

**CFTC weekly positioning** uses the Leveraged Funds category from the Traders in Financial Futures, Futures Only report for Nasdaq-100 Consolidated (CME market code `20974+`). The headline shows longs minus shorts in contracts and the change since the preceding reporting week. The chart shows up to 104 reports, scaling each net position by its own week’s total open interest. Spreading positions offset in net contracts. Funds may use these futures to hedge other holdings. The report usually covers Tuesday positions released Friday, with holiday exceptions. [CFTC dataset](https://publicreporting.cftc.gov/Commitments-of-Traders/TFF-Futures-Only/gpe5-46if) · [Release schedule](https://www.cftc.gov/MarketReports/CommitmentsofTraders/ReleaseSchedule/index.htm)

**OFR equity sensitivity** uses the public U.S. Office of Financial Research API. OFR publishes quarterly SEC Form PF data with a lag. The chart displays each quarter on its observation date, so it is suitable for studying exposure and would require release dates for a historical trading signal. [OFR chart and methodology](https://www.financialresearch.gov/hedge-fund-monitor/categories/risk-management/chart-58/) · [OFR API](https://www.financialresearch.gov/hedge-fund-monitor/api-specs/api-full-multi/)

The proxy takes the median change in fund net assets under a +20% equity shock (`FPF-ALLQHF_EQUP20P_P50`) and subtracts the median change under a −20% shock (`FPF-ALLQHF_EQDOWN20P_P50`). Divide that difference by 40 and multiply by 100 to express the sensitivity as a percentage. Both observations must belong to the same quarter. The sample spans qualifying hedge funds across strategies, and the two medians can represent different funds.

**Goldman net leverage** is available from the indicator selector.

The chart posted by @TheRonnieVShow on November 28, 2026 matches the reported levels of Goldman Sachs Prime Services’ **global fundamental long/short beta-adjusted net leverage**. The post omits a vendor identifier. Reporting on Goldman’s book puts this measure at 48.2% on November 19 and its trailing-year high at 84.6%. Goldman distributes prime brokerage leverage history through Marquee to entitled clients. [Reported levels](https://www.gmt8press.com/content/detail/455028) · [Goldman Prime Services report on data access](https://reports.parwalscloud.synology.me/reports/GS%20-%20Prime%20Services%20Europe%20Monthly_%20April%202026_May_2026.pdf) · [Marquee Data Catalog](https://marquee.gs.com/s/developer/datasets)

With an entitled Marquee application, set the following on the Streamlit server using environment variables, the local ignored `.env`, or root-level Streamlit Cloud secrets. For a publicly hosted app, confirm that your agreement covers displaying the series to its audience. [Goldman authentication](https://developer.gs.com/docs/gsquant/authentication/gs-session/) · [Goldman dataset query guide](https://developer.gs.com/docs/gsquant/data/data-environment/datasets/)

| Setting | Value |
| --- | --- |
| `GS_CLIENT_ID`, `GS_CLIENT_SECRET` | Credentials of an entitled Marquee application with the `read_product_data` scope. |
| `GS_PRIME_DATASET`, `GS_PRIME_FIELD` | The date-based dataset ID and numeric measure from the entitled catalog entry for beta-adjusted net leverage. |
| `GS_PRIME_WHERE` | JSON object of the catalog dimensions that select the global fundamental long/short book and measure. Use `{}` only for a dataset already restricted to that series. |
| `GS_PRIME_UNITS` | `percent` when the API returns 48 for 48%, or `fraction` when it returns 0.48. |

The tab queries observations from January 2022 on opening and rechecks hourly while the app session is open. It shows the latest observation date and the time of the API check. During a temporary outage the open session can display its last successful reading with a warning. With no feed available, the chart shows monthly estimates digitized from the posted image and rounded to whole percentage points. Uploading a CSV with `date` (YYYY-MM-DD) and `net_exposure_pct` (48 means 48%) overrides the display for that session. Clearing it restores the automatic source selection.

## Presets and Ticker Syntax

Presets live in [`data/presets.json`](data/presets.json) and are grouped into:

- Core NDXMEGA
- Classic & Diversified
- Leveraged Strategies
- Single Asset & Proxies
- Research & Experimental

The local engine understands Testfol-style query modifiers:

| Modifier | Meaning | Example |
|---|---|---|
| `?L=X` | Daily-reset leverage with financing on the additional exposure. | `SPY?L=2` |
| `?E=X` | Annual operating expense ratio in percent. | `QQQ?E=0.20` |
| `?D=X` | Legacy annual-drag alias. | `SPY?D=0.50` |
| `?UE=X` | Annualized underlying-return adjustment before leverage and caps. | `SPY?UE=1` |
| `?CU=X&CL=Y` | Upper and lower daily underlying-return caps. | `SPY?CU=2&CL=-2` |
| `?SW=X&SP=Y` | Swap-exposure and financing-spread overrides. | `SPY?L=2&SW=1&SP=0.50` |
| `?FR=X` | Funding reference such as `EFFRX`, `CASHX`, `TBILL`, or a FRED `DGS*` series. | `SPY?L=2&FR=DGS3MO` |

Dynamic Nasdaq tickers such as `NDX_TOP2_ANN`, `NDX_TOP8_ANN`, and `NDXMEGA_TOP8_ANN` select constituents using the membership and weights known at each rebalance. They support leverage, automatic per-company expense ratios, and equal-, cap-, or rank-based weighting. See the [User Guide](docs/user_guide.md#dynamic-nasdaq-rotation-tickers) for the complete syntax and bias controls.

### QQUPSIM Versus Theoretical NDXMEGA 2x

`QQUPSIM` is a realized-tracker series designed to approximate the traded QQUP product across its full history:

1. Reconstructed NDXMEGA **total-return** history before an official index series is available.
2. Official `NASDAQNDXMEGAT` total-return index returns after the first common anchor.
3. Daily 2x index returns before the fund starts trading. At each modeled close, financing accrues through the next exchange session at `1.10 × (DFF + 1.30%) × calendar days / 360`. The fund expense accrues at `0.95% × calendar days / 365`. The first price sets the starting level.
4. Actual adjusted QQUP returns once the fund begins trading, without deducting its expense ratio a second time. The Polygon path reinvests each USD cash distribution at the ex-dividend date's closing price using split-adjusted prices and payouts. The yfinance path uses its adjusted close.

Run `.venv/bin/python scripts/compare_qqup_total_returns.py --end YYYY-MM-DD --output-dir /tmp/qqup` to compare the app's live Polygon and yfinance paths with ProShares NAV total return. Add `--replay` to exercise the Polygon calculation with published Nasdaq closes and ProShares distributions. Each run saves source inputs, daily levels on common trading dates, and a summary.

The total-return base matches how ProShares' 2x funds actually perform: from 2006 to 2026, a 2x total-return model tracks QLD within -0.31%/yr and SSO within -0.07%/yr, while a 2x price-return model misses by +1.8%/yr and +3.8%/yr (the funds earn the index dividends through their swaps and holdings). The 1.30% spread is fitted to QQUP's own record against `NASDAQNDXMEGAT`; QQUP carries about 0.7%/yr more financing friction than QLD over the same window.

Use `NDXMEGASIM?L=2&E=0.95` for the theoretical leveraged index with Testfol's default `SP=0.40`; it runs about 1%/yr ahead of QQUP's realized costs.

### NDXMEGASPLIT with expenses

The `NDXMEGASPLIT (w/ ERs)` preset holds 60% `QQUPSIM`, 20% gold (`GLDSIM?E=0.40`), 15% international stocks (`VXUSSIM?E=0.05`), and 5% in a daily 3× Nasdaq-100 proxy (`QQQSIM?L=3&E=0.82`). It rebalances at the first trading close each January. QQUP targets twice the daily return of the companies that make up roughly the largest 45% of Nasdaq-100 index weight. The number of companies varies. Together, the two leveraged holdings give the portfolio about 135% Nasdaq-linked daily exposure at rebalance (`60% × 2 + 5% × 3`). [Nasdaq index methodology](https://indexes.nasdaq.com/docs/NDXMEGA%20Methodology.pdf)

The January 1, 2004 through November 27, 2026 backtest grew $10,000 to **$1,079,118** before investor taxes. January 1 was a market holiday. The app uses the December 31 close as its starting value and includes the January 2 return. The comparison below changes only the allocation of the remaining 35%. QQUP returns before June 2025 and international stock returns before VXUS launched in 2011 use historical proxies. [ProShares QQUP](https://www.proshares.com/our-etfs/leveraged-and-inverse/qqup) · [Vanguard VXUS factsheet](https://institutional.vanguard.com/assets/corp/fund_communications/pdf_publish/us-products/fact-sheet/F3369.pdf)

| Allocation of the remaining 35% | Pre-tax CAGR | Maximum drawdown |
|---|---:|---:|
| 20% gold / 15% international stocks (preset) | 22.67% | −68.17% |
| 25% gold / 10% international stocks | 23.00% | −65.78% |
| 20% gold / 15% U.S. consumer staples (XLP) | 23.44% | −64.30% |

International stocks diversify exposure across countries, but can fall alongside U.S. stocks in a global selloff. Between the preset's November 6, 2007 peak and March 9, 2009 trough, GLD gained 11.2%, the international proxy fell 60.6%, and XLP fell 29.2%. Across monthly total returns from February 2011 through October 2026, correlation with QQQ was 0.73 for VXUS, 0.42 for XLP, and 0.11 for GLD. Gold also has limits as a short-term inflation hedge. [Research on gold and inflation](https://www.nber.org/papers/w18706)

The 35% allocation can shrink between rebalances. By November 19, 2021, gold and international stocks together accounted for only 21.1% of the portfolio, just before a 52.8% drawdown.

To reproduce the table, load the preset in the **Portfolio** tab. Set the dates above, starting value to $10,000, cash flow to $0, and **Re-invest Divs** on. For each alternative, load another copy and edit the gold and international rows. For the staples variant, replace the entire international ticker with `XLP` at 15%. Select **Run Backtest** and compare **Gross CAGR** and **Max Drawdown**. The XLP row uses yfinance dividend-adjusted prices. To reproduce it, launch with yfinance as the standard-price provider (omit `POLYGON_API_KEY` from the environment and project `.env`). A provider with shorter XLP history shifts every portfolio in the same run to a later common start.

## Architecture

```mermaid
flowchart LR
    UI["Streamlit UI\ntestfol_charting.py"] --> ORCH["Backtest orchestrator"]
    UI --> API["Optional local FastAPI"]
    API --> ORCH

    ORCH --> TF["Testfol API"]
    ORCH --> LOCAL["Local shadow engine"]
    ORCH -. failover .-> LOCAL

    LOCAL --> DS["Data service"]
    DS --> CSV["SIM and reconstructed CSVs"]
    DS --> PROVIDERS["Polygon.io to yfinance provider chain"]
    DS --> FRED["FRED rates and official indexes"]

    SEC["SEC index-fund holdings"] --> REBUILD["NDX reconstruction pipeline"]
    NASDAQ["Official Nasdaq membership and methodology"] --> REBUILD
    ARCHIVES["Free historical price archives"] --> REBUILD
    REBUILD --> CSV

    LOCAL --> TAX["FIFO tax-lot ledger"]
    LOCAL --> RESULTS["Charts, metrics, reports, and Monte Carlo"]
```

### Key Modules

| Location | Responsibility |
|---|---|
| [`testfol_charting.py`](testfol_charting.py) | Main Streamlit entry point and API/in-process routing. |
| [`app/core/backtest_orchestrator.py`](app/core/backtest_orchestrator.py) | Chooses API or local execution and handles failover. |
| [`app/core/shadow_backtest.py`](app/core/shadow_backtest.py) | Daily local backtest, rebalancing, cash flows, leverage, and FIFO tax lots. |
| [`app/services/data_service.py`](app/services/data_service.py) | Resolves standard tickers, SIM aliases, official-index splices, and QQUPSIM. |
| [`app/services/price_providers.py`](app/services/price_providers.py) | Polygon.io and yfinance provider abstraction with per-ticker fallback. |
| [`app/services/testfol_api.py`](app/services/testfol_api.py) | Remote Testfol requests and USD margin simulation. |
| [`app/core/tax_library.py`](app/core/tax_library.py) | Federal and state tax calculations and historical tax data. |
| [`app/ui/results/`](app/ui/results/) | Result rendering, taxes, Monte Carlo, withdrawals, and debugging. |
| [`data/ndx_simulation/`](data/ndx_simulation/) | NDX holdings, membership, pricing, reconstruction, validation, and backtest scripts. |

The disk cache in [`app/common/cache.py`](app/common/cache.py) uses HMAC signing and versioned keys. Backtest results are invalidated when their inputs or local reconstruction files change.

## Modeling Notes

### Margin

USD margin is modeled as a separate liability ledger. Interest accrues for every elapsed calendar day on an Actual/360 basis and is posted to principal monthly:

```text
daily interest = settled loan × annual rate / 360
```

Variable-rate simulations use historical Fed Funds plus a configurable spread. Tiered mode applies blended borrowing tiers. Maintenance and portfolio-margin usage are evaluated separately from portfolio market value.

### Tax Lots

The shadow engine uses FIFO accounting. Every purchase creates a dated lot with quantity and basis. Partial sales recover the proportional basis of the shares sold, and only the realized gain is taxable. The tax layer distinguishes short- and long-term gains and includes special handling for Section 1256 contracts and long-term collectibles.

Historical tax simulation is an approximation, not tax-preparation software. The model cannot reproduce every taxpayer-specific election, deduction, carryforward, wash-sale adjustment, or change in law.

### Synthetic Leverage

Synthetic `?L` tickers reset leverage daily. Financing is charged separately from the explicit expense ratio using historical DFF when available and a documented fallback when it is not. This produces path dependence and volatility drag; it is not equivalent to multiplying cumulative returns by the leverage factor.

See [Methodology](docs/methodology.md) for the formulas and return conventions.

## Nasdaq Reconstruction

The NDX reconstruction pipeline combines:

- SEC EDGAR filings from historical Nasdaq-100 tracking funds
- Archived official Nasdaq membership snapshots
- Current Nasdaq component data
- Nasdaq index methodology rules
- Free WIKI, CMU, Stooq, and other historical-price archives for delisted securities
- Explicit mappings and identity checks for renamed, acquired, and recycled tickers

The reconstruction retains source manifests, dated holdings snapshots, price-coverage diagnostics, and benchmark validation instead of hiding unavailable securities behind silent substitutions. Nasdaq's published NDXMEGA back-test is used only as a scorecard (`python data/ndx_simulation/scripts/score_ndxmega_reference.py`), never as an input.

### Generated Series

| File | Return convention | Primary use |
|---|---|---|
| `data/NDXMEGASIM.csv` | Dividend-adjusted total return | NDXMEGA 1.0 research and theoretical leveraged expressions. |
| `data/NDXMEGAPRICESIM.csv` | Raw-close price return, special dividends adjusted out | Validation against the official NDXMEGA price index. |
| `data/NDXMEGA2SIM.csv` | Dividend-adjusted total return | NDXMEGA 2.0 research. |
| `data/NDX30SIM.csv` | Dividend-adjusted total return | NDX30 research and QTOP extension. |

### Rebuilding Everything

Run the complete pipeline from the repository root:

```bash
python data/ndx_simulation/scripts/rebuild_all.py
```

The full rebuild downloads or reuses SEC data, maps historical identities, builds canonical holdings, merges free delisted-price history, reconstructs weights, generates both NDXMEGA return conventions, rebuilds NDXMEGA2 and NDX30, and runs validation. QQUPSIM reads `NDXMEGASIM.csv`, so it stays synchronized with every rebuild.

Useful options:

```bash
# Reuse already-downloaded SEC filings/components.
python data/ndx_simulation/scripts/rebuild_all.py --skip-download

# Refresh all free constituent, index-fund, membership, and price-history inputs.
python data/ndx_simulation/scripts/rebuild_all.py \
  --refresh-official-membership \
  --refresh-index-funds \
  --refresh-free-history

# Select a reconstruction price provider.
python data/ndx_simulation/scripts/rebuild_all.py --stooq
python data/ndx_simulation/scripts/rebuild_all.py --polygon "$POLYGON_API_KEY"
```

`--clear-cache` removes the locally generated NDX caches and simulation outputs before rebuilding. Use it only when a clean reconstruction is intentional.

Official methodology references stored with the project:

- [Nasdaq-100 methodology](data/ndx_simulation/docs/Methodology_NDX.pdf)
- [Nasdaq-100 Mega methodology](data/ndx_simulation/docs/NDXMEGA%20Methodology.pdf)
- [Nasdaq-100 Mega 2 methodology](data/ndx_simulation/docs/NDXMEGA2_Methodology.pdf)
- [Nasdaq-100 Top 30 methodology](data/ndx_simulation/docs/NDX30_Methodology.pdf)

## Testing

Run the complete test suite:

```bash
pytest -q
```

Useful focused suites while working on the reconstructed indexes and QQUPSIM:

```bash
pytest -q tests/test_ndx_rebuild_all.py \
  tests/test_ndxmega_financing_fixes.py \
  tests/test_ndx_holdings_pipeline.py \
  tests/test_ndx_free_historical_data.py
```

## Documentation

- [User Guide](docs/user_guide.md) — configuration, presets, ticker modifiers, and result views.
- [Methodology](docs/methodology.md) — data sources, leverage financing, margin, Monte Carlo, FIFO accounting, and tax methods.
- [FAQ and Troubleshooting](docs/faq.md) — common errors, local/API differences, limitations, and provider setup.
- The in-app **Docs** and **Changelog** destinations provide the same operational guidance alongside the simulator.

## Limitations

- Available start dates depend on the selected assets and provider coverage.
- Reconstructed and synthetic series are models, not actual tradable fund histories.
- Delisted-security coverage is strongest where free archival prices and SEC identity evidence overlap.
- Provider corrections, corporate actions, distributions, financing assumptions, and tracking error can change results.
- The local engine does not currently model short selling.
- Tax and margin rules are simplified research assumptions and must not be used as professional advice.

## License

This project is licensed under the [GNU General Public License](LICENSE).

## Disclaimer

**Educational use only.** Historical and simulated performance does not guarantee future results. Leveraged products and margin borrowing can produce losses greater than the initial capital committed. Review the methodology, source coverage, and assumptions before relying on any result.
