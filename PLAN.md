# Crisis Radar: Build Plan

An early-warning system that uses global macro, financial and market data to estimate the **probability** of a market crash, a recession or a financial crisis over the next 6 to 12 months.

> **Framing (read first).** No model can reliably predict the exact timing of crashes. Markets react to their own forecasts, there have been only a few dozen real crises, and every crisis looks a bit different. The realistic goal is a **calibrated risk gauge**: something that says "conditions now look like the run-up to past crises, so risk is elevated", and that is honest about its uncertainty. Judge it against simple baselines (the yield curve alone is a hard baseline to beat). This is a research tool, not investment advice.

---

## 1. What exactly we predict (targets)

Each target is a binary label: "does event X **start** within the next H months?" (H = 6 and 12).

| Target | Definition | Source |
|---|---|---|
| `equity_crash` | A drawdown of at least 20% from the prior peak in the S&P 500 (later also MSCI World and other major indices), starting within H months | Market prices (yfinance / FRED `SP500`) |
| `us_recession` | An NBER recession starts within H months | FRED `USREC` |
| `banking_crisis` | A systemic banking crisis starts (cross-country panel) | Jordà-Schularick-Taylor Macrohistory Database; Laeven & Valencia crisis database |
| `currency_crisis` | The currency depreciates at least 30% against USD within a year, with an acceleration of at least 10 points (Frankel-Rose style) | IMF / FRED FX series |
| `stress_regime` (optional) | The financial stress index rises above its 90th percentile | St. Louis Fed `STLFSI4`, Chicago Fed `NFCI` |

Rules:
- Labels mark the **onset** of an event. Months already inside a crisis are excluded from training, so the model isn't rewarded for "predicting" a crash that's already happening.
- All target definitions live in `config/targets.yaml` so they can be changed without changing code.

## 2. Data sources

These are all free. Claude Code should check that each endpoint and library still works before relying on it.

| Source | What it provides | Access |
|---|---|---|
| **FRED / ALFRED** (St. Louis Fed) | US yields, spreads, unemployment, claims, NFCI, recession flags. ALFRED keeps **historical vintages** | `fredapi` (free API key) |
| **World Bank WDI** | GDP, debt, current account, reserves for about 200 countries | `wbgapi` |
| **IMF** (IFS, WEO) | Global macro data, FX, reserves | SDMX API (`sdmx1` / `pandasdmx`) |
| **OECD** | Composite Leading Indicators (CLI), unemployment | OECD SDMX API |
| **BIS** | Credit-to-GDP gaps, property prices, debt service ratios | BIS data portal (CSV/SDMX) |
| **Jordà-Schularick-Taylor Macrohistory** | 18 countries since 1870, with crisis dates. The core training panel for banking crises | CSV download |
| **Shiller data** | CAPE, long-run S&P earnings and prices | Spreadsheet download |
| **Market prices** | Indices, VIX, DXY, oil, gold, copper | `yfinance` and FRED |
| **ECB Data Portal** | Euro-area spreads and credit | SDMX API |

## 3. Features (backed by the early-warning research literature)

Grouped by what they capture. Each feature gets a **publication lag** so that the model never uses data that wasn't public yet on the date it's "predicting" from.

- **Yield curve:** 10y−3m (`T10Y3M`), 10y−2y (`T10Y2Y`), including how long and how deeply the curve has been inverted
- **Credit and leverage:** BIS credit-to-GDP gap, growth in household and corporate debt, debt service ratios
- **Credit spreads:** BAA−10y (`BAA10Y`), high-yield OAS (`BAMLH0A0HYM2`)
- **Valuations and bubbles:** CAPE, CAPE z-score, house price-to-income gap, equity momentum, how far the price is above its trend
- **Labour market:** Sahm rule (`SAHMREALTIME`), 4-week average of initial claims (`ICSA`), change in unemployment
- **Financial conditions:** `NFCI`, `STLFSI4`, VIX level and term structure
- **Leading indicators:** OECD CLI (level and 6-month change), new orders and PMI-type data where free
- **External and currency:** current account/GDP, FX reserves/imports, real exchange rate overvaluation, USD strength
- **Commodities:** oil price shocks (year-on-year), copper/gold ratio
- **Global spillovers:** the share of countries whose CLI is falling, and synchronised credit booms

Transformations: levels, year-on-year changes, rolling z-scores (expanding window only, never centred) and percentile ranks. Every transform is computed **point-in-time**.

## 4. Modeling approach

Rare events plus a small sample means simple models come first.

1. **Baselines (required):**
   - Probit on the yield-curve spread alone (the NY Fed recession model)
   - Logistic regression on about 5 hand-picked features
   - "Always predict the base rate"
2. **Main models:**
   - Regularised logistic regression (L1/L2)
   - Gradient boosting (LightGBM or XGBoost) with **monotonic constraints** where economic theory says which way a feature should push (for example, a wider spread means more risk)
   - A cross-country **panel model** for banking crises, which gives many more events to learn from than the US alone
3. **Ensemble:** a weighted average of the calibrated probabilities
4. **Calibration:** isotonic or Platt scaling, fitted only on out-of-sample folds
5. **Explainability:** SHAP values per prediction, so the dashboard can say "risk is up mainly because of credit spreads and the inverted curve"
6. **Not in v1:** deep learning or LSTMs. There are too few events, so they would overfit. Revisit only after the baselines are solid.

Optional later layer: an **LLM news-sentiment signal** (for example, Claude scoring central-bank statements or headlines). Add it as one extra feature and check that it actually improves out-of-sample results.

## 5. Validation (this decides whether the project is real)

- **Walk-forward / expanding-window backtest only.** Train up to year *t*, predict *t+1*, then move forward.
- **Purging and embargo:** labels look H months ahead, so drop that many months between the training and test windows.
- **Real-time data:** use ALFRED vintages for revised series (GDP, payrolls). Otherwise the model learns from revised numbers that weren't available at the time.
- **Metrics:** AUROC, PR-AUC, Brier score, reliability (calibration) plots, lead time before each event, and false alarms per decade. **Not accuracy:** because crises are rare, accuracy is misleading.
- **Event study:** a chart of the predicted probability around each past crisis (1929, 1973, 1987, 2000, 2008, 2020, Asian crisis 1997, Euro crisis 2010–12).
- **Out-of-sample honesty:** keep 2015 onward as a final holdout that is only looked at once.
- Every model must beat the yield-curve baseline on Brier score, or the report has to say clearly that it doesn't.

## 6. Architecture

```
crisis-radar/
├── CLAUDE.md
├── PLAN.md
├── pyproject.toml            # uv-managed, Python 3.11+
├── .env.example              # FRED_API_KEY=...
├── config/
│   ├── sources.yaml          # series IDs, source, frequency, publication lag
│   ├── features.yaml         # transforms per series
│   └── targets.yaml          # crisis definitions, horizons
├── data/                     # gitignored
│   ├── raw/                  # untouched downloads (parquet), with fetch timestamp
│   └── processed/            # point-in-time feature matrix
├── src/crisis_radar/
│   ├── data/                 # one fetcher per source: fred.py, worldbank.py, imf.py,
│   │                         #   oecd.py, bis.py, markets.py, jst.py, shiller.py
│   ├── store.py              # DuckDB + parquet cache
│   ├── features/             # transforms, point-in-time alignment
│   ├── targets/              # label builders
│   ├── models/               # baselines.py, logit.py, gbm.py, panel.py, ensemble.py
│   ├── backtest/             # walk-forward engine, metrics, event studies
│   ├── explain.py            # SHAP
│   ├── report.py             # HTML/markdown report
│   └── cli.py                # `radar fetch|build|train|backtest|predict|report`
├── app/dashboard.py          # Streamlit dashboard
├── tests/
└── notebooks/                # exploration only; nothing in here is depended on
```

Stack: pandas or polars, DuckDB, scikit-learn, LightGBM, statsmodels, shap, Streamlit, Plotly, typer (CLI), pytest, ruff.

## 7. Build phases

Run each phase as its own Claude Code session. Each phase has a "done when" check.

### Phase 0: Scaffold
Set up the repo, `uv`, ruff, pytest, the CLI skeleton, the config files and `.env.example`.
**Done when:** `uv run radar --help` works and `pytest` passes.

### Phase 1: Data ingestion
Write the fetchers for FRED, yfinance, World Bank, OECD CLI, BIS, JST and Shiller. Cache raw data to parquet with metadata (source, series ID, fetch time). Retry on failures and skip downloads that are already cached.
**Done when:** `radar fetch` downloads at least 40 series and 18 countries, and tests cover each fetcher using recorded responses.

### Phase 2: Targets
Build the label builders from §1, with a plot that shows every labelled event.
**Done when:** the US recession labels match NBER dates exactly, the equity-crash dates are listed and manually checked (1987, 2000–02, 2007–09, 2020, 2022), and unit tests cover edge cases.

### Phase 3: Point-in-time feature matrix
Apply the transforms and publication lags, and use ALFRED vintages where they exist.
**Done when:** a test proves that no feature at date *t* uses data published after *t* (the "look-ahead guard" test), and `radar build` writes `data/processed/features.parquet`.

### Phase 4: Baselines and backtest engine
Build the walk-forward engine with purging, the metrics, the calibration plots and the event-study charts. Run the baselines.
**Done when:** `radar backtest --model yield_curve_probit` produces a report with AUROC, Brier score and event-study charts.

### Phase 5: Main models
Add regularised logit, monotonic GBM, the panel model, the ensemble and calibration.
**Done when:** a comparison table against the baselines is in the report, and the holdout has only been evaluated once, with the result logged.

### Phase 6: Explainability and report
Compute SHAP for each date, list the top drivers, and generate a "what's driving risk now" narrative.
**Done when:** `radar report` produces an HTML report with the current probabilities, their drivers and historical analogues (the most similar past periods).

### Phase 7: Dashboard
Build a Streamlit app with a risk gauge for each target and horizon, a probability timeline with crisis periods shaded, SHAP drivers, country heat maps and a raw-indicator explorer.
**Done when:** `uv run streamlit run app/dashboard.py` works with no API calls (it reads from the cache).

### Phase 8: Automation
A daily or weekly refresh through a GitHub Actions cron or a local cron. Save each prediction with its date so that real out-of-sample performance builds up over time. Optional email or Slack alert when a probability crosses a threshold.
**Done when:** the scheduled job runs, adds to `predictions_log.parquet` and regenerates the report.

### Phase 9 (optional): Extensions
LLM news/central-bank sentiment feature, more countries, regime-switching models, scenario stress tests ("what if spreads widen 200bp").

## 8. Known pitfalls checklist

- [ ] Look-ahead bias (revised data, centred rolling windows, fitting scalers on all the data)
- [ ] Overlapping labels inflating the scores (use purging and embargo)
- [ ] Too few events (use the cross-country panel; report confidence intervals with a block bootstrap)
- [ ] Data snooping (keep a log of every experiment; touch the holdout once)
- [ ] Regime changes (pre-1980 data may behave differently; test with and without it)
- [ ] Survivorship bias in index or country selection
- [ ] Mixing frequencies (daily, monthly, quarterly): always align to month-end using the publication date
- [ ] Reading too much into one model: show the probability range across models, not a single number

## 9. Kickoff prompt for Claude Code

> Read PLAN.md and CLAUDE.md. Then do Phase 0 and Phase 1 only. Before writing the fetchers, check that each data source's API or library still works and report anything that has changed. Stop at the end of Phase 1 and summarise what you fetched, what failed, and any decisions you made.

For each later phase: *"Read PLAN.md and CLAUDE.md. Do Phase N only, meet its 'done when' check, and stop."*
