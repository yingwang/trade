# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Is

Multi-factor quantitative equity trading system for medium-term US equities. Three books run live against three Alpaca paper accounts: a 5-factor momentum composite (paper_trade.py), a LightGBM cross-sectional ranking model (paper_trade_lgbm.py), and the momentum book (paper_trade_momentum.py, `quant/momentum_strategy.py`, `config_momentum.yaml`): SPMO held at a fixed 1.3x gross on margin for good, traded only when the gross exposure leaves 1.3 +/- 0.10 or on the first session of a quarter, no timing, no stops, no drawdown gate. The momentum book trades, from its first run on main (December 2026), the account the earnings book had from 2026-10-23 (paper_trade_earnings.py, `quant/earnings_strategy.py`, `config_earnings.yaml`; retired by the owner in 2026-12 after its signals trailed their universe by 1.6 points a year over 2007-2022 and it was the weakest of the three on paper), and before that the leveraged trend book (paper_trade_trend.py, retired 2026-10-22). `rebalance-momentum.yml` and the dashboard read that account's keys (`ALPACA_TREND_*`, else the legacy `ALPACA_CLAUDE_*`); `rebalance-earnings.yml` and `rebalance-trend.yml` have no schedule and refuse live runs, and so do their scripts (`TradeProfile.retired`: anything but `--dry-run` / `--status` prints `STAND_DOWN:book_retired` and exits before building a broker, which also stops a run created from an older definition of those workflows; the earnings workflow can still dry-run either book with `-f book=momentum`). Never re-enable the earnings or trend workflow while the momentum book holds the account. The two factor books allocate score-proportional weights (then vol scaling, the total turnover cap, sector and position limits), use dynamic leverage via market regime detection, and automated execution through the Alpaca API, driven by GitHub Actions; a constrained mean-variance optimizer is available via `portfolio.allocation: mvo` as a research option.

## Commands

```bash
# Install dependencies
python3.12 -m pip install --require-hashes -r requirements.lock

# Run full backtest
python run.py backtest --start 2021-03-16 --plot
python run.py backtest-lgbm --start 2021-03-16        # LightGBM strategy
python run.py -c config_trend.yaml backtest-trend --start 2021-09-16 --yearly   # trend book (or the Trend Backtest workflow)
python run.py -c config_etf.yaml backtest --start 2007-01-01  # ETF robustness control

# View current alpha signals
python run.py signal

# Run tests (fully offline, synthetic fixtures)
pytest tests/
pytest tests/test_factors.py -v        # single module
pytest --cov=quant tests/              # with coverage

# Paper trading (Alpaca) — same flags for paper_trade_lgbm.py and paper_trade_momentum.py
python paper_trade.py --dry-run        # preview trades
python paper_trade.py                  # execute rebalance
python paper_trade.py --status         # check status
python paper_trade.py --force          # force immediate rebalance
python paper_trade.py --reconcile      # post-trade check
```

Do NOT run generate_site.py / generate_site_lgbm.py / generate_site_momentum.py / refresh_backtest_tables.py locally — they run on GitHub Actions (update-site.yml nightly, readme-backtest.yml on dispatch). Refresh data via workflow_dispatch instead.

## Architecture

```
run.py / paper_trade.py / paper_trade_lgbm.py     ← Entry points
        │            └── paper_trade_common.py     ← shared live-trading logic
quant/strategy.py · quant/signals/lgbm_strategy.py ← Strategy orchestrators
        │
   ┌────┼────────────┬──────────────┐
   │    │            │              │
data/   signals/   portfolio/   execution/   backtest/
```

- **`quant/strategy.py`** — Multi-factor orchestrator: `run_backtest()`, `get_current_signal()`, `get_current_portfolio(capital, prev_weights)`
- **`quant/signals/lgbm_strategy.py`** — LightGBM orchestrator, same interface plus `prev_scores`; live path hard-fails instead of falling back to constant scores
- **`quant/signals/lgbm_model.py`** — Date-grouped LambdaRank model + `purged_train_val_split`, missingness-aware inputs, Rank IC/ICIR and baseline-skill diagnostics
- **`quant/data/market_data.py`** — yfinance wrapper for prices, same-download opens/volumes, and fundamentals
- **`quant/data/quality.py`** — `DataQualityChecker` (logging, backtest path) and `enforce_live_data_quality` (hard gate, live path — drops dead symbols, aborts on breadth collapse, carries a lone straggler's last bar forward and refuses a half-written last bar with `PartialBarError`); `require_held_symbols_kept` raises `HeldDataMissingError` when the gate dropped a name the account holds (the runner stands down on both, the dashboards show the target without that name)
- **`quant/signals/factors.py`** — Alpha factor calculations. Factors are industry-neutralized and winsorized to ±3σ. `factor_weights` in config is the single source of truth: unlisted factors are 0, no hidden defaults
- **`quant/portfolio/optimizer.py`** — Portfolio construction. `optimize_weights()` builds score-proportional weights by default (`portfolio.allocation: proportional`, what the live books run); `portfolio.allocation: mvo` runs the constrained mean-variance optimizer instead (Ledoit-Wolf covariance, smooth turnover penalty, SLSQP with analytic gradients, outcome in `last_solve_status`), a research option that backtested below proportional (multi-factor 5y +127.5% MVO vs +151.8% proportional, windows ending 2026-10-22, both before the backtest was industry-neutralized; neutralized proportional is +127.5% too, run 39801405697). `detect_regime()` (SPY vol), `apply_vol_scaling()` (0.8x–1.8x), and `enforce_turnover_cap()` — the real 40% cap, applied to final weights including exit legs and leverage changes, the same way for either allocation
- **`quant/execution/safety.py`** — `PreTradeCheck` limits; `DailyTracker` counters persist across same-day runs via the state file
- **`quant/backtest/engine.py`** — Event-driven daily simulator: T-close signal / next-session-open execution, pending missing-bar orders, next-bar stop-losses, delisting returns, margin interest, market impact, and corrected risk metrics. A target provider returns None for "no decision" and an empty target for "hold cash"; a holding with no bar for `backtest.dead_holding_sessions` (default 5) sessions is closed at its last close
- **`quant/attribution.py`** — Actual-account attribution against SPY. Reconstructs holdings from fills; uses strictly lagged returns-based ETF factors for market/style/industry, keeps selection/cash/implementation-shortfall explicit, exposes reconciliation residual, and Carino-links terminal contributions
- **`paper_trade_common.py`** — All live-trading logic (market-closed gate, daily stop-loss check, kill-switch, entry-price semantics, state/lock handling). The two entry scripts are thin wrappers whose module-level names (STATE_FILE, ExecutionLogger, ...) exist for tests to patch
- **`quant/momentum_strategy.py`** — the momentum book's pure rules shared by the runner, the dashboard and the tests: `assess_book` (gross from Alpaca's equity, positions and quotes), `sell_plan` / `buy_size` (sell everything outside the book and any excess first; size the buy after the sells from the account's buying power and the overnight limit, Reg-T 2x on margin, 1x for a cash account, less `buying_power_buffer`), `quarterly_alignment_due`, `band_breached`, `simulate_levered_hold` (the backtest: band and quarterly alignment at the close, margin interest per calendar day, cost each way) and `MomentumStrategy` (what run_main expects: `data`, `optimizer.stop_loss_pct = 0`). The runner side is `paper_trade_momentum.py`: `TradeProfile` hooks `scheduled_due` (first run, an unfinished attempt, the quarter's alignment), `rebalance_trigger` (holdings outside the book or gross out of band), `execute_rebalance` (two-phase, the daily-loss limit holds back buys only, `GROSS_CAPPED:` when the account cannot carry the target) and `drawdown_gate=False`; the other books keep `run_rebalance` and their gate
- **`quant/earnings_strategy.py`** — (retired 2026-12) `EarningsStrategy(TrendStrategy)`: the trend machinery with its parameters under `earnings:`, its own universe (`quant/data/earnings.py`: S&P 500 membership history from the fja05680/sp500 CSV, cached under `data/universe/`, gitignored) and signals (Yahoo earnings calendar via `yfinance.Ticker.get_earnings_dates(limit=100)`, point-in-time panels). `fixed_gross`, `sizing: equal`, `trailing_stop: 0` and `regime_caps` all null are what config_earnings.yaml runs; the 2026-10-22 variants (`research/earnings_book.py --override`) showed each risk device costing return on this ranking (the regime-light variants were measured while the engine ignored an empty target, so the two-light cash rule never executed in them; rerun before leaning on that row)
- **`quant/data/edgar.py`** — SEC EDGAR XBRL company facts as point-in-time fundamentals (discrete quarters with derived Q4, as-of by filing date, TTM, seasonal SUE); needs the `EDGAR_USER_AGENT` secret (the SEC refuses undeclared tools and this machine's network entirely). Research only: its factors measured weak on both universes
- **`research/`** — scripts run by the `Research` workflow (`gh workflow run research.yml -f script=<name>.py -f args=...`, output in the job summary, `research/out` as an artifact): `factor_lab.py` (IC of existing and candidate factors, `--universe static|sp500 --horizons`), `earnings_lab.py`, `edgar_fundamentals.py`, `composite_lab.py`, `benchmarks.py` (levered beta), `earnings_book.py` (the new book's backtest with JSON overrides). Never run them locally: they pull data and take minutes
- **`config.yaml`** — All strategy parameters; `config_etf.yaml` — ETF robustness-control universe (not a survivorship-bias estimate); `config_earnings.yaml` — the retired earnings book (its `universe.symbols` list is the latest S&P 500 snapshot and is replaced at runtime); `config_momentum.yaml` — the momentum book, validated on its own terms by `_validate_momentum_book` (no signals/optimizer sections; stop must be 0, no drawdown limit, safety must admit one position of gross + band)

## Signal Pipeline

Raw prices → live quality gate → factor scores (momentum 50%, high_proximity 20%, reversal 10%, vol_contraction 10%, trend_persistence 10%) → industry-neutral z-scores → trend filter (< 200d SMA → 0.5x) → blowoff filter (z > 4.0 → 0.5x) → composite score → score-proportional allocation (or MVO when `portfolio.allocation: mvo`) → vol scaling → total turnover cap → target weights

## Key Constraints in config.yaml

- Target portfolio: 12 positions, 3%–12% per stock, max 50% per sector. The held book can carry more names in transition: exits the turnover blend would leave below 3% are sold in full within the budget, larger exits are sold down over successive rebalances
- `portfolio.allocation`: `proportional` (default, live) builds the weights from the scores; `mvo` is the research-only mean-variance path. Vol scaling, the turnover cap and the sector/position limits are applied the same way after either; `alpha_scale`, `risk_aversion` and `turnover_penalty_epsilon` only matter for `mvo`
- `universe.sectors` is the static sector table used by both the backtest and the live path (industry neutralization, sector caps, attribution). `SignalGenerator.generate` neutralizes only by the `sector_map` it is given; the yfinance `.info` snapshot's sector column is never used for it (before 2026-10-22 it was, so the backtest was never neutralized while the live book was: README 5y +151.8% un-neutralized against +127.5% neutralized)
- Rebalance every 21 trading days; 40% cap on TOTAL turnover (exit legs and vol-scaling included). When it binds, the budget is split between sells and buys first, so a capped rebalance slows down but never sells gross exposure below min(current, target). If the blend would push a sector over its cap, that sector's buys give back the excess and the freed budget goes to the other sectors' buys, each up to its target, its sector's room and the position cap; only when those buys have no room left does the remainder stay in cash and gross end below that floor
- Transaction cost: 10 bps + per-symbol volume-participation Almgren-Chriss market impact (turnover fallback when volume is missing); Sharpe/Sortino vs 4% risk-free rate
- Quality and value factors are **disabled** — yfinance only provides current snapshots, causing look-ahead bias in backtests
- `risk.reentry_cooldown_sessions` (config.yaml: 5, since 2026-10-22): a name sold on its fixed stop is not selected again for that many sessions. The backtest reads `BacktestEngine.stop_exits`, the live path the runner's `state["stop_exits"]` (`record_fixed_stop_exits` / `stop_exit_context` hooks on the multi-factor and LightGBM profiles, with a fallback to the stop-flagged fills of an older state), both counted by `quant.backtest.calendar.active_cooldowns`
- `risk.stop_loss_pct: 0` means no fixed stop: the engine, the runner's `check_stop_losses` and the validator all read it that way (the earnings book runs without one)

## Live Operation (GitHub Actions)

- `rebalance.yml`, `rebalance-lgbm.yml` and `rebalance-momentum.yml` are scheduled ten times each weekday, every other hour from 01:xx to 19:xx UTC (:47, :37 and :17; :17 was the earnings book's until it was retired): GitHub's scheduler runs them late by an amount that changes from day to day (4 to 7 hours in late October 2026, 7 to 12 through November, 13 and 22 on 11-30 and 12-01), so slots spread over the day put about three runs in the session at any delay up to about 13 hours, and the afternoon slots are in session when nothing is late; every attempt is idempotent, and one that finds the market closed records nothing and leaves only a notice. A run that stood down stays green but is flagged with a warning annotation and a job-summary entry (the owner asked for no failure mail on 2026-10-22, so never make a stand-down fail the job): the Python prints `FULL_DAY_MARKET_CLOSED` (a New York trading session, on the broker's calendar, ended with no run of this book finding the market open: reported once, by the first live run after it; `last_session_run` and `missed_sessions` in the state) or `STAND_DOWN:<reason>` (`drawdown_gate`, `open_orders`, `trigger_failed`, `daily_loss_limit`, `quotes_unavailable`, `missing_keys`, `earnings_coverage`: the earnings calendar came back for too few members, `held_data_missing`: a held name has no usable price today, `partial_bar`: the newest bar is missing for more than 20% of the universe (all three decline the target and leave the rebalance due; other data-gate errors, such as no data, a breadth collapse or stale bars, still fail the step), `empty_target`: an empty target while positions are held that the strategy did not mean, `near_close`: the session ended or has under `execution.min_minutes_to_close` minutes left (default 10) by the time the target is computed, `state_behind_broker`: today's broker shows rebalance fills the state does not record, i.e. a lost state commit, `book_retired`: a retired book's script asked to trade, `buy_rejected` / `buy_unfilled` / `sell_rejected` / `sell_unfilled`: a momentum-book order the broker refused or cancelled without a fill, with its reason; a buy refused for buying power is first retried once 5% smaller) and the workflow greps `run.log` for them; a traceback still fails the step, and a quiet open day ("not time to rebalance yet") is silent. Check the run list for the warnings in the morning. Each Alpaca account has its own concurrency group (a group shared across accounts let GitHub cancel a pending run); `rebalance-momentum.yml` uses the earnings workflow's `paper-trading-earnings-<repo>`, as the two trade one account. State is committed to main `[skip ci]` (the commit step runs even when the trading step failed), with `git pull --rebase` and a retried push; there is no Actions cache any more, git is the record (a restored cache overwrote hand-fixed state twice)
- Market-closed days exit before submitting anything; stop-losses are checked on every daily run, not only rebalance days
- Before the stop check each live run makes the stop records follow the broker: `entry_prices` / `entry_dates` / `stop_loss_attempts` of names no longer held are dropped, and a held name without an entry price takes Alpaca's average entry (dated that day); existing entries are never changed and a quiet day writes nothing
- An incomplete rebalance keeps its target (and, for LightGBM, its scores) in `pending_rebalance`; the resumed attempt executes that target without asking the strategy again, minus names sold on a stop since, unless it is more than 3 sessions old. A zero-fill `cancelled` order keeps the cycle pending; a sell refused outright leaves only the smallest buys covering its proceeds unbought (status `unfunded`, final), while any other unfinished sell still blocks every buy
- The split guard reads the runner's records (`broker.entry_record_lookup`): a position opened on or after the split's first adjusted session is fine, one opened before it was adjusted by Alpaca iff the state's entry over Alpaca's average entry exceeds sqrt(ratio), and then its stop base is divided by the ratio once (`split_reconciled`); without a record the price-scale test applies (ratio/3 for ratios of 6 or more, sqrt(ratio) below)
- Share classes are spelled as Yahoo does (`BRK-B`) everywhere but inside `AlpacaBroker`, which translates to `BRK.B` for quotes and orders and back for positions; client order ids hash the internal spelling
- The momentum book's safety limits scale with equity (`safety.max_single_order_equity_multiple` 1.5, `max_daily_trade_equity_multiple` 3.5, `max_daily_loss_fraction` 0.08; the effective limit is the smaller of the multiple times equity and the dollar key, so these can only tighten), and `max_position_pct_of_portfolio` may be up to 2 (Reg-T). The split guard covers the ETF like any stock and also reverse splits (ratio below 1, as yfinance reports them): `broker_adjusted` and `looks_presplit` mirror the comparisons
- The earnings book (retired) declined a live target (`EarningsCoverageError`, defined in `quant/data/earnings.py`) when Yahoo returns announcements for fewer than `earnings.min_coverage` (0.9) of the members with a price: the run stands down (`STAND_DOWN:earnings_coverage`), records nothing and the next slot fetches again. A held, still-eligible name missing from a fetch that passed the gate keeps its slot instead of being sold
- Covered stop-loss/emergency sells bypass entry-oriented size, daily-turnover, penny-stock, and ADV throttles; oversized sells remain blocked
- Entry prices back the stop-loss and are recorded only when a position is newly established (adds don't reset the base) — same semantics as the backtest engine
- The LGBM account persists `prev_scores` in its state file so the score-level turnover penalty is active across runs
- `update-site.yml` regenerates dashboards nightly onto gh-pages (the momentum page starts at the book's first fill and shows the earnings stretch before it as a labelled prior curve; it reads the account's INT/DIV activities into trades.json, and while `backtest.paper_margin_annual_rate` is null they decide the paper basis's margin rate: interest posted, the published rate; none a week past the first month end, 0; before that, the published rate marked unverified on the page; the earnings page is a static archive whose data files are carried over from gh-pages, never regenerated); site/data on main is gitignored (never commit generated snapshots)
- Both dashboards publish `attribution.json`: actual equity is the truth set, paper cash earns 0%, and any unexplained P&L stays visible as a reconciliation residual rather than being folded into stock selection
- `honest-backtest.yml` / `readme-backtest.yml` are manual, read-only backtest runners for the ETF control and README tables

## Testing

Tests use synthetic fixtures (3 years of 10 stocks + benchmark) defined in `tests/conftest.py` — fully offline, no API calls needed. Test modules cover factors, portfolio optimization (incl. the turnover cap), backtesting, broker, safety checks, purged splits, live quality gate, and paper-trade operational paths. Three modules check the system rather than one helper: `tests/test_runner_e2e.py` drives `run_main` end to end against an in-memory broker with a frozen clock (a due day, a quiet day, a closed market, a stop-loss day, same-day reruns, a resumed attempt, and the stand-down markers the workflows grep for, matched with the workflows' own pattern); `tests/test_target_equivalence.py` requires the live target to equal the backtest provider's target for the same date and the same book (an empty book reaches the optimizer as None on both paths, and a fundamentals snapshot cannot change the live signal); `tests/test_momentum_book.py` drives the momentum book's hooks through `run_main` against a margin broker (the switch sells before it buys, buying power caps without failing, band, quarterly alignment, the daily-loss limit on buys only, the ETF split guard) and checks its workflows; `tests/test_lookahead.py` checks that every enabled factor, the composite, the trend book's decisions and the engine's book at T do not depend on bars after T.

## Deployment Notes

- Logs go to `logs/paper_trade_YYYYMMDD.log`; state tracked in `logs/paper_trade_state.json` / `logs/paper_trade_lgbm_state.json` / `logs/paper_trade_momentum_state.json` with event logs `logs/trade_events_{multi,lgbm,momentum}.jsonl` (committed to main by the workflows); the earnings and trend books' state files stay as history
- `logs/paper_trade.lock` protects a local process; each account's Actions concurrency group serializes the hosted runs on it
- Alpaca paper accounts may not process corporate actions. The dashboard annotates known splits, while the trading path fails closed if BKNG still appears in pre-split units

## Known Limitations

- **Survivorship bias**: Static 100-stock universe excludes delisted companies. The ETF workflow is a robustness control, not a bias estimate; use PIT constituents plus delisting returns for a bias-reduced stock run
- **Next-open execution**: Backtest signals at T close and fills at the next available session open (same-day close fallback only when the open is absent); real fills can still differ
- **No point-in-time fundamentals in the factor books**: Why quality/value factors are disabled. `quant/data/edgar.py` provides them for research; they measured weak
- **The 100-name universe carries the return**: on 2008-2026 IC the factor books' composites rank no better than chance; their backtest excess over SPY is the universe's own return plus leverage (see the README's earnings-book section)
- **Paper fills**: Alpaca paper fills carry no real spread/impact; live costs will be higher
