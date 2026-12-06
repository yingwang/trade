# Stop conditions / 可执行停止条件

Checked on the Weekly Decision Card. Numbers are product gates, not marketing.

## LightGBM — Research (paper orders)

**Operating mode:** scheduled rebalance runs place **paper orders** (the account is paper; nothing touches real money). Research status limits what the line may claim, not whether its paper book trades.

**Unfreeze note (2026-09-22, CEO):** scheduled runs were dry-run from 2026-09-18 (#13). A dry-run schedule froze the account at its 2026-09-01 book, with stop-losses no longer executed, while the dashboard and the paper attribution kept scoring that frozen basket as the model. The CEO's call: it is paper anyway, so trade it. Paper history from 2026-09-18 to 2026-09-22 reflects the frozen book, not the model.

### Soft hold (stay Research)

Trigger if **any** remain true for **2 consecutive weekly cards**:

1. Honest README backtest windows still fail to beat SPY on excess return (all of 5y/3y/1y negative vs SPY, as currently documented).
2. Latest training refresh `val_rank_ic` **&lt; 0**.
3. Paper attribution (when paper history is still shown) shows excess dominated by **industry** rather than stock selection for the card window.

Action: keep Research label; do not discuss Candidate promotion.

### Hard stop on Candidate promotion

Do **not** promote LGBM to Candidate until **all** hold for **4 consecutive weeks**:

1. At least one honest backtest window shows **positive** excess vs SPY after costs.
2. Rolling `val_rank_ic` **≥ 0.02** on the last two training refreshes.
3. Attribution stock-selection component **&gt; industry** component over the paper window used on the card.

### Pause telemetry (optional escalate)

Recommend pausing the scheduled LGBM Actions if:

- Training / site update fails **3** scheduled attempts in a row, or
- `val_rank_ic` **&lt; −0.05** on **3** consecutive refreshes.

Record the pause on the weekly card; CTO executes the workflow change if needed.

---

## Trend — Sandbox (params frozen)

**Params freeze:** values in `config_trend.yaml` as of the freeze date in that file header.
No same-window parameter sweeps without an explicit **unfreeze** note (date + reason + who) appended here and in the config header.

### No Candidate discussion until sample gate

Do not open “keep as Candidate” debate until **either**:

- **≥ 60** paper trading days of history, **or**
- **≥ 2** full rebalance cycles (10-session cadence) **and** at least one calendar week with SPY 21-day realized vol **&gt; 20%**

Whichever comes first is enough to *start* the discussion; both preferred.

### Sandbox kill / demote to parked

Recommend parking the Trend paper account (stop scheduled rebalance, keep dashboard read-only) if **any**:

1. Paper max drawdown from peak **≥ 20%** before the sample gate is met, or
2. Daily loss breaker / stop-loss path fires **≥ 3** times in **10** trading days, or
3. Trend rebalance or dashboard Actions fail **3** consecutive scheduled attempts.

### Unfreeze rule

Unfreezing params requires: sample gate met **or** a written CEO exception on the weekly card, plus a new freeze snapshot after the change.

## 2026-10-22: trend book retired, account handed to the earnings book; factor-book re-entry cooldown

- The owner retired the trend book as the lowest actual paper return of the three (100,000 on 2026-09-17, 92,707 on 2026-10-22). `rebalance-trend.yml` is disabled, has no schedule and refuses live runs. From 2026-10-23 the same Alpaca paper account trades the earnings book (`rebalance-earnings.yml`, keys `ALPACA_TREND_*` or legacy `ALPACA_CLAUDE_*`); its state file starts empty and does not import the trend book's equity history, and its dashboard starts at 2026-10-23.
- LightGBM stays a Research line. Its workflow was disabled for part of 2026-10-22 while the cooldown below was added, then re-enabled.
- Both factor books now skip names sold on a fixed stop for 5 sessions (`risk.reentry_cooldown_sessions`), backtest and live alike.

## 2026-12: earnings book retired, account handed to the momentum book

- The owner retired the earnings book and replaced it with the momentum book (SPMO held at about 1.3x on margin, no timing) on the same Alpaca paper account. The research of 2026-12-06 behind it: on this exposure both timing overlays, the 200-day average and volatility targeting, lost to holding the same exposure throughout (`research/index_timing.py`, run 47659862608); the earnings signals trailed their own universe by about 1.6 points a year over 2007–2022 and the pre-registered event study came out FAIL (`research/ear_study.py`, run 47660146675); on paper the earnings book was the weakest of the three.
- `rebalance-earnings.yml` has no schedule and refuses live runs, and `paper_trade_earnings.py` refuses them itself (`STAND_DOWN:book_retired`), as does `paper_trade_trend.py`; dry runs and status checks still work. `rebalance-momentum.yml` shares the earnings workflow's concurrency group (one lock per account).
- The momentum book's state file starts empty; its record and its dashboard start at its first fill, and the earnings stretch before it is shown on that page as a labelled prior curve, not counted.

---

## Momentum Book — Candidate (observing from its first fill, 2026-12)

**Params freeze:** the `momentum:` section of `config_momentum.yaml` as chosen by the owner in 2026-12: `SPMO`, `gross_target: 1.3`, `rebalance_band: 0.10` (trade only outside 1.2x–1.4x), `quarterly_alignment: true` (back to 1.3x on the first session of each calendar quarter). `buying_power_buffer` is execution sizing, not strategy. No parameter changes, and no timing overlay, without an explicit **unfreeze** note (date + reason + who) appended here and in the config header.

**What is deliberately absent:** no stop, no regime lights and no drawdown gate (`drawdown_gate=False`, no `risk.max_drawdown_limit`): holding through drawdowns is the owner's decision. **None of the conditions below is enforced by code.** Each is a prompt to record the fact on the weekly card; the owner decides hold / cut.

### Minimum paper sample before keep / cut debate

Do not judge the book on its return, or open parameter changes, until **≥ 60** paper trading days from its first fill (about March 2027, the same sample the earnings book was given) **and** at least one quarterly alignment executed (the first is due on the first session of 2027-Q1). Until then the weekly card judges execution only: gross exposure in its band, tracking against the paper-basis backtest, stand-downs.

### Review triggers (manual review by the owner; not automatically enforced)

Write it on the weekly card and ask the owner if **any**:

1. **Drawdown beyond the backtest:** the paper drawdown from the book's own peak (since its first fill) is deeper than the paper-basis backtest's maximum drawdown on the dashboard (`lev_paper`, Max DD, since 2015-10). A drawdown inside that range is what was accepted, and is not by itself a reason to act.
2. **Tracking gap:** the account trails or leads the paper-basis reference ("vs paper backtest" on the dashboard) by more than **3** percentage points since the first fill. While the dashboard marks the paper basis's margin interest as unverified, up to about 2 points a year of such a gap can be that assumption (see 5).
3. **Exposure:** gross exposure outside 1.2x–1.4x on **2** consecutive weekly cards, or any `GROSS_CAPPED` run (the account could not carry 1.3x: a multiplier or buying-power change).
4. **Operations:** a `STAND_DOWN:*` marker (for example `buy_rejected`, `open_orders`, `trigger_failed`) or `FULL_DAY_MARKET_CLOSED` on **3** consecutive trading days, or the rebalance or dashboard Actions failing **3** consecutive scheduled days.
5. **Interest basis:** on the first weekly card after 2027-01-07 (a week past the first month end), record the dashboard's paper-interest status (posted / none posted) and, once it is settled, fix `backtest.paper_margin_annual_rate` in `config_momentum.yaml`.

---

## Earnings Book — Retired 2026-12 (observed from 2026-10-23)

These conditions applied while the book traded; they are kept as the record of what was pre-registered and are no longer checked. The book's account trades the momentum book now.

**Params freeze:** values in `config_earnings.yaml` as selected on 2026-10-22 (`docs/research/2026-10-22-alpha-audit.md`): point-in-time S&P 500 universe, equal-weighted 3-part composite (`sue`, `eps_growth`, `12-6m momentum`), top 25 equal weights with 40-rank buffer, 5-session rebalance on the anchored calendar, `1.0x` gross exposure, no stops and no regime lights.

### Minimum paper sample before keep / cut debate

Do not judge structural edge or open parameter changes until **≥ 60** paper trading days (~12 five-session rebalance cycles, mid-January 2027), unless a hard stop below fires earlier.

### Hard circuit breaker / park conditions

Recommend parking or halting the Earnings paper book if **any**:

1. **Drawdown breaker (`config_earnings.yaml` `risk.max_drawdown_limit: 0.30`):** paper max drawdown from post-takeover peak (`$97,105.27`) reaches **≥ 30%** (enforced by `check_portfolio_drawdown` on the book's daily runs while it traded; with the book retired it no longer runs).
2. **Calendar coverage degradation:** `STAND_DOWN:earnings_coverage` (`< 90%` of priced S&P 500 members returning Yahoo earnings dates) blocks **3** consecutive 5-session rebalance cycles.
3. **Operational failure:** scheduled rebalance or dashboard Actions fail **3** consecutive scheduled days.

### Pre-registered research watch (no live change without unfreeze note)

- `max_sector_weight: 1.0` and `industry_neutral: false` allowed ~44% concentration in Semis / Optical / Storage hardware during Oct–Nov 2026 (21-day drawdown `-20.4%`). Any sector cap or sector-neutral z-score adjustment must first beat or match the 2010–2026 unlevered baseline (`16.7%` CAGR, `0.63` Sharpe, `-34%` MDD) on `research.yml` before an explicit unfreeze note is recorded here.
