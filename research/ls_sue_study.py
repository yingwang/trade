"""Study 1 (H2) of the 2026-12-08 pre-registration: earnings-surprise long-short on the S&P 500.

The specification is docs/research/2026-12-08-prereg-midsmall-longshort.md
(section "研究一"); the protocol below is printed at the top of every run and
the last line of the output is the verdict.

Stage ``gate`` is the fast-fail stage and the only one that exists.  It
computes the gross spread of the registered consensus-surprise books and
nothing else: no costs, no borrow fee, no whole-share rule, no simulator.
The pre-registration calls it the quintile spread; what is measured is the
spread of the books it registers (the top and bottom 20% enter, a held name
leaves beyond 30%, so a leg holds 20% to 30% of the ranked names), because
the 5.0-point line was derived for those books.

* Universe: the fja05680 point-in-time membership table.  On day T a name is
  ranked when it is a member, has 252 Yahoo closes up to T (no full-sample
  filter, no price floor) and a close on T.
* Signal: ``sue_consensus``, (reported - estimate) over the standard deviation
  of the previous 8 such errors (at least 6, lagged one), clipped to +-10,
  effective at the close of the announcement date.  The announcement must be
  within 100 calendar days; a tie goes to the more recent announcement.  The
  value is computed here to that definition and compared, on every run, with
  ``quant.data.earnings.announcement_panels``.
* Books: every 5 sessions the top and the bottom 20% enter and a held name
  leaves once it is beyond 30%; equal weight within a leg; decided at the
  close of T, traded at the open of T+1.  Five books start one session apart;
  their annualized spreads are averaged and their t-statistics reduced to the
  median.
* Development 2008-01 to 2022-12, sub-periods 2008-12, 2013-17, 2018-22.
  Nothing after 2022-12-31 is requested: the price request ends there and the
  earnings calendar and the membership table are cut when loaded.
* Both bases are printed: paper (price returns) and economic (dividends
  included).  GATE-PASS needs, on both, a gross spread of at least 5.0 points
  a year per unit of notional, a Newey-West t of at least 2.4, and at least
  60% of the spread left when every trade moves to the open of T+2.
  Otherwise FAIL-FAST: the simulator is not written and no short path is
  built.

Stage ``net`` (costs, borrow, whole shares, alpha, the variants and the
placebos) is written only after the gate has passed; asking for it here ends
the run with a message.  Its open values are fixed here all the same
(``NET_CONSTANTS``) and printed in the gate's protocol header: the gate is
the study's first printed return, and the pre-registration lets no value be
chosen after that.

    python research/ls_sue_study.py --stage gate    # on Actions, about 12 minutes
    python research/ls_sue_study.py --selftest      # synthetic data, no network
"""
from __future__ import annotations

import argparse
import io
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from quant.data.earnings import (
    DEFAULT_UNIVERSE_FILE,
    announcement_panels,
    fetch_earnings,
    load_sp500_membership,
    membership_mask,
)
from research import prereg_common as pc

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
# Per-symbol fetch failures are counted and printed below; hundreds of log
# lines would push the protocol out of the job summary.
logging.getLogger("quant.data.earnings").setLevel(logging.ERROR)
logging.getLogger("yfinance").setLevel(logging.CRITICAL)

STUDY = "study1"
TITLE = "study 1 (H2), sue_consensus long-short on the point-in-time S&P 500"
OUT_DIR = Path("research/out")

# -- registered (the pre-registration states these) ---------------------
DEV_START = "2008-01-01"
SUBPERIODS = (("2008-2012", "2008-01-01", "2012-12-31"),
              ("2013-2017", "2013-01-01", "2017-12-31"),
              ("2018-2022", "2018-01-01", "2022-12-31"))
MIN_CLOSES = 252
SUE_WINDOW, SUE_MIN_PERIODS, SUE_CLIP = 8, 6, 10.0
MAX_ANNOUNCEMENT_AGE = 100          # calendar days
REBALANCE_EVERY = 5                 # sessions
N_BOOKS = 5                         # staggered starts
ENTER_PCT, EXIT_PCT = 20, 30        # enter within the top/bottom 20%, leave beyond 30%
EXEC_LAG, DELAY_LAG = 1, 2          # trade at the open of T+1; the retention check trades at T+2
GATE_MIN_SPREAD = 0.05              # gross, per unit of notional, per year
GATE_MIN_RETENTION = 0.60
BASES = ("paper", "econ")

# -- registered for --stage net (stated by the pre-registration; research/ls_book.py reads them from here) --
EQUITY = 100_000.0
LEG_GROSS = 0.80                    # each leg, as a share of equity
COST_BPS, STRESS_COST_BPS = 15.0, 30.0              # one way
BORROW_FEE, STRESS_BORROW_FEE = 0.0030, 0.010       # a year, on the short market value
SHORT_SKIP_MULTIPLE = 1.5           # a share dearer than this multiple of its target position is not shorted
NET_MIN_RETURN, NET_MIN_ALPHA, NET_MAX_DRAWDOWN = 0.03, 0.02, 0.15
SURVIVOR_PREMIUM = 0.35             # deduction = short notional x a x this
PLACEBO_SHUFFLES, PLACEBO_PERCENTILE = 200, 99
STALE_QUARTERS, STALE_MAX_SHARE = 4, 0.5
HOLDOUT_MIN_NET = 0.015

# -- left open by the pre-registration, fixed here before the first run --
PRICE_START = "2006-06-01"          # 399 sessions before 2008, so 252 closes can exist on the first decision
CALENDAR_TICKER = "SPY"             # its sessions are the calendar; its returns are not used in this stage
SESSIONS_PER_YEAR = 252
PERIODS_PER_YEAR = SESSIONS_PER_YEAR / REBALANCE_EVERY     # annualized spread = mean 5-session spread x 50.4
NW_LAGS = 4                         # on the non-overlapping 5-session spreads of one book
BOOT_BLOCK = 10                     # periods per bootstrap block (50 sessions)
N_BOOT = 2000
MIN_RANKED = 100                    # fewer ranked names at a decision: both legs flat for that period
MAX_EMPTY_SHARE = 0.05              # more flat decisions than this in the development period: no verdict
MIN_PERIODS = 700                   # per book (about 754 are expected): fewer means the bars are incomplete
MIN_EARNINGS_COVERAGE = 0.95        # tickers with prices that came back with announcements (known: 570/579 = 98.4%)
# Members with 252 closes over members in the table, by year: a floor six
# points under the known levels (2008 about 0.61, 2022 about 0.91), linear in
# between.  A run in which Yahoo dropped a tenth of the live tickers must not
# reach a verdict: yahoo_daily cannot tell a dropped ticker from a delisted one.
MIN_PRICE_COVERAGE = {2008: 0.55, 2022: 0.85}
MAX_NO_ADJ_SHARE = 0.02             # tickers without any dividend-adjusted close
LOOKAHEAD_CHECKS = 3                # decision dates at which the targets are recomputed from truncated data
EARNINGS_LIMIT = 100                # announcements per name asked of Yahoo
SUE_TOLERANCE = 1e-9
OUTLIER_MOVE = 1.0                  # a single-name period return beyond +-100% is counted and listed (reported)
OUTLIER_TOP = 3                     # largest single-name period returns printed per basis and lag
OUTLIER_SAVED = 10                  # ... and saved per book, basis and lag

# -- left open for --stage net, fixed here too: the gate prints the study's first return --
NET_ROUNDING = "nearest"            # whole shares of a short: floor(target / price + 0.5)
NET_DAY_COUNT = 360                 # the borrow fee accrues per calendar day over this
NET_DECILE_ENTER_PCT, NET_DECILE_EXIT_PCT = 10, 15  # the decile cell keeps the main cell's 1.5 ratio
NET_REVERSAL_SESSIONS = 5           # the negative control ranks on minus the return of the last 5 sessions
NET_PLACEBO_STATISTIC = "gross"     # what the real book and the shuffles are compared on
NET_DRAWDOWN_MARK = "daily close"   # ... and the worst of the five books is the one that counts
NET_CELLS = 4                       # main, decile, sue_seasonal, 5-day reversal

GATE_PASS, FAIL_FAST = "GATE-PASS", "FAIL-FAST"

# -- selftest only ------------------------------------------------------
SELFTEST_DRIFT_BP = 2.0             # planted daily log drift of the top (bottom: minus) fifth, in bp
SELFTEST_DIVIDEND_GAP = 0.03        # the bottom fifth yields this much more a year
SELFTEST_TOLERANCE = 0.015          # recovered spread within 1.5 points a year of the planted one

NET_REFUSAL = (
    "ls_sue_study.py --stage net is not written, on purpose: the pre-registration writes the long-short "
    "simulator (research/ls_book.py: costs, borrow fee, whole-share shorts, alpha, variants, placebos) only "
    "after --stage gate has printed GATE-PASS. Run --stage gate first; after FAIL-FAST there is no net stage."
)
HOLDOUT_REFUSAL = (
    "HOLDOUT REFUSED: study1: the gate has no holdout. --holdout belongs to --stage net, which does not "
    f"exist until the gate has passed; nothing after {pc.DEV_END.date()} was requested."
)

def min_price_coverage(year: int) -> float:
    """The floor on members with ``MIN_CLOSES`` closes over members in the
    table for one development year: ``MIN_PRICE_COVERAGE`` at its two anchor
    years, linear between them, flat outside."""
    (y0, c0), (y1, c1) = sorted(MIN_PRICE_COVERAGE.items())
    return c0 + (c1 - c0) * (min(max(int(year), y0), y1) - y0) / (y1 - y0)


RULES = [
    f"this stage computes the gross spread of the registered sue_consensus books (the top and bottom {ENTER_PCT}% "
    f"enter, a held name leaves beyond {EXIT_PCT}%: a leg holds {ENTER_PCT}% to {EXIT_PCT}% of the ranked names, "
    "which is what the pre-registration's quintile spread is read as, the 5.0-point line having been derived for "
    "these books) and nothing else: no costs, no borrow fee, no whole-share rule, no simulator",
    "variants, alpha and placebos belong to --stage net, which is written only after GATE-PASS; its open values "
    "are fixed below all the same (NET_*), because this stage prints the study's first return",
    f"universe: fja05680 point-in-time S&P 500 membership; on day T a name is ranked when it is a member, has "
    f"{MIN_CLOSES} Yahoo closes up to T (no full-sample filter, no price floor) and a close on T",
    f"signal: sue_consensus = (reported - estimate) / std of the previous {SUE_WINDOW} errors (at least "
    f"{SUE_MIN_PERIODS}, lagged one), clipped to +-{SUE_CLIP:g}; effective at the close of the announcement date; "
    f"the announcement must be within {MAX_ANNOUNCEMENT_AGE} calendar days; a tie goes to the more recent one",
    f"books: every {REBALANCE_EVERY} sessions the top and bottom {ENTER_PCT}% enter and a held name leaves beyond "
    f"{EXIT_PCT}%; equal weight within a leg; decided at the close of T, traded at the open of T+{EXEC_LAG}; "
    f"{N_BOOKS} books start one session apart, annualized spreads averaged, t the median of the {N_BOOKS}",
    f"development {DEV_START} .. {pc.DEV_END.date()}; sub-periods " + ", ".join(s[0] for s in SUBPERIODS)
    + " (reported, not part of the gate)",
    "bases: paper (price returns) and econ (dividends included), both printed; a condition is met only when it "
    "holds on both, which is the worse of the two",
    f"{GATE_PASS} iff gross spread per unit of notional >= {GATE_MIN_SPREAD * 100:.1f} points a year, Newey-West "
    f"t >= {pc.T_MIN}, and trading at the open of T+{DELAY_LAG} keeps >= {GATE_MIN_RETENTION:.0%} of the spread; "
    f"otherwise {FAIL_FAST}: no simulator is written and no short path is built",
    "unusable data (coverage, calendar, look-ahead self-check) ends the run with a message and no verdict",
    f"registered for --stage net (not computed here): equity {EQUITY:,.0f}, each leg {LEG_GROSS:.0%}; PASS iff net "
    f"return >= {100 * NET_MIN_RETURN:.1f} points of equity a year with t >= {pc.T_MIN}, three sub-periods "
    f"positive, alpha against {CALENDAR_TICKER} >= {100 * NET_MIN_ALPHA:.1f} points, still positive under stress "
    f"cost, stress borrow fee and the survivor deduction together, maximum drawdown <= {NET_MAX_DRAWDOWN:.0%}; "
    f"placebo: real above the {PLACEBO_PERCENTILE}th percentile of {PLACEBO_SHUFFLES} shuffles, stale signal below "
    f"{STALE_MAX_SHARE:.0%} of the real net return",
]

# The values --stage net needs and the pre-registration leaves open.  They are
# part of CONSTANTS, so the gate prints them (and their fingerprint) before
# its first return; research/ls_book.py must take them from here unchanged.
NET_CONSTANTS = {
    "NET_SERIES": f"judged per book on its non-overlapping {REBALANCE_EVERY}-session returns on equity, from the "
                  f"open of T+{EXEC_LAG} to the next decision's (the gate's periods and PERIOD_DATING), net of "
                  f"trading cost and borrow fee; annualized x {PERIODS_PER_YEAR:g}, arithmetic; the {N_BOOKS} "
                  f"books' annualized returns averaged, t = median Newey-West t ({NW_LAGS} lags); every pass "
                  "condition must hold on both bases; prices, carried prices, flat decisions and data checks as "
                  "in the gate",
    "NET_SIZING": f"each book starts at {EQUITY:,.0f} and compounds; at each of its rebalances both legs are reset "
                  f"from its equity at that open: short target per name = {LEG_GROSS:.0%} of equity / names in the "
                  "short leg; the long leg is equal dollars per name (fractional shares) scaled to the short "
                  f"notional actually filled, so the book is dollar neutral and no leg exceeds {LEG_GROSS:.0%}",
    "NET_WHOLE_SHARES": f"shares short = floor(target / price + 0.5) ({NET_ROUNDING}) at the unadjusted "
                        f"T+{EXEC_LAG} open (Yahoo's split-adjusted open x the split ratios dated later); a name "
                        f"whose share price exceeds {SHORT_SKIP_MULTIPLE:g} x its target is skipped: not replaced, "
                        "its dollars not redistributed; skipped names are counted",
    "NET_COST": f"{COST_BPS:g} bp (stress {STRESS_COST_BPS:g}) of every dollar traded in either leg at each "
                "rebalance, the reset to equal dollars and the first entry included, the liquidation after the "
                "last period not; charged to the period the trade opens",
    "NET_BORROW": f"{BORROW_FEE:.2%} a year (stress {STRESS_BORROW_FEE:.1%}) of the short market value at the "
                  f"previous close, per calendar day / {NET_DAY_COUNT}; cash and short proceeds earn nothing",
    "NET_ALPHA": f"OLS of a book's {REBALANCE_EVERY}-session net return on {CALENDAR_TICKER}'s return over the same "
                 "open-to-open window (paper: price return, econ: with dividends); the intercept x "
                 f"{PERIODS_PER_YEAR:g}, averaged over the {N_BOOKS} books, is the alpha of the pass line, on both "
                 f"bases; beta and the Newey-West t of alpha ({NW_LAGS} lags, median of the books) are reported",
    "NET_DRAWDOWN": f"each book's equity marked at every session's close ({NET_DRAWDOWN_MARK}), costs and borrow "
                    f"fee accrued; the largest peak-to-trough loss of the WORST of the {N_BOOKS} books is the "
                    "maximum drawdown of the pass line, on both bases",
    "NET_SUBPERIODS": "a period belongs to the sub-period of its entry date; positive = the books' mean annualized "
                      "net return > 0 on both bases, in each of the three",
    "NET_SURVIVOR_A": "for year y, a = table tickers that were members during y, are not members at the last "
                      "snapshot of y and have no Yahoo bars, over the members at the first snapshot in force in y "
                      f"(a renamed ticker counts as gone, which overstates a); deduction = {LEG_GROSS:g} x a x "
                      f"{SURVIVOR_PREMIUM:.0%} of equity a year, spread evenly over the periods of y",
    "NET_STRESS": f"{STRESS_COST_BPS:g} bp, {STRESS_BORROW_FEE:.1%} and the survivor deduction applied together to "
                  "the same trades: the books' mean annualized net return must be > 0 on both bases",
    "NET_PLACEBO": f"shuffle i of {PLACEBO_SHUFFLES} (seed {pc.SEED} + i): at every decision the (SUE, announcement "
                   "age) pairs are permuted among the names ranked that day and the book rules run unchanged; "
                   f"statistic = annualized {NET_PLACEBO_STATISTIC.upper()} return on equity (before cost and "
                   "borrow fee, so that a shuffle's higher turnover does not flatter the real book), mean of the "
                   f"{N_BOOKS} books; the real value must exceed the {PLACEBO_PERCENTILE}th percentile (linear "
                   "interpolation) of the shuffles on both bases",
    "NET_STALE": f"each name's value is replaced by the sue_consensus of its {STALE_QUARTERS}th reported "
                 "announcement before the one in force; ranked names, ages and book rules as in the main cell; its "
                 f"annualized net return must be below {STALE_MAX_SHARE:.0%} of the main cell's on both bases (not "
                 "met when the main cell's is <= 0)",
    "NET_DECILE": f"the top and bottom {NET_DECILE_ENTER_PCT}% enter, a held name leaves beyond "
                  f"{NET_DECILE_EXIT_PCT}%; everything else as the main cell",
    "NET_SEASONAL": "sue_seasonal per announcement as in announcement_panels: (reported EPS - reported EPS four "
                    f"announcements earlier) / std of the previous {SUE_WINDOW} such differences (at least "
                    f"{SUE_MIN_PERIODS}, lagged one), clipped to +-{SUE_CLIP:g}; age rule, tie rule and books as "
                    "the main cell",
    "NET_REVERSAL": f"signal = -(Close[T] / Close[T-{NET_REVERSAL_SESSIONS}] - 1) on Yahoo's split-adjusted close, "
                    "ranked among the main cell's ranked names of that day (ties by ticker order); books as the "
                    "main cell; a net return > 0 on either basis prints COST_MODEL_SUSPECT and changes no verdict",
    "NET_NON_MAIN": "decile, sue_seasonal and reversal are reported and cannot produce a PASS; their p value is "
                    f"the one-sided normal p of the median Newey-West t x {NET_CELLS} cells, capped at 1",
    "NET_REPORTED": "per cell, gross and net: bootstrap interval and deflated Sharpe as in the gate (BOOT_BLOCK, "
                    "N_BOOT, DEFLATED_SHARPE), traded notional per year as in the gate, and the legs: long minus "
                    "pool and pool minus short, gross, the pool being the equal-weighted return of the names "
                    "ranked at the decision over the same period",
    "NET_HOLDOUT": "the books run on from the development period; a period is holdout when its entry date is on or "
                   f"after {pc.HOLDOUT_START.date()}; confirmed iff the annualized net return is >= "
                   f"{100 * HOLDOUT_MIN_NET:.1f} points and the alpha > 0, each on both bases (t reported)",
    "NET_VERDICT_WORDS": "PASS or FAIL for the development run, HOLDOUT-CONFIRMED or HOLDOUT-NOT-CONFIRMED for the "
                         "holdout run",
}

CONSTANTS = {
    "PRICE_START": f"{PRICE_START} (bars are requested from here to {pc.DEV_END.date()})",
    "CALENDAR_TICKER": f"{CALENDAR_TICKER} (its sessions are the calendar; its returns are not used)",
    "PERIODS_PER_YEAR": f"{PERIODS_PER_YEAR:g} (annualized spread = mean {REBALANCE_EVERY}-session spread x "
                        f"{SESSIONS_PER_YEAR}/{REBALANCE_EVERY}, arithmetic; legs reset to equal weight at each rebalance)",
    "NW_LAGS": f"{NW_LAGS} (Bartlett, on one book's non-overlapping {REBALANCE_EVERY}-session spreads)",
    "BOOT_BLOCK, N_BOOT": f"{BOOT_BLOCK} periods, {N_BOOT} circular block resamples per book, percentile 95%, "
                          f"bounds averaged over the {N_BOOKS} books like the spread (reported)",
    "DEFLATED_SHARPE": f"n_trials {pc.N_TRIALS}, trial variance 1/(T-1), median of the {N_BOOKS} books (reported)",
    "SIGNAL_SOURCE": "computed here to the registered definition and compared with announcement_panels; the "
                     f"{MAX_ANNOUNCEMENT_AGE}-day rule and the tie rule use the date of the announcement that "
                     "produced the value",
    "TIE_RULE": "long leg ordered by (SUE high, announcement recent, ticker), short leg by (SUE low, announcement "
                "recent, ticker); both legs prefer the fresher announcement",
    "LEG_SIZES": f"floor({ENTER_PCT}% x ranked) enter, a held name stays within floor({EXIT_PCT}% x ranked)",
    "EXECUTION_PRICE": "Yahoo Open, else that bar's Close; a position is valued at the last such price at or "
                       "before the date (a name whose bars stop keeps its last price until the next decision "
                       "drops it); econ = paper x Adj Close / Close",
    "PERIOD_DATING": "a 5-session period belongs to the year and sub-period of its T+1 entry date; the T+2 "
                     "variant uses the same decisions and the same periods",
    "MIN_RANKED": f"{MIN_RANKED} (fewer ranked names: both legs flat, the period counts as a zero spread)",
    "MAX_EMPTY_SHARE": f"{MAX_EMPTY_SHARE:.0%} of decisions flat: no verdict",
    "MIN_PERIODS": f"{MIN_PERIODS} per book: fewer, no verdict",
    "MIN_EARNINGS_COVERAGE": f"{MIN_EARNINGS_COVERAGE:.0%} of the tickers with prices (known level 98.4%): below, "
                             "no verdict",
    "MIN_PRICE_COVERAGE": "members with " + f"{MIN_CLOSES} closes / members in the table, per year, at least "
                          + ", ".join(f"{c:.2f} in {y}" for y, c in sorted(MIN_PRICE_COVERAGE.items()))
                          + ", linear in between (known levels about 0.61 and 0.91): below in any year, no verdict",
    "UNDATED_CALENDAR": "a ticker whose earnings calendar comes back with a row without a date is dropped whole "
                        "and counted (yfinance then dates every older announcement a quarter early)",
    "MAX_NO_ADJ_SHARE": f"{MAX_NO_ADJ_SHARE:.0%} of tickers without Adj Close (they use price returns on the econ "
                        "basis): above, no verdict",
    "LOOKAHEAD_CHECKS": f"{LOOKAHEAD_CHECKS} decision dates recomputed from data truncated there: any difference, no verdict",
    "EARNINGS_LIMIT": f"{EARNINGS_LIMIT} announcements per name (yfinance get_earnings_dates)",
    "OUTLIER_REPORT": f"single-name period returns beyond +-{OUTLIER_MOVE:.0%} are left in and counted on both "
                      f"bases and both lags; the {OUTLIER_TOP} largest per basis and lag are printed with ticker "
                      "and entry date, and the spread with them left out of their leg is printed; reported only: "
                      "the gate uses the spread with every return left in",
    "VERDICT_WORDS": f"{GATE_PASS} or {FAIL_FAST} for this stage; PASS and FAIL are reserved for --stage net",
    **NET_CONSTANTS,
}


# ----------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------

@dataclass
class GateInputs:
    """Everything the gate reads, already cut at the end of the period."""
    snapshots: pd.DataFrame            # membership table: snapshot date x every ticker of the table, bool
    opens: pd.DataFrame                # sessions x tickers with data: Yahoo Open (split-adjusted)
    closes: pd.DataFrame               # Yahoo Close (split-adjusted, no dividends)
    adj_closes: pd.DataFrame           # Yahoo Adj Close (dividends too)
    events: dict[str, pd.DataFrame]    # per ticker: announcement date -> estimate, actual, ...
    notes: list[str] = field(default_factory=list)     # provenance lines for the Data section
    no_data: list[str] = field(default_factory=list)   # table tickers Yahoo has no bars for
    undated: list[str] = field(default_factory=list)   # tickers dropped for a calendar row without a date

    def truncated(self, day) -> "GateInputs":
        """The same inputs as they would have been loaded on ``day``."""
        day = pd.Timestamp(day)
        return GateInputs(self.snapshots.loc[:day], self.opens.loc[:day], self.closes.loc[:day],
                          self.adj_closes.loc[:day], {s: ev.loc[:day] for s, ev in self.events.items()})


def window_members(snapshots: pd.DataFrame, start, end) -> list[str]:
    """Every ticker that was a member on some day of [start, end]: the
    snapshot in force at ``start`` and those dated up to ``end``."""
    first = max(0, int(snapshots.index.searchsorted(pd.Timestamp(start), side="right")) - 1)
    last = int(snapshots.index.searchsorted(pd.Timestamp(end), side="right"))
    part = snapshots.iloc[first:last]
    return sorted(part.columns[part.to_numpy(dtype=bool).any(axis=0)])


def load_inputs(guard: pc.HoldoutGuard, out: pc.Output, membership_loader=load_sp500_membership,
                download=None, earnings_fetcher=fetch_earnings, pause: float = 15.0) -> GateInputs:
    """Download the development data.  The price request ends at the day the
    guard lets through; the membership table and the earnings calendar have
    no end date at their source and are cut by the guard when loaded.  The
    three callables exist for the tests."""
    end = guard.check(pc.DEV_END)
    notes = []

    table = membership_loader(DEFAULT_UNIVERSE_FILE)
    snapshots = guard.clip(table)
    names = window_members(snapshots, DEV_START, end)
    if not names:
        raise SystemExit("The membership table has no member in the development period; no verdict")
    sha = pc.sha256_file(DEFAULT_UNIVERSE_FILE)[:16] if os.path.exists(DEFAULT_UNIVERSE_FILE) else "-"
    notes.append(f"membership table (fja05680/sp500): sha256 {sha}, {len(snapshots)} of {len(table)} snapshots used "
                 f"({snapshots.index[0].date()} .. {snapshots.index[-1].date()}), {len(names)} tickers were members "
                 f"between {DEV_START} and {end.date()}")

    t0 = time.time()
    out(f"requesting Yahoo daily bars for {len(names)} tickers, {PRICE_START} .. {end.date()} ...")
    bars, missing = pc.yahoo_daily(guard, names + [CALENDAR_TICKER], PRICE_START, end, download=download, pause=pause)
    calendar = bars["Close"][CALENDAR_TICKER].dropna().index
    if len(calendar) == 0:
        raise SystemExit(f"Yahoo returned no {CALENDAR_TICKER} bars, so there is no session calendar; no verdict")
    gone = set(missing)
    has_close = bars["Close"].reindex(calendar).notna().any(axis=0)
    tickers = [t for t in names if t not in gone and bool(has_close.get(t, False))]
    opens = bars["Open"].reindex(index=calendar, columns=tickers)
    closes = bars["Close"].reindex(index=calendar, columns=tickers)
    adj = bars["Adj Close"].reindex(index=calendar, columns=tickers)
    no_data = sorted(set(names) - set(tickers))
    notes.append(f"Yahoo daily bars (auto_adjust off): {calendar[0].date()} .. {calendar[-1].date()}, {len(calendar)} "
                 f"sessions ({CALENDAR_TICKER} calendar), {len(tickers)}/{len(names)} tickers with data "
                 f"({len(no_data)} without: delisted or renamed, listed in the output files); fingerprints open "
                 f"{pc.digest(opens)}, close {pc.digest(closes)}, adj {pc.digest(adj)}; {time.time() - t0:.0f}s")

    t0 = time.time()
    out(f"requesting Yahoo earnings calendars for {len(tickers)} tickers ...")
    fetched = earnings_fetcher(tickers, limit=EARNINGS_LIMIT)
    events, rows_cut, undated = {}, 0, []
    for sym in tickers:
        ev = fetched.get(sym)
        if ev is None or len(ev) == 0:
            continue
        # yfinance 1.5.1 drops the rows without a date and then puts the dates
        # back by row label: every row after a dropped one takes the date of
        # the row below it, so each older EPS sits on the previous quarter's
        # announcement date (a quarter of look-ahead) and the oldest row is
        # left without a date.  That undated row is the only symptom, and the
        # cut below would swallow it: the whole ticker goes instead.
        if pd.isna(pd.DatetimeIndex(ev.index)).any():
            undated.append(sym)
            continue
        kept = guard.clip(ev)
        rows_cut += len(ev) - len(kept)
        if len(kept):
            events[sym] = kept[~kept.index.duplicated(keep="last")].sort_index()
    reported = sum(int(ev["actual"].notna().sum()) for ev in events.values())
    stamp = pc.digest(np.concatenate([ev[["estimate", "actual"]].to_numpy(dtype=float).ravel()
                                      for _, ev in sorted(events.items())] or [np.zeros(0)]))
    notes.append(f"Yahoo earnings calendar: {len(events)}/{len(tickers)} tickers with prices returned announcements, "
                 f"{reported} with a reported EPS dated up to {end.date()} ({rows_cut} later rows cut at load); "
                 f"fingerprint {stamp}; {time.time() - t0:.0f}s")
    notes.append(f"tickers dropped because their calendar has a row without a date: {len(undated)}"
                 + (f" ({', '.join(undated[:30])}{', ...' if len(undated) > 30 else ''}); they count against the "
                    "earnings coverage" if undated else ""))
    return GateInputs(snapshots, opens, closes, adj, events, notes, no_data, undated)


# ----------------------------------------------------------------------
# Signal and eligibility
# ----------------------------------------------------------------------

def event_sue(ev: pd.DataFrame) -> pd.Series:
    """The registered sue_consensus of every announcement with a reported EPS:
    (reported - estimate) over the standard deviation of the previous
    ``SUE_WINDOW`` errors (at least ``SUE_MIN_PERIODS``, lagged one), clipped."""
    reported = ev.dropna(subset=["actual"])
    err = reported["actual"] - reported["estimate"]
    sd = err.rolling(SUE_WINDOW, min_periods=SUE_MIN_PERIODS).std().shift(1)
    return (err / sd.replace(0, np.nan)).clip(-SUE_CLIP, SUE_CLIP)


def signal_panels(events: dict[str, pd.DataFrame], sessions: pd.DatetimeIndex, columns) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(sue, age), sessions x tickers: the SUE of the latest announcement on or
    before the session that has one (known at that close), and the calendar
    days since that announcement."""
    columns = list(columns)
    sue = np.full((len(sessions), len(columns)), np.nan)
    age = np.full((len(sessions), len(columns)), np.nan)
    days = sessions.values.astype("datetime64[D]")
    for j, sym in enumerate(columns):
        ev = events.get(sym)
        if ev is None or len(ev) == 0:
            continue
        values = event_sue(ev).dropna()
        if values.empty:
            continue
        announced = values.index.values.astype("datetime64[D]")
        pos = np.searchsorted(announced, days, side="right") - 1
        known = pos >= 0
        sue[known, j] = values.to_numpy()[pos[known]]
        age[known, j] = (days[known] - announced[pos[known]]).astype(float)
    return (pd.DataFrame(sue, index=sessions, columns=columns), pd.DataFrame(age, index=sessions, columns=columns))


def library_check(events: dict[str, pd.DataFrame], closes: pd.DataFrame, sue: pd.DataFrame, age: pd.DataFrame) -> dict:
    """Compare the signal computed here with announcement_panels' sue_consensus."""
    panels = announcement_panels(events, closes.index, closes, sue_lookback=SUE_WINDOW, sue_clip=SUE_CLIP)
    lib = panels["sue_consensus"].to_numpy(dtype=float)
    own = sue.to_numpy(dtype=float)
    both = np.isfinite(lib) & np.isfinite(own)
    max_diff = float(np.abs(lib[both] - own[both]).max()) if both.any() else 0.0
    only_lib = int((np.isfinite(lib) & ~np.isfinite(own)).sum())
    only_own = int((~np.isfinite(lib) & np.isfinite(own)).sum())
    # The library's days_since counts from the latest reported announcement,
    # whether or not it has a SUE; the value may come from the one before.
    carried = np.isfinite(own) & (age.to_numpy() > panels["days_since"].to_numpy(dtype=float) + 0.5)
    return {"max_diff": max_diff, "cells": int(both.sum()), "only_lib": only_lib, "only_own": only_own,
            "carried": carried, "agrees": max_diff <= SUE_TOLERANCE and only_lib == 0 and only_own == 0}


def priced_members(inputs: GateInputs) -> pd.DataFrame:
    """Members on the day with ``MIN_CLOSES`` closes so far and a close that day."""
    closes = inputs.closes
    member = membership_mask(inputs.snapshots, closes.index, closes.columns)
    listed = closes.notna()
    return member & listed & (listed.cumsum() >= MIN_CLOSES)


def eligibility(inputs: GateInputs, sue: pd.DataFrame, age: pd.DataFrame) -> pd.DataFrame:
    """Names ranked on each day: priced members with a SUE from an announcement
    at most ``MAX_ANNOUNCEMENT_AGE`` calendar days old.  Uses that day and
    earlier days only."""
    return priced_members(inputs) & sue.notna() & (age <= MAX_ANNOUNCEMENT_AGE)


# ----------------------------------------------------------------------
# Books
# ----------------------------------------------------------------------

def select_legs(sue: np.ndarray, age: np.ndarray, eligible: np.ndarray, held_long: np.ndarray,
                held_short: np.ndarray, min_ranked: int = MIN_RANKED) -> tuple[np.ndarray, np.ndarray, int]:
    """One decision: (long, short, names ranked) as boolean arrays over tickers.

    The top ``ENTER_PCT`` percent enter the long leg and a held long stays
    while it is within the top ``EXIT_PCT`` percent; the short leg mirrors it
    from the bottom.  Equal SUEs are ordered by the more recent announcement,
    then by ticker position, in both legs.  Fewer than ``min_ranked`` names,
    or an empty leg: both legs empty.
    """
    long = np.zeros(len(sue), dtype=bool)
    short = np.zeros(len(sue), dtype=bool)
    idx = np.flatnonzero(eligible)
    n = len(idx)
    n_in, n_out = n * ENTER_PCT // 100, n * EXIT_PCT // 100
    if n < min_ranked or n_in == 0:
        return long, short, n
    s, a = sue[idx], age[idx]
    top = idx[np.lexsort((idx, a, -s))]          # best first
    bottom = idx[np.lexsort((idx, a, s))]        # worst first
    long[top[:n_in]] = True
    stay = top[:n_out]
    long[stay[held_long[stay]]] = True
    short[bottom[:n_in]] = True
    stay = bottom[:n_out]
    short[stay[held_short[stay]]] = True
    return long, short, n


@dataclass
class Book:
    offset: int
    positions: np.ndarray      # session positions of its decisions
    long: np.ndarray           # decisions x tickers: target long leg
    short: np.ndarray
    ranked: np.ndarray         # names ranked at each decision


def build_book(offset: int, sue: np.ndarray, age: np.ndarray, eligible: np.ndarray, first: int) -> Book:
    """The targets of the book whose decisions are ``first + offset`` and
    every ``REBALANCE_EVERY`` sessions after it."""
    positions = np.arange(first + offset, len(sue), REBALANCE_EVERY)
    width = sue.shape[1]
    long = np.zeros((len(positions), width), dtype=bool)
    short = np.zeros((len(positions), width), dtype=bool)
    ranked = np.zeros(len(positions), dtype=int)
    held_long = np.zeros(width, dtype=bool)
    held_short = np.zeros(width, dtype=bool)
    for j, p in enumerate(positions):
        held_long, held_short, ranked[j] = select_legs(sue[p], age[p], eligible[p], held_long, held_short)
        long[j], short[j] = held_long, held_short
    return Book(offset, positions, long, short, ranked)


@dataclass
class Decisions:
    sue: pd.DataFrame
    age: pd.DataFrame
    eligible: pd.DataFrame
    first: int                 # position of the first decision session
    books: list[Book]


def decide(inputs: GateInputs) -> Decisions:
    """Signal, eligibility and the targets of the five books."""
    sessions = inputs.closes.index
    sue, age = signal_panels(inputs.events, sessions, inputs.closes.columns)
    eligible = eligibility(inputs, sue, age)
    first = int(sessions.searchsorted(pd.Timestamp(DEV_START)))
    s, a, e = sue.to_numpy(), age.to_numpy(), eligible.to_numpy(dtype=bool)
    return Decisions(sue, age, eligible, first, [build_book(k, s, a, e, first) for k in range(N_BOOKS)])


def target_weights(inputs: GateInputs, decisions: Decisions | None = None) -> pd.DataFrame:
    """Target weights by decision date (every session from the first decision
    belongs to exactly one book): +1/n over the long leg, -1/n over the short."""
    d = decisions if decisions is not None else decide(inputs)
    sessions, columns = inputs.closes.index, inputs.closes.columns
    weights = np.zeros((len(sessions) - d.first, len(columns)))
    for book in d.books:
        rows = book.positions - d.first
        n_long = np.maximum(book.long.sum(axis=1, keepdims=True), 1)
        n_short = np.maximum(book.short.sum(axis=1, keepdims=True), 1)
        weights[rows] = book.long / n_long - book.short / n_short
    return pd.DataFrame(weights, index=sessions[d.first:], columns=columns)


def execution_prices(inputs: GateInputs) -> tuple[dict[str, np.ndarray], np.ndarray, int]:
    """({basis: carried execution price, sessions x tickers}, the uncarried
    paper price, tickers without any dividend-adjusted close)."""
    opens = inputs.opens.where(inputs.opens > 0)
    closes = inputs.closes.where(inputs.closes > 0)
    paper = opens.combine_first(closes)
    factor = (inputs.adj_closes / closes).where(lambda f: np.isfinite(f) & (f > 0)).ffill()
    has_bars = closes.notna().any(axis=0)
    no_adj = has_bars & ~factor.notna().any(axis=0)
    factor.loc[:, no_adj[no_adj].index] = 1.0
    econ = paper * factor
    return ({"paper": paper.ffill().to_numpy(dtype=float), "econ": econ.ffill().to_numpy(dtype=float)},
            paper.to_numpy(dtype=float), int(no_adj.sum()))


def _leg_mean(ret: np.ndarray, leg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ok = leg & np.isfinite(ret)
    count = ok.sum(axis=1)
    total = np.where(ok, ret, 0.0).sum(axis=1)
    return np.divide(total, count, out=np.zeros(len(count)), where=count > 0), count


def _completed(book: Book, sessions: pd.DatetimeIndex) -> tuple[int, np.ndarray, np.ndarray]:
    """(number of completed periods, their decision positions, the next
    decisions' positions): a period is complete when the next decision's
    T+``DELAY_LAG`` session exists."""
    pos = book.positions
    last = len(sessions) - 1
    n = int((pos[1:] + DELAY_LAG <= last).sum()) if len(pos) > 1 else 0
    return n, pos[:n], pos[1:n + 1]


def book_periods(book: Book, sessions: pd.DatetimeIndex, prices: dict[str, np.ndarray], raw: np.ndarray) -> pd.DataFrame:
    """One row per completed period of a book: the equal-weighted return of
    each leg from the open of T+lag to the open of the next decision's T+lag,
    for both bases and both lags, and their difference.  Per basis and lag
    also the number of single-name returns beyond ``OUTLIER_MOVE`` inside a
    leg (``*_big_*``) and the spread with those returns left out of their
    leg (``*_trim_*``); neither enters the gate."""
    n, start, stop = _completed(book, sessions)
    long, short = book.long[:n], book.short[:n]
    held = long | short
    data = {
        "book": np.full(n, book.offset),
        "decision": sessions[start],
        "entry": sessions[start + EXEC_LAG],
        "exit": sessions[stop + EXEC_LAG],
        "n_ranked": book.ranked[:n],
        "n_long": long.sum(axis=1),
        "n_short": short.sum(axis=1),
    }
    for basis, px in prices.items():
        for lag in (EXEC_LAG, DELAY_LAG):
            with np.errstate(divide="ignore", invalid="ignore"):
                ret = px[stop + lag] / px[start + lag] - 1.0
            long_ret, long_n = _leg_mean(ret, long)
            short_ret, short_n = _leg_mean(ret, short)
            both = (long_n > 0) & (short_n > 0)
            data[f"{basis}_long_t{lag}"] = np.where(both, long_ret, 0.0)
            data[f"{basis}_short_t{lag}"] = np.where(both, short_ret, 0.0)
            data[f"{basis}_spread_t{lag}"] = np.where(both, long_ret - short_ret, 0.0)
            with np.errstate(invalid="ignore"):
                big = held & (np.abs(ret) > OUTLIER_MOVE)
            trimmed = np.where(big, np.nan, ret)
            long_ret, long_n = _leg_mean(trimmed, long)
            short_ret, short_n = _leg_mean(trimmed, short)
            data[f"{basis}_big_t{lag}"] = big.sum(axis=1)
            data[f"{basis}_trim_t{lag}"] = np.where((long_n > 0) & (short_n > 0), long_ret - short_ret, 0.0)
            if basis == "paper" and lag == EXEC_LAG:
                data["flat"] = ~both
                data["unpriced"] = (held & ~np.isfinite(ret)).sum(axis=1)
                data["carried"] = (held & ~np.isfinite(raw[start + EXEC_LAG])).sum(axis=1)
    return pd.DataFrame(data)


def largest_moves(book: Book, sessions: pd.DatetimeIndex, columns, prices: dict[str, np.ndarray],
                  top: int = OUTLIER_SAVED) -> pd.DataFrame:
    """The ``top`` largest single-name period returns (by absolute value)
    inside the legs of one book, for each basis and lag: which ticker, which
    leg, from which entry date.  A wrong price at a rebalance open shows up
    here by name; the period table only has it averaged into a leg."""
    n, start, stop = _completed(book, sessions)
    columns = np.asarray(list(columns), dtype=object)
    held = book.long[:n] | book.short[:n]
    rows = []
    for basis, px in prices.items():
        for lag in (EXEC_LAG, DELAY_LAG):
            with np.errstate(divide="ignore", invalid="ignore"):
                ret = px[stop + lag] / px[start + lag] - 1.0
            size = np.where(held & np.isfinite(ret), np.abs(ret), -1.0)
            flat = np.argsort(-size, axis=None, kind="stable")[:top]
            for i, j in zip(*np.unravel_index(flat, size.shape)):
                if size[i, j] < 0:
                    break
                rows.append({"basis": basis, "lag": lag, "book": book.offset, "ticker": columns[j],
                             "leg": "long" if book.long[i, j] else "short", "entry": sessions[start[i] + lag],
                             "exit": sessions[stop[i] + lag], "return": float(ret[i, j])})
    return pd.DataFrame(rows, columns=["basis", "lag", "book", "ticker", "leg", "entry", "exit", "return"])


def traded_notional(leg: np.ndarray) -> float:
    """Mean of sum |change of equal weights| per rebalance of one leg (buys
    plus sells, in units of the leg's notional), the first entry left out."""
    if len(leg) < 2:
        return float("nan")
    weights = leg / np.maximum(leg.sum(axis=1, keepdims=True), 1)
    return float(np.abs(np.diff(weights, axis=0)).sum(axis=1).mean())


# ----------------------------------------------------------------------
# Statistics and the gate rule
# ----------------------------------------------------------------------

def summarize(periods: pd.DataFrame) -> dict:
    """Per basis: the five books' annualized spreads averaged, the median of
    their Newey-West t, the same spread traded a session later and what it
    keeps, sub-periods, and the reported bootstrap interval (bounds averaged
    like the spread) and deflated Sharpe (the median, like the t).  When the
    periods carry them, also the reported outlier view: per lag the number
    of single-name returns beyond ``OUTLIER_MOVE`` and the spread without
    them (``big``, ``trimmed``); the gate never reads those."""
    out = {}
    for basis in BASES:
        main, late = f"{basis}_spread_t{EXEC_LAG}", f"{basis}_spread_t{DELAY_LAG}"
        rows = []
        for k, part in periods.groupby("book"):
            x = part[main].to_numpy(dtype=float)
            lo, hi = pc.block_bootstrap_ci(x, BOOT_BLOCK, N_BOOT, 0.95, pc.SEED + int(k))
            row = {"book": int(k), "periods": len(x), "spread": x.mean() * PERIODS_PER_YEAR,
                   "t": pc.nw_t(x, NW_LAGS), "delayed": part[late].mean() * PERIODS_PER_YEAR,
                   "ci_lo": lo * PERIODS_PER_YEAR, "ci_hi": hi * PERIODS_PER_YEAR,
                   "dsr": pc.deflated_sharpe(x, pc.N_TRIALS)[0]}
            for label, a, b in SUBPERIODS:
                inside = part[(part["entry"] >= pd.Timestamp(a)) & (part["entry"] <= pd.Timestamp(b))]
                row[label] = inside[main].mean() * PERIODS_PER_YEAR if len(inside) else float("nan")
            for lag in (EXEC_LAG, DELAY_LAG):
                if f"{basis}_trim_t{lag}" in part:
                    row[f"trim_t{lag}"] = part[f"{basis}_trim_t{lag}"].mean() * PERIODS_PER_YEAR
                    row[f"big_t{lag}"] = int(part[f"{basis}_big_t{lag}"].sum())
            rows.append(row)
        books = pd.DataFrame(rows)
        spread, delayed = float(books["spread"].mean()), float(books["delayed"].mean())
        out[basis] = {
            "spread": spread,
            "t": float(books["t"].median()),
            "delayed": delayed,
            "retention": delayed / spread if spread > 0 else float("nan"),
            "ci": (float(books["ci_lo"].mean()), float(books["ci_hi"].mean())),
            "dsr": float(books["dsr"].median()),
            "subperiods": {label: float(books[label].mean()) for label, _, _ in SUBPERIODS},
            "trimmed": {lag: float(books[f"trim_t{lag}"].mean()) for lag in (EXEC_LAG, DELAY_LAG)
                        if f"trim_t{lag}" in books},
            "big": {lag: int(books[f"big_t{lag}"].sum()) for lag in (EXEC_LAG, DELAY_LAG) if f"big_t{lag}" in books},
            "books": books,
        }
    return out


def gate_decision(summary: dict) -> tuple[str, list[dict]]:
    """(GATE-PASS or FAIL-FAST, the conditions).  Each condition is a dict
    with basis, what ("spread", "t" or "kept"), value, needs and met; every
    one must hold on both bases, and a missing value is not met."""
    checks = []
    for basis in BASES:
        s = summary[basis]
        for what, value, needs in (("spread", s["spread"], GATE_MIN_SPREAD), ("t", s["t"], pc.T_MIN),
                                   ("kept", s["retention"], GATE_MIN_RETENTION)):
            checks.append({"basis": basis, "what": what, "value": float(value), "needs": needs,
                           "met": bool(value >= needs)})
    return (GATE_PASS if all(c["met"] for c in checks) else FAIL_FAST), checks


def lookahead_check(inputs: GateInputs, decisions: Decisions) -> list[pd.Timestamp]:
    """Recompute the targets from inputs truncated at a few seeded decision
    dates; every decision up to the cut must be identical.  Raises SystemExit
    on any difference."""
    sessions = inputs.closes.index
    candidates = np.arange(decisions.first + 250, len(sessions) - 1)
    if len(candidates) == 0:
        return []
    rng = np.random.default_rng(pc.SEED)
    picks = np.sort(rng.choice(candidates, size=min(LOOKAHEAD_CHECKS, len(candidates)), replace=False))
    days = []
    for p in picks:
        day = sessions[p]
        cut = decide(inputs.truncated(day))
        for full, part in zip(decisions.books, cut.books):
            m = len(part.positions)
            same = (np.array_equal(full.positions[:m], part.positions) and np.array_equal(full.long[:m], part.long)
                    and np.array_equal(full.short[:m], part.short))
            if not same:
                raise SystemExit(f"Look-ahead self-check failed: the targets of book {full.offset} up to {day.date()} "
                                 "change when later data is removed; no verdict")
        days.append(day)
    return days


def coverage_by_year(inputs: GateInputs, decisions: Decisions, periods: pd.DataFrame) -> pd.DataFrame:
    """Averages per session, by development year: members in the table, those
    with 252 closes and a close, with a SUE, ranked (announcement within 100
    days), and the mean size of each leg."""
    sessions = inputs.closes.index
    dev = sessions >= pd.Timestamp(DEV_START)
    year = sessions[dev].year
    members = membership_mask(inputs.snapshots, sessions, list(inputs.snapshots.columns)).sum(axis=1)[dev]
    priced = priced_members(inputs)
    with_sue = (priced & decisions.sue.notna()).sum(axis=1)[dev]
    table = pd.DataFrame({
        "members": members.groupby(year).mean(),
        "priced": priced.sum(axis=1)[dev].groupby(year).mean(),
        "with SUE": with_sue.groupby(year).mean(),
        "ranked": decisions.eligible.sum(axis=1)[dev].groupby(year).mean(),
    })
    table["priced/members"] = table["priced"] / table["members"]
    table["ranked/priced"] = table["ranked"] / table["priced"]
    legs = periods.groupby(periods["entry"].dt.year)[["n_long", "n_short"]].mean()
    table["long"], table["short"] = legs["n_long"], legs["n_short"]
    table.index.name = "year"
    return table


@dataclass
class GateResult:
    word: str
    note: str
    checks: list
    summary: dict
    periods: pd.DataFrame
    coverage: pd.DataFrame
    weights: pd.DataFrame
    signal_check: dict
    no_data: list
    moves: pd.DataFrame        # the largest single-name period returns, by book, basis and lag


def _pts(x: float) -> str:
    return f"{100 * x:+.2f}" if np.isfinite(x) else "nan"


def run_gate(inputs: GateInputs, out: pc.Output) -> GateResult:
    """The whole gate on loaded inputs: checks first (unusable data raises
    SystemExit before any return is printed), then the tables and the
    decision lines.  The caller prints the VERDICT line."""
    sessions = inputs.closes.index
    if len(sessions) == 0 or inputs.closes.shape[1] == 0:
        raise SystemExit("No price data; no verdict")
    if sessions[-1] > pc.DEV_END:
        raise pc.HoldoutViolation(f"the gate was handed bars up to {sessions[-1].date()}")

    priced_tickers = [c for c in inputs.closes.columns if inputs.closes[c].notna().any()]
    with_events = [c for c in priced_tickers if c in inputs.events and inputs.events[c]["actual"].notna().any()]
    share = len(with_events) / max(len(priced_tickers), 1)
    if share < MIN_EARNINGS_COVERAGE:
        raise SystemExit(f"Earnings coverage {share:.1%} of the tickers with prices is below "
                         f"{MIN_EARNINGS_COVERAGE:.0%}: Yahoo dropped too many requests; rerun the workflow, no verdict")

    decisions = decide(inputs)
    check = library_check(inputs.events, inputs.closes, decisions.sue, decisions.age)
    prices, raw, no_adj = execution_prices(inputs)
    if no_adj > MAX_NO_ADJ_SHARE * len(priced_tickers):
        raise SystemExit(f"{no_adj} of {len(priced_tickers)} tickers have no dividend-adjusted close "
                         f"(more than {MAX_NO_ADJ_SHARE:.0%}); no verdict")
    periods = pd.concat([book_periods(b, sessions, prices, raw) for b in decisions.books], ignore_index=True)
    per_book = periods.groupby("book").size().reindex(range(N_BOOKS), fill_value=0)
    if per_book.min() < MIN_PERIODS:
        raise SystemExit(f"Only {int(per_book.min())} completed periods in a book (at least {MIN_PERIODS} are needed: "
                         f"{DEV_START} .. {pc.DEV_END.date()}); the bars are incomplete, no verdict")
    coverage = coverage_by_year(inputs, decisions, periods)
    coverage["floor"] = [min_price_coverage(int(y)) for y in coverage.index]
    low = coverage[~(coverage["priced/members"] >= coverage["floor"])]         # a missing ratio is low too
    if len(low):
        shown = ", ".join(f"{int(y)}: {r:.2f} < {f:.2f}" for y, r, f in zip(low.index, low["priced/members"], low["floor"]))
        raise SystemExit(f"Members with {MIN_CLOSES} closes fall below the registered share of the table ({shown}); "
                         "the price download is incomplete (Yahoo dropped live tickers), rerun the workflow; "
                         "no verdict")
    flat_share = float(periods["flat"].mean())
    if flat_share > MAX_EMPTY_SHARE:
        raise SystemExit(f"{flat_share:.1%} of the decisions rank fewer than {MIN_RANKED} names "
                         f"(more than {MAX_EMPTY_SHARE:.0%}); no verdict")
    checked_days = lookahead_check(inputs, decisions)
    summary = summarize(periods)
    word, checks = gate_decision(summary)
    weights = target_weights(inputs, decisions)
    moves = pd.concat([largest_moves(b, sessions, inputs.closes.columns, prices) for b in decisions.books],
                      ignore_index=True)
    moves = moves.reindex(moves["return"].abs().sort_values(ascending=False, kind="stable").index)

    # -- everything above passed.  The text is built in full before a line of
    # it is printed, so a formatting error cannot leave returns on the page
    # without the decision lines.
    body: list[tuple[str, bool]] = []

    def say(text: str, key: bool = False) -> None:
        body.append((text, key))

    say("\n== Data")
    for line in inputs.notes:
        say(line)
    say(f"tickers with prices and a reported announcement: {len(with_events)}/{len(priced_tickers)} ({share:.1%}); "
        f"tickers without a dividend-adjusted close: {no_adj}")

    say(f"\n== Signal: sue_consensus as registered (window {SUE_WINDOW}, at least {SUE_MIN_PERIODS}, lagged one, "
        f"clipped at +-{SUE_CLIP:g})")
    if check["agrees"]:
        say(f"quant.data.earnings.announcement_panels agrees with the definition computed here: max |difference| "
            f"{check['max_diff']:.1e} over {check['cells']} ticker-days, none defined in only one of the two")
    else:
        say(f"DIFFERENCE: announcement_panels departs from the registered definition: max |difference| "
            f"{check['max_diff']:.3g} over {check['cells']} ticker-days, {check['only_lib']} defined only in the "
            f"library, {check['only_own']} only here; the study uses the definition computed here", key=True)
    eligible = decisions.eligible.to_numpy(dtype=bool)
    stale = int((check["carried"] & eligible).sum())
    say(f"ranked ticker-days whose value comes from the announcement before the latest reported one (the latest "
        f"has no SUE): {stale} of {int(eligible.sum())}; the {MAX_ANNOUNCEMENT_AGE}-day rule counts from the "
        "announcement that produced the value")

    say("\n== Coverage by year, averages per session (members: the whole table; priced: with "
        f"{MIN_CLOSES} closes and a close that day; ranked: with a SUE at most {MAX_ANNOUNCEMENT_AGE} days old; "
        "long, short: names per leg)\n")
    shown = coverage.round(2)
    for col in ("members", "priced", "with SUE", "ranked", "long", "short"):
        shown[col] = coverage[col].round(0).astype("Int64")
    say(shown.to_string())
    say(f"\nlook-ahead self-check: targets recomputed from data truncated at "
        f"{', '.join(str(d.date()) for d in checked_days) or '-'} are identical up to each date")
    say(f"data checks ({EXEC_LAG}-session lag, paper basis): flat decisions {int(periods['flat'].sum())} of "
        f"{len(periods)}; positions entered at a carried price {int(periods['carried'].sum())}; positions without a "
        f"price {int(periods['unpriced'].sum())}")

    span = f"{periods['entry'].min().date()} .. {periods['exit'].max().date()}"
    say(f"\n== Gate: gross spread of the registered books (enter {ENTER_PCT}%, leave beyond {EXIT_PCT}%), {span}, per "
        f"unit of notional, points a year (mean of {N_BOOKS} books); "
        f"t = median Newey-West t ({NW_LAGS} lags); T+{DELAY_LAG} = every trade a session later; boot = block "
        f"bootstrap 95% of the T+{EXEC_LAG} spread and DSR = deflated Sharpe with {pc.N_TRIALS} trials "
        "(both reported, not part of the gate)\n")
    rows = []
    for basis in BASES:
        s = summary[basis]
        row = {"basis": basis, f"T+{EXEC_LAG}": _pts(s["spread"]), "t": f"{s['t']:.2f}",
               f"T+{DELAY_LAG}": _pts(s["delayed"]),
               "kept": f"{s['retention']:.2f}" if np.isfinite(s["retention"]) else "nan",
               "boot 95%": f"{_pts(s['ci'][0])} .. {_pts(s['ci'][1])}", "DSR": f"{s['dsr']:.2f}"}
        row.update({label: _pts(v) for label, v in s["subperiods"].items()})
        rows.append(row)
    say(pd.DataFrame(rows).to_string(index=False))
    say("\nby book (decisions one session apart):\n")
    by_book = pd.DataFrame({"periods": summary["paper"]["books"].set_index("book")["periods"]})
    for basis in BASES:
        b = summary[basis]["books"].set_index("book")
        by_book[f"{basis} T+{EXEC_LAG}"] = (100 * b["spread"]).round(2)
        by_book[f"{basis} t"] = b["t"].round(2)
        by_book[f"{basis} T+{DELAY_LAG}"] = (100 * b["delayed"]).round(2)
    say(by_book.to_string())
    long_turn = np.mean([traded_notional(b.long) for b in decisions.books]) * PERIODS_PER_YEAR
    short_turn = np.mean([traded_notional(b.short) for b in decisions.books]) * PERIODS_PER_YEAR
    say(f"\nnames per leg: long {periods['n_long'].mean():.0f}, short {periods['n_short'].mean():.0f}; traded "
        f"notional per year, buys plus sells in units of a leg's notional: long {long_turn:.1f}, short "
        f"{short_turn:.1f} (reported; the gate charges nothing)")

    say(f"\n== Outliers (reported; the gate uses every return as it is): single-name {REBALANCE_EVERY}-session "
        f"returns beyond +-{OUTLIER_MOVE:.0%} inside a leg, and the spread with them left out of their leg")
    for basis in BASES:
        s = summary[basis]
        say(f"  {basis}: " + "; ".join(f"T+{lag}: {s['big'][lag]} such returns, spread without them "
                                       f"{_pts(s['trimmed'][lag])} (with them "
                                       f"{_pts(s['spread'] if lag == EXEC_LAG else s['delayed'])})"
                                       for lag in (EXEC_LAG, DELAY_LAG)))
    top = pd.concat([moves[(moves["basis"] == basis) & (moves["lag"] == lag)].head(OUTLIER_TOP)
                     for basis in BASES for lag in (EXEC_LAG, DELAY_LAG)])
    if len(top):
        top["entry"] = top["entry"].dt.strftime("%Y-%m-%d")
        top["return"] = (100 * top["return"]).map("{:+.1f}%".format)
        say(f"the {OUTLIER_TOP} largest single-name returns per basis and lag (a wrong price at a rebalance open "
            "would show here by name):\n")
        say(top[["basis", "lag", "book", "ticker", "leg", "entry", "return"]].to_string(index=False))

    say(f"\n== Gate decision (pre-registered; every condition on both bases, {DEV_START[:4]}-{pc.DEV_END.year}, "
        f"{int(per_book.min())} to {int(per_book.max())} periods a book)", key=True)
    labels = {"spread": "gross spread per unit of notional, points a year",
              "t": f"Newey-West t (median of {N_BOOKS} books)",
              "kept": f"share of the spread kept when trading at T+{DELAY_LAG}"}
    for c in checks:
        if c["what"] == "spread":
            value, needs = _pts(c["value"]), f"{100 * c['needs']:.2f}"
        else:
            value, needs = (f"{c['value']:.2f}" if np.isfinite(c["value"]) else "nan"), f"{c['needs']:.2f}"
        say(f"  {c['basis']}: {labels[c['what']]}: {value}, needs >= {needs}: {'met' if c['met'] else 'not met'}",
            key=True)
    if word == FAIL_FAST:
        say(f"  {FAIL_FAST}: the simulator (--stage net) is not written and no short path is built", key=True)
    else:
        say(f"  {GATE_PASS}: the gate is passed; this is not a PASS of the study, which --stage net decides", key=True)
    p, e = summary["paper"], summary["econ"]
    note = (f"gross spread paper {_pts(p['spread'])} / econ {_pts(e['spread'])} points a year, t {p['t']:.2f} / "
            f"{e['t']:.2f}, kept at T+{DELAY_LAG} {p['retention']:.2f} / {e['retention']:.2f}; needs "
            f"{100 * GATE_MIN_SPREAD:.1f}, {pc.T_MIN}, {GATE_MIN_RETENTION:.2f} on both")
    for text, key in body:
        out(text, key=key)
    return GateResult(word, note, checks, summary, periods, coverage, weights, check, list(inputs.no_data), moves)


def write_outputs(result: GateResult, out_dir, prefix: str) -> None:
    """Detail files under research/out (uploaded as the run's artifact)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result.periods.to_csv(out_dir / f"{prefix}_periods.csv", index=False, float_format="%.8f")
    result.coverage.to_csv(out_dir / f"{prefix}_coverage.csv", float_format="%.4f")
    result.moves.to_csv(out_dir / f"{prefix}_largest_moves.csv", index=False, float_format="%.6f")
    for basis in BASES:
        result.summary[basis]["books"].to_csv(out_dir / f"{prefix}_books_{basis}.csv", index=False, float_format="%.6f")
    (out_dir / f"{prefix}_tickers_without_data.txt").write_text("\n".join(result.no_data) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------
# Synthetic data (selftest and unit tests; no network)
# ----------------------------------------------------------------------

def synthetic_inputs(drift_bp: float = SELFTEST_DRIFT_BP, dividend_gap: float = SELFTEST_DIVIDEND_GAP,
                     n_names: int = 200, seed: int = pc.SEED, end=pc.DEV_END) -> GateInputs:
    """A panel with a known answer.

    A fifth of the names always beats its estimate by a wide margin (SUE at
    the +10 clip), a fifth always misses (-10), the rest surprise around
    zero; the first fifth drifts ``drift_bp`` basis points a day in log
    price, the second minus that, on top of a common market factor.  The
    quintile legs are therefore exactly those two groups and the gross paper
    spread is 2 x drift x 252 a year.  The losing fifth yields
    ``dividend_gap`` more in dividends, so the economic spread is that much
    lower.  A few names list late, one stops trading, a few join or leave the
    index, a few announcements lack an estimate, and the membership table
    has tickers without any bars, as the real one does.
    """
    rng = np.random.default_rng(seed)
    sessions = pd.bdate_range(PRICE_START, pd.Timestamp(end))
    T = len(sessions)
    names = [f"S{i:03d}" for i in range(n_names)]
    kind = np.zeros(n_names, dtype=int)
    order = rng.permutation(n_names)
    fifth = n_names // 5
    kind[order[:fifth]] = 1
    kind[order[fifth:2 * fifth]] = -1
    neutral = [i for i in range(n_names) if kind[i] == 0]

    market = rng.normal(0.0003, 0.010, size=T)
    log_ret = market[:, None] + drift_bp * 1e-4 * kind[None, :] + rng.normal(0.0, 0.004, size=(T, n_names))
    close = 50.0 * np.exp(np.cumsum(log_ret, axis=0))
    previous = np.vstack([np.full((1, n_names), 50.0), close[:-1]])
    open_ = previous * np.exp(0.4 * log_ret)
    dividend_yield = 0.02 + dividend_gap * (kind == -1)
    years_back = (np.arange(T) - (T - 1)) / SESSIONS_PER_YEAR
    adj = close * np.exp(years_back[:, None] * dividend_yield[None, :])

    late, stopped = neutral[:6], neutral[6]
    for values in (close, open_, adj):
        values[:min(900, T), late] = np.nan
        values[min(2600, T):, stopped] = np.nan

    joiners, leavers = neutral[7:15], neutral[15:19]
    ghosts = [f"X{i:02d}" for i in range(15)]
    snap_dates = pd.to_datetime(["2006-01-03", "2011-03-01", "2016-09-01"])
    snapshots = pd.DataFrame(True, index=snap_dates, columns=names + ghosts)
    snapshots.iloc[0, joiners] = False
    snapshots.iloc[1, leavers] = False
    snapshots.iloc[2, [snapshots.columns.get_loc(g) for g in ghosts[:8]]] = False
    snapshots = snapshots.loc[:pd.Timestamp(end)]

    events = {}
    for i, name in enumerate(names):
        first = pd.Timestamp("2003-01-15") + pd.Timedelta(days=int(rng.integers(0, 76)))
        dates = pd.date_range(first, pd.Timestamp(end), freq="91D")
        n = len(dates)
        if kind[i] == 0:
            err = rng.normal(0.0, 0.05, size=n)
        else:
            err = 0.20 * kind[i] + rng.normal(0.0, 0.01, size=n)
        estimate = np.full(n, 2.0)
        if kind[i] == 0:
            estimate[rng.random(n) < 0.01] = np.nan
        actual = 2.0 + err
        events[name] = pd.DataFrame({"estimate": estimate, "actual": actual, "surprise_pct": 100 * err / 2.0,
                                     "after_close": rng.random(n) < 0.4}, index=dates)

    def panel(values):
        return pd.DataFrame(values, index=sessions, columns=names)

    notes = [f"synthetic panel: {n_names} names ({fifth} drifting {drift_bp:+g} bp a day, {fifth} the opposite), "
             f"{T} sessions {sessions[0].date()} .. {sessions[-1].date()}, {len(ghosts)} table tickers without bars; "
             f"fingerprints open {pc.digest(open_)}, close {pc.digest(close)}, adj {pc.digest(adj)}"]
    return GateInputs(snapshots, panel(open_), panel(close), panel(adj), events, notes)


def selftest() -> int:
    """The whole gate on synthetic data with a planted spread: the recovered
    spread must match the planted one, a panel without a spread must fail."""
    t0 = time.time()
    out = pc.Output()
    guard = pc.HoldoutGuard()
    out("SELFTEST: synthetic data, no network; nothing below is a research result", key=True)
    pc.protocol_header(out, TITLE, "gate, selftest on synthetic data", RULES, CONSTANTS, guard, study=STUDY)
    planted = 2 * SELFTEST_DRIFT_BP * 1e-4 * SESSIONS_PER_YEAR
    result = run_gate(synthetic_inputs(), out)
    write_outputs(result, OUT_DIR, "ls_sue_selftest")
    zero = run_gate(synthetic_inputs(drift_bp=0.0), pc.Output(stream=io.StringIO()))

    paper, econ = result.summary["paper"], result.summary["econ"]
    tests = [
        (f"planted paper spread {_pts(planted)} recovered as {_pts(paper['spread'])}",
         abs(paper["spread"] - planted) <= SELFTEST_TOLERANCE),
        (f"planted econ spread {_pts(planted - SELFTEST_DIVIDEND_GAP)} recovered as {_pts(econ['spread'])}",
         abs(econ["spread"] - (planted - SELFTEST_DIVIDEND_GAP)) <= SELFTEST_TOLERANCE),
        (f"a persistent spread keeps its size at T+{DELAY_LAG}: {paper['retention']:.2f}",
         abs(paper["retention"] - 1.0) <= 0.15),
        (f"the planted panel passes the gate: {result.word}", result.word == GATE_PASS),
        (f"a panel without a spread ({_pts(zero.summary['paper']['spread'])}) does not: {zero.word}",
         zero.word == FAIL_FAST and abs(zero.summary["paper"]["spread"]) < GATE_MIN_SPREAD),
        ("the signal computed here equals announcement_panels", bool(result.signal_check["agrees"])),
    ]
    out("\n== Selftest", key=True)
    for label, ok in tests:
        out(f"  {'ok  ' if ok else 'FAIL'} {label}", key=True)
    failed = [label for label, ok in tests if not ok]
    if failed:
        raise SystemExit("SELFTEST FAILED: " + "; ".join(failed))
    out(f"  run time {time.time() - t0:.0f}s", key=True)
    out.verdict("SELFTEST-OK", "synthetic data, not a research result", report=OUT_DIR / "ls_sue_selftest_report.txt")
    return 0


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def gate_record_lines(entry: dict, run: str) -> tuple[str, str]:
    """(a line for the top of a gate run, a line for its end).  The gate
    counts once among the study's printed returns and the run cannot write
    the state file, so the first says whether the file already records a
    gate run (then this one is a rerun and must be accounted for) and the
    second what to commit there before anything else is dispatched."""
    fingerprint = pc.constants_fingerprint(CONSTANTS)
    earlier = entry.get("gate_run", "")
    if earlier:
        top = (f"  RERUN OF THE GATE: {pc.STATE_FILE} records that the gate printed its returns in run {earlier}. "
               "The gate counts once: this run is either the one registered error fix (state what was fixed in the "
               f"pre-registration) or N_TRIALS goes from {pc.N_TRIALS} to {pc.N_TRIALS + 1}")
    else:
        top = (f"  {pc.STATE_FILE} records no earlier gate run: this is the gate's one registered printing of "
               "returns")
    end = (f"  to record before anything else is dispatched, in {pc.STATE_FILE} under {STUDY}: "
           f"\"gate_run\": \"{run or '<this run id>'}\", \"protocol_fingerprint\": \"{fingerprint}\"")
    return top, end


def gate() -> int:
    t0 = time.time()
    out = pc.Output()
    guard = pc.HoldoutGuard()
    state = pc.load_state()
    pc.protocol_header(out, TITLE, "gate", RULES, CONSTANTS, guard, study=STUDY, state=state)
    top, end = gate_record_lines(pc.study_state(state, STUDY), os.environ.get("GITHUB_RUN_ID", ""))
    out(top, key=True)
    inputs = load_inputs(guard, out)
    result = run_gate(inputs, out)
    # The returns are printed by now: a failure to write the detail files must not cost the verdict line.
    try:
        write_outputs(result, OUT_DIR, "ls_sue_gate")
        out(f"  run time {time.time() - t0:.0f}s; detail in {OUT_DIR}/ls_sue_gate_*", key=True)
    except Exception as exc:
        out(f"  run time {time.time() - t0:.0f}s; the detail files could not be written: {exc!r}", key=True)
    out(end, key=True)
    # The report is written before the verdict is printed: nothing may follow the VERDICT line.
    out.verdict(result.word, result.note, report=OUT_DIR / "ls_sue_gate_report.txt")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", choices=["gate", "net"],
                    help="gate: the gross spread of the registered books (fast fail); net: refused until the gate "
                         "has passed")
    ap.add_argument("--holdout", action="store_true",
                    help="belongs to --stage net (once, after a development PASS); refused here")
    ap.add_argument("--selftest", action="store_true",
                    help="run the whole gate on synthetic data with a planted spread (no network)")
    args = ap.parse_args(argv)
    np.random.seed(pc.SEED)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_rows", 200)
    if args.selftest:
        return selftest()
    if args.stage is None:
        ap.error("choose --stage gate (or --selftest)")
    if args.stage == "net":
        raise SystemExit(NET_REFUSAL)
    if args.holdout:
        raise SystemExit(HOLDOUT_REFUSAL)
    return gate()


if __name__ == "__main__":
    sys.exit(main())
