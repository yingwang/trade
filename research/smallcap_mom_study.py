"""Study 2 (H1) of the 2026-12-08 pre-registration: 12-1 momentum on the S&P 400 + 600, long only.

The specification is docs/research/2026-12-08-prereg-midsmall-longshort.md
(section "研究二"); the protocol below is printed at the top of every run and
the last line of the output is the verdict.

The universe is the point-in-time membership of IJR and IJH with the funds'
own file prices (research/ishares_panel.py), so a company that was later
delisted is in the pool, and priced, for as long as the index held it.

* ``--stage census`` builds (or loads) the panel, prints its fingerprint and
  applies the registered gates: snapshots fetched, adjacent-month linkage,
  the funds' returns rebuilt from their holdings against the funds' prices,
  file returns against Yahoo's, and the share of exits with no known cause.
  It computes no signal and prints no return sorted by one.  Any gate
  failing is UNTESTABLE.
* ``--stage dev`` needs the census fingerprint recorded in
  research/prereg_1208_state.json.  Main cell: at each month-end t rank the
  pool by P[t-1]/P[t-12] - 1, hold the top 100 at 1% each, sell a name only
  when it falls out of the top 200.  Reported against B1 (the equal-weighted
  pool, same files, same exit rules, no costs) on the paper basis (price
  returns) and the economic basis (dividend-yield difference subtracted),
  under three exit scenarios and two cost levels, with the four other
  cells, the lagged signal, the rank IC, the shuffled-signal placebo and the
  Yahoo-only view.  The verdict is PASS, FAIL, FAIL-FAST or INVALID.
* ``--stage dev --holdout`` recomputes the development result from data cut
  at 2022-12-31 in the same process, and only after a PASS (and a matching
  state file and fingerprint) asks for anything later.  PASS-A or PASS-B is
  decided there.

    python research/smallcap_mom_study.py --stage census    # on Actions, about 65 minutes
    python research/smallcap_mom_study.py --stage dev       # on Actions, about 55 minutes
    python research/smallcap_mom_study.py --selftest        # synthetic data, no network
"""
from __future__ import annotations

import argparse
import io
import json
import logging
import math
import os
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from research import ishares_panel as ip
from research import prereg_common as pc

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
# Per-symbol download failures (every delisted member) are counted and printed
# below; thousands of log lines would push the protocol out of the job summary.
logging.getLogger("yfinance").setLevel(logging.CRITICAL)

STUDY = "study2"
TITLE = "study 2 (H1), 12-1 momentum on the point-in-time S&P 400 + 600, long only"
OUT_DIR = Path("research/out")

# -- registered (the pre-registration states these) ---------------------
DEV_START = pd.Timestamp("2007-10-01")      # first development return month
HISTORY = 13                                # month-ends t-12 .. t with a file price
# Amendment 1 (修订一): the registered gap (ip.REGISTERED_GAP, 2017-01 .. 2017-06) splits the development
# period into two segments of return months, 111 + 53 = 164 months joined end to end, cut into thirds in order.
DEV_SEGMENTS = (("2007-10", "2016-12"), ("2018-08", "2022-12"))
DEV_MONTHS = 164
SUBPERIOD_MONTHS = (55, 55, 54)
MIN_PRICE = 5.0                             # unadjusted file price at t-1
N_TOP, N_EXIT = 100, 200                    # hold the top 100 at 1%, sell beyond rank 200
COST_IJH, COST_IJR_UPPER, COST_IJR_LOWER = 0.0010, 0.0020, 0.0035      # one way
COST_DOUBLE_BEFORE = pd.Timestamp("2010-01-01")
STRESS_MULT = 2.0
B2_MIX = {"IJR": 0.6, "IJH": 0.4}
B3_MIX = {"XSMO": 0.6, "XMMO": 0.4}
GATE_SNAPSHOTS, GATE_LINK, GATE_REPLICATION, GATE_YAHOO, GATE_UNKNOWN = 0.98, 0.97, 0.0075, 0.97, 0.25
FAIL_FAST_GROSS = 0.03                      # main cell gross excess over B1, per year
PASS_NET, PASS_IC_T, PASS_ROBUST, PASS_LAG_KEEP = 0.03, 2.0, 0.015, 0.5
N_PLACEBO, PLACEBO_PCT, PLACEBO_BIAS = 500, 99.0, 0.005
HOLDOUT_B1, PASS_A_MARGIN = 0.015, 0.01
BASES = ("paper", "econ")

# -- left open by the pre-registration, fixed here before the first run --
MONTHS_PER_YEAR = 12                        # annualized = 12 x mean monthly difference (arithmetic)
NW_LAGS = 4                                 # Bartlett, on monthly series
BOOT_BLOCK, N_BOOT = 6, 2000                # circular blocks of 6 months, percentile 95%
N_TOP_600, N_EXIT_600 = 60, 120             # the S&P 600 cell: top 60 at 1/60, sold beyond rank 120
DY_CAP = 0.10                               # a month's dividend return is clipped to [0, 10%]
B3_START = pd.Timestamp("2019-07-01")       # first full month after both funds changed index (from memory)
SPMO_LEVERAGE, MARGIN_RATE = 1.3, 0.06      # listing only; as research/benchmarks.py levered()
IC_MIN_NAMES = 20
MIN_WINDOW_SHARE = 0.95                     # months with a main-cell return, of the window's month-ends
LOOKAHEAD_CHECKS = 3
HOLDOUT_REQUIRED_GATES = 3                  # snapshots, linkage, replication (one period) on the holdout months
DEV_ETFS = ("IJR", "IJH", "SPY", "SPMO")
HOLDOUT_ETFS = DEV_ETFS + ("XSMO", "XMMO")

CENSUS_PASS, UNTESTABLE = "CENSUS-PASS", "UNTESTABLE"
PASS, FAIL, FAIL_FAST, INVALID = "PASS", "FAIL", "FAIL-FAST", "INVALID"
PASS_A, PASS_B, HOLDOUT_FAIL = "PASS-A", "PASS-B", "HOLDOUT-FAIL"

CENSUS_HOLDOUT_REFUSAL = (
    "HOLDOUT REFUSED: study2: the census has no holdout. --holdout belongs to --stage dev, once, after a "
    f"development PASS; nothing after {pc.DEV_END.date()} was requested."
)

RULES = [
    "pool: members of IJR (S&P 600) or IJH (S&P 400) at month-end t, from the funds' holdings files; IVV only "
    "to follow names promoted to the S&P 500; prices are the files' unitPrice (unadjusted close, delisted "
    "names included), splits from the units-held ratio over the fund's median ratio (settled by the verified "
    "Yahoo series where there is one); securities followed by ISIN, an ISIN change continued by ticker and name "
    f"from {ip.LABELS_FROM:%Y} on and without labels before (the older files carry later labels)",
    f"eligible at t: in IJR or IJH at t, a file price on each of the {HISTORY} month-ends t-12..t, unadjusted "
    f"price at t-1 >= {MIN_PRICE:g}; tickers, names and exchange tags are never used for a signal or a filter",
    f"signal MOM = P[t-1]/P[t-12] - 1; trade at the month-end file price; top {N_TOP} at {1 / N_TOP:.0%} each, a "
    f"held name is sold only beyond rank {N_EXIT} (or when no longer eligible); no sector cap",
    f"cost, one way: IJH member {COST_IJH * 1e4:.0f} bp; IJR member {COST_IJR_UPPER * 1e4:.0f} bp in the upper "
    f"half by fund weight and {COST_IJR_LOWER * 1e4:.0f} bp in the lower; doubled before "
    f"{COST_DOUBLE_BEFORE.year}; stress level doubles again",
    "benchmarks: B1 the equal-weighted pool (same files, same exit rules, no costs), which decides; B2 60% IJR + "
    "40% IJH; B3 60% XSMO + 40% XMMO only after a holdout confirmation; SPY and SPMO x1.3 listed only",
    "bases: paper (price returns, cash at zero) and econ (the dividend-yield difference between the portfolio "
    "and the pool subtracted); a condition is met only when it holds on both, the worse of the two",
    f"development return months (amendment 1, no file for {ip.REGISTERED_GAP[0]} .. {ip.REGISTERED_GAP[1]}): "
    + " and ".join(f"{a} .. {b}" for a, b in DEV_SEGMENTS) + f", {DEV_MONTHS} joined end to end, sub-periods "
    f"the thirds {' / '.join(map(str, SUBPERIOD_MONTHS))} in order; no rebalance after 2016-12, no closing cost; "
    "the second segment opens at 2018-07 at full cost; a later IJR/IJH start moves the start to the month after "
    f"their 13th common month-end; holdout {pc.HOLDOUT_START:%Y-%m} .. {ip.HOLDOUT_END:%Y-%m} goes on from it",
    f"census gates, any failure {UNTESTABLE}: snapshots fetched >= {GATE_SNAPSHOTS:.0%}; "
    f"linkage over truly adjacent month-ends >= {GATE_LINK:.0%}; IJR and IJH rebuilt from their holdings within "
    f"{GATE_REPLICATION * 100:.2f} points a year of the fund price return in each sub-period, on the development "
    f"return months only; >= {GATE_YAHOO:.0%} of file and Yahoo monthly returns within {ip.YAHOO_TOL:.0%}; exits "
    f"of unknown cause <= {GATE_UNKNOWN:.0%} of the exits without a price",
    "exit returns (base / optimistic / adverse): measured from the verified Yahoo price when there is one, "
    "else merger 0% / +5% / -5%, failure -30% / 0% / -100%, unknown -10% / +5% / -100%; in the adverse "
    "scenario a name only in the benchmark takes +5%, 0%, +5%",
    f"{FAIL_FAST} iff the main cell's gross excess over B1 is below {FAIL_FAST_GROSS * 100:.1f} points a year; "
    f"{PASS} iff, base scenario: net excess over B1 >= {PASS_NET * 100:.1f} points with Newey-West t >= "
    f"{pc.T_MIN}; monthly rank IC t >= {PASS_IC_T}; three sub-periods positive; adverse scenario, doubled cost "
    f"and versus B2 each >= {PASS_ROBUST * 100:.1f} points; the signal lagged one more month keeps "
    f">= {PASS_LAG_KEEP:.0%}; the main cell above the {PLACEBO_PCT:.0f}th percentile of {N_PLACEBO} shuffles",
    f"{INVALID} iff the mean gross excess of the shuffled signal is beyond +-{PLACEBO_BIAS * 100:.1f} points",
    "cells (5): main; 6-1 momentum; 12-7 momentum; bottom 100 (the pool minus it); S&P 600 only, top 60. Only "
    "the main cell decides; the others' p-values are multiplied by 5",
    f"holdout (once, after a development PASS recomputed in the same run): confirmed iff net excess over B1 >= "
    f"{HOLDOUT_B1 * 100:.1f} points and over B2 > 0; then {PASS_A} iff the book beats B3 by >= "
    f"{PASS_A_MARGIN * 100:.0f} point, else {PASS_B} (buy the ETFs)",
    "unusable data ends the run with a message and no verdict",
]

CONSTANTS = dict(ip.CONSTANTS)
CONSTANTS.update({
    "ANNUALIZED": f"{MONTHS_PER_YEAR} x the mean monthly difference (arithmetic), in points",
    "NW_LAGS": f"{NW_LAGS} (Bartlett, monthly series)",
    "BOOT_BLOCK, N_BOOT": f"{BOOT_BLOCK} months, {N_BOOT} circular block resamples, percentile 95% (reported)",
    "DEFLATED_SHARPE": f"n_trials {pc.N_TRIALS}, trial variance 1/(T-1), on the monthly net excess (reported)",
    "SIGNALS": "a-b momentum = P[t-b]/P[t-a] - 1 on split-free file prices: 12-1, 6-1, 12-7; the lagged check "
               "uses P[t-2]/P[t-13] - 1; kept share = its net excess over B1 / the main cell's, over the months "
               "both have, neither book's opening month",
    "GAP_RULE": "by calendar month: a signal is void if a month t-a .. t-b is in the gap; a decision at t needs "
                "t-12 .. t+1 outside it (every cell; the lagged one also t-13); a return month r needs r-13 .. r "
                "outside it; book, B1, IC, placebo and cost rates restart after it",
    "SUBPERIODS": "numpy array_split of the window's return months in calendar order",
    "BOOK": "targets are reset to 1/N every month-end; a held name stays while eligible and ranked within the "
            "exit rank; freed slots go to the best-ranked names not held; fewer than N names leaves cash at zero; "
            "ties by security number",
    "COST_TIMING": "the rebalance at t is charged to the return of t+1 on |target - drifted weight| x the "
                   "name's rate at t (an opening month pays for the whole book); a name no longer in a pool fund "
                   "keeps its last rate; turnover is one way, averaged without opening months",
    "COST_HALVES": "IJR names ranked by units x price on the trade date: at or above the median is the upper "
                   "half; a name in both funds counts as IJR",
    "ECON_BASIS": "dividend return of a month = Yahoo Adj Close ratio - Close ratio of the verified symbol, "
                  f"clipped to [0, {DY_CAP:.0%}]; a name without one takes that month's mean over the pool "
                  "names that have one; econ return = price return + dividend return, for the book and for B1; "
                  "B2 and B3 use Adj Close",
    "S&P 600 CELL": f"IJR members only, top {N_TOP_600} at 1/{N_TOP_600}, sold beyond rank {N_EXIT_600}, "
                    "against the equal-weighted IJR pool",
    "BOTTOM CELL": "the 100 lowest by the same rule; reported as pool minus book, net = that minus the book's "
                   "trading cost",
    "B2": "rebalanced to 60/40 every month; paper = Yahoo Close, econ = Adj Close",
    "B3_START": f"{B3_START.date()} (from memory: XSMO and XMMO track the S&P momentum indexes from "
                "2019-06-21; to be confirmed before the holdout); PASS-A window = B3_START to the holdout's end",
    "LINK_GATE": "pool members at t with a file price at t+1 in any of the three funds, pooled over the pairs of "
                 "consecutive month-ends outside the gap (not 2016-12 / 2017-07); the worst is printed",
    "REPLICATION_GATE": "sum of fund weight (units x price at t) x base-scenario return to t+1, against the "
                        "fund's Yahoo Close return, on the window's return months; |12 x mean gap| per sub-period",
    "YAHOO_GATE": "pool-member months of the securities with an accepted Yahoo symbol",
    "RANK_IC": f"Spearman of the signal at t and the base-scenario return to t+1 over the eligible names "
               f"(at least {IC_MIN_NAMES}); t is Newey-West on the monthly ICs",
    "PLACEBO": f"signal values permuted among the eligible names of each month, {N_PLACEBO} times, seed "
               f"{pc.SEED}; statistic = annualized gross excess over B1, base scenario, paper basis",
    "YAHOO_ONLY_VIEW": "the main cell on the names with an accepted Yahoo symbol, against their own "
                       "equal-weighted pool",
    "SPMO x1.3": f"{SPMO_LEVERAGE} x monthly return - {SPMO_LEVERAGE - 1:.1f} x {MARGIN_RATE:.0%}/12",
    "MIN_WINDOW_SHARE": f"{MIN_WINDOW_SHARE:.0%} of the window's months need a main-cell return, else no verdict",
    "CALENDAR": "rows are consecutive months (the gap's without data); any other month-end missing (IJR and IJH "
                "both) from 13 months before the window to its end: no verdict",
    "LOOKAHEAD_CHECKS": f"{LOOKAHEAD_CHECKS} month-ends where the holdings are recomputed from data cut "
                        "there: any difference, no verdict",
    "HOLDOUT_DATA": "before any holdout return: snapshots, linkage and replication (the holdout months as one "
                    "period) must meet the census thresholds and XSMO and XMMO must have prices on 90% of the "
                    "month-ends from B3_START, else no verdict and the holdout stays unrecorded; once a holdout "
                    "return is printed, the run id goes in holdout_run whatever follows; the dividend "
                    "and exit rules are unchanged",
    "OUTCOME_WORDS": f"census {CENSUS_PASS} / {UNTESTABLE}; development {PASS} / {FAIL} / {FAIL_FAST} / "
                     f"{INVALID}; holdout {PASS_A} / {PASS_B} / {HOLDOUT_FAIL}",
})


@dataclass(frozen=True)
class Settings:
    """Sizes of the rule.  The registered run uses the defaults; the tests and
    the selftest shrink them to a small synthetic pool."""
    n_top: int = N_TOP
    n_exit: int = N_EXIT
    n_top_600: int = N_TOP_600
    n_exit_600: int = N_EXIT_600
    n_placebo: int = N_PLACEBO
    n_boot: int = N_BOOT


@dataclass(frozen=True)
class Spec:
    name: str
    label: str
    kind: str = "12-1"
    lag: int = 0
    pool: str = "all"             # "all": IJR or IJH; "ijr": IJR only
    small: bool = False           # use the S&P 600 cell's sizes
    ascending: bool = False       # rank from the lowest signal
    short_side: bool = False      # report pool minus book


CELLS = (
    Spec("main", "12-1 momentum, top 100"),
    Spec("mom_6_1", "6-1 momentum, top 100", kind="6-1"),
    Spec("mom_12_7", "12-7 momentum, top 100", kind="12-7"),
    Spec("bottom", "12-1 momentum, bottom 100: pool minus it", ascending=True, short_side=True),
    Spec("sp600", "12-1 momentum, S&P 600 only, top 60", pool="ijr", small=True),
)
LAGGED = Spec("lagged", "12-1 momentum, signal lagged one more month", lag=1)
SIGNALS = {"12-1": (12, 1), "6-1": (6, 1), "12-7": (12, 7)}


# ----------------------------------------------------------------------
# Data of the study
# ----------------------------------------------------------------------

@dataclass
class StudyData:
    """The panel as arrays, month-ends x securities.  A return, a dividend
    return or an ETF return in row k is that of the step from k-1 to k."""
    dates: pd.DatetimeIndex
    sids: np.ndarray
    raw: np.ndarray                 # file price, unadjusted
    adj: np.ndarray                 # split-free file price
    in_ijr: np.ndarray
    in_ijh: np.ndarray
    w_ijr: np.ndarray               # fund weights (units x price)
    w_ijh: np.ndarray
    rets: dict[str, np.ndarray]     # per scenario of ip.SCENARIOS
    dy: np.ndarray                  # dividend return, NaN when unknown
    on_yahoo: np.ndarray            # per security: an accepted Yahoo symbol
    etf_close: pd.DataFrame
    etf_adj: pd.DataFrame

    def truncated(self, row: int) -> "StudyData":
        """The data as known at month-end ``row`` (later rows removed)."""
        cut = slice(0, row + 1)
        return replace(self, dates=self.dates[cut], raw=self.raw[cut], adj=self.adj[cut], in_ijr=self.in_ijr[cut],
                       in_ijh=self.in_ijh[cut], w_ijr=self.w_ijr[cut], w_ijh=self.w_ijh[cut],
                       rets={k: v[cut] for k, v in self.rets.items()}, dy=self.dy[cut],
                       etf_close=self.etf_close.iloc[cut], etf_adj=self.etf_adj.iloc[cut])


def study_data(panel: ip.Panel) -> StudyData:
    if panel.scenario is None or panel.yret is None:
        raise ValueError("the panel has no market data attached")
    gap = ip.in_gap(panel.dates)
    if np.isfinite(panel.price.to_numpy(dtype=float)[gap]).any() or panel.pool.to_numpy()[gap].any():
        raise SystemExit("The panel has data on a month-end of the registered gap, which is never requested. "
                         "No verdict")
    dy = np.clip(panel.ytot.to_numpy(dtype=float) - panel.yret.to_numpy(dtype=float), 0.0, DY_CAP)
    return StudyData(
        dates=panel.dates, sids=panel.sids,
        raw=panel.price.to_numpy(dtype=float), adj=panel.adj.to_numpy(dtype=float),
        in_ijr=panel.member["IJR"].to_numpy(), in_ijh=panel.member["IJH"].to_numpy(),
        w_ijr=panel.weights("IJR").to_numpy(dtype=float), w_ijh=panel.weights("IJH").to_numpy(dtype=float),
        rets={name: frame.to_numpy(dtype=float) for name, frame in panel.scenario.items()},
        dy=dy, on_yahoo=(panel.yahoo_symbol.to_numpy() != ""),
        etf_close=panel.etf_close, etf_adj=panel.etf_adj)


def dev_start(dates: pd.DatetimeIndex) -> pd.Timestamp:
    """First month of the development returns: ``DEV_START``, or, when the
    panel (the month-ends on which IJR and IJH both have a file) begins
    later, the month after its 13th month-end (the pre-registration's rule
    for a later IJH; the sub-periods stay thirds of the window)."""
    if not len(dates):
        return DEV_START
    first = (pd.Timestamp(dates[0]).to_period("M") + HISTORY).to_timestamp()
    return max(DEV_START, first)


def return_months(start, end) -> list[str]:
    """Calendar months r from ``start`` to ``end`` (YYYY-MM) whose return the
    study counts (amendment 1): the 14 months r-13 .. r all lie outside the
    registered gap, i.e. the decision at r-1 has its t-12 .. t and the
    return its r.  Without a gap: every month."""
    months = pd.period_range(pd.Timestamp(start), pd.Timestamp(end), freq="M")
    clear = ip.gap_free(months.to_timestamp(), HISTORY)
    return [m.strftime("%Y-%m") for m, ok in zip(months, clear) if ok]


def segments(months: list[str]) -> list[tuple[str, str, int]]:
    """Runs of consecutive months: (first, last, count)."""
    runs: list[tuple[str, str, int]] = []
    for month in months:
        if runs and pd.Period(month, freq="M") == pd.Period(runs[-1][1], freq="M") + 1:
            runs[-1] = (runs[-1][0], month, runs[-1][2] + 1)
        else:
            runs.append((month, month, 1))
    return runs


def dev_window(dates: pd.DatetimeIndex) -> np.ndarray:
    """The development return months among the rows: from ``dev_start`` to
    the end of the period, without the months the registered gap rules out
    (2017-01 .. 2018-07 for the registered gap)."""
    return np.asarray((dates >= dev_start(dates)) & (dates <= pc.DEV_END)) & ip.gap_free(dates, HISTORY)


def subperiods(window: np.ndarray, parts: int = 3) -> list[np.ndarray]:
    """Masks of the window's rows cut in order into ``parts`` (numpy
    array_split: 164 gives 55 / 55 / 54), by calendar month, not by the
    months a series happens to have."""
    rows = np.nonzero(window)[0]
    masks = []
    for chunk in np.array_split(rows, parts):
        mask = np.zeros(len(window), dtype=bool)
        mask[chunk] = True
        masks.append(mask)
    return masks


def require_calendar(dates: pd.DatetimeIndex, start, end) -> int:
    """The study reads the panel's rows as consecutive months: every month
    from 13 before ``start`` to ``end`` must have its month-end (a month of
    the registered gap is a row without data), else the run ends without a
    verdict.  Returns the number of return months from ``start`` to ``end``
    (``return_months``)."""
    first = (pd.Timestamp(start).to_period("M") - HISTORY).to_timestamp()
    missing = ip.missing_months(dates, first, end)
    if missing:
        raise SystemExit(f"The panel lacks the month-ends of {', '.join(missing[:12])}"
                         f"{' ...' if len(missing) > 12 else ''} ({len(missing)} months between {first:%Y-%m} and "
                         f"{pd.Timestamp(end):%Y-%m}, where every month is needed): its rows would not be "
                         "consecutive months. No verdict")
    return len(return_months(start, end))


def holdout_window(dates: pd.DatetimeIndex) -> np.ndarray:
    return np.asarray((dates >= pc.HOLDOUT_START) & (dates <= ip.HOLDOUT_END)) & ip.gap_free(dates, HISTORY)


def decision_rows(dates: pd.DatetimeIndex) -> np.ndarray:
    """Month-ends at which a book may be set (amendment 1): t-12 .. t+1 all
    outside the registered gap.  None at the last month-end before the gap
    (no rebalance, no closing cost), the first after it 13 months after the
    gap ends (2018-07): nothing is carried across."""
    return ip.gap_free(dates, HISTORY - 1, 1)


# ----------------------------------------------------------------------
# Pool, signal, holdings
# ----------------------------------------------------------------------

def eligibility(data: StudyData, pool: str = "all", yahoo_only: bool = False) -> np.ndarray:
    """Eligible at t: a pool-fund member at t, a file price on each of the 13
    month-ends t-12..t, unadjusted price at t-1 of at least 5 dollars; and
    (amendment 1) t a ``decision_rows`` month-end, so no eligibility rests on
    a pair of month-ends with the registered gap between them."""
    present = np.isfinite(data.adj)
    history = present.copy()
    for lag in range(1, HISTORY):
        history[lag:] &= present[:-lag]
        history[:lag] = False
    floor = np.zeros_like(present)
    with np.errstate(invalid="ignore"):
        floor[1:] = data.raw[:-1] >= MIN_PRICE
    member = data.in_ijr if pool == "ijr" else (data.in_ijr | data.in_ijh)
    eligible = member & history & floor & decision_rows(data.dates)[:, None]
    if yahoo_only:
        eligible &= data.on_yahoo[None, :]
    return eligible


def signal(data: StudyData, kind: str = "12-1", lag: int = 0) -> np.ndarray:
    """a-b momentum at t = P[t-b-lag] / P[t-a-lag] - 1 on split-free file
    prices: nothing later than t-1 is used.  Void (amendment 1) when any
    calendar month from t-a-lag to t-b-lag lies in the registered gap: the
    two prices would straddle it (and a split inside it is never seen)."""
    far, near = SIGNALS[kind]
    far, near = far + lag, near + lag
    T = len(data.adj)
    out = np.full(data.adj.shape, np.nan)
    if T > far:
        with np.errstate(divide="ignore", invalid="ignore"):
            out[far:] = data.adj[far - near:T - near] / data.adj[:T - far] - 1.0
    out[~ip.gap_free(data.dates, far, -near)] = np.nan
    return out


def select(sig: np.ndarray, eligible: np.ndarray, n_top: int, n_exit: int, ascending: bool = False) -> np.ndarray:
    """Holdings by month-end (bool, month-ends x securities).  A held name
    stays while it is eligible and ranked within ``n_exit``; the free slots
    go to the best-ranked names not held, up to ``n_top`` names."""
    T, N = sig.shape
    held = np.zeros(N, dtype=bool)
    out = np.zeros((T, N), dtype=bool)
    for t in range(T):
        idx = np.nonzero(eligible[t] & np.isfinite(sig[t]))[0]
        if not len(idx):
            held = np.zeros(N, dtype=bool)
            continue
        values = sig[t, idx]
        order = np.argsort(values if ascending else -values, kind="stable")
        rank = np.full(N, N + n_exit, dtype=np.int64)
        rank[idx[order]] = np.arange(len(idx))
        keep = held & (rank < n_exit)
        need = n_top - int(keep.sum())
        if need > 0:
            best = idx[order]
            keep[best[~keep[best]][:need]] = True
        held = keep
        out[t] = keep
    return out


def cost_rates(data: StudyData) -> np.ndarray:
    """One-way cost rate of every security on every month-end: by fund and,
    in IJR, by half of the fund weight; a name outside the pool funds keeps
    its last rate, though not across the registered gap; doubled before
    2010."""
    T, N = data.adj.shape
    rate = np.full((T, N), np.nan)
    last = np.full(N, np.nan)
    gap = ip.in_gap(data.dates)
    for t in range(T):
        if gap[t]:
            last = np.full(N, np.nan)
        row = np.full(N, np.nan)
        row[data.in_ijh[t]] = COST_IJH
        ijr = data.in_ijr[t]
        if ijr.any():
            weight = data.w_ijr[t]
            median = np.nanmedian(weight[ijr])
            row[ijr] = np.where(weight[ijr] >= median, COST_IJR_UPPER, COST_IJR_LOWER)
        last = np.where(np.isfinite(row), row, last)
        rate[t] = last
    rate = np.where(np.isfinite(rate), rate, COST_IJR_LOWER)
    era = np.where(np.asarray(data.dates < COST_DOUBLE_BEFORE), 2.0, 1.0)
    return rate * era[:, None]


@dataclass
class Book:
    """Monthly series of one set of holdings under one exit scenario.  Row k
    belongs to the step from k-1 to k and to the holdings chosen at k-1."""
    gross: np.ndarray       # price return of the book
    pool: np.ndarray        # B1: the equal-weighted eligible names
    cost: np.ndarray        # of the rebalance at k-1, at the 1x rates
    turnover: np.ndarray    # one way, of that rebalance
    dy_book: np.ndarray     # dividend return of the book
    dy_pool: np.ndarray
    n_held: np.ndarray
    dy_known: np.ndarray    # share of the pool with a dividend return
    missing: int            # eligible names without a return, in the book or the pool (must be zero)


def run_book(data: StudyData, held: np.ndarray, eligible: np.ndarray, weight: float, scenario: str,
             rates: np.ndarray) -> Book:
    r_held = data.rets["adverse_held" if scenario == "adverse" else scenario]
    r_other = data.rets["adverse_bench" if scenario == "adverse" else scenario]
    T, N = held.shape
    nan = lambda: np.full(T, np.nan)      # noqa: E731
    book = Book(nan(), nan(), nan(), nan(), nan(), nan(), np.zeros(T), nan(), 0)
    drift = np.zeros(N)
    steps = ip.step_rows(data.dates)
    for k in range(1, T):
        e, h = eligible[k - 1], held[k - 1]
        # no pool, no book yet (the signal has no history), or a step that is not one month outside the
        # registered gap: no return, and the next book starts from cash
        if not steps[k] or not e.any() or not h.any():
            drift = np.zeros(N)
            continue
        each = np.where(h, r_held[k], r_other[k])            # a held name takes the book's exit value in B1 too
        lost = e & ~np.isfinite(each)
        book.missing += int(lost.sum())
        r = np.where(h & ~lost, each, 0.0)
        book.gross[k] = weight * float(r.sum())
        book.pool[k] = float(each[e & ~lost].mean()) if (e & ~lost).any() else np.nan
        d = data.dy[k]
        known = np.isfinite(d) & e
        mean = float(d[known].mean()) if known.any() else 0.0
        book.dy_known[k] = known.sum() / e.sum()
        book.dy_pool[k] = mean
        book.dy_book[k] = weight * float(np.where(np.isfinite(d[h]), d[h], mean).sum())
        target = np.where(h, weight, 0.0)
        trade = np.abs(target - drift)
        book.cost[k] = float(trade @ rates[k - 1])
        book.turnover[k] = 0.5 * float(trade.sum())
        book.n_held[k] = int(h.sum())
        drift = target * (1.0 + r) / max(1.0 + book.gross[k], 1e-12)
    return book


def opening_rows(book: Book) -> np.ndarray:
    """Per row: the first return of a book bought from cash, a month with a
    book after a month without one (for the main cell 2007-10 and, after the
    registered gap, 2018-08).  Its turnover and cost are the whole book's."""
    on = np.isfinite(book.gross)
    return on & ~np.r_[False, on[:-1]]


def mean_turnover(book: Book, window: np.ndarray) -> float:
    """Average one-way turnover over the window's months, a book's opening
    months left out: a purchase from cash is not a rebalance (amendment 1
    gives the main cell two of them)."""
    x = book.turnover[window & ~opening_rows(book)]
    x = x[np.isfinite(x)]
    return float(x.mean()) if len(x) else float("nan")


@dataclass
class Cell:
    spec: Spec
    sig: np.ndarray
    eligible: np.ndarray
    held: np.ndarray
    books: dict[str, Book]          # base, optimistic, adverse

    def excess(self, basis: str, scenario: str = "base", mult: float = 1.0, gross: bool = False) -> np.ndarray:
        """Monthly excess over B1 (for a short-side cell: pool minus book)."""
        book = self.books[scenario]
        spread = book.gross - book.pool
        if basis == "econ":
            spread = spread + book.dy_book - book.dy_pool
        if self.spec.short_side:
            spread = -spread
        return spread if gross else spread - mult * book.cost

    def net_return(self, basis: str, scenario: str = "base", mult: float = 1.0) -> np.ndarray:
        book = self.books[scenario]
        return book.gross + (book.dy_book if basis == "econ" else 0.0) - mult * book.cost

    def pool_return(self, basis: str, scenario: str = "base") -> np.ndarray:
        book = self.books[scenario]
        return book.pool + (book.dy_pool if basis == "econ" else 0.0)


def sizes(spec: Spec, settings: Settings) -> tuple[int, int]:
    return (settings.n_top_600, settings.n_exit_600) if spec.small else (settings.n_top, settings.n_exit)


def build_cell(data: StudyData, spec: Spec, settings: Settings, rates: np.ndarray, yahoo_only: bool = False) -> Cell:
    n_top, n_exit = sizes(spec, settings)
    eligible = eligibility(data, spec.pool, yahoo_only)
    sig = signal(data, spec.kind, spec.lag)
    held = select(sig, eligible, n_top, n_exit, spec.ascending)
    books = {name: run_book(data, held, eligible, 1.0 / n_top, name, rates)
             for name in ("base", "optimistic", "adverse")}
    return Cell(spec, sig, eligible, held, books)


def rank_ic(sig: np.ndarray, ret: np.ndarray, eligible: np.ndarray, steps: np.ndarray | None = None) -> np.ndarray:
    """Spearman correlation of the signal at k-1 with the return to k, on
    the steps ``steps`` allows (``ip.step_rows``: one month, outside the gap)."""
    T = len(sig)
    out = np.full(T, np.nan)
    steps = np.r_[False, np.ones(max(T - 1, 0), dtype=bool)] if steps is None else steps
    for k in range(1, T):
        if not steps[k]:
            continue
        ok = eligible[k - 1] & np.isfinite(sig[k - 1]) & np.isfinite(ret[k])
        if int(ok.sum()) < IC_MIN_NAMES:
            continue
        a, b = rankdata(sig[k - 1, ok]), rankdata(ret[k, ok])
        a, b = a - a.mean(), b - b.mean()
        den = math.sqrt(float(a @ a) * float(b @ b))
        out[k] = float(a @ b) / den if den > 0 else np.nan
    return out


def placebo(data: StudyData, cell: Cell, settings: Settings, window: np.ndarray, n: int, seed: int = pc.SEED) -> np.ndarray:
    """Annualized gross excess over B1 (base scenario, paper basis) of the
    main rule run on the signal permuted among each month's eligible names."""
    rng = np.random.default_rng(seed)
    n_top, n_exit = sizes(cell.spec, settings)
    steps = ip.step_rows(data.dates)
    base = np.nan_to_num(data.rets["base"], nan=0.0)
    pool = cell.books["base"].pool
    rows = [(t, np.nonzero(cell.eligible[t] & np.isfinite(cell.sig[t]))[0]) for t in range(len(cell.sig))]
    out = np.empty(n)
    for i in range(n):
        shuffled = np.full(cell.sig.shape, np.nan)
        for t, idx in rows:
            if len(idx):
                shuffled[t, idx] = cell.sig[t, rng.permutation(idx)]
        held = select(shuffled, cell.eligible, n_top, n_exit, cell.spec.ascending)
        gross = np.full(len(pool), np.nan)
        gross[1:] = (held[:-1] * base[1:]).sum(axis=1) / n_top
        gross[~steps] = np.nan
        out[i] = annual((gross - pool)[window])
    return out


def lookahead_check(data: StudyData, spec: Spec, settings: Settings, held: np.ndarray) -> list[pd.Timestamp]:
    """Month-ends at which the holdings recomputed from data cut there differ."""
    rows = np.nonzero(held.any(axis=1))[0]
    if len(rows) < LOOKAHEAD_CHECKS + 2:
        return []
    picks = rows[np.linspace(0, len(rows) - 1, LOOKAHEAD_CHECKS + 2).astype(int)[1:-1]]
    n_top, n_exit = sizes(spec, settings)
    bad = []
    for row in picks:
        cut = data.truncated(int(row))
        again = select(signal(cut, spec.kind, spec.lag), eligibility(cut, spec.pool), n_top, n_exit, spec.ascending)
        if not np.array_equal(again[row], held[row]):
            bad.append(data.dates[row])
    return bad


# ----------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------

def annual(x) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(MONTHS_PER_YEAR * x.mean()) if len(x) else float("nan")


def summary(x: np.ndarray, window: np.ndarray, n_boot: int = N_BOOT) -> dict:
    """Annualized mean, Newey-West t, bootstrap interval and the three
    sub-periods (``subperiods``) of a monthly series inside ``window``.  The
    window's months are joined end to end: Newey-West and the blocks of the
    bootstrap treat the months on either side of the registered gap as
    neighbours (amendment 1)."""
    x = np.asarray(x, dtype=float)
    v = x[window]
    v = v[np.isfinite(v)]
    nan = float("nan")
    if len(v) < 12:
        return {"n": len(v), "ann": nan, "t": nan, "lo": nan, "hi": nan, "subs": (nan, nan, nan)}
    lo, hi = pc.block_bootstrap_ci(v, BOOT_BLOCK, n_boot)
    return {"n": len(v), "ann": annual(v), "t": pc.nw_t(v, lags=NW_LAGS), "lo": MONTHS_PER_YEAR * lo,
            "hi": MONTHS_PER_YEAR * hi, "subs": tuple(annual(x[part]) for part in subperiods(window))}


def lag_check(main: Cell, lagged: Cell, window: np.ndarray) -> dict:
    """Per basis: net excess over B1 of the signal lagged one more month and
    of the main cell, and the share kept, over the window's months in which
    both have a return and neither book is bought from cash
    (``opening_rows``).  The lagged book opens a month after the main one in
    each segment; without the last condition it alone would pay for its
    purchases from cash (twice, with the registered gap)."""
    opening = opening_rows(main.books["base"]) | opening_rows(lagged.books["base"])
    out = {}
    for basis in BASES:
        a, b = main.excess(basis), lagged.excess(basis)
        both = window & np.isfinite(a) & np.isfinite(b) & ~opening
        kept_main, kept_lag = annual(a[both]), annual(b[both])
        out[basis] = {"main": kept_main, "lagged": kept_lag, "months": int(both.sum()),
                      "kept": kept_lag / kept_main if kept_main > 0 else float("nan")}
    return out


def p_value(t: float, cells: int = 1) -> float:
    if not np.isfinite(t):
        return float("nan")
    return min(1.0, cells * 2.0 * (1.0 - NormalDist().cdf(abs(t))))


def etf_return(data: StudyData, symbol: str, basis: str) -> np.ndarray:
    frame = data.etf_close if basis == "paper" else data.etf_adj
    out = np.full(len(data.dates), np.nan)
    if symbol in frame.columns:
        v = frame[symbol].to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[1:] = v[1:] / v[:-1] - 1.0
    return out


def blend(data: StudyData, mix: dict[str, float], basis: str) -> np.ndarray:
    return sum(weight * etf_return(data, symbol, basis) for symbol, weight in mix.items())


def pts(x: float, digits: int = 2) -> str:
    return "n/a" if not np.isfinite(x) else f"{100 * x:+.{digits}f}"


def num(x: float, digits: int = 2) -> str:
    return "n/a" if not np.isfinite(x) else f"{x:.{digits}f}"


# ----------------------------------------------------------------------
# Census
# ----------------------------------------------------------------------

def census_gates(panel: ip.Panel, data: StudyData, log: pd.DataFrame, window: np.ndarray | None = None,
                 parts: int = 3) -> list[dict]:
    """The five registered gates, in order: name, value, limit, ok, text.
    ``window`` (the holdout months) restricts the linkage, the replication,
    split into ``parts`` periods, and the exits; the Yahoo comparison always
    covers the whole panel."""
    dates = data.dates
    whole = window is None
    # the pairs of month-ends that count: consecutive months, neither in the registered gap (amendment 1)
    steps = ip.adjacent_steps(dates) & (True if window is None else window[1:])
    window = dev_window(dates) if window is None else window
    gates: list[dict] = []

    def add(name: str, value: float, limit: float, ok: bool, text: str) -> None:
        gates.append({"name": name, "value": float(value), "limit": limit, "ok": bool(ok), "text": text})

    got, expected = ip.snapshot_coverage(log)
    share = got / expected if expected else 0.0
    skipped = int((log["status"] == "gap").sum())
    add("snapshots", share, GATE_SNAPSHOTS, share >= GATE_SNAPSHOTS,
        f"{got}/{expected} fund month-ends fetched = {share:.2%} (>= {GATE_SNAPSHOTS:.0%}); {skipped} of the "
        "registered gap not requested and not counted")

    pool = data.in_ijr | data.in_ijh
    present = np.isfinite(data.raw)
    before = np.where(steps, pool[:-1].sum(axis=1), 0)
    linked = np.where(steps, (pool[:-1] & present[1:]).sum(axis=1), 0)
    rate = linked.sum() / before.sum() if before.sum() else 0.0
    monthly = np.where(before > 0, linked / np.maximum(before, 1), np.nan)
    worst = int(np.nanargmin(monthly)) if np.isfinite(monthly).any() else 0
    add("linkage", rate, GATE_LINK, rate >= GATE_LINK,
        f"{linked.sum()}/{before.sum()} pool members found a month later = {rate:.2%} (>= {GATE_LINK:.0%}), over "
        f"{int(steps.sum())} pairs of consecutive month-ends, none across the registered gap; worst month "
        f"{dates[worst + 1]:%Y-%m} {monthly[worst]:.2%}")

    base = data.rets["base"]
    worst_gap, texts = 0.0, []
    parts_of = subperiods(window, parts)
    for fund, weights in (("IJR", data.w_ijr), ("IJH", data.w_ijh)):
        rebuilt = np.full(len(dates), np.nan)
        rebuilt[1:] = np.nansum(weights[:-1] * np.nan_to_num(base[1:], nan=0.0), axis=1)
        rebuilt[1:][~np.isfinite(weights[:-1]).any(axis=1) | ~ip.adjacent_steps(dates)] = np.nan
        gap = rebuilt - etf_return(data, fund, "paper")
        subs = [annual(gap[part]) for part in parts_of]
        if int(np.isfinite(gap[window]).sum()) < 12 or not all(np.isfinite(s) for s in subs):
            raise SystemExit(f"No {fund} price return from Yahoo for the window or one of its sub-periods: the "
                             "replication gate cannot be computed. No verdict")
        worst_gap = max(worst_gap, max(abs(s) for s in subs))
        texts.append(f"{fund} " + " / ".join(pts(s) for s in subs))
    add("replication", worst_gap, GATE_REPLICATION, worst_gap <= GATE_REPLICATION,
        f"rebuilt minus fund price return, points a year{' by sub-period' if parts > 1 else ''}, on the "
        f"{int(window.sum())} return months: {'; '.join(texts)} (each within {GATE_REPLICATION * 100:.2f})")

    stats = panel.yahoo_stats
    compared, within = stats.get("months_compared", 0), stats.get("months_within", 0)
    agree = within / compared if compared else 0.0
    with_bars = stats.get("with_bars", 0)
    rejected = stats.get("rejected", 0)
    add("yahoo", agree, GATE_YAHOO, compared > 0 and agree >= GATE_YAHOO,
        f"{within}/{compared} file and Yahoo monthly returns within {ip.YAHOO_TOL:.0%} = {agree:.2%} "
        f"(>= {GATE_YAHOO:.0%}), on the accepted symbols, {stats.get('set_by_yahoo', 0)} steps whose split factor "
        f"Yahoo set left out; symbols accepted {stats.get('accepted', 0)}, rejected {rejected} "
        f"({rejected / with_bars if with_bars else 0.0:.1%} of those with bars; reported, no limit; "
        f"{stats.get('rejected_split_like', 0)} of them also differ by a split ratio somewhere), too short "
        f"{stats.get('too_short', 0)}, of {stats.get('asked', 0)} securities with a usable ticker"
        + ("" if whole else " (whole panel)"))

    exits = panel.exits if whole else panel.exits[panel.exits["next_date"].isin(dates[window])]
    unpriced = exits[exits["source"] == "class"]
    unknown = int((unpriced["cls"] == "unknown").sum())
    share = unknown / len(unpriced) if len(unpriced) else 0.0
    near, near_unknown, rest_share = gap_shadowed_exits(unpriced)
    add("unknown exits", share, GATE_UNKNOWN, share <= GATE_UNKNOWN,
        f"{unknown}/{len(unpriced)} exits without a price have no known cause = {share:.2%} "
        f"(<= {GATE_UNKNOWN:.0%}); {int((exits['source'] == 'yahoo').sum())} more exits were measured"
        + (f"; {near} of them ({near_unknown} unknown) within {ip.FALL_MONTHS} months after the registered gap, "
           f"with no {ip.FALL_MONTHS}-month fall to read: without them {rest_share:.2%} (reported, the gate "
           "counts them)" if whole else ""))
    return gates


def gap_shadowed_exits(unpriced: pd.DataFrame) -> tuple[int, int, float]:
    """Exits without a price dated within 12 months after the registered
    gap: ``ip.classify_exits`` reads no 12-month fall for them, so that test
    cannot make them failures.  The unknown-exit gate keeps them (amendment 1
    leaves its scope as it was); returns (how many, how many unknown, the
    unknown share of the other exits without a price), for the census to
    print."""
    near = ~ip.gap_free(pd.DatetimeIndex(unpriced["date"]), ip.FALL_MONTHS)
    unknown = (unpriced["cls"] == "unknown").to_numpy()
    rest = len(unpriced) - int(near.sum())
    rest_share = int(unknown[~near].sum()) / rest if rest else 0.0
    return int(near.sum()), int(unknown[near].sum()), rest_share


def yearly_table(panel: ip.Panel, data: StudyData) -> pd.DataFrame:
    """Members, eligible names, Yahoo coverage and exits by class, per year.
    No signal and no return is involved."""
    eligible = eligibility(data)
    years = pd.Index(data.dates.year)
    blank = ip.in_gap(data.dates)                 # the registered gap's rows have no data
    exits = panel.exits.assign(year=pd.DatetimeIndex(panel.exits["next_date"]).year) if len(panel.exits) else None
    rows = []
    for year in sorted(set(years)):
        m = np.asarray(years == year) & ~blank
        e = eligible[m]
        row = {"year": int(year), "month_ends": int(m.sum()), "IJR": round(float(data.in_ijr[m].sum(axis=1).mean())),
               "IJH": round(float(data.in_ijh[m].sum(axis=1).mean())),
               "eligible": round(float(e.sum(axis=1).mean())),
               "on_yahoo": f"{(e & data.on_yahoo[None, :]).sum() / e.sum():.0%}" if e.sum() else "n/a"}
        for cls in ("measured", "merger", "failure", "unknown"):
            row[cls] = int(((exits["year"] == year) & (exits["cls"] == cls)).sum()) if exits is not None else 0
        rows.append(row)
    return pd.DataFrame(rows)


def describe_panel(out: pc.Output, panel: ip.Panel, bundle: ip.Bundle, recorded: str | None = None) -> None:
    out("== Panel", key=True)
    note = "" if recorded is None else (" (matches the census record)" if recorded == panel.fingerprint
                                         else f" (census record: {recorded or 'none'})")
    out(f"  PANEL FINGERPRINT: {panel.fingerprint}{note}", key=True)
    out(f"  source: {bundle.meta.get('source', '?')}; not registered, compare with the census output: Yahoo/Tiingo "
        f"digest {ip.aux_digest(bundle.yahoo, bundle.tiingo)}, label digest {ip.label_digest(bundle.holdings)} "
        "(Yahoo's split-adjusted closes and the old files' later labels can change between downloads)", key=True)
    if bundle.meta.get("yahoo_batches"):
        out(f"  Yahoo batches, symbols with bars / asked: {bundle.meta['yahoo_batches']}; asked again "
            f"{bundle.meta.get('yahoo_asked_again', 0)}; without bars and without a stated reason "
            f"{bundle.meta.get('yahoo_unclear', 0)}", key=True)
    stats = panel.stats
    log = bundle.log
    out(f"  month-ends {len(panel.dates)}: {panel.dates[0].date()} .. {panel.dates[-1].date()}; "
        f"{len(panel.holdings)} equity lines, {stats['securities']} securities; months without both pool funds "
        f"{stats['months_without_pool_fund']}; calendar months missing inside the panel "
        f"{len(stats.get('missing_months', []))}")
    blank = stats.get("gap_months", [])
    out(f"  registered gap (amendment 1) {ip.REGISTERED_GAP[0]} .. {ip.REGISTERED_GAP[1]}: {len(blank)} month-ends "
        f"are rows without data, {int((log['status'] == 'gap').sum())} fund month-ends were not requested, "
        f"{stats.get('gap_lines_ignored', 0)} lines dated in it ignored", key=True)
    out(f"  identifiers continued: {stats['by_identifier']} by CUSIP/SEDOL, {stats['by_issuer']} by CUSIP issuer, "
        f"{stats['by_units']} by units and price (files before {ip.LABELS_FROM.date()}), {stats['by_ticker_name']} "
        f"by ticker and name (files from {ip.LABELS_FROM.date()}); ambiguous {stats['ambiguous']}; same ticker but "
        f"another name (not linked) {stats['ticker_only_refused']}; before {ip.LABELS_FROM.date()} the later labels "
        f"alone would have linked {stats['labels_not_used']} more (not used, listed in the links file)", key=True)
    splits = panel.splits
    factors = splits["factor"].round(4).value_counts().head(8) if len(splits) else {}
    sources = splits["source"].value_counts().to_dict() if len(splits) else {}
    out(f"  splits {stats['split_events']}" + (": " + ", ".join(f"{k:g} x{v}" for k, v in factors.items())
                                               if len(splits) else "")
        + f"; by source {sources}; candidates not taken {stats.get('split_rejected', 0)}; Yahoo added "
          f"{stats.get('yahoo_split_added', 0)}, removed {stats.get('yahoo_split_removed', 0)}, changed "
          f"{stats.get('yahoo_split_changed', 0)}, confirmed {stats.get('yahoo_split_confirmed', 0)}, could not "
          f"read {stats.get('yahoo_split_unread', 0)} steps", key=True)
    conflicts = int(log["conflicts"].sum()) if "conflicts" in log.columns else 0
    mismatch = int(log["mismatch"].sum()) if "mismatch" in log.columns else 0
    out(f"  lines merged on one identifier {int(log['merged'].sum())}; lines on one identifier priced apart (not "
        f"added up) {conflicts}; two funds disagreeing on a price {stats['price_conflicts']}; answers dated "
        f"another day than asked {mismatch}")


def window_text(dates: pd.DatetimeIndex, window: np.ndarray, parts: int = 3) -> str:
    """'2007-10 .. 2016-12 (111) + 2018-08 .. 2022-12 (53)' and the
    sub-periods of the window's rows."""
    def runs(mask: np.ndarray) -> str:
        found = segments([d.strftime("%Y-%m") for d in dates[mask]])
        return " + ".join(f"{a} .. {b} ({n})" if n > 1 else f"{a} (1)" for a, b, n in found) or "none"
    subs = subperiods(window, parts)
    return (f"{runs(window)}; sub-periods " + " | ".join(runs(part) for part in subs)) if parts > 1 else runs(window)


def window_line(out: pc.Output, dates: pd.DatetimeIndex) -> int:
    """Print the development window and check that its months are all in
    the panel (13 before it included); returns its length in months."""
    start = dev_start(dates)
    months = require_calendar(dates, start, pc.DEV_END)
    window = dev_window(dates)
    if int(window.sum()) != months:
        raise SystemExit(f"The panel's rows give {int(window.sum())} development return months, the calendar "
                         f"{months}. No verdict")
    out(f"  development return months {months}: {window_text(dates, window)}; every month-end from 13 months "
        "before the window is in the panel (the registered gap's as rows without data)", key=True)
    return months


def run_census(panel: ip.Panel, bundle: ip.Bundle, out: pc.Output) -> tuple[str, str, list[dict]]:
    """Print the census and return (verdict word, note, gates).  No signal is
    computed here and no return sorted by one is printed."""
    data = study_data(panel)
    describe_panel(out, panel, bundle)
    window_line(out, panel.dates)
    gates = census_gates(panel, data, bundle.log)
    out(f"== Census gates (any failure: {UNTESTABLE})", key=True)
    for gate in gates:
        out(f"  [{'ok' if gate['ok'] else 'FAILED'}] {gate['name']}: {gate['text']}", key=True)
    out("== By year (averages over the year's month-ends; exits by the month they left)")
    out(yearly_table(panel, data).to_string(index=False))
    exits = panel.exits
    if len(exits):
        out("== Exits: how the last month's return is set")
        table = exits.groupby(["source", "cls"]).size().rename("exits").reset_index()
        out(table.to_string(index=False))
        flagged = exits[exits["cls"] == "failure"]
        out(f"  failure class by reason (a name can show several): Q suffix {int(flagged['q_suffix'].sum())}, "
            f"over-the-counter tag {int(flagged['otc'].sum())}, 12-month fall beyond {-ip.FAILURE_DROP:.0%} "
            f"{int((flagged['drop12'] < ip.FAILURE_DROP).sum())}")
    failed = [g["name"] for g in gates if not g["ok"]]
    if failed:
        return UNTESTABLE, "failed: " + ", ".join(failed), gates
    return CENSUS_PASS, (f"all five gates passed; record panel_fingerprint {panel.fingerprint} for study2 in "
                         f"{pc.STATE_FILE} before --stage dev"), gates


# ----------------------------------------------------------------------
# Development
# ----------------------------------------------------------------------

def analyse(data: StudyData, settings: Settings, window: np.ndarray | None = None, full: bool = True,
            bounds: tuple | None = None) -> dict:
    """Every number of the development report.  ``full`` False computes the
    main cell and its benchmarks only (the holdout evaluation).  ``bounds``
    (first and last day of the window; by default the development window)
    fixes the calendar months the window must cover."""
    if window is None:
        window = dev_window(data.dates)
        bounds = bounds or (dev_start(data.dates), pc.DEV_END)
    elif bounds is None:
        inside = data.dates[window]
        bounds = (inside[0], inside[-1]) if len(inside) else (pc.DEV_END, pc.DEV_END)
    months = require_calendar(data.dates, *bounds)
    if int(window.sum()) != months:
        raise SystemExit(f"The window has {int(window.sum())} rows for {months} return months. No verdict")
    rates = cost_rates(data)
    main = build_cell(data, CELLS[0], settings, rates)
    series = main.excess("paper")
    have = int(np.isfinite(series[window]).sum())
    if have < max(12, MIN_WINDOW_SHARE * months):
        raise SystemExit(f"The main cell has a return in {have} of the window's {months} months "
                         f"(at least {MIN_WINDOW_SHARE:.0%} and 12 are needed). No verdict")
    if any(book.missing for book in main.books.values()):
        raise SystemExit("An eligible name has no return in some month: the panel is inconsistent. No verdict")
    if main.held[~decision_rows(data.dates)].any() or np.isfinite(series[~ip.step_rows(data.dates)]).any():
        raise SystemExit("A book or a return reaches across the registered gap. No verdict")
    late = lookahead_check(data, CELLS[0], settings, main.held)
    if late:
        raise SystemExit("Look-ahead self-check failed: the holdings recomputed from truncated data differ on "
                         + ", ".join(str(d.date()) for d in late) + ". No verdict")
    res: dict = {"window": window, "months": have, "main": main, "settings": settings, "dates": data.dates,
                 "rates": rates}
    b2 = {basis: blend(data, B2_MIX, basis) for basis in BASES}
    if any(int(np.isfinite(b2[basis][window]).sum()) < have for basis in BASES):
        raise SystemExit("IJR or IJH lacks a Yahoo price in the window: B2 cannot be computed. No verdict")
    res["b2"] = b2
    rows = {}
    for basis in BASES:
        rows[basis] = {
            "gross": summary(main.excess(basis, gross=True), window, settings.n_boot),
            "net": summary(main.excess(basis), window, settings.n_boot),
            "net_2x": summary(main.excess(basis, mult=STRESS_MULT), window, settings.n_boot),
            "optimistic": summary(main.excess(basis, "optimistic"), window, settings.n_boot),
            "adverse": summary(main.excess(basis, "adverse"), window, settings.n_boot),
            "vs_b2": summary(main.net_return(basis) - b2[basis], window, settings.n_boot),
        }
    res["rows"] = rows
    if not full:
        return res

    cells = {CELLS[0].name: main}
    for spec in CELLS[1:]:
        cells[spec.name] = build_cell(data, spec, settings, rates)
    res["cells"] = cells
    table = []
    for spec in CELLS:
        cell = cells[spec.name]
        book = cell.books["base"]
        for basis in BASES:
            net = cell.excess(basis)
            s = summary(net, window, settings.n_boot)
            alpha, beta, alpha_t = pc.alpha_beta(cell.net_return(basis)[window], cell.pool_return(basis)[window],
                                                 lags=NW_LAGS)
            dsr, _ = pc.deflated_sharpe(net[window])
            table.append({
                "cell": spec.name, "basis": basis, "gross": annual(cell.excess(basis, gross=True)[window]),
                "net": s["ann"], "t": s["t"], "p": p_value(s["t"], 1 if spec.name == "main" else len(CELLS)),
                "lo": s["lo"], "hi": s["hi"], "subs": s["subs"],
                "adverse": annual(cell.excess(basis, "adverse")[window]),
                "turnover": mean_turnover(book, window),
                "mdd": pc.max_drawdown(cell.net_return(basis)[window]),
                "alpha": MONTHS_PER_YEAR * alpha, "beta": beta, "alpha_t": alpha_t, "dsr": dsr,
            })
    res["table"] = table

    ic = rank_ic(main.sig, data.rets["base"], main.eligible, ip.step_rows(data.dates))
    res["ic"] = {"mean": float(np.nanmean(ic[window])), "t": pc.nw_t(ic[window], lags=NW_LAGS),
                 "months": int(np.isfinite(ic[window]).sum())}

    res["lag"] = lag_check(main, build_cell(data, LAGGED, settings, rates), window)

    shuffled = placebo(data, main, settings, window, settings.n_placebo)
    actual = annual(main.excess("paper", gross=True)[window])
    res["placebo"] = {"mean": float(shuffled.mean()), "pct": float(np.percentile(shuffled, PLACEBO_PCT)),
                      "max": float(shuffled.max()), "actual": actual, "n": len(shuffled),
                      "above": float((shuffled < actual).mean())}

    yahoo = build_cell(data, CELLS[0], settings, rates, yahoo_only=True)
    res["yahoo_only"] = {basis: {"gross": annual(yahoo.excess(basis, gross=True)[window]),
                                 "net": annual(yahoo.excess(basis)[window])} for basis in BASES}
    res["yahoo_only"]["names"] = float(yahoo.eligible[:-1][window[1:]].sum(axis=1).mean()) if window[1:].any() else 0.0
    res["yahoo_only"]["all"] = float(main.eligible[:-1][window[1:]].sum(axis=1).mean()) if window[1:].any() else 0.0

    listing = []
    book = main.books["base"]
    for basis in BASES:
        entries = [("book, net of costs", main.net_return(basis)), ("B1 equal-weighted pool", main.pool_return(basis)),
                   ("B2 60% IJR + 40% IJH", b2[basis]), ("SPY", etf_return(data, "SPY", basis))]
        spmo = SPMO_LEVERAGE * etf_return(data, "SPMO", basis) - (SPMO_LEVERAGE - 1.0) * MARGIN_RATE / MONTHS_PER_YEAR
        both = window & np.isfinite(spmo)
        for label, x in entries:
            listing.append({"basis": basis, "series": label, "months": int(np.isfinite(x[window]).sum()),
                            "ann": annual(x[window]), "mdd": pc.max_drawdown(x[window])})
        listing.append({"basis": basis, "series": f"SPMO x{SPMO_LEVERAGE:g} (its own months)", "months": int(both.sum()),
                        "ann": annual(spmo[both]), "mdd": pc.max_drawdown(spmo[both])})
        listing.append({"basis": basis, "series": "book, net, over SPMO's months", "months": int(both.sum()),
                        "ann": annual(main.net_return(basis)[both]), "mdd": pc.max_drawdown(main.net_return(basis)[both])})
    res["listing"] = listing
    res["dividends"] = {"book": annual(book.dy_book[window]), "pool": annual(book.dy_pool[window]),
                        "known": float(np.nanmean(book.dy_known[window]))}
    res["names"] = float(np.nanmean(book.n_held[window]))
    res["cost"] = annual(book.cost[window])
    plain = rates / np.where(np.asarray(data.dates < COST_DOUBLE_BEFORE), 2.0, 1.0)[:, None]
    traded = window[1:] & main.held[:-1].any(axis=1)          # month-ends whose book earns a window return
    res["buckets"] = {
        label: float(((main.held & np.isclose(plain, rate)).sum(axis=1) / np.maximum(main.held.sum(axis=1), 1))[:-1][traded].mean())
        for label, rate in (("IJH", COST_IJH), ("IJR upper half", COST_IJR_UPPER), ("IJR lower half", COST_IJR_LOWER))}
    return res


def decide(res: dict) -> tuple[str, list[tuple[str, str, bool]]]:
    """(verdict, checks).  Every condition is taken on the worse basis."""
    rows = res["rows"]

    def worst(key: str, field: str = "ann") -> float:
        values = [rows[basis][key][field] for basis in BASES]
        return float("nan") if any(not np.isfinite(v) for v in values) else float(min(values))

    def at_least(value: float, limit: float) -> bool:
        return bool(np.isfinite(value) and value >= limit)

    gross, net, t = worst("gross"), worst("net"), worst("net", "t")
    subs = [min(rows[basis]["net"]["subs"][i] for basis in BASES) for i in range(3)]
    adverse, doubled, vs_b2 = worst("adverse"), worst("net_2x"), worst("vs_b2")
    kept = min((res["lag"][basis]["kept"] for basis in BASES), default=float("nan"))
    kept = float("nan") if any(not np.isfinite(res["lag"][basis]["kept"]) for basis in BASES) else kept
    placebo_res, ic = res["placebo"], res["ic"]
    checks = [
        (f"net excess over B1 >= {PASS_NET * 100:.1f} points", pts(net), at_least(net, PASS_NET)),
        (f"its Newey-West t >= {pc.T_MIN}", num(t), at_least(t, pc.T_MIN)),
        (f"monthly rank IC t >= {PASS_IC_T}", num(ic["t"]), at_least(ic["t"], PASS_IC_T)),
        ("three sub-periods positive", " / ".join(pts(s) for s in subs), all(np.isfinite(s) and s > 0 for s in subs)),
        (f"adverse scenario >= {PASS_ROBUST * 100:.1f} points", pts(adverse), at_least(adverse, PASS_ROBUST)),
        (f"doubled cost >= {PASS_ROBUST * 100:.1f} points", pts(doubled), at_least(doubled, PASS_ROBUST)),
        (f"net excess over B2 >= {PASS_ROBUST * 100:.1f} points", pts(vs_b2), at_least(vs_b2, PASS_ROBUST)),
        (f"lagged signal keeps >= {PASS_LAG_KEEP:.0%}", "n/a" if not np.isfinite(kept) else f"{kept:.0%}",
         at_least(kept, PASS_LAG_KEEP)),
        (f"gross excess above the {PLACEBO_PCT:.0f}th percentile of the shuffles", f"{pts(placebo_res['actual'])} "
         f"against {pts(placebo_res['pct'])}", bool(placebo_res["actual"] > placebo_res["pct"])),
    ]
    if not abs(placebo_res["mean"]) <= PLACEBO_BIAS:
        return INVALID, checks
    if not at_least(gross, FAIL_FAST_GROSS):
        return FAIL_FAST, checks
    return (PASS if all(ok for _, _, ok in checks) else FAIL), checks


def report_dev(out: pc.Output, res: dict, verdict: str, checks: list) -> None:
    rows, window, dates = res["rows"], res["window"], res["dates"]
    out(f"== Main cell against B1, {res['months']} months {window_text(dates, window, parts=1)} joined end to end "
        "(points a year; sub-periods are the thirds in order)", key=True)
    out("  basis  line                    mean      t   95% interval       sub-periods")
    labels = (("gross", "gross, base scenario"), ("net", "net, base scenario"), ("net_2x", "net, doubled cost"),
              ("optimistic", "net, optimistic exits"), ("adverse", "net, adverse exits"), ("vs_b2", "net, against B2"))
    for basis in BASES:
        for key, label in labels:
            s = rows[basis][key]
            out(f"  {basis:<5}  {label:<22} {pts(s['ann']):>6} {num(s['t']):>6}   [{pts(s['lo'])}, {pts(s['hi'])}]   "
                + " / ".join(pts(x) for x in s["subs"]), key=key in ("gross", "net"))
    dividends = res["dividends"]
    out(f"  names held {res['names']:.0f} on average; trading cost {pts(res['cost'])} points a year at the 1x rates; "
        f"dividend yield of the book {pts(dividends['book'])}, of the pool {pts(dividends['pool'])} "
        f"(known for {dividends['known']:.0%} of the pool, the rest take the pool's mean)")
    out("  book by cost bucket, average share of the names: "
        + ", ".join(f"{label} {share:.0%}" for label, share in res["buckets"].items()))
    out("== The five cells (base scenario, 1x cost, each against its own pool; p x5 except the main cell)", key=True)
    out("  cell      basis  gross    net      t     p   95% interval       adverse  turnover  maxDD  alpha  beta  "
        "t(a)   DSR")
    for row in res["table"]:
        out(f"  {row['cell']:<9} {row['basis']:<5} {pts(row['gross']):>6} {pts(row['net']):>6} {num(row['t']):>6} "
            f"{num(row['p'], 3):>5}   [{pts(row['lo'])}, {pts(row['hi'])}]   {pts(row['adverse']):>6}   "
            f"{row['turnover']:>6.1%}  {row['mdd']:>5.1%} {pts(row['alpha']):>6} {num(row['beta']):>5} "
            f"{num(row['alpha_t']):>5} {num(row['dsr']):>5}")
    out("  " + "; ".join(f"{spec.name} = {spec.label}" for spec in CELLS))
    out("  bottom: gross, net, t and the interval are of pool minus book; turnover, maxDD, alpha and beta are the "
        "book's own; the exit scenarios are built for a long book, so its adverse column is not a lower bound")
    out("  sub-periods, net: " + "; ".join(f"{row['cell']}/{row['basis']} " + " / ".join(pts(x) for x in row["subs"])
                                            for row in res["table"]))
    out("== Benchmarks and listings (mean return, points a year; not excess; only the window's return months)")
    for row in res["listing"]:
        out(f"  {row['basis']:<5} {row['series']:<32} {pts(row['ann']):>7}  maxDD {row['mdd']:.1%}  "
            f"({row['months']} months)")
    ic, lag, shuffled, yahoo = res["ic"], res["lag"], res["placebo"], res["yahoo_only"]
    out("== Checks", key=True)
    out(f"  rank IC: mean {num(ic['mean'], 4)}, Newey-West t {num(ic['t'])} over {ic['months']} months", key=True)
    out(f"  signal lagged one more month, net excess over the {lag['paper']['months']} common months, neither "
        "book's opening month: " + "; ".join(
        f"{basis} {pts(lag[basis]['lagged'])} against {pts(lag[basis]['main'])} "
        f"(kept {'n/a' if not np.isfinite(lag[basis]['kept']) else format(lag[basis]['kept'], '.0%')})"
        for basis in BASES), key=True)
    out(f"  placebo, {shuffled['n']} shuffles: mean {pts(shuffled['mean'])}, {PLACEBO_PCT:.0f}th percentile "
        f"{pts(shuffled['pct'])}, max {pts(shuffled['max'])}; main cell gross {pts(shuffled['actual'])} "
        f"(above {shuffled['above']:.1%} of the shuffles)", key=True)
    out(f"  Yahoo-only view ({yahoo['names']:.0f} of {yahoo['all']:.0f} eligible names on average): "
        + "; ".join(f"{basis} gross {pts(yahoo[basis]['gross'])}, net {pts(yahoo[basis]['net'])} "
                    f"(all names: {pts(rows[basis]['gross']['ann'])}, {pts(rows[basis]['net']['ann'])})"
                    for basis in BASES), key=True)
    out("== Pass line (every condition on the worse of the two bases)", key=True)
    for label, value, ok in checks:
        out(f"  [{'x' if ok else ' '}] {label}: {value}", key=True)
    if verdict == INVALID:
        out(f"  the shuffled signal's mean gross excess is beyond +-{PLACEBO_BIAS * 100:.1f} points: the pipeline "
            "is biased, nothing above can be trusted", key=True)
    if verdict == FAIL_FAST:
        out(f"  the main cell's gross excess is below {FAIL_FAST_GROSS * 100:.1f} points: fast fail", key=True)


def load_inputs(guard: pc.HoldoutGuard, out: pc.Output, end, etfs: tuple[str, ...], source=None,
                in_dir=ip.IN_DIR, out_dir=ip.OUT_DIR, known: ip.Bundle | None = None) -> ip.Bundle:
    """The bundle up to ``end`` (downloaded, or loaded from ``in_dir``), saved
    under ``out_dir`` for the run's artifact; when the holdings are in hand
    and Yahoo is still to be asked, they are saved there first as a partial
    panel (not in a holdout run, which extends ``known``).  ``source`` is a
    SyntheticWorld in the tests and the selftest."""
    collector = ip.collect if source is None else source.collect
    bundle = collector(guard, end, etfs, say=out, in_dir=in_dir, known=known, out_dir=out_dir)
    if out_dir is not None:
        try:
            ip.save_bundle(bundle, out_dir)
        except OSError as exc:
            out(f"  the panel could not be saved under {out_dir}: {exc!r}", key=True)
    return bundle


def census(out: pc.Output, source=None, in_dir=ip.IN_DIR, out_dir=ip.OUT_DIR, state_path=None,
           detail_dir=OUT_DIR) -> tuple[str, str]:
    guard = pc.HoldoutGuard()
    pc.protocol_header(out, TITLE, "census", RULES, CONSTANTS, guard, study=STUDY, state=pc.load_state(state_path))
    out("  this stage computes no signal and prints no return sorted by one", key=True)
    bundle = load_inputs(guard, out, pc.DEV_END, DEV_ETFS, source, in_dir, out_dir)
    panel = ip.assemble(bundle, DEV_ETFS)
    word, note, _ = run_census(panel, bundle, out)
    if detail_dir is not None:
        try:
            detail_dir = Path(detail_dir)
            detail_dir.mkdir(parents=True, exist_ok=True)
            panel.exits.to_csv(detail_dir / "smallcap_census_exits.csv", index=False)
            # every split taken (with its source) and every candidate not taken (with the reason), for audit
            pd.concat([panel.splits.assign(taken=True), panel.split_candidates.assign(taken=False)],
                      ignore_index=True).sort_values(["date", "sid"], kind="stable") \
                .to_csv(detail_dir / "smallcap_census_splits.csv", index=False)
            panel.links.to_csv(detail_dir / "smallcap_census_links.csv", index=False)
        except OSError as exc:
            out(f"  the detail files could not be written: {exc!r}", key=True)
    return word, note


def develop(guard: pc.HoldoutGuard, out: pc.Output, settings: Settings = Settings(), source=None,
            in_dir=ip.IN_DIR, out_dir=ip.OUT_DIR, state_path=None, detail_dir=OUT_DIR) -> pc.DevOutcome:
    """The development computation, with the guard locked.  Returns the
    outcome ``open_holdout`` needs; prints everything but the verdict line."""
    bundle = load_inputs(guard, out, pc.DEV_END, DEV_ETFS, source, in_dir, out_dir)
    panel = ip.assemble(bundle, DEV_ETFS)
    recorded = pc.study_state(pc.load_state(state_path), STUDY)["panel_fingerprint"]
    describe_panel(out, panel, bundle, recorded)
    source = str(bundle.meta.get("source", ""))
    if os.environ.get("PANEL_RUN", "").strip() and not source.startswith("saved"):
        out(f"  the saved panel of run {os.environ['PANEL_RUN'].strip()} was asked for but not found under "
            f"{in_dir}: everything was downloaded again (the Yahoo, Tiingo and label digests above are not "
            "covered by the registered fingerprint)", key=True)
    elif source.startswith("saved holdings"):
        out(f"  the saved panel under {in_dir} held the holdings only (saved before Yahoo was asked): Yahoo was "
            "asked in this run (the Yahoo/Tiingo digest above is not covered by the registered fingerprint)",
            key=True)
    pc.require_census_fingerprint(STUDY, panel.fingerprint, state_path)
    window_line(out, panel.dates)
    data = study_data(panel)
    gates = census_gates(panel, data, bundle.log)
    out("== Census gates, recomputed on this panel", key=True)
    for gate in gates:
        out(f"  [{'ok' if gate['ok'] else 'FAILED'}] {gate['name']}: {gate['text']}")
    failed = [g["name"] for g in gates if not g["ok"]]
    if failed:
        out(f"  a census gate fails on this run's data ({', '.join(failed)}): no return is computed", key=True)
        return pc.DevOutcome(UNTESTABLE, panel.fingerprint, {"bundle": bundle, "note": "failed: " + ", ".join(failed)})
    res = analyse(data, settings)
    verdict, checks = decide(res)
    report_dev(out, res, verdict, checks)
    if detail_dir is not None:
        try:
            write_monthly(res, Path(detail_dir) / "smallcap_dev_monthly.csv")
        except OSError as exc:
            out(f"  the detail file could not be written: {exc!r}", key=True)
    rows = res["rows"]
    worse = lambda key, field="ann": min(rows[basis][key][field] for basis in BASES)     # noqa: E731
    note = (f"main cell net excess over B1 {pts(worse('net'))} points a year, t {num(worse('net', 't'))}, gross "
            f"{pts(worse('gross'))}, worse basis"
            + (f"; PASS-A or PASS-B is decided by the holdout; record run {os.environ.get('GITHUB_RUN_ID') or '?'} "
               f"as dev_pass_run in {pc.STATE_FILE}" if verdict == PASS else ""))
    return pc.DevOutcome(verdict, panel.fingerprint, {"bundle": bundle, "note": note, "res": res})


def write_monthly(res: dict, path: Path) -> None:
    main, window = res["main"], res["window"]
    frame = pd.DataFrame({"date": res["dates"]})
    for basis in BASES:
        frame[f"book_net_{basis}"] = main.net_return(basis)
        frame[f"pool_{basis}"] = main.pool_return(basis)
        frame[f"b2_{basis}"] = res["b2"][basis]
    frame["cost"], frame["turnover"] = main.books["base"].cost, main.books["base"].turnover
    path.parent.mkdir(parents=True, exist_ok=True)
    frame[window].to_csv(path, index=False)


# ----------------------------------------------------------------------
# Holdout
# ----------------------------------------------------------------------

def run_holdout(guard: pc.HoldoutGuard, out: pc.Output, outcome: pc.DevOutcome, settings: Settings, source=None,
                out_dir=ip.OUT_DIR) -> tuple[str, str]:
    """After ``open_holdout``: fetch the holdout months, confirm or not, and
    only after a confirmation compare with B3."""
    if guard.locked:
        raise pc.HoldoutViolation("run_holdout needs the guard opened by open_holdout")
    out(f"== HOLDOUT OPENED: development {PASS} recomputed in this run, fingerprint {outcome.fingerprint}; "
        f"now requesting {pc.HOLDOUT_START:%Y-%m} .. {ip.HOLDOUT_END:%Y-%m}", key=True)
    bundle = load_inputs(guard, out, ip.HOLDOUT_END, HOLDOUT_ETFS, source, None, out_dir,
                         known=outcome.payload["bundle"])
    if bundle.fingerprint != outcome.fingerprint:
        raise SystemExit(f"The development part of the extended panel has fingerprint {bundle.fingerprint}, not "
                         f"{outcome.fingerprint}. No verdict")
    panel = ip.assemble(bundle, HOLDOUT_ETFS)
    data = study_data(panel)
    window = holdout_window(data.dates)
    log = bundle.log[bundle.log["day"] >= pc.HOLDOUT_START]
    gates = census_gates(panel, data, log, window, parts=1)
    out(f"== Data of the holdout months (the census thresholds; the first {HOLDOUT_REQUIRED_GATES} are required, "
        "a failure means no verdict)", key=True)
    for gate in gates:
        out(f"  [{'ok' if gate['ok'] else 'FAILED'}] {gate['name']}: {gate['text']}", key=True)
    failed = [g["name"] for g in gates[:HOLDOUT_REQUIRED_GATES] if not g["ok"]]
    if failed:
        raise SystemExit(f"The holdout months are unusable ({', '.join(failed)}). No verdict; the holdout stays "
                         "unrecorded and may be run again")
    # Everything a verdict could need is checked before the first holdout return is printed: the B3 prices
    # (only their presence: B3 itself is computed after a confirmation) and, in analyse, the calendar and B2.
    b3_window = np.asarray((data.dates >= B3_START) & (data.dates <= ip.HOLDOUT_END))
    for symbol in B3_MIX:
        for frame in (data.etf_close, data.etf_adj):
            have = int(np.isfinite(frame[symbol].to_numpy(dtype=float)[b3_window]).sum()) if symbol in frame else 0
            if have < 0.9 * int(b3_window.sum()):
                raise SystemExit(f"{symbol} has Yahoo prices on {have} of the {int(b3_window.sum())} month-ends from "
                                 f"{B3_START:%Y-%m}: B3 could not be computed. No verdict; no holdout return was "
                                 "printed, the holdout stays unrecorded and may be run again")
    res = analyse(data, settings, window, full=False, bounds=(pc.HOLDOUT_START, ip.HOLDOUT_END))
    rows, main = res["rows"], res["main"]
    inside = data.dates[window]
    run_id = os.environ.get("GITHUB_RUN_ID", "") or "?"
    out(f"  the holdout returns follow: record run {run_id} as holdout_run for {STUDY} in {pc.STATE_FILE}, "
        "whatever the rest of this run does (the holdout opens once)", key=True)
    out(f"== Holdout: main cell, {res['months']} months {inside[0]:%Y-%m} .. {inside[-1]:%Y-%m} (points a year)",
        key=True)
    for basis in BASES:
        for key, label in (("gross", "gross over B1"), ("net", "net over B1"), ("vs_b2", "net over B2")):
            s = rows[basis][key]
            out(f"  {basis:<5} {label:<14} {pts(s['ann']):>6}  t {num(s['t'])}  [{pts(s['lo'])}, {pts(s['hi'])}]", key=True)
    over_b1 = min(rows[basis]["net"]["ann"] for basis in BASES)
    over_b2 = min(rows[basis]["vs_b2"]["ann"] for basis in BASES)
    confirmed = bool(over_b1 >= HOLDOUT_B1 and over_b2 > 0)
    out(f"  confirmation: net over B1 {pts(over_b1)} (>= {HOLDOUT_B1 * 100:.1f}) and over B2 {pts(over_b2)} (> 0), "
        f"worse basis: {'confirmed' if confirmed else 'not confirmed'}", key=True)
    if not confirmed:
        return HOLDOUT_FAIL, (f"holdout net excess over B1 {pts(over_b1)}, over B2 {pts(over_b2)} points a year; "
                              "B3 was not computed")
    margins = {}
    for basis in BASES:
        b3 = blend(data, B3_MIX, basis)
        both = b3_window & np.isfinite(b3) & np.isfinite(main.net_return(basis))
        margins[basis] = annual((main.net_return(basis) - b3)[both])
        out(f"  {basis:<5} book net minus B3 (60% XSMO + 40% XMMO), {int(both.sum())} months from "
            f"{B3_START:%Y-%m}: {pts(margins[basis])}; holdout months only (reported): "
            f"{pts(annual((main.net_return(basis) - b3)[both & window]))}", key=True)
    margin = min(margins.values())
    word = PASS_A if margin >= PASS_A_MARGIN else PASS_B
    return word, (f"holdout confirmed (over B1 {pts(over_b1)}, over B2 {pts(over_b2)}); against B3 {pts(margin)} "
                  f"points a year, {'at least' if word == PASS_A else 'less than'} {PASS_A_MARGIN * 100:.0f}"
                  + ("" if word == PASS_A else ": buy the ETFs"))


# ----------------------------------------------------------------------
# Stages
# ----------------------------------------------------------------------

def _finish(out: pc.Output, word: str, note: str, started: float, report: str) -> int:
    out(f"  run time {time.time() - started:.0f}s", key=True)
    out.verdict(word, note)
    try:
        out.save(OUT_DIR / report)
    except OSError as exc:
        print(f"report file not written: {exc!r}", file=sys.stderr, flush=True)
    return 0


def stage_census(source=None) -> int:
    started = time.time()
    out = pc.Output()
    word, note = census(out, source=source)
    return _finish(out, word, note, started, "smallcap_census_report.txt")


def stage_dev(holdout: bool, source=None, settings: Settings | None = None) -> int:
    started = time.time()
    out = pc.Output()
    guard = pc.HoldoutGuard()
    settings = settings or Settings()
    pc.protocol_header(out, TITLE, "dev --holdout" if holdout else "dev", RULES, CONSTANTS, guard, study=STUDY)
    if not holdout:
        outcome = develop(guard, out, settings, source=source)
        return _finish(out, outcome.verdict, outcome.payload["note"], started, "smallcap_dev_report.txt")
    out("  --holdout: the development result is recomputed first from data cut at "
        f"{pc.DEV_END.date()}; unless it is {PASS} nothing later is requested", key=True)
    if ip.has_partial(ip.IN_DIR):
        raise SystemExit(f"The saved panel under {ip.IN_DIR} holds the holdings only (saved before Yahoo was asked): "
                         "a holdout run would ask Yahoo for the development period and then again for the whole "
                         "period. Give it the run id of a complete panel (a development run's). No verdict")
    outcome = pc.open_holdout(guard, STUDY, lambda g: develop(g, out, settings, source=source))
    word, note = run_holdout(guard, out, outcome, settings, source=source)
    return _finish(out, word, note, started, "smallcap_holdout_report.txt")


# ----------------------------------------------------------------------
# Selftest
# ----------------------------------------------------------------------

SELFTEST_SETTINGS = Settings(n_placebo=60, n_boot=300)
SELFTEST_PREMIUM = 0.015            # planted: about 0.83 x 1.5% a month for the top sixth


def write_state(path: Path, fingerprint: str = "", dev_pass_run: str = "", holdout_run: str = "") -> Path:
    """A state file for the selftest and the tests (never the committed one)."""
    state = pc.initial_state()
    state["studies"][STUDY].update(panel_fingerprint=fingerprint, dev_pass_run=dev_pass_run, holdout_run=holdout_run)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(pc.validate_state(state), indent=2) + "\n", encoding="utf-8")
    return path


def gap_audit(world, res: dict) -> dict:
    """How a development result treats the registered gap (selftest and
    tests): requests made in it, the return months, the book at the last
    month-end before it, and the first book after it, which must be bought
    from cash at the full cost."""
    dates, main = res["dates"], res["main"]
    months = list(dates.strftime("%Y-%m"))
    gap = ip.gap_months()
    book = main.books["base"]
    before = months.index((pd.Period(gap[0], freq="M") - 1).strftime("%Y-%m"))
    later = [k for k in range(before + 1, len(months)) if main.held[k].any()]
    opened = later[0] if later else None
    full = False
    if opened is not None and opened + 1 < len(months):
        weight = 1.0 / res["settings"].n_top
        bought = main.held[opened]
        # from cash: every target weight is traded, at the name's rate on the decision day
        full = bool(np.isclose(book.turnover[opened + 1], 0.5 * weight * bought.sum())
                    and np.isclose(book.cost[opened + 1], weight * float(res["rates"][opened][bought].sum())))
    return {"asked": sum(d.strftime("%Y-%m") in gap for d in world.requested_days()),
            "months": int(res["window"].sum()),
            "segments": " + ".join(f"{a} .. {b}" for a, b, _ in segments([months[k] for k in np.nonzero(res["window"])[0]])),
            "held_before": int(main.held[before].sum()),
            "opened": months[opened] if opened is not None else "never", "full_cost": full}


def selftest() -> int:
    """The whole chain on two synthetic worlds, no network: one with a planted
    momentum effect (census passes, the effect is recovered, PASS) and one
    without (not PASS, the placebo is centred).  Both serve no table in the
    registered gap; each run must leave it unasked, count 164 return months
    and reopen the book at 2018-07 from cash."""
    started = time.time()
    out = pc.Output()
    out("== Selftest of study 2: synthetic funds, no network; none of this is a result", key=True)
    scratch = OUT_DIR / "smallcap_selftest"
    problems: list[str] = []
    for label, premium in (("planted", SELFTEST_PREMIUM), ("null", 0.0)):
        world = ip.SyntheticWorld(seed=11 if premium else 12, premium=premium)
        quiet = pc.Output(limit=10_000_000, stream=io.StringIO())
        state = write_state(scratch / f"state_{label}.json")
        word, note = census(quiet, source=world, in_dir=None, out_dir=scratch / f"panel_{label}", state_path=state,
                            detail_dir=None)
        out(f"  {label}: census {word} ({note[:90]}); {len(world.requests)} synthetic requests")
        if word != CENSUS_PASS:
            problems.append(f"{label}: census {word}: {note}")
            continue
        guard = pc.HoldoutGuard()
        saved = ip.load_bundle(scratch / f"panel_{label}", guard)
        write_state(state, fingerprint=saved.fingerprint)
        asked = len(world.requests)
        outcome = develop(guard, quiet, SELFTEST_SETTINGS, source=world, in_dir=scratch / f"panel_{label}",
                          out_dir=None, state_path=state, detail_dir=None)
        if len(world.requests) != asked:
            problems.append(f"{label}: the saved panel was not used ({len(world.requests) - asked} requests)")
        res = outcome.payload.get("res")
        if res is None:
            problems.append(f"{label}: development gave {outcome.verdict}")
            continue
        gross = res["rows"]["paper"]["gross"]["ann"]
        out(f"  {label}: development {outcome.verdict}; gross excess {pts(gross)}, net "
            f"{pts(res['rows']['paper']['net']['ann'])}, t {num(res['rows']['paper']['net']['t'])}, "
            f"IC t {num(res['ic']['t'])}, placebo mean {pts(res['placebo']['mean'])}", key=True)
        found = gap_audit(world, res)
        out(f"  {label}: registered gap: {found['asked']} requests in it; return months {found['months']} "
            f"({found['segments']}); held at the last month-end before it {found['held_before']}; second segment "
            f"opened {found['opened']} at full cost: {found['full_cost']}", key=True)
        if (found["asked"] or found["months"] != DEV_MONTHS or found["held_before"] or not found["full_cost"]
                or found["segments"] != " + ".join(f"{a} .. {b}" for a, b in DEV_SEGMENTS)
                or found["opened"] != "2018-07"):
            problems.append(f"{label}: the registered gap is not handled as amendment 1 says: {found}")
        if premium and (outcome.verdict != PASS or gross < 12 * 0.5 * premium):
            problems.append(f"planted effect not recovered: {outcome.verdict}, gross {pts(gross)}")
        if not premium and (outcome.verdict == PASS or abs(res["placebo"]["mean"]) > PLACEBO_BIAS):
            problems.append(f"null world: {outcome.verdict}, placebo mean {pts(res['placebo']['mean'])}")
        if label == "planted":
            try:
                pc.open_holdout(pc.HoldoutGuard(), STUDY, lambda g: outcome, state_path=state, run_id="")
                problems.append("the holdout opened outside Actions")
            except pc.HoldoutRefused as exc:
                out(f"  holdout protection: {str(exc)[:110]}")
    out(f"  run time {time.time() - started:.0f}s", key=True)
    if problems:
        for problem in problems:
            out(f"  PROBLEM: {problem}", key=True)
        out.verdict("SELFTEST-FAILED", f"{len(problems)} problem(s)")
        return 1
    out.verdict("SELFTEST-OK", "planted effect recovered, null world not passed, saved panel reloaded, "
                "registered gap kept")
    return 0


def main(argv=None, source=None, settings: Settings | None = None) -> int:
    """``source`` (a SyntheticWorld in place of the network) and ``settings``
    (a smaller rule for a small synthetic pool) exist for the unit tests; the
    command line never sets them."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", choices=["census", "dev"],
                    help="census: build the panel and apply the gates; dev: the development run")
    ap.add_argument("--holdout", action="store_true",
                    help="with --stage dev, once, after a development PASS recorded in the state file")
    ap.add_argument("--selftest", action="store_true",
                    help="run census and development on synthetic funds (no network)")
    args = ap.parse_args(argv)
    np.random.seed(pc.SEED)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_rows", 200)
    if args.selftest:
        return selftest()
    if args.stage is None:
        ap.error("choose --stage census or --stage dev (or --selftest)")
    if args.stage == "census":
        if args.holdout:
            raise SystemExit(CENSUS_HOLDOUT_REFUSAL)
        return stage_census(source)
    return stage_dev(args.holdout, source, settings)


if __name__ == "__main__":
    sys.exit(main())
