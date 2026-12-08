"""What the three studies of the 2026-12-08 pre-registration share.

The specification is docs/research/2026-12-08-prereg-midsmall-longshort.md;
this module holds the parts of it that must be identical in every study:

* the holdout protocol: ``HoldoutGuard`` (locked unless ``open_holdout`` has
  recomputed a development PASS in the same process) and the committed state
  file research/prereg_1208_state.json (``load_state``, ``study_state``,
  ``require_census_fingerprint``);
* the statistics: Newey-West t of a mean, a seeded circular block bootstrap,
  the deflated Sharpe ratio with ``n_trials``, alpha and beta with a
  Newey-West t, the maximum drawdown;
* data fingerprints, the fingerprint of a study's fixed values
  (``constants_fingerprint``, printed in every protocol header), the guarded
  Yahoo download, the protocol header and the output budget (protocol first,
  the ``VERDICT:`` line last, at most 40 KB).

What the holdout protocol cannot do in code is stated in ``open_holdout``:
the run cannot write the state file, so "the holdout opens once" holds only
if its run id is committed before anything else is dispatched.

How a study uses it::

    out = Output()
    guard = HoldoutGuard()                        # locked
    protocol_header(out, "study 1", "gate", RULES, CONSTANTS, guard, study="study1")
    end = guard.check(DEV_END)                    # every dated request goes through check()
    bars, missing = yahoo_daily(guard, tickers, "2006-06-01", end)
    events = guard.clip(fetch_earnings(tickers))  # sources without an end date are cut at load
    ...
    out.verdict("FAIL", note, report=path)        # last line; PASS and FAIL both return 0

and, for a ``--holdout`` run (the only way to unlock the guard)::

    outcome = open_holdout(guard, "study2", lambda g: develop(g, out))
    # develop() ran with the guard still locked and returned
    # DevOutcome("PASS", fingerprint); only now may guard.check(None) pass.

Nothing here downloads anything at import time and nothing reads a secret.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import sys
import time
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from statistics import NormalDist
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------
# Constants of the pre-registration
# ----------------------------------------------------------------------

PREREG_DOC = "docs/research/2026-12-08-prereg-midsmall-longshort.md"
DEV_END = pd.Timestamp("2022-12-31")        # last day of the development period, inclusive
HOLDOUT_START = pd.Timestamp("2023-01-01")
T_MIN = 2.4                                 # Newey-West t of a primary cell (three cells, Bonferroni)
N_TRIALS = 14                               # cells of the three studies; a rerun outside the plan adds one
SEED = 20261208
BODY_LIMIT = 40_000                         # bytes of printed body, the VERDICT line included
VERDICT_PREFIX = "VERDICT:"

STUDIES = ("study1", "study2", "study3")
FINGERPRINT_STUDIES = ("study2", "study3")  # their development run must match the census panel
GATE_STUDIES = ("study1",)                  # a fast-fail gate that prints returns of its own, counted once
RESEARCH_WORKFLOW_FILE = ".github/workflows/research.yml"   # the only workflow that runs a study
STATE_SCHEMA = 1
STATE_FILE = "research/prereg_1208_state.json"          # as printed; the path below is what is read
STATE_PATH = Path(__file__).resolve().with_name("prereg_1208_state.json")

YAHOO_FIELDS = ("Open", "Close", "Adj Close")


# ----------------------------------------------------------------------
# Holdout protocol
# ----------------------------------------------------------------------

class HoldoutViolation(RuntimeError):
    """A request or a statistic reached past the development period while the
    guard was locked.  A programming error: it is meant to fail the run."""


class HoldoutRefused(SystemExit):
    """``open_holdout`` declined.  The message starts with ``HOLDOUT REFUSED``;
    as a SystemExit it ends the run with that line and a non-zero status."""


@dataclass(frozen=True)
class DevOutcome:
    """What a study's development recomputation hands to ``open_holdout``."""
    verdict: str                 # "PASS" opens the holdout, anything else refuses
    fingerprint: str = ""        # panel fingerprint (studies 2 and 3), "" otherwise
    payload: Any = None          # whatever the study wants back (its development results)


_HOLDOUT_TOKEN = object()


def _as_day(value) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        ts = ts.tz_localize(None)
    return ts.normalize()


class HoldoutGuard:
    """Keeps everything after ``DEV_END`` out of a run until the holdout is opened.

    Locked on construction.  There is no public way to unlock it: only
    ``open_holdout`` does, after it has recomputed a development PASS with
    this same guard still locked.
    """

    def __init__(self) -> None:
        self._unlocked = False
        self.checked: list[pd.Timestamp | None] = []   # ends that were let through, in order

    @property
    def locked(self) -> bool:
        return not self._unlocked

    @property
    def limit(self) -> pd.Timestamp | None:
        """Last day that may be used: ``DEV_END`` while locked, None once unlocked."""
        return None if self._unlocked else DEV_END

    def check(self, end) -> pd.Timestamp | None:
        """Call with the inclusive end date of every dated fetch BEFORE building
        the request; use the returned value as the end.

        Locked: raises HoldoutViolation when ``end`` is None (an open-ended
        request) or falls after ``DEV_END``.  Unlocked: returns the day, or
        None for "to the latest session".
        """
        if end is None:
            if self._unlocked:
                self.checked.append(None)
                return None
            raise HoldoutViolation(
                f"a fetch without an end date would reach past {DEV_END.date()}; the holdout is locked")
        day = _as_day(end)
        if not self._unlocked and day > DEV_END:
            raise HoldoutViolation(
                f"a fetch ending {day.date()} reaches past {DEV_END.date()}; the holdout is locked")
        self.checked.append(day)
        return day

    def clip(self, obj, column: str | None = None):
        """Cut data whose source cannot be asked for an end date (the earnings
        calendar, the membership table, a code table).

        A DataFrame or Series is cut on its DatetimeIndex, or on the date
        column ``column`` when given; a DatetimeIndex is cut itself; a dict
        is cut value by value.  Rows dated after ``DEV_END`` (and rows
        without a date) are dropped.  Unlocked: returned unchanged.
        """
        limit = self.limit
        if limit is None:
            return obj
        if isinstance(obj, dict):
            return {key: self.clip(value, column) for key, value in obj.items()}
        if isinstance(obj, pd.DatetimeIndex):
            return obj[_naive_days(obj) <= limit]
        if isinstance(obj, (pd.DataFrame, pd.Series)):
            if column is not None:
                days = _naive_days(pd.DatetimeIndex(pd.to_datetime(obj[column])))
            elif isinstance(obj.index, pd.DatetimeIndex):
                days = _naive_days(obj.index)
            else:
                raise TypeError("clip needs a DatetimeIndex or the name of a date column")
            return obj.loc[np.asarray(days <= limit)]
        raise TypeError(f"clip does not know how to cut a {type(obj).__name__}")

    def censor(self, dates: pd.Series) -> pd.Series:
        """Dates after ``DEV_END`` become NaT: an end date in the holdout
        period (a delisting, a ticker's last day) is not known yet.  Takes a
        Series of timezone-naive dates; unlocked, they come back unchanged."""
        dates = pd.to_datetime(dates)
        if self.limit is None:
            return dates
        return dates.where(~(dates >= HOLDOUT_START))

    def _unlock(self, token) -> None:
        if token is not _HOLDOUT_TOKEN:
            raise HoldoutViolation("the guard is unlocked by open_holdout() and by nothing else")
        self._unlocked = True


def _naive_days(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    if index.tz is not None:
        index = index.tz_localize(None)
    return index.normalize()


def run_attempt_of(run_attempt=None) -> int:
    """The attempt number of this Actions run: 1 for a first attempt, 0 when
    it cannot be told.

    An explicit ``run_attempt`` wins.  Otherwise ``GITHUB_RUN_ATTEMPT`` is
    read, but only inside a run of the research workflow
    (``GITHUB_WORKFLOW_REF`` names ``RESEARCH_WORKFLOW_FILE``): anywhere else
    (the unit tests under the tests workflow, whose own re-run is not a
    re-run of a study) the attempt counts as the first.
    """
    if run_attempt is None:
        if f"/{RESEARCH_WORKFLOW_FILE}@" not in os.environ.get("GITHUB_WORKFLOW_REF", ""):
            return 1
        run_attempt = os.environ.get("GITHUB_RUN_ATTEMPT", "")
    text = str(run_attempt).strip()
    return int(text) if text.isdigit() else 0


def open_holdout(guard: HoldoutGuard, study: str, recompute_dev: Callable[[HoldoutGuard], DevOutcome],
                 state_path=None, run_id: str | None = None, run_attempt=None,
                 protocol: str | None = None) -> DevOutcome:
    """The ``--holdout`` path of every study, and the only way to unlock ``guard``.

    In this order, refusing (HoldoutRefused, a SystemExit whose message starts
    with ``HOLDOUT REFUSED``) at the first condition that fails:

    1. the run is on Actions (``GITHUB_RUN_ID``, or ``run_id``), where the
       state file is the committed one, and it is the first attempt of that
       run (``run_attempt_of``): a re-run of a holdout run is never let in;
    2. the state file records a development PASS run for ``study`` and no
       holdout run, and for studies 2 and 3 a panel fingerprint; with
       ``protocol`` (``constants_fingerprint`` of the study's fixed values)
       a recorded ``protocol_fingerprint`` must be the same;
    3. ``recompute_dev(guard)``, called with the guard still locked, returns
       ``DevOutcome("PASS", ...)``: the development result is recomputed from
       truncated data in this process, before any request past ``DEV_END``
       can be built;
    4. for studies 2 and 3 the recomputed fingerprint equals the recorded one.

    Returns the outcome with the guard unlocked.

    What this does NOT guarantee: that the holdout opens once.  The run
    cannot write the state file (the workflow has ``contents: read``), so the
    holdout run id is recorded by hand afterwards, and until that commit a
    second dispatch from the same commit passes every check above.  Only an
    atomic marker on the remote, claimed by the workflow before the script
    starts (a tag that cannot be pushed twice), would close that; until the
    workflow has one, "once" rests on the owner dispatching ``--holdout``
    once and committing its run id before anything else runs.  Likewise the
    recorded ``dev_pass_run`` is any run id: what proves the PASS is step 3.
    """
    if study not in STUDIES:
        raise ValueError(f"unknown study {study!r}; expected one of {STUDIES}")
    if not guard.locked:
        raise HoldoutViolation("the guard is already unlocked")

    def refuse(reason: str):
        raise HoldoutRefused(f"HOLDOUT REFUSED: {study}: {reason}")

    run = os.environ.get("GITHUB_RUN_ID", "") if run_id is None else str(run_id)
    if not run:
        refuse("not an Actions run (no GITHUB_RUN_ID); the holdout opens only where the state file "
               "is the committed one")
    attempt = run_attempt_of(run_attempt)
    if attempt != 1:
        refuse(f"run {run} is at attempt {attempt or '(unknown)'}; the holdout opens in the first attempt of a "
               "run only, because an earlier attempt may already have printed it. Do not dispatch again "
               f"either: record the holdout run in {STATE_FILE}")
    entry = study_state(load_state(state_path), study)
    if not entry["dev_pass_run"]:
        refuse(f"{STATE_FILE} records no development PASS run; commit it there first")
    if entry["holdout_run"]:
        refuse(f"the holdout was already opened in run {entry['holdout_run']}; it opens once")
    if entry["dev_pass_run"] == run:
        refuse("the recorded development PASS run is this run")
    needs_fingerprint = study in FINGERPRINT_STUDIES
    if needs_fingerprint and not entry["panel_fingerprint"]:
        refuse(f"{STATE_FILE} records no panel fingerprint")
    recorded_protocol = entry.get("protocol_fingerprint", "")
    if protocol is not None and recorded_protocol and protocol != recorded_protocol:
        refuse(f"the fixed values of this script have fingerprint {protocol}, the recorded protocol is "
               f"{recorded_protocol}: a value changed after a return was printed")

    outcome = recompute_dev(guard)
    if not isinstance(outcome, DevOutcome):
        raise TypeError("recompute_dev must return a DevOutcome")
    if not guard.locked:
        raise HoldoutViolation("the development recomputation left the guard unlocked")
    if outcome.verdict != "PASS":
        refuse(f"the development result recomputed in this run is {outcome.verdict}, not PASS; "
               f"nothing after {DEV_END.date()} was requested")
    if needs_fingerprint and outcome.fingerprint != entry["panel_fingerprint"]:
        refuse(f"panel fingerprint {outcome.fingerprint or '(none)'} differs from the recorded "
               f"{entry['panel_fingerprint']}")
    guard._unlock(_HOLDOUT_TOKEN)
    return outcome


# ----------------------------------------------------------------------
# State file
# ----------------------------------------------------------------------

def initial_state() -> dict:
    """The state before any run: no development PASS, no holdout, no fingerprint."""
    studies = {}
    for name in STUDIES:
        studies[name] = {"dev_pass_run": "", "holdout_run": ""}
        if name in FINGERPRINT_STUDIES:
            studies[name]["panel_fingerprint"] = ""
    return {"schema": STATE_SCHEMA, "prereg": PREREG_DOC, "studies": studies}


def validate_state(state) -> dict:
    """Return ``state`` when it has exactly the registered shape, else ValueError.

    Per study: ``dev_pass_run`` and ``holdout_run`` (Actions run ids as digit
    strings, "" when not yet), plus ``panel_fingerprint`` (hex, "" when not
    yet) for studies 2 and 3.  A holdout run needs a development PASS run; a
    development PASS of study 2 or 3 needs the census fingerprint.

    Two more keys may be recorded once there is something to record, and are
    checked when present: ``protocol_fingerprint`` (``constants_fingerprint``
    of the values the script fixed, as printed by the run that first printed
    a return) for any study, and ``gate_run`` (the run of study 1's gate,
    which counts once and is neither the development nor the holdout run).
    """
    if not isinstance(state, dict) or set(state) != {"schema", "prereg", "studies"}:
        raise ValueError("state must be an object with exactly the keys schema, prereg, studies")
    if state["schema"] != STATE_SCHEMA:
        raise ValueError(f"state schema {state['schema']!r}, expected {STATE_SCHEMA}")
    if state["prereg"] != PREREG_DOC:
        raise ValueError(f"state belongs to {state['prereg']!r}, expected {PREREG_DOC}")
    studies = state["studies"]
    if not isinstance(studies, dict) or set(studies) != set(STUDIES):
        raise ValueError(f"state must hold exactly the studies {STUDIES}")
    for name in STUDIES:
        entry = studies[name]
        keys = {"dev_pass_run", "holdout_run"} | ({"panel_fingerprint"} if name in FINGERPRINT_STUDIES else set())
        optional = {"protocol_fingerprint"} | ({"gate_run"} if name in GATE_STUDIES else set())
        if not isinstance(entry, dict) or not keys <= set(entry) <= keys | optional:
            raise ValueError(f"{name} must have exactly the keys {sorted(keys)} (optional: {sorted(optional)})")
        runs = ["dev_pass_run", "holdout_run"] + [key for key in ("gate_run",) if key in entry]
        for key in runs:
            value = entry[key]
            if not isinstance(value, str) or (value and not value.isdigit()):
                raise ValueError(f"{name}.{key} must be an Actions run id (digits) or empty, got {value!r}")
        if entry["holdout_run"] and not entry["dev_pass_run"]:
            raise ValueError(f"{name} records a holdout run without a development PASS run")
        if entry["holdout_run"] and entry["holdout_run"] == entry["dev_pass_run"]:
            raise ValueError(f"{name}: the holdout run cannot be the development PASS run")
        if entry.get("gate_run") and entry["gate_run"] in (entry["dev_pass_run"], entry["holdout_run"]):
            raise ValueError(f"{name}: the gate run cannot be the development PASS run or the holdout run")
        for key in ("panel_fingerprint", "protocol_fingerprint"):
            if key in entry:
                fp = entry[key]
                if not isinstance(fp, str) or (fp and not all(c in "0123456789abcdef" for c in fp)):
                    raise ValueError(f"{name}.{key} must be lower-case hex or empty, got {fp!r}")
        if name in FINGERPRINT_STUDIES and entry["dev_pass_run"] and not entry["panel_fingerprint"]:
            raise ValueError(f"{name} records a development PASS without the census panel fingerprint")
    return state


def load_state(path=None) -> dict:
    """Read and validate the state file (default: research/prereg_1208_state.json).
    A missing or malformed file ends the run (SystemExit): no verdict without it."""
    path = Path(path) if path is not None else STATE_PATH
    try:
        with open(path, encoding="utf-8") as fh:
            state = json.load(fh)
        return validate_state(state)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"{STATE_FILE} is unusable: {exc}") from exc


def study_state(state: dict, study: str) -> dict:
    """The entry of one study (``study1``, ``study2`` or ``study3``)."""
    if study not in STUDIES:
        raise ValueError(f"unknown study {study!r}; expected one of {STUDIES}")
    return state["studies"][study]


def require_census_fingerprint(study: str, fingerprint: str, state_path=None) -> None:
    """Development runs of studies 2 and 3: the panel in hand must be the one
    the census recorded.  Ends the run (SystemExit, no verdict) when the state
    file holds no fingerprint for ``study`` or a different one."""
    if study not in FINGERPRINT_STUDIES:
        raise ValueError(f"{study!r} has no panel fingerprint; expected one of {FINGERPRINT_STUDIES}")
    recorded = study_state(load_state(state_path), study)["panel_fingerprint"]
    if not recorded:
        raise SystemExit(f"{STATE_FILE} records no census panel fingerprint for {study}; run the census and "
                         "commit its fingerprint first. No verdict")
    if fingerprint != recorded:
        raise SystemExit(f"Panel fingerprint {fingerprint or '(none)'} differs from the census record {recorded} "
                         f"for {study}: the panel changed. No verdict")


# ----------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------

def _finite(x) -> np.ndarray:
    arr = np.asarray(x, dtype=float).ravel()
    return arr[np.isfinite(arr)]


def _constant(x: np.ndarray) -> bool:
    """No variation beyond floating-point noise."""
    return len(x) == 0 or float(np.ptp(x)) <= 1e-12 * max(float(np.abs(x).max()), 1e-300)


def nw_auto_lags(n: int) -> int:
    """Newey and West's rule of thumb, floor(4 (n/100)^(2/9))."""
    return int(math.floor(4.0 * (max(n, 1) / 100.0) ** (2.0 / 9.0)))


def nw_t(x, lags: int | None = None, min_obs: int = 12) -> float:
    """t-statistic of the mean of ``x`` with a Newey-West (Bartlett) standard
    error; ``lags`` None uses ``nw_auto_lags``.  Non-finite values are
    dropped; NaN when fewer than ``min_obs`` remain or the variance is not
    positive.  With ``lags=0`` this is mean / (population std / sqrt(n))."""
    x = _finite(x)
    n = len(x)
    if n < max(min_obs, 2) or _constant(x):
        return float("nan")
    lags = nw_auto_lags(n) if lags is None else int(lags)
    lags = max(0, min(lags, n - 1))
    e = x - x.mean()
    var = float(e @ e) / n
    for lag in range(1, lags + 1):
        var += 2.0 * (1.0 - lag / (lags + 1.0)) * float(e[lag:] @ e[:-lag]) / n
    if not var > 0:
        return float("nan")
    return float(x.mean() / math.sqrt(var / n))


def block_bootstrap_means(x, block: int, n_boot: int = 2000, seed: int = SEED) -> np.ndarray:
    """Means of ``n_boot`` circular block-bootstrap resamples of ``x`` (blocks
    of ``block`` consecutive observations, wrapping around the end; a resample
    has the length of ``x``).  Seeded: the same inputs give the same array."""
    x = _finite(x)
    n = len(x)
    if n == 0:
        return np.full(int(n_boot), np.nan)
    block = int(max(1, min(int(block), n)))
    k = -(-n // block)                               # blocks per resample
    rng = np.random.default_rng(seed)
    offsets = np.arange(block)
    out = np.empty(int(n_boot))
    step = max(1, 2_000_000 // (k * block))          # resamples per chunk, to bound memory
    for a in range(0, int(n_boot), step):
        b = min(int(n_boot), a + step)
        starts = rng.integers(0, n, size=(b - a, k))
        idx = ((starts[:, :, None] + offsets[None, None, :]) % n).reshape(b - a, k * block)[:, :n]
        out[a:b] = x[idx].mean(axis=1)
    return out


def block_bootstrap_ci(x, block: int, n_boot: int = 2000, level: float = 0.95,
                       seed: int = SEED) -> tuple[float, float]:
    """Percentile confidence interval of the mean of ``x`` from
    ``block_bootstrap_means``: (low, high) at ``level``."""
    means = block_bootstrap_means(x, block, n_boot, seed)
    if not np.isfinite(means).all():
        return float("nan"), float("nan")
    tail = (1.0 - level) / 2.0
    lo, hi = np.quantile(means, [tail, 1.0 - tail])
    return float(lo), float(hi)


def dsr_from_moments(sr: float, var_trials: float, n_trials: int, T: int, skew: float,
                     kurt: float) -> tuple[float, float]:
    """Bailey and Lopez de Prado (2014): (deflated Sharpe ratio, SR0).

    ``sr`` is per period, ``var_trials`` the variance of the trials' Sharpe
    ratios, ``kurt`` Pearson's (normal = 3).  SR0 is the Sharpe ratio the best
    of ``n_trials`` skill-less trials is expected to show; the result is the
    probability that the true Sharpe ratio exceeds it.  One trial: SR0 = 0.
    """
    nd = NormalDist()
    gamma = 0.5772156649015329
    if n_trials <= 1:
        sr0 = 0.0
    else:
        sr0 = math.sqrt(max(var_trials, 0.0)) * ((1 - gamma) * nd.inv_cdf(1 - 1 / n_trials)
                                                 + gamma * nd.inv_cdf(1 - 1 / (n_trials * math.e)))
    denom = math.sqrt(max(1e-12, 1 - skew * sr + (kurt - 1) / 4 * sr * sr))
    return nd.cdf((sr - sr0) * math.sqrt(T - 1) / denom), sr0


def deflated_sharpe(returns, n_trials: int = N_TRIALS, var_trials: float | None = None) -> tuple[float, float]:
    """(DSR, SR0 per period) of a return series against ``n_trials`` trials.

    The Sharpe ratio is mean / sample std per period (no risk-free rate: the
    studies pass excess or long-short returns).  ``var_trials`` None takes
    1 / (T - 1), the sampling variance of a Sharpe ratio whose true value is
    zero: the trials are treated as independent and skill-less, which is the
    registered convention because the 14 cells are not one comparable grid.
    (nan, nan) when the series is too short or constant.
    """
    x = _finite(returns)
    T = len(x)
    if T < 3 or _constant(x):
        return float("nan"), float("nan")
    e = x - x.mean()
    m2 = float(e @ e) / T
    sr = float(x.mean() / x.std(ddof=1))
    skew = float((e ** 3).mean() / m2 ** 1.5)
    kurt = float((e ** 4).mean() / m2 ** 2)
    if var_trials is None:
        var_trials = 1.0 / (T - 1)
    return dsr_from_moments(sr, var_trials, n_trials, T, skew, kurt)


def alpha_beta(y, x, lags: int | None = None, min_obs: int = 12) -> tuple[float, float, float]:
    """OLS of ``y`` on a constant and ``x``: (alpha per period, beta, t of
    alpha).  The t uses the Newey-West (Bartlett) covariance of the two
    coefficients, ``lags`` None meaning ``nw_auto_lags``.  Pairs with a
    non-finite value are dropped; NaNs when fewer than ``min_obs`` remain or
    ``x`` does not vary."""
    y = np.asarray(y, dtype=float).ravel()
    x = np.asarray(x, dtype=float).ravel()
    if len(y) != len(x):
        raise ValueError("y and x must have the same length")
    ok = np.isfinite(y) & np.isfinite(x)
    y, x = y[ok], x[ok]
    n = len(y)
    nan = float("nan")
    if n < max(min_obs, 3) or _constant(x):
        return nan, nan, nan
    X = np.column_stack([np.ones(n), x])
    xtx = X.T @ X / n
    coef = np.linalg.solve(xtx, X.T @ y / n)
    u = X * (y - X @ coef)[:, None]
    lags = nw_auto_lags(n) if lags is None else int(lags)
    lags = max(0, min(lags, n - 1))
    S = u.T @ u / n
    for lag in range(1, lags + 1):
        G = u[lag:].T @ u[:-lag] / n
        S += (1.0 - lag / (lags + 1.0)) * (G + G.T)
    bread = np.linalg.inv(xtx)
    var_alpha = float((bread @ S @ bread)[0, 0]) / n
    t = float(coef[0] / math.sqrt(var_alpha)) if var_alpha > 0 else nan
    return float(coef[0]), float(coef[1]), t


def max_drawdown(returns) -> float:
    """Largest peak-to-trough loss of the compounded series, as a positive
    fraction (0.15 = 15%); the series starts at its first peak, 1.0."""
    r = _finite(returns)
    if len(r) == 0:
        return float("nan")
    equity = np.concatenate([[1.0], np.cumprod(1.0 + r)])
    return float(np.max(1.0 - equity / np.maximum.accumulate(equity)))


# ----------------------------------------------------------------------
# Fingerprints
# ----------------------------------------------------------------------

def digest(values) -> str:
    """12 hex digits of the sha256 of a numeric array rounded to 6 decimals
    (NaNs and signed zeros normalized): a fingerprint of downloaded data."""
    arr = np.round(np.asarray(values, dtype=float), 6) + 0.0
    arr = np.where(np.isnan(arr), np.nan, arr)
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()[:12]


def digest_frame(frame: pd.DataFrame) -> str:
    """16 hex digits of the sha256 of a frame's labels and values (floats at 6
    decimals, as CSV): a fingerprint that also covers text columns and the
    index, for the holdings panel of studies 2 and 3."""
    text = frame.to_csv(float_format="%.6f", lineterminator="\n", date_format="%Y-%m-%d")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def constants_fingerprint(constants: Mapping[str, object]) -> str:
    """16 hex digits of the sha256 of the values a study fixes, exactly as the
    protocol header prints them (``name = value``, in order).  Two runs of a
    study whose headers show the same fingerprint ran with the same open
    values; the pre-registration forbids changing them after the study's
    first printed return."""
    text = "\n".join(f"{name} = {value}" for name, value in constants.items())
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def sha256_file(path) -> str:
    """Hex sha256 of a file's bytes."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------
# Output: protocol first, VERDICT last, body within the budget
# ----------------------------------------------------------------------

class Output:
    """Prints with flush and keeps the printed body within ``limit`` bytes.

    ``out(text)`` prints a detail block; once the body would pass
    ``limit - reserve`` such blocks are no longer printed (one marker line
    says so) but still kept for ``save``.  ``out(text, key=True)`` is for the
    protocol and the decision lines, which may use the reserve.
    ``out.verdict(word, note)`` prints ``VERDICT: word (note)`` and closes the
    output: it is the last line, anything printed after it raises.  With
    ``report=path`` the full report, verdict line included, is written to
    that file BEFORE the verdict is printed, so that nothing (not even a
    failure to write it) can follow the verdict line.
    """

    VERDICT_ROOM = 400

    def __init__(self, limit: int = BODY_LIMIT, reserve: int = 3000, stream=None) -> None:
        if reserve < self.VERDICT_ROOM or limit <= reserve:
            raise ValueError("need limit > reserve >= VERDICT_ROOM")
        self.limit, self.reserve, self.stream = int(limit), int(reserve), stream
        self.lines: list[str] = []      # everything, printed or not
        self.used = 0                   # bytes printed so far
        self.dropped = 0                # detail blocks kept out of the body
        self.closed = False

    def _emit(self, text: str) -> None:
        print(text, file=self.stream if self.stream is not None else sys.stdout, flush=True)
        self.used += len(text.encode("utf-8")) + 1

    @staticmethod
    def _fit(text: str, room: int) -> str:
        return text.encode("utf-8")[:max(room, 0)].decode("utf-8", errors="ignore")

    def __call__(self, text: object = "", key: bool = False) -> None:
        if self.closed:
            raise RuntimeError("nothing may be printed after the VERDICT line")
        text = str(text)
        self.lines.append(text)
        size = len(text.encode("utf-8")) + 1
        if key:
            room = self.limit - self.VERDICT_ROOM - self.used - 1
            if room > 0:
                self._emit(text if size - 1 <= room else self._fit(text, room))
            return
        if self.used + size > self.limit - self.reserve:
            if not self.dropped:
                self._emit("[output budget reached: further detail is only in the saved report]")
            self.dropped += 1
            return
        self._emit(text)

    def verdict(self, word: str, note: str = "", report=None) -> None:
        """Print the verdict line last and close the output.

        ``report``: a path the whole report (dropped detail and the verdict
        line included) is written to first.  If that fails, one line saying
        so is printed before the verdict; the verdict line stays last."""
        if self.closed:
            raise RuntimeError("the VERDICT line was already printed")
        full = (f"{VERDICT_PREFIX} {word}" + (f" ({note})" if note else "")).replace("\n", " ")
        line = self._fit(full, self.limit - self.used - 1)
        if report is not None:
            try:
                self._write(report, self.lines + [line])
            except OSError as exc:
                self(f"report file not written: {exc!r}", key=True)
                line = self._fit(full, self.limit - self.used - 1)
        self.lines.append(line)
        self._emit(line)
        self.closed = True

    @staticmethod
    def _write(path, lines: Sequence[str]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def save(self, path) -> None:
        """Write everything given to this output, dropped detail included."""
        self._write(path, self.lines)


def provenance() -> str:
    """Commit, run id and library versions, for the protocol header."""
    def version(name: str) -> str:
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return "?"
    return (f"commit {os.environ.get('GITHUB_SHA', 'local')[:12]}, run {os.environ.get('GITHUB_RUN_ID', '-')}, "
            f"python {sys.version.split()[0]}, numpy {np.__version__}, pandas {pd.__version__}, "
            f"scipy {version('scipy')}, yfinance {version('yfinance')}")


def protocol_header(out: Output, title: str, stage: str, rules: Sequence[str], constants: Mapping[str, object],
                    guard: HoldoutGuard, study: str | None = None, state: dict | None = None) -> None:
    """Print the protocol at the top of a run, before any data is touched.

    ``rules`` are the study's registered rules, one line each; ``constants``
    are the values the pre-registration leaves open and the script fixes
    (name -> value), which may not change after the study's first printed
    return; their ``constants_fingerprint`` is printed under them.  With
    ``study`` the state-file entry is shown (``state`` is read from the file
    when not given), and a ``protocol_fingerprint`` recorded there is
    compared with the one of this run.
    """
    entry = None if study is None else study_state(state if state is not None else load_state(), study)
    out(f"== Pre-registered protocol: {title}, stage {stage}", key=True)
    out(f"  specification {PREREG_DOC}, written before any result", key=True)
    mode = ("development: locked, nothing after " + str(DEV_END.date()) + " is requested, computed or printed"
            if guard.locked else "HOLDOUT: unlocked after a development PASS recomputed in this run")
    out(f"  development period ends {DEV_END.date()}, holdout from {HOLDOUT_START.date()}; mode {mode}", key=True)
    out(f"  T_MIN {T_MIN} (Newey-West t of a primary cell), N_TRIALS {N_TRIALS} (deflated Sharpe), seed {SEED}",
        key=True)
    for line in rules:
        out(f"  {line}", key=True)
    if constants:
        out("  values the pre-registration leaves open, fixed in the script:", key=True)
        for name, value in constants.items():
            out(f"    {name} = {value}", key=True)
        fingerprint = constants_fingerprint(constants)
        recorded = (entry or {}).get("protocol_fingerprint", "")
        if not recorded:
            against = "unchanged values give the same fingerprint in every later run"
        elif recorded == fingerprint:
            against = "matches the protocol_fingerprint on record"
        else:
            against = f"DIFFERS from the protocol_fingerprint on record, {recorded}: a fixed value changed"
        out(f"  fingerprint of these values: {fingerprint} ({against})", key=True)
    if entry is not None:
        shown = ", ".join(f"{k} {v or '-'}" for k, v in entry.items())
        out(f"  {STATE_FILE}: {study}: {shown}", key=True)
    out(f"  {provenance()}", key=True)


# ----------------------------------------------------------------------
# Yahoo daily bars, guarded
# ----------------------------------------------------------------------

def _field(df, name: str, tickers: list[str]) -> pd.DataFrame | None:
    if df is None or len(df) == 0:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        if name not in df.columns.get_level_values(0):
            return None
        part = df[name]
    else:
        if name not in df.columns:
            return None
        part = df[[name]].rename(columns={name: tickers[0]})
    part = part.copy()
    part.index = _naive_days(pd.DatetimeIndex(part.index))
    part = part[~part.index.duplicated(keep="last")].sort_index()
    return part.reindex(columns=list(tickers)).astype(float)


def yahoo_daily(guard: HoldoutGuard, tickers: Sequence[str], start: str, end, fields: Sequence[str] = YAHOO_FIELDS,
                download: Callable | None = None, pause: float = 15.0,
                sleep: Callable[[float], None] | None = None,
                second_ask: bool = True) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """Daily bars from Yahoo for many tickers in one batch (plus one batch for
    the tickers the first left empty), through the guard.

    ``end`` is inclusive and goes through ``guard.check`` before any request
    exists.  Returns ({field: frame, sessions x tickers}, tickers without a
    close).  The bars are unadjusted for dividends: ``Open`` and ``Close`` are
    split-adjusted prices (the paper basis), ``Adj Close`` adds dividends (the
    economic basis).  Rows after ``end`` are dropped whatever Yahoo returns.
    ``download`` replaces ``yfinance.download`` in tests; ``fields`` must
    include ``Close``.  yfinance's per-ticker failures are silenced and
    counted through the second element instead.  ``sleep`` (``time.sleep``
    when None) takes the waits, ``pause`` seconds before the second batch and
    after a failed download; tests pass a fake that does not wait.  With
    ``second_ask`` False the tickers the first batch left empty are not asked
    again here (the caller decides which of them to ask again).
    """
    end_day = guard.check(end)
    sleep = time.sleep if sleep is None else sleep
    if "Close" not in fields:
        raise ValueError("fields must include 'Close'")
    tickers = list(dict.fromkeys(tickers))
    end_excl = None if end_day is None else (end_day + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    if download is None:
        import yfinance as yf

        logging.getLogger("yfinance").setLevel(logging.CRITICAL)
        download = yf.download

    def get(batch: list[str]):
        last = None
        for attempt in range(3):
            try:
                return download(batch, start=start, end=end_excl, auto_adjust=False, actions=False,
                                progress=False, threads=True)
            except Exception as exc:  # a dropped connection or a rate limit: wait and retry
                last = exc
                sleep(pause * (attempt + 1))
        raise SystemExit(f"Yahoo download failed for {len(batch)} tickers: {last}")

    def parse(df, batch: list[str]) -> dict[str, pd.DataFrame]:
        out = {}
        for name in fields:
            part = _field(df, name, batch)
            if part is None:            # nothing came back (a batch of delisted tickers): no rows, dated index
                part = pd.DataFrame(index=pd.DatetimeIndex([]), columns=batch, dtype=float)
            out[name] = part
        return out

    def without_close(frames: dict[str, pd.DataFrame]) -> list[str]:
        close = frames["Close"]
        return [t for t in tickers if t not in close.columns or not close[t].notna().any()]

    frames = {name: part.reindex(columns=tickers) for name, part in parse(get(tickers), tickers).items()}
    missing = without_close(frames)
    if missing and second_ask:
        sleep(pause)
        again = parse(get(missing), missing)
        frames = {name: frames[name].combine_first(again[name]).reindex(columns=tickers) for name in fields}
        missing = without_close(frames)
    index = frames["Close"].index
    for name in fields:
        index = index.union(frames[name].index)
    if end_day is not None:
        index = index[index <= end_day]
    return {name: frames[name].reindex(index) for name in fields}, missing
