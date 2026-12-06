"""EAR event study: one research run that keeps or drops the earnings route.

Candidate five of the 2026-12-06 strategy review (earnings-announcement events,
EAR plus SUE, fresh events only), cut down by the review's critic to a single
event study.  Its only job is to decide whether the earnings route stays,
including the live earnings book (quant/earnings_strategy.py).  The protocol
below was fixed before any of its numbers were seen; it is printed at the top
of every run, repeated before the verdict, and the last line of the output is
the verdict, PASS or FAIL.

Events.  Point-in-time S&P 500 members (the membership history in
quant/data/earnings.py) and Yahoo's announcement history
(quant.data.earnings.fetch_earnings, up to 100 announcements a name), kept
with the hour Yahoo stamps on each announcement (New York time).  The event
session d0 follows that timestamp:

* before the open (01:00 to 09:59) or during the session (10:00 to 15:59):
  that session;
* after the close (16:00 or later): the next session;
* no usable time (Yahoo shows midnight): the next session, the conservative
  reading;
* a date that is not a session: the next session.

Only announcements with a reported EPS count, the stock must be a member at
d0, and an announcement of the same name within 20 sessions of a kept one is
treated as a duplicate and dropped.

Signals.  EAR = the stock's return from the close of d0-1 to the close of d0+1
minus SPY's over the same two closes; it is complete at the close of d0+1.
SUE is the repository's consensus surprise (reported minus estimate over the
standard deviation of the previous eight errors, clipped to +-10, the
``sue_consensus`` of announcement_panels), per announcement.

Selection, long only.  An event is ranked by its signal among the member
events of its week: those whose d0 falls in the five sessions ending at its
own d0.  A calendar week would rank Monday's event against Thursday's
reactions, which do not exist yet when Monday's event is bought; in the
trailing week every reaction is complete by the close of d0+1, one session
before the earliest entry.  A cohort needs at least 10 events.  Two rules:

* top10pct: rank <= floor(10% of the cohort);
* top30: rank <= 30.

The top decile is the primary rule.  The index has about 2,000 announcements a
year; a tenth of them held 42 sessions is about 33 names on average, the
30-name book the candidate specified.  A weekly top 30 keeps most of the ~40
announcements of an average week and every announcement outside the reporting
season, so it is reported but does not decide.

Positions.  Each selected event is bought at the close of d0+2, d0+3 or d0+6
and held 21, 42 or 63 sessions (sold at the close).  The book is the one the
candidate specified: up to 30 names at 1/30 each and the rest in the pool;
when more than 30 events are active they share the book equally (1/n).  This
rather than the textbook 1/n calendar-time portfolio, which outside the
reporting season puts the whole book into two or three names.  15 bp of a
position's weight is charged when it is bought and again when it is sold (30
bp round trip); the reshuffling among positions as their number changes is
not charged.  The control is the equal-weighted pool of point-in-time members
(the members as of the previous close, every name with a return that day).
The net excess of a period is the book's compounded return minus the pool's.

The live book's ranking is measured the same way as a reference: the
EarningsStrategy class itself (scores_on and select, config_earnings.yaml as it
stands: SUE, EPS growth and 12-6 momentum, top 25 with the rank buffer of 40,
every five sessions on the anchored calendar), decided at a close and traded at
the next close, 1/25 a name, 15 bp of its weight on each name that enters or
leaves, against the same pool.

Point in time.  An event's EAR uses closes up to d0+1; its cohort holds only
events with an earlier or the same d0, so every EAR it ranks against is
complete by the close of d0+1 too; the earliest entry is the close of d0+2.  A
date or hour Yahoo has wrong by a session moves the EAR window, never the
entry before the window's end.  SUE uses the announcement's own surprise and
the eight before it.  Membership is the snapshot in force at d0 (events) or at
the previous close (pool).  The live book's ranking reads its panels at the
decision close (announcements dated that day or earlier) and trades a session
later.  No name is filtered on data it has later in the sample.

Window.  Development 2007-2022.  Without --holdout nothing after 2022-12-31 is
downloaded, so nothing after it can be printed.  --holdout downloads to the
latest session and adds the same statistics for 2023 onward; run it once, and
only after a development PASS.  Its confirmation rule is fixed here too.  In a
holdout run the development numbers can differ slightly from a development
run's: the positions open at the end of 2022 are no longer cut at 2022-12-30
and Yahoo's data is downloaded again.

Known limits (the same as every point-in-time run in this repository):
delisted names, and renamed members before the rename (FB before META, ANTM
before ELV), have no Yahoo data and are missing from the events and the pool
alike; Yahoo's dates and hours for old announcements are not audited.  The run
prints the coverage by year and the mix of announcement hours so both can be
judged.  There is no random sampling; the seed is fixed anyway.

    python research/ear_study.py              # development run, about 10 to 15 minutes on Actions
    python research/ear_study.py --holdout    # once, after a development PASS
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import os
import random
import sys
import time
from contextlib import contextmanager

import numpy as np
import pandas as pd

from quant.backtest.calendar import fixed_rebalance_dates
from quant.data import earnings as earnings_data
from quant.data.earnings import DEFAULT_UNIVERSE_FILE, load_sp500_membership, membership_mask
from quant.data.market_data import MarketData
from quant.earnings_strategy import EarningsStrategy
from quant.utils.config import load_config

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
# Per-symbol fetch failures are counted and printed below; hundreds of log
# lines would push the protocol out of the job summary.
logging.getLogger("quant.data.earnings").setLevel(logging.ERROR)
logging.getLogger("yfinance").setLevel(logging.CRITICAL)

SEED = 20261206
CONFIG = "config_earnings.yaml"
PRICE_START = "2005-06-01"     # the control's 12-6 momentum needs a year of closes before 2007
EVENT_START = "2006-06-01"     # events from here, so the 2007 book is already invested
CONTROL_START = "2006-12-01"   # first decision of the control book
DEV_START, DEV_END = "2007-01-01", "2022-12-31"
HOLDOUT_START = "2023-01-01"
UNIVERSE_LEAD_DAYS = 400
SUBPERIODS = (("2007-2012", 2007, 2012), ("2013-2017", 2013, 2017), ("2018-2022", 2018, 2022))

ENTRY_LAGS = (2, 3, 6)
HOLDS = (21, 42, 63)
RULES = ("top10pct", "top30")
PRIMARY = ("EAR", "top10pct", 2, 42)
COHORT_SESSIONS = 5
MIN_COHORT = 10
TOP_FRACTION = 0.10
TOP_N = 30
SLOTS = 30                      # the book: up to 30 names at 1/30, the rest in the pool
DEDUP_SESSIONS = 20
SUE_LOOKBACK, SUE_MIN_PERIODS, SUE_CLIP = 8, 6, 10.0   # announcement_panels' defaults
EARNINGS_LIMIT = 100
ROUND_TRIP_COST = 0.0030

PASS_EXCESS = 0.03
PASS_T = 2.0
NW_LAGS = 3
HOLDOUT_EXCESS = 0.015          # half the development bar
HOLDOUT_T = 1.0
MIN_EVENT_COVERAGE = 0.75       # below this share of tickers with announcements the run aborts

NEXT_SESSION = ("after_close", "unknown")


# ----------------------------------------------------------------------
# Protocol
# ----------------------------------------------------------------------

def protocol_lines(holdout: bool) -> list[str]:
    sig, rule, lag, hold = PRIMARY
    lines = [
        "== Pre-registered protocol (fixed before any result was seen)",
        f"  development window {DEV_START} .. {DEV_END}; nothing after it is downloaded or printed without --holdout",
        f"  primary cell: signal {sig}, rule {rule}, entry at the close of d0+{lag}, hold {hold} sessions;"
        f" book of up to {SLOTS} names at 1/{SLOTS}, the rest in the pool",
        f"  PASS iff the primary cell, net of {ROUND_TRIP_COST * 1e4:.0f} bp round trip, against the equal-weighted"
        " point-in-time S&P pool, over 2007-2022 has:",
        f"    (1) mean calendar-year net excess >= {PASS_EXCESS * 100:.1f} points",
        f"    (2) t of the monthly net excess > {PASS_T:.1f} (Newey-West, {NW_LAGS} lags)",
        "    (3) mean yearly net excess > 0 in each sub-period: "
        + ", ".join(label for label, _, _ in SUBPERIODS),
        "  every other cell (2 rules x 3 entries x 3 holds, the SUE ranking, all events, the live book's ranking)"
        " is reported and changes nothing",
        "  FAIL drops the whole earnings route, the live earnings book included",
        f"  holdout confirmation (only with --holdout, after a development PASS): primary cell 2023-latest annualized"
        f" net excess >= {HOLDOUT_EXCESS * 100:.1f} points and t > {HOLDOUT_T:.1f}",
        f"  seed {SEED} (the study draws no random numbers)",
    ]
    if holdout:
        lines.append("  mode: HOLDOUT (2023 to the latest session is downloaded and printed)")
    else:
        lines.append("  mode: development (no data after 2022-12-31)")
    return lines


# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------

def sha256_of(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def window_members(snapshots: pd.DataFrame, start, end, lead_days: int = UNIVERSE_LEAD_DAYS) -> list[str]:
    """Every ticker that was a member between ``lead_days`` before ``start`` and
    ``end`` (None: the latest snapshot): members_since with an end."""
    cutoff = pd.Timestamp(start) - pd.Timedelta(days=lead_days)
    first = max(0, int(snapshots.index.searchsorted(cutoff, side="right")) - 1)
    last = len(snapshots) if end is None else int(snapshots.index.searchsorted(pd.Timestamp(end), side="right"))
    part = snapshots.iloc[first:last]
    return sorted(c for c in part.columns if part[c].any())


@contextmanager
def keep_announcement_hour():
    """fetch_earnings with an extra ``hour`` column (New York time).

    fetch_earnings reduces Yahoo's timestamp to ``after_close`` (hour >= 16),
    which cannot tell a pre-market release from one without a time.  This
    wraps the module's normalize_earnings_frame for the duration of the fetch:
    the frame is the module's own (same columns, same de-duplication), plus
    the hour of the row it kept.
    """
    original = earnings_data.normalize_earnings_frame

    def normalize(ed: pd.DataFrame) -> pd.DataFrame:
        frame = original(ed)
        idx = pd.DatetimeIndex(ed.index)
        if idx.tz is not None:
            idx = idx.tz_convert("America/New_York").tz_localize(None)
        hour = pd.Series(np.asarray(idx.hour, dtype=float), index=idx.normalize())
        hour = hour[~hour.index.duplicated(keep="last")]
        frame["hour"] = hour.reindex(frame.index).to_numpy()
        return frame

    earnings_data.normalize_earnings_frame = normalize
    try:
        yield
    finally:
        earnings_data.normalize_earnings_frame = original


def fetch_events(symbols: list[str]) -> dict[str, pd.DataFrame]:
    with keep_announcement_hour():
        return earnings_data.fetch_earnings(list(symbols), limit=EARNINGS_LIMIT)


class Market:
    """Closes of the stocks and SPY on SPY's sessions, as arrays.

    ``pool`` is the equal-weighted return of the members as of the previous
    close that have a return that day (0 on the first session).
    """

    def __init__(self, closes: pd.DataFrame, spy: pd.Series, member: pd.DataFrame):
        self.sessions = pd.DatetimeIndex(closes.index)
        self.T = len(self.sessions)
        self.symbols = list(closes.columns)
        self.col_of = {s: i for i, s in enumerate(self.symbols)}
        self.px = closes.to_numpy(dtype=float)
        self.pxf = closes.ffill().to_numpy(dtype=float)
        self.spy = spy.to_numpy(dtype=float)
        ret = closes.pct_change(fill_method=None).to_numpy(dtype=float, copy=True)   # writable under pandas 3
        ret[0] = np.nan
        self.valid = np.isfinite(ret)
        self.validf = self.valid.astype(float)
        self.ret0 = np.where(self.valid, ret, 0.0)
        self.member = member.reindex(index=self.sessions, columns=self.symbols, fill_value=False).to_numpy(dtype=bool)
        previous = np.zeros_like(self.member)
        previous[1:] = self.member[:-1]
        in_pool = previous & self.valid
        count = in_pool.sum(axis=1)
        self.pool = np.where(count > 0, (self.ret0 * in_pool).sum(axis=1) / np.maximum(count, 1), 0.0)
        self.pool_count = count
        self.pool_index = np.cumprod(1.0 + self.pool)
        self.big_moves = int((previous & self.valid & (np.abs(self.ret0) > 0.5)).sum())


# ----------------------------------------------------------------------
# Events
# ----------------------------------------------------------------------

def timing_classes(hours) -> np.ndarray:
    """pre_open (01-09h), in_session (10-15h), after_close (16h on), unknown (midnight or missing)."""
    h = np.asarray(hours, dtype=float)
    out = np.full(h.shape, "unknown", dtype=object)
    known = np.isfinite(h) & (h > 0)
    out[known & (h <= 9)] = "pre_open"
    out[known & (h >= 10) & (h <= 15)] = "in_session"
    out[known & (h >= 16)] = "after_close"
    return out


def event_sessions(dates, next_session, sessions: pd.DatetimeIndex) -> np.ndarray:
    """Position of d0 in ``sessions``: the first session on or after the
    announcement date, one later when the announcement is read as after the
    close and its date is itself a session.  May equal len(sessions)."""
    dates = pd.DatetimeIndex(dates)
    T = len(sessions)
    pos = np.asarray(sessions.searchsorted(dates, side="left"), dtype=int)
    at = np.minimum(pos, T - 1)
    on_session = (pos < T) & np.asarray(sessions[at] == dates, dtype=bool)
    return pos + (on_session & np.asarray(next_session, dtype=bool)).astype(int)


def drop_duplicates(p: np.ndarray, gap: int = DEDUP_SESSIONS) -> np.ndarray:
    """Keep an announcement only when it is at least ``gap`` sessions after the
    last kept one of the same name (the earlier of two is kept)."""
    keep = np.zeros(len(p), dtype=bool)
    last = None
    for i in np.argsort(p, kind="stable"):
        if last is None or p[i] - last >= gap:
            keep[i] = True
            last = p[i]
    return keep


def consensus_sue(reported: pd.DataFrame) -> pd.Series:
    """announcement_panels' sue_consensus, one value per announcement."""
    err = reported["actual"] - reported["estimate"]
    std = err.rolling(SUE_LOOKBACK, min_periods=SUE_MIN_PERIODS).std().shift(1)
    return (err / std.replace(0, np.nan)).clip(-SUE_CLIP, SUE_CLIP)


def build_events(events: dict, market: Market, first, last) -> tuple[pd.DataFrame, dict]:
    """One row per member announcement dated ``first`` .. ``last`` with a complete EAR window."""
    first, last = pd.Timestamp(first), pd.Timestamp(last)
    T = market.T
    counts = {"announcements": 0, "duplicates": 0, "outside_prices": 0, "not_member": 0, "no_ear": 0}
    frames = []
    for sym in sorted(events):
        c = market.col_of.get(sym)
        frame = events[sym]
        if c is None or frame is None or frame.empty:
            continue
        reported = frame.dropna(subset=["actual"]).sort_index()
        if reported.empty:
            continue
        sue = consensus_sue(reported)       # uses earlier announcements only (shift 1)
        hours = reported["hour"] if "hour" in reported.columns else pd.Series(np.nan, index=reported.index)
        inside = (reported.index >= first) & (reported.index <= last)
        reported, sue, hours = reported[inside], sue[inside], hours[inside]
        if reported.empty:
            continue
        hour_values = hours.to_numpy(dtype=float)
        timing = timing_classes(hour_values)
        p = event_sessions(reported.index, np.isin(timing, NEXT_SESSION), market.sessions)
        counts["announcements"] += len(p)
        keep = drop_duplicates(p)
        counts["duplicates"] += int((~keep).sum())
        in_prices = keep & (p >= 1) & (p <= T - 2)
        counts["outside_prices"] += int((keep & ~in_prices).sum())
        pc = np.clip(p, 1, T - 2)
        member = market.member[pc, c]
        counts["not_member"] += int((in_prices & ~member).sum())
        # The close of d0-1 to the close of d0+1, stock minus SPY.
        stock = market.px[pc + 1, c] / market.px[pc - 1, c] - 1.0
        bench = market.spy[pc + 1] / market.spy[pc - 1] - 1.0
        ear = stock - bench
        ok = in_prices & member & np.isfinite(ear)
        counts["no_ear"] += int((in_prices & member & ~np.isfinite(ear)).sum())
        if not ok.any():
            continue
        frames.append(pd.DataFrame({
            "symbol": sym,
            "col": c,
            "announced": reported.index[ok],
            "hour": hour_values[ok],
            "timing": timing[ok],
            "p": p[ok],
            "d0": market.sessions[p[ok]],
            "ear": ear[ok],
            "sue": sue.to_numpy(dtype=float)[ok],
        }))
    if not frames:
        raise SystemExit("No usable announcement: nothing to study")
    ev = pd.concat(frames, ignore_index=True)
    ev = ev.sort_values(["p", "symbol"], kind="stable").reset_index(drop=True)
    return ev, counts


def cohort_ranks(p, values, sessions_back: int = COHORT_SESSIONS) -> tuple[np.ndarray, np.ndarray]:
    """Rank (1 = highest) of each event's value among the events whose d0 is
    in the ``sessions_back`` sessions ending at its own d0, and that cohort's
    size.  Later events never enter a cohort.  NaN values are left out."""
    p = np.asarray(p, dtype=int)
    values = np.asarray(values, dtype=float)
    rank = np.full(len(p), np.nan)
    size = np.zeros(len(p), dtype=int)
    idx = np.flatnonzero(np.isfinite(values))
    if idx.size == 0:
        return rank, size
    order = idx[np.argsort(p[idx], kind="stable")]
    pp, vv = p[order], values[order]
    days = np.unique(pp)
    lo = np.searchsorted(pp, days - (sessions_back - 1), side="left")
    first = np.searchsorted(pp, days, side="left")
    hi = np.searchsorted(pp, days, side="right")
    for a, b0, b in zip(lo, first, hi):
        ref = np.sort(vv[a:b])
        own = vv[b0:b]
        better = ref.size - np.searchsorted(ref, own, side="right")
        rank[order[b0:b]] = 1 + better
        size[order[b0:b]] = ref.size
    return rank, size


def select_mask(rank, size, rule: str) -> np.ndarray:
    rank = np.asarray(rank, dtype=float)
    size = np.asarray(size, dtype=float)
    ok = np.isfinite(rank) & (size >= MIN_COHORT)
    if rule == "top10pct":
        return ok & (rank <= np.floor(TOP_FRACTION * size + 1e-9))
    if rule == "top30":
        return ok & (rank <= TOP_N)
    raise ValueError(f"unknown rule {rule}")


# ----------------------------------------------------------------------
# Books
# ----------------------------------------------------------------------

def calendar_book(market: Market, cols, entry, exit_, slots: int = SLOTS) -> tuple:
    """Daily return of the book that holds every position from the close of
    its ``entry`` to the close of its ``exit_``.

    Each active position weighs 1/max(slots, n), n the positions active that
    day, and the rest of the book is in the pool: up to ``slots`` names at
    1/slots each, more than that sharing the book equally (slots=0 is the
    textbook calendar-time portfolio, 1/n with no pool).  15 bp of the
    position's weight is charged on its first and on its last day.  Returns
    (book return, fee as a return, positions held, weight in positions).
    """
    T, N = market.ret0.shape
    held = np.zeros((T + 1, N))
    np.add.at(held, (entry + 1, cols), 1.0)
    np.add.at(held, (exit_ + 1, cols), -1.0)
    held = np.cumsum(held[:T], axis=0)
    n = (held * market.validf).sum(axis=1)
    gross = (held * market.ret0).sum(axis=1)
    trades = np.zeros(T)
    np.add.at(trades, entry + 1, 1.0)
    np.add.at(trades, exit_, 1.0)
    weight = np.where(n > 0, 1.0 / np.maximum(np.maximum(n, slots), 1.0), 0.0)
    fee = trades * (ROUND_TRIP_COST / 2) * weight
    book = market.pool + weight * (gross - n * market.pool) - fee
    return book, fee, held.sum(axis=1), n * weight


def book_from_positions(market: Market, cols, entry, exit_, slots: int = SLOTS,
                        source=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    cols = np.asarray(cols, dtype=int)
    entry = np.asarray(entry, dtype=int)
    exit_ = np.asarray(exit_, dtype=int)
    book, fee, held, invested = calendar_book(market, cols, entry, exit_, slots)
    daily = pd.DataFrame({"book": book, "pool": market.pool, "fee": fee, "positions": held,
                          "invested": invested}, index=market.sessions)
    # Per position: net return over the pool's for the same closes (a name
    # whose data ends early keeps its last close).
    car = (market.pxf[exit_, cols] / market.px[entry, cols]
           - market.pool_index[exit_] / market.pool_index[entry] - ROUND_TRIP_COST)
    trades = pd.DataFrame({
        "entry": market.sessions[entry],
        "car": car,
        "event": np.full(len(entry), -1) if source is None else np.asarray(source),
    })
    return daily, trades


def run_cell(market: Market, ev: pd.DataFrame, lag: int, hold: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Buy every event of ``ev`` at the close of d0+lag, sell ``hold`` sessions later."""
    entry = ev["p"].to_numpy(dtype=int) + lag
    cols = ev["col"].to_numpy(dtype=int)
    source = ev.index.to_numpy()
    ok = entry <= market.T - 2
    entry, cols, source = entry[ok], cols[ok], source[ok]
    ok = np.isfinite(market.px[entry, cols])
    entry, cols, source = entry[ok], cols[ok], source[ok]
    exit_ = np.minimum(entry + hold, market.T - 1)
    return book_from_positions(market, cols, entry, exit_, SLOTS, source)


def control_positions(market: Market, strategy: EarningsStrategy, pre: dict, not_before) -> tuple:
    """The live earnings book's holdings as positions: decided at the close of
    each scheduled date, traded at the next close; a name is one position for
    as long as consecutive decisions keep it."""
    dates = fixed_rebalance_dates(market.sessions, strategy.rebalance_freq,
                                  anchor=strategy.anchor, not_before=not_before)
    spells, open_ = [], {}
    held: list[str] = []
    decisions = 0
    for date in dates:
        trade = int(market.sessions.get_loc(date)) + 1
        if trade > market.T - 2:
            break
        scores = strategy.scores_on(pre, date)
        current = pd.Series(1.0, index=held) if held else None
        chosen = [s for s in strategy.select(scores, current) if s in market.col_of]
        for sym in [s for s in open_ if s not in chosen]:
            spells.append((market.col_of[sym], open_.pop(sym), trade))
        for sym in chosen:
            open_.setdefault(sym, trade)
        held = chosen
        decisions += 1
    for sym, start in open_.items():
        spells.append((market.col_of[sym], start, market.T - 1))
    arr = np.array(spells, dtype=int).reshape(-1, 3)
    return arr[:, 0], arr[:, 1], arr[:, 2], decisions


# ----------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------

def nw_t(x, lags: int = NW_LAGS) -> float:
    """Mean over its Newey-West (Bartlett) standard error."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 12:
        return float("nan")
    e = x - x.mean()
    var = float(e @ e) / n
    for lag in range(1, lags + 1):
        var += 2.0 * (1.0 - lag / (lags + 1.0)) * float(e[lag:] @ e[:-lag]) / n
    if var <= 0:
        return float("nan")
    return float(x.mean() / np.sqrt(var / n))


def excess_by(daily: pd.DataFrame, key) -> pd.Series:
    growth = (1.0 + daily[["book", "pool"]]).groupby(key).prod()
    return growth["book"] - growth["pool"]


def summarize(daily: pd.DataFrame, trades: pd.DataFrame, start, end) -> dict:
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    d = daily.loc[start:end]
    yearly = excess_by(d, d.index.year)
    monthly = excess_by(d, d.index.to_period("M"))
    fees = d["fee"].groupby(d.index.year).sum()
    t = trades[(trades["entry"] >= start) & (trades["entry"] <= end)]
    car = t["car"].dropna()
    out = {
        "net_yr": float(yearly.mean()),
        "net_ann": float(monthly.mean() * 12.0),
        "t": nw_t(monthly.to_numpy()),
        "fee_yr": float(fees.mean()),
        "positions": float(d["positions"].mean()),
        "invested": float(d["invested"].mean()),
        "entries_yr": len(t) / max(len(d) / 252.0, 1e-9),
        "car": float(car.mean()) if len(car) else float("nan"),
        "hit": float((car > 0).mean()) if len(car) else float("nan"),
        "yearly": yearly,
        "months": len(monthly),
    }
    for label, a, b in SUBPERIODS:
        part = yearly.loc[a:b]
        out[label] = float(part.mean()) if len(part) else float("nan")
    return out


def passes(s: dict) -> bool:
    return bool(s["net_yr"] >= PASS_EXCESS and s["t"] > PASS_T
                and all(s[label] > 0 for label, _, _ in SUBPERIODS))


def confirms(s: dict) -> bool:
    return bool(s["net_ann"] >= HOLDOUT_EXCESS and s["t"] > HOLDOUT_T)


def yearly_table(daily: pd.DataFrame, trades: pd.DataFrame, start, end) -> pd.DataFrame:
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    d = daily.loc[start:end]
    growth = (1.0 + d[["book", "pool"]]).groupby(d.index.year).prod() - 1.0
    t = trades[(trades["entry"] >= start) & (trades["entry"] <= end)]
    table = pd.DataFrame({
        "book %": growth["book"] * 100,
        "pool %": growth["pool"] * 100,
        "net excess pts": (growth["book"] - growth["pool"]) * 100,
        "fees pts": d["fee"].groupby(d.index.year).sum() * 100,
        "avg positions": d["positions"].groupby(d.index.year).mean(),
        "in events": d["invested"].groupby(d.index.year).mean(),
        "entries": t.groupby(t["entry"].dt.year).size(),
    })
    table["entries"] = table["entries"].fillna(0).astype(int)
    return table.round(1)


def grid_row(key, s: dict, dev: bool) -> dict:
    sig, rule, lag, hold = key
    row = {
        "cell": ("* " if key == PRIMARY else "  ") + f"{sig} {rule}",
        "entry": f"d0+{lag}" if lag is not None else "next close",
        "hold": hold if hold is not None else "rebal 5",
        "net/yr": round(100 * (s["net_yr"] if dev else s["net_ann"]), 2),
        "t": round(s["t"], 2),
    }
    if dev:
        for label, _, _ in SUBPERIODS:
            row[label] = round(100 * s[label], 2)
    row.update({
        "fees/yr": round(100 * s["fee_yr"], 2),
        "avg pos": round(s["positions"], 1),
        "in events": round(s["invested"], 2),
        "entries/yr": round(s["entries_yr"], 0),
        "car/pos %": round(100 * s["car"], 2),
        "hit": round(s["hit"], 2),
    })
    if dev and sig == "EAR":
        row["meets rule"] = "yes" if passes(s) else "no"
    return row


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def pct(x: float) -> str:
    return f"{100 * x:+.2f}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--holdout", action="store_true",
                    help="also download and print 2023 to the latest session (run once, after a development PASS)")
    ap.add_argument("--out", default="research/out", help="directory for the CSV outputs")
    args = ap.parse_args(argv)
    np.random.seed(SEED)
    random.seed(SEED)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_rows", 200)
    t_start = time.time()

    for line in protocol_lines(args.holdout):
        print(line)
    import yfinance
    print(f"\ncommit {os.environ.get('GITHUB_SHA', 'local')[:12]}, run {os.environ.get('GITHUB_RUN_ID', '-')}, "
          f"python {sys.version.split()[0]}, pandas {pd.__version__}, numpy {np.__version__}, "
          f"yfinance {yfinance.__version__}", flush=True)

    end = None if args.holdout else DEV_END

    # -- universe -------------------------------------------------------
    snapshots = load_sp500_membership(DEFAULT_UNIVERSE_FILE)
    used = snapshots if end is None else snapshots.loc[:pd.Timestamp(end)]
    names = window_members(snapshots, DEV_START, end)
    print(f"\nmembership table {DEFAULT_UNIVERSE_FILE} (fja05680/sp500): sha256 {sha256_of(DEFAULT_UNIVERSE_FILE)[:16]}, "
          f"{len(used)} snapshots used ({used.index[0].date()} .. {used.index[-1].date()}); "
          f"{len(names)} tickers were members from {UNIVERSE_LEAD_DAYS} days before {DEV_START} "
          f"to {end or 'the latest snapshot'}", flush=True)

    # -- prices ---------------------------------------------------------
    t0 = time.time()
    config = load_config(CONFIG)
    data = MarketData(config)
    data.symbols = names
    raw = data.fetch_prices(start=PRICE_START, end=end)
    bench = data.benchmark
    raw = raw.loc[raw[bench].notna()]
    spy = raw[bench].astype(float)
    stocks = [c for c in raw.columns if c != bench and raw[c].notna().any()]
    closes = raw[stocks].astype(float)
    returns_fingerprint = float(np.nansum(closes.pct_change(fill_method=None).to_numpy()))
    print(f"prices (Yahoo adjusted closes): {closes.index[0].date()} .. {closes.index[-1].date()}, "
          f"{len(closes)} sessions, {len(stocks)}/{len(names)} tickers with data, "
          f"{int(closes.notna().to_numpy().sum())} closes; {bench} {spy.index[0].date()} .. {spy.index[-1].date()}, "
          f"{int(spy.notna().sum())} closes; sum of daily stock returns {returns_fingerprint:.4f} "
          f"(a fingerprint); {time.time() - t0:.0f}s", flush=True)

    # -- announcements --------------------------------------------------
    t0 = time.time()
    events = fetch_events(stocks)
    covered = [s for s in stocks if s in events and events[s] is not None and not events[s].empty]
    share = len(covered) / max(len(stocks), 1)
    print(f"Yahoo announcement history: {len(covered)}/{len(stocks)} tickers with prices came back with announcements "
          f"({share:.1%}); {time.time() - t0:.0f}s", flush=True)
    if share < MIN_EVENT_COVERAGE:
        raise SystemExit(f"Announcement coverage {share:.1%} is below {MIN_EVENT_COVERAGE:.0%}: Yahoo dropped too many "
                         "requests for a verdict; rerun the workflow")

    member = membership_mask(snapshots, closes.index, stocks)
    market = Market(closes, spy, member)
    last = closes.index[-1]
    ev, counts = build_events(events, market, EVENT_START, last)
    print(f"announcements dated {EVENT_START} .. {last.date()} with a reported EPS: {counts['announcements']}; "
          f"dropped as duplicates (within {DEDUP_SESSIONS} sessions) {counts['duplicates']}, "
          f"outside the price window {counts['outside_prices']}, not a member at d0 {counts['not_member']}, "
          f"no EAR (missing close) {counts['no_ear']}; events kept {len(ev)} "
          f"(d0 {ev['d0'].min().date()} .. {ev['d0'].max().date()}), with a SUE {int(np.isfinite(ev['sue']).sum())}",
          flush=True)
    print(f"member-days with a daily move beyond 50% (left in, a data check): {market.big_moves}")

    ev["ear_rank"], ev["ear_n"] = cohort_ranks(ev["p"].to_numpy(), ev["ear"].to_numpy())
    ev["sue_rank"], ev["sue_n"] = cohort_ranks(ev["p"].to_numpy(), ev["sue"].to_numpy())

    windows = [("dev", pd.Timestamp(DEV_START), pd.Timestamp(DEV_END))]
    if args.holdout:
        windows.append(("holdout", pd.Timestamp(HOLDOUT_START), last))

    # -- coverage and timing diagnostics (development window) -----------
    ws, we = windows[0][1], windows[0][2]
    in_dev = ev[(ev["d0"] >= ws) & (ev["d0"] <= we)]
    full = membership_mask(snapshots, closes.index, list(snapshots.columns)).sum(axis=1)
    with_price = pd.Series((market.member & np.isfinite(market.px)).sum(axis=1), index=market.sessions)
    cov = pd.DataFrame({
        "members": full.loc[ws:we].groupby(full.loc[ws:we].index.year).mean(),
        "with prices": with_price.loc[ws:we].groupby(with_price.loc[ws:we].index.year).mean(),
        "events": in_dev.groupby(in_dev["d0"].dt.year).size(),
        "with SUE": in_dev[np.isfinite(in_dev["sue"])].groupby(in_dev["d0"].dt.year).size(),
    })
    cov["events per name"] = cov["events"] / cov["with prices"]
    timing_share = pd.crosstab(in_dev["d0"].dt.year, in_dev["timing"], normalize="index")
    print("\n== Coverage and announcement hours by year (2007-2022; events per name should be near 4)\n")
    print(cov.join(timing_share.round(2)).round(2).to_string())
    hours = in_dev["hour"].fillna(-1).astype(int).value_counts().sort_index()
    print("\nannouncement hour (New York) -> events, -1 = missing:", {int(k): int(v) for k, v in hours.items()})
    print(f"EAR across events: mean {pct(in_dev['ear'].mean())}%, median {pct(in_dev['ear'].median())}%, "
          f"std {100 * in_dev['ear'].std():.2f}%; Spearman EAR vs SUE "
          f"{in_dev[['ear', 'sue']].corr(method='spearman').iloc[0, 1]:.3f}; "
          f"median cohort size {int(np.median(in_dev['ear_n']))}", flush=True)

    # -- the grid -------------------------------------------------------
    t0 = time.time()
    selections = {("ALL", "all"): np.ones(len(ev), dtype=bool)}
    for sig in ("EAR", "SUE"):
        for rule in RULES:
            selections[(sig, rule)] = select_mask(ev[f"{sig.lower()}_rank"], ev[f"{sig.lower()}_n"], rule)
    cells = {}
    for (sig, rule), mask in selections.items():
        chosen = ev[mask]
        for lag in ENTRY_LAGS:
            for hold in HOLDS:
                cells[(sig, rule, lag, hold)] = run_cell(market, chosen, lag, hold)
    print(f"\n{len(cells)} cells in {time.time() - t0:.0f}s; events selected: "
          + ", ".join(f"{sig} {rule} {int(m.sum())}" for (sig, rule), m in selections.items()), flush=True)

    # -- the live book's ranking, same measure ---------------------------
    t0 = time.time()
    strategy = EarningsStrategy(config)
    strategy._snapshots = snapshots
    strategy._events = events
    strategy._requested = set(events)
    pre = strategy.precompute(pd.concat([closes, spy.rename(bench)], axis=1))
    c_cols, c_entry, c_exit, decisions = control_positions(market, strategy, pre, CONTROL_START)
    control = book_from_positions(market, c_cols, c_entry, c_exit, strategy.positions)
    control_key = ("BOOK", f"top{strategy.positions}", None, None)
    print(f"live book ranking (EarningsStrategy, {CONFIG}: weights {strategy.weights}, top {strategy.positions}, "
          f"buffer {strategy.rank_buffer}, every {strategy.rebalance_freq} sessions): {decisions} decisions, "
          f"{len(c_cols)} holding spells; {time.time() - t0:.0f}s", flush=True)

    order = [k for k in cells if k[0] == "EAR"] + [k for k in cells if k[0] == "SUE"] + [k for k in cells if k[0] == "ALL"]
    results = {}
    for label, start, stop in windows:
        dev = label == "dev"
        summaries = {k: summarize(*cells[k], start, stop) for k in order}
        summaries[control_key] = summarize(*control, start, stop)
        results[label] = summaries
        span = f"{start.date()} .. {stop.date()}"
        heading = "mean calendar-year net excess, points" if dev else "annualized net excess (monthly mean x 12), points"
        print(f"\n== {label}: {span}, net of {ROUND_TRIP_COST * 1e4:.0f} bp round trip, against the equal-weighted "
              f"point-in-time pool; net/yr = {heading}; t = Newey-West ({NW_LAGS} lags) on monthly net excess; "
              f"in events = mean weight of the book in positions (up to {SLOTS} at 1/{SLOTS}); "
              "car/pos = mean net excess per position over its holding; * = primary cell\n")
        rows = [grid_row(k, summaries[k], dev) for k in order + [control_key]]
        print(pd.DataFrame(rows).to_string(index=False))

        p_daily, p_trades = cells[PRIMARY]
        print(f"\n== {label}: primary cell by year (EAR, top10pct, entry d0+{PRIMARY[2]}, hold {PRIMARY[3]})\n")
        print(yearly_table(p_daily, p_trades, start, stop).to_string())
        print(f"\n== {label}: the live book's ranking by year (top {strategy.positions}, same measure)\n")
        print(yearly_table(*control, start, stop).to_string())
        c = summaries[control_key]
        line = f"live book ranking: net/yr {pct(c['net_yr'] if dev else c['net_ann'])} points, t {c['t']:.2f}"
        if dev:
            line += ", sub-periods " + ", ".join(f"{lab} {pct(c[lab])}" for lab, _, _ in SUBPERIODS)
        print(line, flush=True)

        # Event-level diagnostics: EAR deciles and announcement hours.
        all_daily, all_trades = cells[("ALL", "all", PRIMARY[2], PRIMARY[3])]
        t_all = all_trades[(all_trades["entry"] >= start) & (all_trades["entry"] <= stop)]
        t_all = t_all.join(ev[["ear_rank", "ear_n", "timing"]], on="event")
        ranked = t_all[t_all["ear_n"] >= MIN_COHORT].copy()
        ranked["decile"] = np.ceil(10 * ranked["ear_rank"] / ranked["ear_n"]).clip(1, 10).astype(int)
        dec = ranked.groupby("decile")["car"].agg(["count", "mean"])
        print(f"\n== {label}: every event bought at d0+{PRIMARY[2]} and held {PRIMARY[3]}, mean net excess per position"
              " (%) by EAR decile in its cohort (1 = highest EAR)\n")
        print(pd.DataFrame({"events": dec["count"], "car %": (100 * dec["mean"]).round(2)}).T.to_string())
        _, p_tr = cells[PRIMARY]
        p_tr = p_tr[(p_tr["entry"] >= start) & (p_tr["entry"] <= stop)].join(ev[["timing"]], on="event")
        by_timing = pd.DataFrame({
            "primary events": p_tr.groupby("timing").size(),
            "primary car %": 100 * p_tr.groupby("timing")["car"].mean(),
            "all events": t_all.groupby("timing").size(),
            "all car %": 100 * t_all.groupby("timing")["car"].mean(),
        }).round(2)
        print(f"\n== {label}: by announcement hour class (unknown = d0 set to the next session)\n")
        print(by_timing.to_string())

    # -- outputs --------------------------------------------------------
    os.makedirs(args.out, exist_ok=True)
    suffix = "holdout" if args.holdout else "dev"
    ev.drop(columns=["col"]).to_csv(os.path.join(args.out, f"ear_events_{suffix}.csv"), index=False)
    grid = []
    for label, summaries in results.items():
        for key, s in summaries.items():
            row = {"window": label, "signal": key[0], "rule": key[1], "lag": key[2], "hold": key[3]}
            row.update({k: v for k, v in s.items() if k != "yearly"})
            grid.append(row)
    pd.DataFrame(grid).to_csv(os.path.join(args.out, f"ear_grid_{suffix}.csv"), index=False)

    # -- verdict --------------------------------------------------------
    s = results["dev"][PRIMARY]
    meets = [s["net_yr"] >= PASS_EXCESS, s["t"] > PASS_T, all(s[lab] > 0 for lab, _, _ in SUBPERIODS)]
    n_ear = [k for k in order if k[0] == "EAR"]
    n_meeting = sum(passes(results["dev"][k]) for k in n_ear)
    print(f"\n== Verdict (pre-registered; primary cell {PRIMARY[0]} {PRIMARY[1]}, entry d0+{PRIMARY[2]}, "
          f"hold {PRIMARY[3]}, {DEV_START[:4]}-{DEV_END[:4]}, {s['months']} months)")
    print(f"  (1) mean yearly net excess {pct(s['net_yr'])} points, needs >= {PASS_EXCESS * 100:.2f}: "
          f"{'met' if meets[0] else 'not met'}")
    print(f"  (2) t {s['t']:.2f}, needs > {PASS_T:.2f}: {'met' if meets[1] else 'not met'}")
    print("  (3) sub-periods " + ", ".join(f"{lab} {pct(s[lab])}" for lab, _, _ in SUBPERIODS)
          + f", each needs > 0: {'met' if meets[2] else 'not met'}")
    print(f"  EAR cells meeting all three: {n_meeting} of {len(n_ear)} (reported, not the verdict)")
    verdict = all(meets)
    if args.holdout:
        h = results["holdout"][PRIMARY]
        confirmed = confirms(h)
        print(f"  holdout {HOLDOUT_START[:4]}-{last.date()}: annualized net excess {pct(h['net_ann'])} points "
              f"(needs >= {HOLDOUT_EXCESS * 100:.2f}), t {h['t']:.2f} (needs > {HOLDOUT_T:.2f}): "
              f"{'confirmed' if confirmed else 'not confirmed'}")
        verdict = verdict and confirmed
    print(f"  run time {time.time() - t_start:.0f}s")
    print("PASS" if verdict else "FAIL")
    return 0


if __name__ == "__main__":
    sys.exit(main())
