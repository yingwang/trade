"""Shared implementation for the Alpaca paper-trading entry points.

paper_trade.py (multi-factor) and paper_trade_lgbm.py (LightGBM) used to be
95% line-identical copies; every operational fix had to be applied twice and
a missed copy meant silent behavior divergence between the two live accounts.
All logic now lives here, parameterized by a TradeProfile.  The entry scripts
keep thin module-level wrappers (STATE_FILE, load_state, run_rebalance, ...)
because tests and operators patch those names.

Operational behavior implemented here (differences vs the historical copies
are deliberate fixes):

  - Market-closed days abort BEFORE submitting anything.  Submitting market
    orders on a holiday left them queued for the next open; a failed cancel
    plus the next day's fresh rebalance meant double buying.
  - Stop-losses are checked on EVERY daily run.  They used to sit behind the
    "not time to rebalance yet" early return, so they only actually ran on
    rebalance days despite the docs promising daily enforcement.
  - Entry prices are recorded only when a NEW position is established,
    matching the backtest engine's stop-loss semantics.  Adding to a position
    no longer resets its stop-loss base.
  - The account's actual current weights are passed to the strategy so the
    turnover penalty, turnover constraint, and total turnover cap all bind
    against reality (they used to be dead code in the live path).
  - The LightGBM profile persists the score cross-section in the state file,
    activating the score-level turnover penalty across runs.
  - The daily safety counters (total traded value, realised PnL) are
    persisted in the state file, so a manual re-run on the same day resumes
    the cumulative limits instead of resetting them.
"""

import argparse
import json
import logging
import math
import os
import sys
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from quant.data.earnings import EarningsCoverageError
from quant.data.quality import HeldDataMissingError, PartialBarError
from quant.execution.alpaca_broker import client_id_intent
from quant.execution.broker import (
    DEFAULT_MIN_TRADE_FRACTION,
    DEFAULT_MIN_TRADE_NOTIONAL_USD,
    Order,
    generate_rebalance_orders,
)
from quant.execution.safety import ExecutionLogger, PreTradeCheck, SafetyConfig

logger = logging.getLogger(__name__)


@dataclass
class TradeProfile:
    """Everything that differs between the paper-trading entry points."""
    name: str
    description: str
    status_banner: str
    portfolio_banner: str
    state_file: Path
    lock_file: Path
    log_prefix: str
    strategy_factory: Callable[[dict], object]
    api_key_env: str = "ALPACA_API_KEY"
    secret_key_env: str = "ALPACA_SECRET_KEY"
    # Legacy names still accepted while repository secrets are renamed.
    api_key_env_alts: tuple = field(default_factory=tuple)
    secret_key_env_alts: tuple = field(default_factory=tuple)
    persist_scores: bool = False
    # Which config the profile trades from; the factor books share config.yaml.
    config_file: str = "config.yaml"
    # Per-book structured event log (multi / lgbm / trend must not share one file).
    events_log: str = "logs/trade_events_multi.jsonl"
    # Optional (strategy, broker, state) -> reason. Asked on days when no
    # scheduled rebalance is due; a reason forces one (exits, de-risking).
    rebalance_trigger: Optional[Callable[[object, object, dict], Optional[str]]] = None
    # Optional state -> keyword arguments for get_current_portfolio: what a
    # book keeps in its state file for the strategy's benefit (the trend
    # book's entry dates and recent stop exits).
    portfolio_context: Optional[Callable[[dict], dict]] = None
    # Optional (strategy, state, stopped), called after the fixed stop sold
    # ``stopped`` and, with an empty list, after a rebalance ran, so a book
    # with a re-entry cooldown can note what left on a stop before the state
    # is saved.
    record_stop_exits: Optional[Callable[[object, dict, list], None]] = None
    # Optional (state, now in UTC) -> reason.  When set it replaces the
    # anchored N-session calendar (portfolio.rebalance_frequency_days) as the
    # book's schedule; a reason means a rebalance is due today, None that it
    # is not (rebalance_trigger is still asked).  The momentum book's first
    # run and its quarterly alignment come from here.
    scheduled_due: Optional[Callable[[dict, datetime], Optional[str]]] = None
    # Optional replacement for run_rebalance: same keyword arguments, same
    # (filled, target_weights) contract.  The momentum book sizes its buy
    # after its sells have filled, from the account's buying power.
    execute_rebalance: Optional[Callable[..., tuple]] = None
    # False: no max-drawdown gate for this book (the momentum book holds
    # through drawdowns by design).  The other books keep theirs unchanged.
    drawdown_gate: bool = True
    # Set (to a short note: when, and who has the account now) for a book
    # whose account another book trades.  A run that could place orders then
    # stands down (STAND_DOWN:book_retired) before it reads the config or
    # builds a broker; --dry-run and --status still work.  The workflows'
    # refusal of live runs is a line of YAML that a run created from an older
    # definition of the workflow does not have, and that run checks out the
    # newest code: this check is the one it cannot miss.
    retired: Optional[str] = None


def setup_logging(log_prefix: str):
    os.makedirs("logs", exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(f"logs/{log_prefix}_{datetime.now():%Y%m%d}.log"),
        ],
    )


def load_state(state_file: Path) -> dict:
    if state_file.exists():
        try:
            state = json.loads(state_file.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            # Starting from an empty state would erase idempotency, entry-price
            # and daily-limit history.  Corruption must stop the workflow.
            raise RuntimeError(f"Trade state is unreadable: {state_file}") from exc
        state.setdefault("last_rebalance", None)
        state.setdefault("trade_history", [])
        return state
    return {"schema_version": 2, "last_rebalance": None, "trade_history": []}


def save_state(state_file: Path, state: dict):
    state_file.parent.mkdir(parents=True, exist_ok=True)
    state["schema_version"] = 2
    tmp = state_file.with_suffix(state_file.suffix + ".tmp")
    tmp.write_text(json.dumps(state, indent=2, default=str) + "\n")
    os.replace(tmp, state_file)



def env_first(*names: str) -> str:
    """Return the first non-empty environment value among *names*."""
    for name in names:
        val = os.environ.get(name) or ""
        if val:
            return val
    return ""


def record_equity_snapshot(state: dict, equity: float, *, max_points: int = 756) -> pd.Series:
    """Append today's equity to state and return the curve for RiskMonitor.

    ~3 years of trading days is enough for portfolio max-drawdown; older
    points are dropped so the state file stays small.
    """
    today = datetime.now().strftime("%Y-%m-%d")
    history = dict(state.get("equity_history") or {})
    history[today] = float(equity)
    if len(history) > max_points:
        for key in sorted(history)[: len(history) - max_points]:
            history.pop(key, None)
    state["equity_history"] = history
    peak = float(state.get("peak_equity") or equity)
    state["peak_equity"] = max(peak, float(equity))
    return pd.Series(history, dtype=float).sort_index()


def seed_equity_history(state: dict, broker) -> int:
    """Backfill ``equity_history`` from the broker's own daily equity, once.

    The state file only started recording equity the day the drawdown gate
    went live (2026-09-18), so the gate's peak ignored every earlier high:
    the multi-factor book really peaked at 130,804 on 2026-06-22, and the
    gate saw a 4.7% drawdown where the account was 8.1% down. The broker
    keeps the account's daily equity, so when the state has no history, or
    its first entry is later than the account's first, the days the state
    does not have are copied in. Existing entries are never changed or
    dropped. ``equity_history_seeded_at`` records that the seed ran so it
    runs once; a failed broker call is logged and the gate carries on with
    what it has, so the seed can never block a run. Returns the number of
    days added.
    """
    if state.get("equity_history_seeded_at"):
        return 0
    fetch = getattr(broker, "get_portfolio_history", None)
    if fetch is None:
        return 0
    try:
        points = list(fetch() or [])
    except Exception as exc:
        logger.warning(
            "Equity history not seeded; broker portfolio history unavailable: %s",
            exc,
        )
        return 0

    account: dict[str, float] = {}
    for day, equity in points:
        try:
            value = float(equity)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(value) or value <= 0:
            continue
        account[str(day)[:10]] = value
    if not account:
        logger.info("Equity history not seeded: broker returned no daily equity")
        return 0

    history = dict(state.get("equity_history") or {})
    first_known = min(history) if history else None
    if first_known is not None and min(account) >= first_known:
        # The state already reaches back as far as the account does.
        state["equity_history_seeded_at"] = datetime.now().isoformat()
        return 0

    added = {day: value for day, value in account.items() if day not in history}
    history.update(added)
    state["equity_history"] = history
    peak = max(history.values())
    state["peak_equity"] = max(float(state.get("peak_equity") or 0.0), peak)
    state["equity_history_seeded_at"] = datetime.now().isoformat()
    logger.info(
        "Seeded equity history with %d day(s) from the broker (%s to %s); "
        "peak equity is now %.2f",
        len(added), min(account), max(account), peak,
    )
    return len(added)


def check_portfolio_drawdown(
    state: dict, config: dict, equity: float, broker=None
) -> tuple[bool, float, float]:
    """Wire config risk.max_drawdown_limit into the paper path.

    Returns (breached, current_drawdown, limit). Uses RiskMonitor.check_drawdown
    so paper and backtest share one definition of the breach. With a broker
    the equity history is first seeded from the account's own history (see
    seed_equity_history), so the peak is the account's real peak and not the
    highest value since the state file began.
    """
    from quant.portfolio.optimizer import RiskMonitor

    if broker is not None:
        seed_equity_history(state, broker)
    curve = record_equity_snapshot(state, equity)
    monitor = RiskMonitor(config)
    limit = float(monitor.max_drawdown)
    if len(curve) < 2:
        return False, 0.0, limit
    breached = bool(monitor.check_drawdown(curve))
    peak = curve.cummax()
    current_dd = float(((curve - peak) / peak).iloc[-1])
    return breached, current_dd, limit


NY_TZ = ZoneInfo("America/New_York")
# How far back a live run looks for trading sessions that no run covered.
MISSED_SESSION_LOOKBACK_DAYS = 14


def last_session_run(state: dict) -> Optional[str]:
    """New York date of this book's latest live run that found the market open.

    ``last_session_run`` is recorded from 2026-12-06 on.  Before that, the
    latest ``equity_history`` key stands in: every live run that finds the
    market open records its equity there under the runner's UTC date, which
    during the session is New York's date.
    """
    recorded = state.get("last_session_run")
    if recorded:
        return str(recorded)
    history = state.get("equity_history") or {}
    return max(history) if history else None


def newly_missed_sessions(state: dict, broker, now: datetime) -> list[str]:
    """Trading sessions (New York dates) that ended with no live run of this
    book finding the market open, and that no earlier run reported.

    The sessions come from the broker's calendar, so a holiday is not a
    session, an early close ends its session early, and an attempt GitHub
    delays past midnight UTC still counts against the session it missed
    (the per-UTC-day counter this replaces warned on 11-24 2026, a day with
    a run in session, and not on 11-23, 11-30 or 12-01, which had none).
    With no record of an earlier run in session, or no calendar, nothing is
    reported.
    """
    last = last_session_run(state)
    if last is None or not hasattr(broker, "market_sessions"):
        return []
    today = now.astimezone(NY_TZ).date()
    try:
        start = max(
            date.fromisoformat(str(last)[:10]) + timedelta(days=1),
            today - timedelta(days=MISSED_SESSION_LOOKBACK_DAYS),
        )
    except ValueError:
        return []
    if start > today:
        return []
    try:
        sessions = broker.market_sessions(start, today)
    except Exception as exc:
        logger.warning("Market calendar unavailable; missed sessions not checked: %s", exc)
        return []
    reported = set(state.get("missed_sessions") or [])
    return sorted(
        day for day, close in sessions
        if day > last and close <= now and day not in reported
    )


def note_session_coverage(state: dict, now: datetime, market_open: bool,
                          missed: list[str]) -> bool:
    """Record a live run in the state's session coverage; True if it changed.

    A run that finds the market open sets ``last_session_run`` to today's New
    York date; ``missed_sessions`` keeps the sessions already reported until
    then, so each is reported once.
    """
    changed = False
    if "market_closed_attempts" in state:
        # The per-UTC-day attempt counter this coverage record replaces.
        state.pop("market_closed_attempts")
        changed = True
    if missed:
        state["missed_sessions"] = sorted(set(state.get("missed_sessions") or []) | set(missed))
        changed = True
    if market_open:
        today = now.astimezone(NY_TZ).date().isoformat()
        if state.get("last_session_run") != today:
            state["last_session_run"] = today
            changed = True
        # Every reported session lies before today and cannot be found again.
        if state.pop("missed_sessions", None) is not None:
            changed = True
    return changed


def acquire_lock(lock_file: Path) -> bool:
    """Simple file-based lock to prevent concurrent rebalances.

    If a previous run crashed, a stale lock file may remain. We consider
    locks older than 1 hour to be stale and remove them.
    """
    if lock_file.exists():
        age = datetime.now().timestamp() - lock_file.stat().st_mtime
        if age > 3600:
            logger.warning("Removing stale lock file (age: %.0f seconds)", age)
            lock_file.unlink()
        else:
            return False
    try:
        fd = os.open(lock_file, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False

    with os.fdopen(fd, "w") as f:
        json.dump({"pid": os.getpid(), "started": datetime.now().isoformat()}, f)
    return True


def release_lock(lock_file: Path):
    if lock_file.exists():
        lock_file.unlink()


def should_rebalance(
    state: dict,
    freq_days: int = 21,
    anchor: Optional[str] = None,
    today: Optional[datetime] = None,
) -> bool:
    """Whether a rebalance is due.

    With ``anchor`` the live path follows the same fixed business-day schedule
    as the backtest (see quant/backtest/calendar.py): a rebalance is due once a
    scheduled date on or before today lies after the last rebalance, so both
    paths trade on the same phase and a missed day is caught up on the next
    run rather than sliding the whole schedule.  Without an anchor the old
    calendar-day rule applies: calendar days times 5/7 as an estimate of
    trading days, which rebalances slightly early rather than late.
    """
    last = state.get("last_rebalance")
    if last is None:
        return True
    last_date = datetime.fromisoformat(last)
    now = today or datetime.now()
    if anchor:
        scheduled = pd.bdate_range(start=pd.Timestamp(anchor), end=pd.Timestamp(now).normalize(),
                                   freq=f"{int(freq_days)}B")
        if len(scheduled) == 0:
            return False
        latest = scheduled[-1]
        return pd.Timestamp(last_date).normalize() < latest
    days_passed = (now - last_date).days
    trading_days = days_passed * 5 / 7
    return trading_days >= freq_days


# Attempts an incomplete rebalance may make before it is declared settled:
# without a bound, one order that keeps failing turned the 21-day cycle into
# a daily re-optimization with up to 40% turnover each time.
MAX_PENDING_REBALANCE_ATTEMPTS = 3


def classify_rebalance_outcome(filled: list, attempts: int,
                               max_attempts: int = MAX_PENDING_REBALANCE_ATTEMPTS) -> tuple[bool, str]:
    """Decide whether a rebalance attempt closes the cycle.

    Returns (completed, reason).  Every order filled: completed.  Every order
    either filled, deterministically rejected (safety layer, broker reject) or
    left unfunded by such a rejected sell, with nothing left open, unknown or
    unsubmitted: completed as well; a reject is final for the day and
    repeating the whole optimization tomorrow would not change it.  A
    cancelled order with no fill is not final: the broker took it and it
    never traded (a DAY market order sent after the close is queued and then
    cancelled at its fill timeout), so its leg is still owed.  Anything
    uncertain keeps the rebalance pending, but only up to ``max_attempts``;
    after that it is settled with a warning so the schedule is not hijacked
    by one stuck order.
    """
    statuses = [str(t.get("status", "")) for t in filled]
    if statuses and all(s == "filled" for s in statuses):
        return True, "all orders filled"
    uncertain = [
        s for s in statuses
        if s in {"unknown", "submitted", "partial_fill_open", "not_submitted", "cancelled"}
    ]
    if not uncertain:
        rejected = sum(1 for s in statuses if s == "rejected")
        unfunded = sum(1 for s in statuses if s == "unfunded")
        if unfunded:
            return True, (
                f"settled with {rejected} rejected order(s) and {unfunded} unfunded "
                "buy(s); nothing left open"
            )
        return True, f"settled with {rejected} rejected order(s); nothing left open"
    if attempts + 1 >= max_attempts:
        return True, (
            f"abandoned after {attempts + 1} attempts with {len(uncertain)} "
            "uncertain order(s); the next scheduled rebalance repairs the drift"
        )
    return False, f"{len(uncertain)} order(s) uncertain; attempt {attempts + 1} of {max_attempts}"


def show_status(broker, banner: str = "PAPER TRADING STATUS"):
    """Print current portfolio status."""
    print(f"\n{'='*60}")
    print(f"  {banner}")
    print(f"{'='*60}")
    print(f"  Portfolio Value:  ${broker.get_portfolio_value():>12,.2f}")
    print(f"  Cash:             ${broker.get_cash():>12,.2f}")
    print("  Positions:")

    positions = broker.get_positions()
    if positions.empty:
        print("    (no positions)")
    else:
        prices = broker.get_current_prices(positions.index.tolist())
        for sym, shares in positions.items():
            price = prices.get(sym, 0)
            value = shares * price
            print(f"    {sym:<8} {shares:>6.0f} shares  @ ${price:>8.2f}  = ${value:>10,.2f}")

    print(f"{'='*60}\n")


def min_trade_settings(config: dict) -> tuple[float, float]:
    """``(min_trade_notional_usd, min_trade_fraction)`` for this book.

    Read from the ``portfolio`` section next to the other sizing knobs; a
    missing key takes the default from quant.execution.broker, so every book
    gets the floor without a config edit.
    """
    portfolio = (config or {}).get("portfolio") or {}
    usd = portfolio.get("min_trade_notional_usd", DEFAULT_MIN_TRADE_NOTIONAL_USD)
    fraction = portfolio.get("min_trade_fraction", DEFAULT_MIN_TRADE_FRACTION)
    return float(usd), float(fraction)


DEFAULT_MIN_MINUTES_TO_CLOSE = 10.0


def min_minutes_to_close(config: dict) -> float:
    """``execution.min_minutes_to_close``: orders are not started with less
    of the session left than this.  A missing key means the default, so no
    book needs a config edit."""
    execution = (config or {}).get("execution") or {}
    return float(execution.get("min_minutes_to_close", DEFAULT_MIN_MINUTES_TO_CLOSE))


def reconcile_entry_records(state: dict, broker) -> bool:
    """Make the stop-loss records describe the positions the broker holds.

    The records are built from the runner's own fills, so a fill it never saw
    (an order of unknown fate that executed, a reject the broker had in fact
    accepted, a job killed between submit and checkpoint) left a held
    position with no stop base, and an exit it never saw left a stale base
    that a later re-buy of the name inherited.  Records for names not held
    are dropped; a held name with no entry price gets the broker's average
    entry (dated today).  Existing entries are never changed.  Returns True
    when anything changed, so a quiet day writes nothing.
    """
    details_fn = getattr(broker, "get_position_details", None)
    if details_fn is not None:
        held = {}
        for d in details_fn() or []:
            try:
                qty = float(d.get("qty", 0) or 0)
            except (TypeError, ValueError):
                continue
            if qty > 0:
                held[str(d.get("symbol"))] = d
    else:
        positions = broker.get_positions()
        held = {str(s): {"symbol": s} for s, q in positions.items() if q > 0}

    changed = False
    records = [k for k in ("entry_prices", "entry_dates", "stop_loss_attempts") if state.get(k)]
    if not held and records:
        # Every position gone at once is either a liquidation the runner did
        # not make or a broker answer to distrust; keep the records and say so.
        logger.warning(
            "Broker reports no positions while the state keeps stop records; "
            "leaving them for the next run"
        )
    else:
        for key in records:
            for sym in [s for s in state[key] if s not in held]:
                state[key].pop(sym, None)
                logger.warning("Dropping %s[%s]: the account no longer holds it", key, sym)
                changed = True

    today = datetime.now().strftime("%Y-%m-%d")
    for sym, detail in held.items():
        if sym in (state.get("entry_prices") or {}):
            continue
        try:
            avg = float(detail.get("avg_entry_price") or 0)
        except (TypeError, ValueError):
            avg = 0.0
        if not math.isfinite(avg) or avg <= 0:
            continue
        state.setdefault("entry_prices", {})[sym] = avg
        state.setdefault("entry_dates", {}).setdefault(sym, today)
        logger.warning(
            "Held %s had no stop-loss base; taking the broker's average entry %.2f", sym, avg
        )
        changed = True
    return changed


def apply_split_rescales(state: dict, rescale: dict) -> bool:
    """Put the stop-loss base of a position the broker adjusted for a split
    on the new scale, once per split (``split_reconciled`` records it).

    Without this the first run after a split compared the post-split quote
    with the pre-split entry and sold the position on its stop."""
    changed = False
    entry_prices = state.setdefault("entry_prices", {})
    done = state.setdefault("split_reconciled", {})
    for sym, split in (rescale or {}).items():
        day = split.first_adjusted_session.isoformat()
        if done.get(sym) == day:
            continue
        if sym in entry_prices and float(split.ratio) > 0:
            old = float(entry_prices[sym])
            entry_prices[sym] = old / float(split.ratio)
            logger.warning(
                "%s split %g-for-1 (first adjusted session %s): stop-loss base %.2f -> %.2f",
                sym, split.ratio, day, old, entry_prices[sym],
            )
        done[sym] = day
        changed = True
    return changed


def unknown_broker_fills(state: dict, broker, prefix: str = "qts-reba-") -> list[str]:
    """Today's filled rebalance orders at the broker that the state has no
    record of: the trace of a run whose state commit never landed.  A query
    failure is logged and treated as nothing found."""
    try:
        ids = list(broker.todays_filled_client_ids(prefix))
    except Exception as exc:
        logger.warning("Could not list today's broker orders; state not checked against them: %s", exc)
        return []
    today = datetime.now().strftime("%Y-%m-%d")
    known = {
        client_id_intent(t.get("client_order_id"))
        for t in (state.get("pending_rebalance") or {}).get("trades", [])
    }
    for entry in state.get("trade_history", []):
        if str(entry.get("date", ""))[:10] != today:
            continue
        known.update(client_id_intent(t.get("client_order_id")) for t in entry.get("trades", []))
    known.discard("")
    return [cid for cid in ids if client_id_intent(cid) not in known]


# A resumed attempt executes the target its first attempt computed, for this
# many sessions; an older one is recomputed.
PENDING_TARGET_MAX_SESSIONS = 3


def resumable_target(pending: dict, state: dict, today: Optional[datetime] = None):
    """``(target, scores)`` a resumed attempt should execute, or (None, None)
    to recompute: no stored target (an older state), or one more than
    PENDING_TARGET_MAX_SESSIONS weekdays old.  Names sold on a stop since
    the target was computed are taken out of it, so a resume cannot buy back
    what the cooldown blocks."""
    if not pending or not isinstance(pending.get("target"), dict):
        return None, None
    try:
        computed = datetime.fromisoformat(str(pending.get("target_date"))[:10]).date()
    except (TypeError, ValueError):
        return None, None
    now = (today or datetime.now()).date()
    age = int(np.busday_count(computed, now))
    if age > PENDING_TARGET_MAX_SESSIONS:
        logger.warning(
            "Pending target from %s is %d sessions old; recomputing it", computed, age,
        )
        return None, None
    target = pd.Series(pending["target"], dtype=float)
    stopped = [
        sym for sym, day in stop_exit_record(state).items()
        if str(day)[:10] >= computed.isoformat() and sym in target.index
    ]
    if stopped:
        logger.info("Resumed target drops %s, sold on a stop since it was computed", sorted(stopped))
        target = target.drop(labels=stopped)
    scores = pending.get("scores")
    scores = pd.Series(scores, dtype=float) if isinstance(scores, dict) else None
    return target, scores


def current_broker_weights(broker) -> Optional[pd.Series]:
    """The account's actual portfolio weights (shares * price / equity).

    Used as prev_weights for the optimizer's turnover machinery. A held
    position with an unavailable mark must abort the trading path; silently
    treating it as zero disables turnover/concentration controls and can buy
    more of an already-held symbol.
    """
    try:
        positions = broker.get_positions()
        if positions.empty:
            return pd.Series(dtype=float)
        positions = pd.to_numeric(positions, errors="coerce")
        if not np.isfinite(positions.to_numpy(dtype=float)).all() or (positions < 0).any():
            raise ValueError("broker positions contain non-finite or short quantities")
        equity = float(broker.get_portfolio_value())
        if not np.isfinite(equity) or equity <= 0:
            raise ValueError("broker equity is not finite and positive")
        prices = broker.get_current_prices(positions.index.tolist())
        missing = [
            symbol
            for symbol in positions.index
            if symbol not in prices
            or not np.isfinite(float(prices[symbol]))
            or float(prices[symbol]) <= 0
        ]
        if missing:
            raise ValueError(f"missing valid marks for {sorted(missing)}")
        values = pd.Series(
            {sym: shares * float(prices[sym]) for sym, shares in positions.items()},
            dtype=float,
        )
        return values / equity
    except Exception as e:
        raise RuntimeError(f"Could not derive current broker weights: {e}") from e


def stop_exit_record(state: dict) -> dict:
    """Symbol to the day it was last sold on a stop, for the re-entry cooldown.

    ``state["stop_exits"]`` when the runner has kept one; for a state written
    before that record existed, the fixed stops flagged in the fill history
    (so a stop sold the day the cooldown was introduced still counts).
    """
    if "stop_exits" in state:
        return dict(state["stop_exits"])
    exits: dict = {}
    for entry in state.get("trade_history", []):
        if not entry.get("stop_loss"):
            continue
        for trade in entry.get("trades", []):
            if trade.get("side") != "sell" or trade.get("status") not in (
                "filled", "partial_fill", "partial_fill_open",
            ):
                continue
            day = str(trade.get("time") or entry.get("date") or "")[:10]
            if day:
                exits[trade["symbol"]] = max(day, exits.get(trade["symbol"], ""))
    return exits


def record_fixed_stop_exits(strategy, state: dict, stopped: list) -> None:
    """TradeProfile.record_stop_exits for the factor books: note today's fixed
    stops and drop records past the strategy's cooldown once it has prices
    to count sessions on (the trend book keeps its own, richer record)."""
    from quant.backtest.calendar import active_cooldowns

    exits = stop_exit_record(state)
    today = datetime.now().strftime("%Y-%m-%d")
    for sym in stopped:
        exits[sym] = today
    cooldown = int(getattr(strategy, "reentry_cooldown", 0) or 0)
    prices = getattr(strategy, "last_prices_", None)
    if cooldown > 0 and prices is not None and len(prices.index):
        exits = active_cooldowns(prices.index, prices.index[-1], exits, cooldown)
    state["stop_exits"] = exits


def stop_exit_context(state: dict) -> dict:
    """TradeProfile.portfolio_context for the factor books."""
    return {"stop_exits": stop_exit_record(state)}


def check_stop_losses(
    broker,
    optimizer,
    state,
    dry_run=False,
    persist_callback: Optional[Callable[[dict], None]] = None,
    retry_cooldown_seconds: int = 300,
):
    """Check stop-losses against entry prices stored in state.

    Returns list of symbols that were stopped out (and sold if not dry_run).
    """
    entry_prices = state.get("entry_prices", {})
    if not entry_prices:
        return []
    # A book configured without a fixed stop (risk.stop_loss_pct 0): nothing
    # to check, rather than every losing position being sold.
    if float(getattr(optimizer, "stop_loss_pct", 0.0) or 0.0) <= 0.0:
        return []

    positions = broker.get_positions()
    if positions.empty:
        return []

    held_symbols = [s for s in positions.index if s in entry_prices and positions[s] > 0]
    if not held_symbols:
        return []

    current_prices = broker.get_current_prices(held_symbols)
    stopped = []
    attempts = state.setdefault("stop_loss_attempts", {})
    now = datetime.now()
    for sym in held_symbols:
        entry = entry_prices[sym]
        current = current_prices.get(sym, 0)
        if current > 0 and entry > 0:
            pnl_pct = (current / entry) - 1.0
            if pnl_pct < -optimizer.stop_loss_pct:
                previous = attempts.get(sym, {})
                try:
                    previous_at = datetime.fromisoformat(previous.get("time", ""))
                except (TypeError, ValueError):
                    previous_at = None
                uncertain = previous.get("status") in {
                    "unknown", "submitted", "partial_fill_open"
                }
                if (uncertain and previous_at is not None
                        and (now - previous_at).total_seconds() < retry_cooldown_seconds):
                    logger.error(
                        "Stop-loss for %s is in cooldown because the prior order "
                        "may still be open (status=%s)",
                        sym,
                        previous.get("status"),
                    )
                    continue
                stopped.append(sym)
                logger.warning("Stop-loss triggered for %s: %.1f%% loss (entry=$%.2f, now=$%.2f)",
                               sym, pnl_pct * 100, entry, current)

    if not stopped:
        return []

    if dry_run:
        logger.info("DRY RUN: would sell stopped positions: %s", stopped)
        return stopped

    triggered = list(stopped)
    stopped = []
    executed_records = []
    for sym in triggered:
        shares = positions[sym]
        order = Order(
            symbol=sym,
            side="sell",
            quantity=shares,
            order_type="market",
            purpose="stop_loss",
            signal_price=current_prices.get(sym),
        )
        result = broker.submit_order(order)
        logger.info("Stop-loss sell %s: %s (qty=%d)", sym, result.status, shares)
        # A rejected sell changed nothing: it must neither freeze the day's
        # rebalance nor count as an exit.  Anything that went out (filled,
        # partial, or of unknown fate) does.
        if result.status != "rejected":
            stopped.append(sym)
        filled_qty = float(getattr(result, "filled_quantity", 0) or 0)
        if filled_qty > 0:
            executed_records.append({
                "time": datetime.now().isoformat(),
                "symbol": sym,
                "side": "sell",
                "qty": filled_qty,
                "requested_qty": float(shares),
                "status": result.status,
                "price": result.filled_price,
                "signal_price": result.signal_price,
                "order_id": result.order_id,
                "client_order_id": getattr(result, "client_order_id", ""),
                "purpose": "stop_loss",
            })
        attempts[sym] = {
            "time": datetime.now().isoformat(),
            "status": result.status,
            "requested_qty": float(shares),
            "filled_qty": float(getattr(result, "filled_quantity", 0) or 0),
            "order_id": getattr(result, "order_id", ""),
            "client_order_id": getattr(result, "client_order_id", ""),
        }

        # Clear the stop base only after the broker confirms a complete exit.
        # A rejected, cancelled, unknown or partial order keeps both the entry
        # price and retry metadata for the next run.
        fully_exited = result.status == "filled"
        if result.status in {"partial_fill", "partial_fill_open"}:
            fully_exited = False
        if fully_exited:
            try:
                after = broker.get_positions()
                fully_exited = sym not in after.index or float(after.get(sym, 0)) <= 0
            except Exception:
                # A fully-filled sell for the exact pre-order position quantity
                # is sufficient if the follow-up query is unavailable.
                fully_exited = True
        if fully_exited:
            entry_prices.pop(sym, None)
            (state.get("entry_dates") or {}).pop(sym, None)
            attempts.pop(sym, None)

        state["entry_prices"] = entry_prices
        state["stop_loss_attempts"] = attempts
        if persist_callback is not None:
            persist_callback(state)

    state["entry_prices"] = entry_prices
    state["stop_loss_attempts"] = attempts
    # Stop-loss exits are trades too; without this they existed only in the
    # event log and the local trade history missed every risk exit.
    if executed_records:
        state.setdefault("trade_history", []).append({
            "date": datetime.now().isoformat(),
            "completed": True,
            "stop_loss": True,
            "trades": executed_records,
        })
        if persist_callback is not None:
            persist_callback(state)

    return stopped


def update_entry_prices(state: dict, filled: list, broker, fallback_prices: dict):
    """Record stop-loss entry prices after a rebalance.

    Matches the backtest engine's semantics: an entry price is recorded only
    when a position goes from zero to positive.  Adding to an existing
    position must NOT reset its stop-loss base (the historical behavior
    overwrote the entry on every buy fill, silently moving the stop).
    Fully-sold positions have their entry price cleared. The day the position
    was opened is kept alongside (``entry_dates``) for strategies whose
    trailing stop is measured from the peak since entry.
    """
    entry_prices = state.get("entry_prices", {})
    entry_dates = state.get("entry_dates", {})
    positions_after = None

    for trade in filled:
        sym = trade["symbol"]
        if trade["status"] not in ("filled", "partial_fill", "partial_fill_open"):
            continue
        if trade["side"] == "buy":
            if sym not in entry_prices:
                entry_prices[sym] = trade["price"] or fallback_prices.get(sym, 0)
                entry_dates[sym] = str(trade.get("time") or datetime.now().isoformat())[:10]
        elif trade["side"] == "sell":
            if positions_after is None:
                positions_after = broker.get_positions()
            if sym not in positions_after.index or positions_after[sym] == 0:
                entry_prices.pop(sym, None)
                entry_dates.pop(sym, None)

    state["entry_prices"] = entry_prices
    state["entry_dates"] = entry_dates


def run_rebalance(strategy, broker, config, dry_run=False,
                  banner: str = "TARGET PORTFOLIO",
                  exec_logger_cls=ExecutionLogger,
                  prev_scores: Optional[pd.Series] = None,
                  order_result_callback: Optional[Callable[[dict], None]] = None,
                  batch_id: str = "",
                  events_log: str = "logs/trade_events_multi.jsonl",
                  drawdown_breached: bool = False,
                  drawdown_info: Optional[tuple] = None,
                  portfolio_context: Optional[dict] = None,
                  pending_target: Optional[pd.Series] = None,
                  target_callback: Optional[Callable[[pd.Series], None]] = None):
    """Compute target portfolio and execute rebalance trades.

    Returns (filled, target_weights) where filled is:
      - None if nothing was attempted (dry run, market closed, daily loss
        kill-switch, missing quotes, a target declined on incomplete data,
        an empty target while positions are held, or too little of the
        session left to send orders)
      - [] if the portfolio is already at target (counts as a completed
        rebalance)
      - a list of trade records otherwise

    When drawdown_breached is True, new opens (buys) are blocked and only
    de-risking sells are submitted; an alert is written to the event log.
    ``portfolio_context`` is passed on to get_current_portfolio as keyword
    arguments (see TradeProfile.portfolio_context).  ``pending_target`` is
    the target of the attempt being resumed: it is executed as it is, without
    asking the strategy again.  ``target_callback`` receives the target
    before any order is sent, so the runner can keep it for a resume.
    """
    exec_log = exec_logger_cls(events_log)
    capital = broker.get_portfolio_value()
    logger.info("Computing target portfolio for $%.2f...", capital)

    # Market-closed gate: market orders submitted on a holiday queue for the
    # next open; a failed cancel plus the next day's rerun means double
    # buying. Abort outright — the run is retried on the next weekday.
    if not dry_run and hasattr(broker, "is_market_open"):
        if not broker.is_market_open():
            logger.error(
                "Market is closed (holiday or off-hours) — aborting rebalance "
                "instead of queueing orders for the next open."
            )
            return None, None

    # Daily loss kill-switch: if today's loss already exceeds the configured
    # limit, do not trade into a falling market — skip the rebalance entirely.
    if hasattr(broker, "get_daily_pnl"):
        daily_pnl = broker.get_daily_pnl()
        if daily_pnl is not None:
            checker = PreTradeCheck(SafetyConfig.from_config(config))
            ok, reason = checker.check_daily_loss_limit(unrealised_pnl=daily_pnl)
            if not ok:
                logger.error("Rebalance blocked by daily loss limit: %s", reason)
                if not dry_run:
                    print("STAND_DOWN:daily_loss_limit")
                    return None, None
                print(f"\n  ** DAILY LOSS LIMIT BREACHED ({reason}) — "
                      f"live run would abort here **")

    # The account's real current weights drive the turnover penalty,
    # constraint, and total turnover cap inside the strategy.
    prev_weights = current_broker_weights(broker)

    if pending_target is not None:
        # A resumed attempt finishes the target its first attempt computed:
        # re-optimizing against the half-traded book granted a fresh turnover
        # budget each time and could turn over several times the cap.
        target_weights = pd.Series(pending_target, dtype=float)
        target_weights = target_weights[target_weights > 0]
        print(f"\n{'='*65}")
        print(f"  {banner} (resumed)  |  Capital: ${capital:,.0f}")
        print(f"{'='*65}")
        for sym, weight in target_weights.sort_values(ascending=False).items():
            print(f"  {sym:<8} {weight * 100:>7.1f}% ${weight * capital:>9,.0f}")
        print(f"  {'TOTAL':<8} {target_weights.sum() * 100:>7.1f}% "
              f"${target_weights.sum() * capital:>9,.0f}")
        print(f"{'='*65}")
    else:
        # Get optimized portfolio
        portfolio_kwargs = {"capital": capital, "prev_weights": prev_weights}
        if prev_scores is not None:
            portfolio_kwargs["prev_scores"] = prev_scores
        if portfolio_context:
            portfolio_kwargs.update(portfolio_context)
        try:
            portfolio = strategy.get_current_portfolio(**portfolio_kwargs)
        except (EarningsCoverageError, HeldDataMissingError, PartialBarError) as exc:
            # The target was declined because today's data is incomplete
            # (the earnings calendar came back thin, a holding has no usable
            # price, or the newest bar is only half written): nothing is
            # recorded, the rebalance stays due and the next slot fetches
            # again.  A stand-down, not a broken run.  Every other data-gate
            # error (no data, breadth collapse, stale bars) still fails the
            # step.
            if isinstance(exc, EarningsCoverageError):
                marker = "earnings_coverage"
            elif isinstance(exc, HeldDataMissingError):
                marker = "held_data_missing"
            else:
                marker = "partial_bar"
            logger.warning("Rebalance declined, data incomplete: %s", exc)
            if not dry_run:
                print(f"STAND_DOWN:{marker}")
            else:
                print(f"\n  ** DATA INCOMPLETE ({marker}) — live run would stand down: {exc} **")
            return None, None
        target_weights = portfolio["weight"]

        print(f"\n{'='*65}")
        print(f"  {banner}  |  Capital: ${capital:,.0f}")
        print(f"{'='*65}")
        print(f"  {'Stock':<8} {'Weight':>8} {'Dollars':>10} {'Shares':>8} {'Price':>10}")
        print(f"  {'-'*55}")
        for sym, row in portfolio.iterrows():
            print(f"  {sym:<8} {row['weight_pct']:>7.1f}% ${row['dollars']:>9,.0f} "
                  f"{row['shares']:>7.0f}  ${row['price']:>8.2f}")
        print(f"  {'-'*55}")
        print(f"  {'TOTAL':<8} {portfolio['weight_pct'].sum():>7.1f}% "
              f"${portfolio['dollars'].sum():>9,.0f}")
        print(f"{'='*65}")

        # An empty target while the account holds positions sells everything.
        # Unless the strategy says that is its decision (the trend book's
        # regime cap at zero, every holding on its stop), it is a data failure
        # upstream: stand down and let the next slot try again.
        held = [] if prev_weights is None else list(prev_weights.index[prev_weights > 0])
        if held and float(target_weights.clip(lower=0).sum()) <= 0:
            intended = getattr(strategy, "empty_target_intended", None)
            if not (callable(intended) and intended(held)):
                logger.error(
                    "Empty target while the account holds %d position(s); refusing "
                    "to liquidate on what looks like a data failure", len(held),
                )
                if not dry_run:
                    print("STAND_DOWN:empty_target")
                    return None, None
                print("\n  ** EMPTY TARGET with positions held — live run would stand down **")

    if target_callback is not None:
        target_callback(target_weights)

    # Get current positions and prices
    current_positions = broker.get_positions()
    all_symbols = list(set(target_weights.index) | set(current_positions.index))
    prices = broker.get_current_prices(all_symbols)
    missing_prices = [
        sym
        for sym in all_symbols
        if prices.get(sym) is None
        or not pd.notna(prices.get(sym))
        or float(prices.get(sym)) <= 0
    ]
    if missing_prices:
        logger.error(
            "Rebalance aborted: broker quotes unavailable for %s; refusing "
            "to execute an incomplete target",
            sorted(missing_prices),
        )
        print("STAND_DOWN:quotes_unavailable")
        return None, None

    # Generate orders (sells first by default via sort in generate_rebalance_orders).
    # Trims and adds below the minimum trade size are dropped there; full
    # exits always go through.  Stop-loss sells never pass this way.
    min_usd, min_fraction = min_trade_settings(config)
    orders = generate_rebalance_orders(
        current_positions, target_weights, capital, prices, batch=batch_id,
        min_trade_notional_usd=min_usd, min_trade_fraction=min_fraction,
    )

    if not orders:
        print("\n  No trades needed - portfolio already at target.")
        return [], target_weights

    # Portfolio max-drawdown gate (config risk.max_drawdown_limit): block new
    # opens and allow sells so the book can de-risk while alerting operators.
    if drawdown_breached:
        buys = [o for o in orders if o.side == "buy"]
        sells = [o for o in orders if o.side == "sell"]
        current_dd, limit, equity = 0.0, float(config["risk"]["max_drawdown_limit"]), capital
        if drawdown_info:
            current_dd, limit, equity = drawdown_info
        logger.error(
            "MAX DRAWDOWN BREACHED: %.2f%% (limit %.2f%%) — blocking %d new "
            "open(s), allowing %d de-risk sell(s)",
            current_dd * 100, limit * 100, len(buys), len(sells),
        )
        print(
            f"\n  ** MAX DRAWDOWN BREACHED ({current_dd:.1%} vs limit "
            f"{limit:.1%}) — blocking new opens, de-risk sells only **"
        )
        if hasattr(exec_log, "log_drawdown_breach"):
            exec_log.log_drawdown_breach(
                current_dd, limit, equity,
                n_buys_blocked=len(buys), n_sells_allowed=len(sells),
            )
        orders = sells
        if not orders:
            print("\n  No de-risk sells to submit under drawdown gate.")
            return [], target_weights

    # Show planned trades
    print(f"\n  TRADES TO EXECUTE ({len(orders)} orders):")
    print(f"  {'-'*50}")
    total_trade_value = 0
    for o in orders:
        price = prices.get(o.symbol, 0)
        value = o.quantity * price
        total_trade_value += value
        direction = "BUY " if o.side == "buy" else "SELL"
        print(f"  {direction} {o.symbol:<8} {o.quantity:>6.0f} shares "
              f"(~${value:>9,.0f})")
    print(f"  {'-'*50}")
    print(f"  Total trade value: ${total_trade_value:,.0f}")
    est_cost = total_trade_value * 15 / 10000  # ~15 bps total
    print(f"  Est. cost+slippage: ${est_cost:,.0f}")

    if dry_run:
        print("\n  ** DRY RUN - no orders submitted **\n")
        return None, target_weights

    # Fetch average daily volume so the broker's liquidity check (max ADV
    # fraction) and TWAP splitting can engage. Missing ADV data must not
    # block trading — those orders are simply submitted without the check.
    adv_map = strategy.data.fetch_adv([o.symbol for o in orders])
    if adv_map:
        logger.info("Fetched ADV for %d/%d order symbols", len(adv_map), len(orders))
    else:
        logger.warning("No ADV data available — liquidity checks skipped")

    # The target took minutes to compute and the clock was read before it.
    # A DAY market order sent after the close is queued for the next open
    # and cancelled at its fill timeout, so with the session over (or about
    # to be) nothing is sent and the rebalance stays due for the next run.
    close_reason = ""
    if hasattr(broker, "is_market_open") and not broker.is_market_open():
        close_reason = "the market closed while the target was computed"
    elif hasattr(broker, "minutes_to_close"):
        left = broker.minutes_to_close()
        floor = min_minutes_to_close(config)
        # Anything but a finite number means the close is unknown.
        if isinstance(left, (int, float)) and math.isfinite(left) and left < floor:
            close_reason = f"{left:.1f} minute(s) of the session left (minimum {floor:g})"
    if close_reason:
        logger.error("Rebalance not started: %s", close_reason)
        print("STAND_DOWN:near_close")
        return None, None

    # Execute trades
    exec_log.log_rebalance_start(capital, len(orders))
    print("\n  Executing trades...")

    filled = []
    n_filled = 0
    n_rejected = 0
    n_not_submitted = 0
    n_unfunded = 0
    total_value_traded = 0.0
    buy_block_reason = ""
    # What the sells the broker or the safety layer refused outright would
    # have raised; that much of the buy phase is left unfunded.
    rejected_sell_notional = 0.0
    rejected_sells: list[str] = []
    unfunded: set[int] = set()
    buy_phase_planned = False

    def checkpoint(record: dict):
        filled.append(record)
        if order_result_callback is not None:
            order_result_callback(record)

    def skipped_record(order: Order, reason: str, status: str = "not_submitted") -> dict:
        return {
            "time": datetime.now().isoformat(),
            "symbol": order.symbol,
            "side": order.side,
            "qty": 0.0,
            "requested_qty": float(order.requested_quantity or order.quantity),
            "status": status,
            "price": None,
            "signal_price": order.signal_price,
            "order_id": "",
            "client_order_id": getattr(order, "client_order_id", ""),
            "reject_reason": reason,
        }

    for index, o in enumerate(orders):
        if o.side == "buy" and buy_block_reason:
            remaining = orders[index:]
            for skipped in remaining:
                checkpoint(skipped_record(skipped, buy_block_reason))
            n_not_submitted += len(remaining)
            logger.error(
                "Skipped %d buy order(s): %s",
                len(remaining),
                buy_block_reason,
            )
            break

        if o.side == "buy" and not buy_phase_planned:
            buy_phase_planned = True
            if rejected_sell_notional > 0:
                # Skip the smallest buys until what they would cost covers
                # what the refused sells would have raised; the rest go out.
                buys = sorted(
                    (i for i in range(index, len(orders)) if orders[i].side == "buy"),
                    key=lambda i: (orders[i].quantity * float(prices.get(orders[i].symbol) or 0), i),
                )
                covered = 0.0
                for i in buys:
                    if covered >= rejected_sell_notional:
                        break
                    unfunded.add(i)
                    covered += orders[i].quantity * float(prices.get(orders[i].symbol) or 0)
                logger.error(
                    "Sell(s) %s refused; leaving %d buy(s) worth $%.0f unfunded to cover $%.0f",
                    rejected_sells, len(unfunded), covered, rejected_sell_notional,
                )

        if index in unfunded:
            checkpoint(skipped_record(
                o, f"unfunded: refused sell(s) {', '.join(rejected_sells)}", status="unfunded",
            ))
            n_unfunded += 1
            continue

        result = broker.submit_order(o, avg_daily_volume=adv_map.get(o.symbol))
        record = {
            "time": datetime.now().isoformat(),
            "symbol": result.symbol,
            "side": result.side,
            "qty": float(getattr(result, "filled_quantity", 0) or 0),
            "requested_qty": float(
                getattr(result, "requested_quantity", None) or o.quantity
            ),
            "status": result.status,
            "price": result.filled_price,
            "signal_price": result.signal_price,
            "order_id": result.order_id,
            "client_order_id": getattr(result, "client_order_id", ""),
            "reject_reason": result.reject_reason,
        }
        checkpoint(record)

        actual_qty = float(getattr(result, "filled_quantity", 0) or 0)
        if actual_qty > 0:
            n_filled += 1
            total_value_traded += actual_qty * (result.filled_price or 0)
        if result.status == "rejected":
            n_rejected += 1

        if result.status in {"unknown", "submitted", "partial_fill_open"}:
            reason = (
                f"Execution halted after {o.symbol}: broker status "
                f"{result.status!r} may still represent an open order"
            )
            remaining = orders[index + 1:]
            for skipped in remaining:
                checkpoint(skipped_record(skipped, reason))
            n_not_submitted += len(remaining)
            logger.error("%s; skipped %d remaining order(s)", reason, len(remaining))
            break

        # Sells fund and de-risk the subsequent buy phase. A cancelled,
        # unfilled, or only partially-filled sell must not be followed by
        # fresh buys based on the assumption that the exit worked: its fate
        # may still change.  A sell refused outright with nothing filled is
        # final, so only the part of the buy phase it would have paid for is
        # left out (see above).  Other sells remain risk-reducing and are
        # still allowed to proceed.
        requested_qty = float(o.requested_quantity or o.quantity)
        if o.side == "sell" and result.status == "rejected" and actual_qty <= 0:
            rejected_sell_notional += requested_qty * float(
                prices.get(o.symbol) or o.signal_price or 0
            )
            rejected_sells.append(o.symbol)
        elif (
            o.side == "sell"
            and (
                result.status != "filled"
                or actual_qty + 1e-9 < requested_qty
            )
        ):
            buy_block_reason = (
                f"Buy phase blocked because sell {o.symbol} finished with "
                f"status {result.status!r} and filled "
                f"{actual_qty:g}/{requested_qty:g} shares"
            )

    exec_log.log_rebalance_complete(n_filled, n_rejected, total_value_traded)

    print(f"\n  Results: {n_filled} filled, {n_rejected} rejected, "
          f"{n_not_submitted} not submitted, ${total_value_traded:,.0f} traded"
          + (f", {n_unfunded} unfunded" if n_unfunded else ""))

    return filled, target_weights


def _persist_daily_tracker(profile: TradeProfile, broker, state: dict):
    """Write today's cumulative safety counters into the state file.

    Only when something actually happened — otherwise every quiet daily run
    would dirty the state file and produce a noise commit from the workflow.
    """
    daily = getattr(getattr(broker, "safety", None), "daily", None)
    if daily is None:
        return
    if not (daily.orders_submitted or daily.orders_filled
            or daily.orders_rejected or daily.total_value_traded):
        return
    state["daily_tracker"] = daily.to_dict()
    save_state(profile.state_file, state)


def run_main(profile: TradeProfile):
    """Full CLI entry point, shared by both paper-trading scripts."""
    parser = argparse.ArgumentParser(description=profile.description)
    parser.add_argument("--dry-run", action="store_true",
                        help="Show trades without executing")
    parser.add_argument("--status", action="store_true",
                        help="Show current portfolio status")
    parser.add_argument("--force", action="store_true",
                        help="Force rebalance even if not due")
    parser.add_argument("--reconcile", action="store_true",
                        help="Run post-trade reconciliation only")
    args = parser.parse_args()

    if profile.retired and not (args.dry_run or args.status):
        # Exit 0 with a marker: the workflows flag it with a warning rather
        # than failure mail, as for any other stand-down.
        print(f"STAND_DOWN:book_retired the {profile.name} book is retired ({profile.retired}); "
              "only --dry-run and --status run")
        return

    Path("logs").mkdir(exist_ok=True)
    setup_logging(profile.log_prefix)

    from quant.utils.config import load_config
    config = load_config(profile.config_file)
    strategy = profile.strategy_factory(config)
    safety_config = SafetyConfig.from_config(config)

    from quant.execution.alpaca_broker import AlpacaBroker
    api_key = env_first(profile.api_key_env, *profile.api_key_env_alts) or None
    secret_key = env_first(profile.secret_key_env, *profile.secret_key_env_alts) or None
    broker = AlpacaBroker(
        api_key=api_key,
        secret_key=secret_key,
        paper=True,
        safety_config=safety_config,
        events_log_path=profile.events_log,
    )
    # Every held symbol is checked for a recent split, not only the ones in
    # the static table.
    broker.split_lookup = getattr(strategy.data, "fetch_recent_splits", None)

    if args.status:
        show_status(broker, profile.status_banner)
        return

    if args.reconcile:
        state = load_state(profile.state_file)
        last_trades = state.get("trade_history", [])
        if not last_trades:
            print("  No previous rebalance found. Run a rebalance first.")
            return
        capital = broker.get_portfolio_value()
        portfolio = strategy.get_current_portfolio(
            capital=capital, prev_weights=current_broker_weights(broker),
            **(profile.portfolio_context(state) if profile.portfolio_context else {}),
        )
        target_weights = portfolio["weight"]
        drift_df = broker.reconcile(target_weights)
        print("\n  Reconciliation results:")
        print(drift_df.to_string())
        return

    # Acquire lock to prevent concurrent rebalances
    if not args.dry_run:
        if not acquire_lock(profile.lock_file):
            logger.error(
                "Another rebalance is in progress (lock file exists). Exiting."
            )
            sys.exit(1)

    try:
        state = load_state(profile.state_file)
        # A book with its own schedule (profile.scheduled_due) need not carry
        # the anchored calendar's frequency.
        freq = (config.get("portfolio") or {}).get("rebalance_frequency_days")

        # Resume today's cumulative safety counters on same-day re-runs
        if not args.dry_run and state.get("daily_tracker"):
            if broker.safety.daily.restore(state["daily_tracker"]):
                logger.info(
                    "Restored daily safety counters: $%.0f already traded today",
                    broker.safety.daily.total_value_traded,
                )

        def persist_runtime_state(current: dict):
            """Atomically checkpoint order state and today's safety budget."""
            daily = getattr(getattr(broker, "safety", None), "daily", None)
            if daily is not None:
                current["daily_tracker"] = daily.to_dict()
            save_state(profile.state_file, current)

        # The split guard reads the runner's own record of each position: for
        # a small split the price scale alone cannot tell a position the
        # broker adjusted from one it did not.
        broker.entry_record_lookup = lambda: {
            "entry_prices": state.get("entry_prices") or {},
            "entry_dates": state.get("entry_dates") or {},
            "split_reconciled": state.get("split_reconciled") or {},
        }

        # Market-closed gate for the whole live run: neither stop-loss sells
        # nor rebalance orders should queue overnight on a holiday.  It comes
        # before the split guard, so the attempts that land outside the
        # session (most of the scheduled ones, see the workflows) fetch no
        # data.  Each live run also keeps the book's session coverage on the
        # New York trading calendar: a session that ended with no run of this
        # book finding the market open is reported once, with
        # FULL_DAY_MARKET_CLOSED, by the first run after it.
        if not args.dry_run and hasattr(broker, "is_market_open"):
            now = datetime.now(timezone.utc)
            market_open = broker.is_market_open()
            missed = newly_missed_sessions(state, broker, now)
            if missed:
                logger.error(
                    "FULL_DAY_MARKET_CLOSED: no run of this book found the market "
                    "open in the session(s) of %s; no stop-loss check or rebalance "
                    "ran then",
                    ", ".join(missed),
                )
                print("FULL_DAY_MARKET_CLOSED")
            if note_session_coverage(state, now, market_open, missed):
                save_state(profile.state_file, state)
            if not market_open:
                logger.warning(
                    "Market is closed now (outside the session or a holiday) — "
                    "skipping stop-loss check and rebalance; a later slot retries."
                )
                show_status(broker, profile.status_banner)
                return
        elif args.dry_run and hasattr(broker, "market_sessions"):
            # A dry run records nothing, but reads the calendar the live check
            # reads, so a preview on a branch exercises it.
            now = datetime.now(timezone.utc)
            today = now.astimezone(NY_TZ).date()
            try:
                window = broker.market_sessions(
                    today - timedelta(days=MISSED_SESSION_LOOKBACK_DAYS), today
                )
                logger.info(
                    "Session coverage (dry run, nothing recorded): last live run in "
                    "session %s; sessions it would report as missed: %s; calendar "
                    "%s",
                    last_session_run(state),
                    newly_missed_sessions(state, broker, now) or "none",
                    ", ".join(
                        f"{day} close {close.tz_convert(NY_TZ):%H:%M}"
                        for day, close in window
                    ) or "no sessions",
                )
            except Exception as exc:
                logger.warning("Session coverage (dry run): calendar unavailable: %s", exc)

        # A known but unreconciled split can make order quantities wrong by the
        # split ratio.  Status-only runs remain available, but every trading
        # path fails closed before stop-loss or rebalance orders are built.
        # A split the broker did apply moves this book's stop-loss base to the
        # new scale, once.
        if (not args.dry_run
                and hasattr(broker, "assert_corporate_actions_reconciled")):
            rescale = broker.assert_corporate_actions_reconciled()
            if rescale and apply_split_rescales(state, rescale):
                save_state(profile.state_file, state)

        # Portfolio max-drawdown (config risk.max_drawdown_limit) on every live
        # open-market run. Breach blocks new opens in run_rebalance; sells and
        # stop-losses still de-risk.
        drawdown_breached = False
        drawdown_info = None
        if not args.dry_run and not profile.drawdown_gate:
            logger.info("No drawdown gate for this book (%s)", profile.name)
        elif not args.dry_run:
            try:
                equity_now = float(broker.get_portfolio_value())
                drawdown_breached, current_dd, dd_limit = check_portfolio_drawdown(
                    state, config, equity_now, broker=broker
                )
                drawdown_info = (current_dd, dd_limit, equity_now)
                save_state(profile.state_file, state)
                if drawdown_breached:
                    logger.error(
                        "Portfolio drawdown %.2f%% breached limit %.2f%% — "
                        "new opens blocked; de-risk sells and stop-losses only",
                        current_dd * 100, dd_limit * 100,
                    )
                    print("STAND_DOWN:drawdown_gate")
            except Exception as exc:
                logger.warning("Drawdown check skipped: %s", exc)

        # Nothing from an earlier run may still be working at the broker when
        # this one sizes its orders.  Cancel and confirm, or stand down.
        if not args.dry_run and hasattr(broker, "sweep_open_orders"):
            still_open = broker.sweep_open_orders()
            if still_open:
                logger.error(
                    "%d order(s) from an earlier run are still open after a cancel "
                    "sweep; standing down for today rather than trading on top of them",
                    still_open,
                )
                print("STAND_DOWN:open_orders")
                _persist_daily_tracker(profile, broker, state)
                return

        # The stop records follow the broker's positions, not only this
        # runner's own fills (see reconcile_entry_records).
        if not args.dry_run and reconcile_entry_records(state, broker):
            save_state(profile.state_file, state)

        # Stop-losses run on EVERY daily run, not just rebalance days
        stopped = check_stop_losses(
            broker,
            strategy.optimizer,
            state,
            dry_run=args.dry_run,
            persist_callback=(
                persist_runtime_state
                if not args.dry_run else None
            ),
        )
        if stopped:
            logger.info("Stopped out %d position(s): %s", len(stopped), stopped)
            if not args.dry_run:
                if profile.record_stop_exits is not None:
                    profile.record_stop_exits(strategy, state, stopped)
                save_state(profile.state_file, state)
            # A rebalance computed from the pre-stop portfolio can immediately
            # re-buy the same symbol or submit a second exit with a different
            # purpose/idempotency key. Finish this safety run here and let the
            # next daily run recompute from the broker's confirmed positions.
            logger.warning(
                "Skipping rebalance in the same run as a stop-loss trigger; "
                "the next daily run will recompute from confirmed positions"
            )
            if not args.dry_run:
                _persist_daily_tracker(profile, broker, state)
            show_status(broker, profile.status_banner)
            return

        # Check if rebalance is due, on the backtest's fixed schedule
        anchor = config.get("backtest", {}).get("rebalance_anchor_date")
        if profile.scheduled_due is not None:
            scheduled = profile.scheduled_due(state, datetime.now(timezone.utc))
            if scheduled:
                logger.info("Rebalance due: %s", scheduled)
            due = bool(args.force or scheduled)
        else:
            due = args.force or should_rebalance(state, freq, anchor=anchor)
        if not due and profile.rebalance_trigger is not None:
            # Between scheduled dates a strategy may still need to act today
            # (a trailing stop, a regime cut). It says so here, once, from the
            # broker's actual book; the target it computed is what run_rebalance
            # then executes.
            try:
                reason = profile.rebalance_trigger(strategy, broker, state)
            except Exception as e:
                logger.error("Rebalance trigger failed; treating as not due: %s", e)
                print("STAND_DOWN:trigger_failed")
                reason = None
            if reason:
                logger.warning("Unscheduled rebalance today: %s", reason)
                due = True
        if not due:
            if profile.scheduled_due is not None:
                print(
                    "  Not time to rebalance yet (no scheduled date due and the "
                    "trigger found nothing to do). Use --force to override."
                )
            else:
                days_since = (
                    datetime.now()
                    - datetime.fromisoformat(state["last_rebalance"])
                ).days
                print(
                    f"  Not time to rebalance yet ({days_since} days since last, "
                    f"target is {freq} trading days). Use --force to override."
                )
            if not args.dry_run:
                _persist_daily_tracker(profile, broker, state)
            show_status(broker, profile.status_banner)
            return

        # Previous scores (LightGBM): activates the score-level turnover
        # penalty that the backtest applies between rebalances.
        prev_scores = None
        if profile.persist_scores and state.get("prev_scores"):
            prev_scores = pd.Series(state["prev_scores"], dtype=float)

        # Run rebalance.  A resumed attempt keeps the batch id of the attempt
        # it continues, so its orders find their own earlier fills; a fresh
        # attempt gets a new id and can never be matched to an old one.
        pending = state.get("pending_rebalance", {}) or {}
        pending_records = list(pending.get("trades", []))
        pending_attempts = int(pending.get("attempts", 0) or 0)
        batch_id = pending.get("started_at") or datetime.now().isoformat()

        # A fresh attempt on a day the broker already shows rebalance fills
        # this state has never heard of means the state commit of an earlier
        # run was lost: trading again would take a second turnover step.
        if (not args.dry_run and not pending
                and hasattr(broker, "todays_filled_client_ids")):
            unknown = unknown_broker_fills(state, broker)
            if unknown:
                logger.error(
                    "The broker shows %d rebalance fill(s) today that the state does "
                    "not record (%s); standing down instead of rebalancing again",
                    len(unknown), ", ".join(sorted(unknown)[:5]),
                )
                print("STAND_DOWN:state_behind_broker")
                _persist_daily_tracker(profile, broker, state)
                show_status(broker, profile.status_banner)
                return

        # A resumed attempt executes the target its first attempt computed
        # (and, for a book that keeps them, that attempt's scores); a fresh
        # one computes a target and keeps it in the pending record.
        resumed_target, resumed_scores = resumable_target(pending, state)
        target_record: dict = {}
        if resumed_target is not None:
            target_record = {
                "target": dict(pending["target"]),
                "target_date": pending.get("target_date"),
            }
            if isinstance(pending.get("scores"), dict):
                target_record["scores"] = dict(pending["scores"])

        def remember_target(weights: pd.Series):
            if resumed_target is not None:
                return
            target_record.clear()
            target_record["target"] = {
                str(sym): round(float(w), 8) for sym, w in weights.items() if float(w) > 0
            }
            target_record["target_date"] = datetime.now().strftime("%Y-%m-%d")
            scores = getattr(strategy, "last_scores_", None)
            if profile.persist_scores and scores is not None:
                target_record["scores"] = {
                    sym: round(float(v), 6) for sym, v in scores.items() if pd.notna(v)
                }

        def persist_order_result(record: dict):
            pending_records.append(record)
            if (
                record.get("status") in {"filled", "partial_fill", "partial_fill_open"}
                and float(record.get("qty", 0) or 0) > 0
            ):
                update_entry_prices(
                    state,
                    [record],
                    broker,
                    {record["symbol"]: record.get("price", 0)},
                )
            state["pending_rebalance"] = {
                "started_at": batch_id,
                "attempts": pending_attempts,
                "status": "in_progress",
                "trades": pending_records,
                **target_record,
            }
            persist_runtime_state(state)

        # What the book keeps in its state file for the strategy (entry dates,
        # stop exits) travels with the target request, so a scheduled run
        # judges the book exactly as the daily check does.
        portfolio_context = (
            profile.portfolio_context(state) if profile.portfolio_context else {}
        )

        executor = profile.execute_rebalance or run_rebalance
        filled, target_weights = executor(
            strategy, broker, config, dry_run=args.dry_run,
            banner=profile.portfolio_banner,
            prev_scores=prev_scores,
            order_result_callback=(
                persist_order_result if not args.dry_run else None
            ),
            batch_id=batch_id if not args.dry_run else "",
            events_log=profile.events_log,
            drawdown_breached=drawdown_breached,
            drawdown_info=drawdown_info,
            portfolio_context=portfolio_context,
            pending_target=resumed_target,
            target_callback=remember_target if not args.dry_run else None,
        )

        rebalance_completed = False

        if filled is not None and not args.dry_run and profile.record_stop_exits is not None:
            # Whatever the strategy's own stop sold today is noted before
            # either branch below writes the state.
            profile.record_stop_exits(strategy, state, [])

        if filled is not None and not args.dry_run and not filled:
            # Portfolio already at target: counts as a completed rebalance,
            # otherwise the strategy re-runs (and re-fetches data) every day.
            state["last_rebalance"] = datetime.now().isoformat()
            rebalance_completed = True
            state.pop("pending_rebalance", None)
            if pending_records:
                state["trade_history"].append({
                    "date": datetime.now().isoformat(),
                    "completed": True,
                    "trades": pending_records,
                })
            save_state(profile.state_file, state)

        if filled and not args.dry_run:
            any_executed = any(
                t["status"] in ("filled", "partial_fill", "partial_fill_open")
                and float(t.get("qty", 0) or 0) > 0
                for t in filled
            )
            all_completed, outcome = classify_rebalance_outcome(filled, pending_attempts)

            if any_executed:
                prices = broker.get_current_prices(target_weights.index.tolist())
                update_entry_prices(state, filled, broker, prices)

            if all_completed:
                logger.info("Rebalance closed: %s", outcome)
                state["last_rebalance"] = datetime.now().isoformat()
                rebalance_completed = True
                state.pop("pending_rebalance", None)
            else:
                logger.warning(
                    "Rebalance incomplete (%s); last_rebalance not updated, the "
                    "next run resumes this attempt's target and repairs the "
                    "remaining drift",
                    outcome,
                )
                state["pending_rebalance"] = {
                    "started_at": batch_id,
                    "attempts": pending_attempts + 1,
                    "updated_at": datetime.now().isoformat(),
                    "status": "incomplete",
                    "trades": pending_records,
                    **target_record,
                }

            # Always record history for audit trail
            state["trade_history"].append({
                "date": datetime.now().isoformat(),
                "completed": all_completed,
                "outcome": outcome,
                "trades": pending_records,
            })
            save_state(profile.state_file, state)

            # Post-trade reconciliation
            logger.info("Running post-trade reconciliation...")
            drift_df = broker.reconcile(target_weights)

        # Persist the score cross-section for the next run's turnover penalty:
        # the one this run computed, or for a resumed attempt the one its
        # first attempt computed with the target it just finished.
        scores = resumed_scores if resumed_target is not None else getattr(
            strategy, "last_scores_", None
        )
        if rebalance_completed and profile.persist_scores and scores is not None:
            state["prev_scores"] = {
                sym: round(float(v), 6)
                for sym, v in scores.items()
                if pd.notna(v)
            }
            save_state(profile.state_file, state)

        if not args.dry_run:
            _persist_daily_tracker(profile, broker, state)
            show_status(broker, profile.status_banner)

    finally:
        if not args.dry_run:
            release_lock(profile.lock_file)
