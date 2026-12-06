#!/usr/bin/env python3
"""Paper trading entry point for the momentum book.

The book holds SPMO at about 1.3 times equity on margin, with no timing (see
quant/momentum_strategy.py).  It trades the Alpaca paper account the
earnings book had from 2026-10-23 (and the trend book before that); the owner
chose the switch in December 2026, and rebalance-earnings.yml no longer runs
on a schedule.

What differs from the other books, all through paper_trade_common's hooks:

  - Schedule (``scheduled_due``): the first run (no ``last_rebalance`` in the
    state) switches the account; afterwards a rebalance is due only on the
    first session of a calendar quarter (``quarterly_alignment``) or while an
    earlier attempt is unfinished.
  - Trigger (``rebalance_trigger``): on any other in-session run the book is
    rebalanced only when a holding other than the ETF is in the account or the
    gross exposure is more than ``rebalance_band`` from the target.
  - Execution (``execute_rebalance``): sells first (everything that is not
    the ETF, and the ETF's excess over the target); then the account is read
    again and the purchase is sized from the equity, the cash and Alpaca's
    buying power after those fills.  A target the account cannot carry is
    bought up to what it can, with a ``GROSS_CAPPED`` warning, never failed.
    A buy refused for buying power is sent once more, 5% smaller; an order
    still refused, or cancelled without a fill, prints
    ``STAND_DOWN:<side>_rejected`` / ``_unfilled`` with the broker's reason.
    The daily-loss kill-switch holds back purchases only: a sale that lowers
    the leverage on a bad day goes through.
  - No drawdown gate (``drawdown_gate=False``): the owner chose to hold
    through drawdowns.  No fixed stop either (``risk.stop_loss_pct: 0``).

Usage:
    export ALPACA_MOMENTUM_API_KEY="your-paper-key"
    export ALPACA_MOMENTUM_SECRET_KEY="your-paper-secret"

    python paper_trade_momentum.py --dry-run     # preview
    python paper_trade_momentum.py               # trade
    python paper_trade_momentum.py --status      # account status
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional
from zoneinfo import ZoneInfo

import pandas as pd

from quant.execution.broker import Order, min_trade_notional
from quant.execution.safety import ExecutionLogger, PreTradeCheck, SafetyConfig  # patched in tests
from quant.momentum_strategy import (
    BookView,
    MomentumParams,
    assess_book,
    available_buying_power,
    buy_size,
    overnight_gross_cap,
    quarter_start,
    quarterly_alignment_due,
    sell_plan,
)

import paper_trade_common as common
from paper_trade_common import TradeProfile

logger = logging.getLogger(__name__)
NY_TZ = ZoneInfo("America/New_York")

STATE_FILE = Path("logs/paper_trade_momentum_state.json")
LOCK_FILE = Path("logs/paper_trade_momentum.lock")
EVENTS_LOG = "logs/trade_events_momentum.jsonl"
CONFIG_FILE = "config_momentum.yaml"

# Uncertain fates: the order may still be working at the broker.
OPEN_STATUSES = {"unknown", "submitted", "partial_fill_open"}
FILL_STATUSES = {"filled", "partial_fill", "partial_fill_open"}
# A buy refused for buying power is sent once more at this fraction of its
# shares.  The buy is sized at the quote less buying_power_buffer (2%), but
# Alpaca checks a market buy at the far side of the quote and may convert it
# to a limit order with a price collar; how much it adds was not verified,
# and a 5% smaller order clears any such margin up to about 7% in all.
BUY_RETRY_FRACTION = 0.95


def _strategy_factory(config):
    from quant.momentum_strategy import MomentumStrategy
    return MomentumStrategy(config)


# ----------------------------------------------------------------------
# Account reads
# ----------------------------------------------------------------------

def read_margin(broker) -> dict:
    """Alpaca's margin figures, or {} when the broker cannot give them (a
    failed read is logged; sizing then falls back to cash, see buy_size)."""
    fetch = getattr(broker, "get_margin_info", None)
    if fetch is None:
        return {}
    try:
        return dict(fetch() or {})
    except Exception as exc:
        logger.warning("Could not read the account's margin figures: %s", exc)
        return {}


def read_book(broker, params: MomentumParams, margin: Optional[dict] = None) -> tuple[BookView, pd.Series, dict]:
    """``(view, positions, prices)`` from the broker now."""
    equity = float(broker.get_portfolio_value())
    positions = broker.get_positions()
    symbols = sorted(set(positions.index) | {params.symbol})
    prices = broker.get_current_prices(symbols)
    view = assess_book(equity, positions, prices, params, margin)
    return view, positions, prices


def _cash(broker, margin: dict) -> Optional[float]:
    if margin.get("cash") is not None:
        return float(margin["cash"])
    try:
        return float(broker.get_cash())
    except Exception:
        return None


# ----------------------------------------------------------------------
# Schedule and trigger (TradeProfile hooks)
# ----------------------------------------------------------------------

def _ny_date(now: datetime):
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    return now.astimezone(NY_TZ).date()


def scheduled_due(state: dict, now: datetime, params: Optional[MomentumParams] = None) -> Optional[str]:
    """Why a rebalance is due today regardless of the band, or None."""
    params = params or MomentumParams()
    last = state.get("last_rebalance")
    if not last:
        return "first run of the momentum book: switch the account to the ETF"
    if state.get("pending_rebalance"):
        return "an earlier attempt is unfinished"
    if params.quarterly_alignment:
        try:
            last_day = datetime.fromisoformat(str(last)).date()
        except ValueError:
            return "last_rebalance is unreadable; aligning to the target"
        today = _ny_date(now)
        if quarterly_alignment_due(last_day, today):
            return f"quarterly alignment (quarter from {quarter_start(today).isoformat()})"
    return None


def band_trigger(strategy, broker, state: dict) -> Optional[str]:
    """TradeProfile.rebalance_trigger: a holding outside the book, or a gross
    exposure outside the band, makes a rebalance due.  A missing quote or a
    non-positive equity raises, and the runner stands down for the run
    (STAND_DOWN:trigger_failed) rather than guess."""
    params = strategy.params
    margin = read_margin(broker)
    view, _, _ = read_book(broker, params, margin)
    logger.info("Momentum book: %s", view.describe())
    print(f"  Momentum book: {view.describe()}")
    if view.foreign:
        return f"holdings outside the book: {', '.join(sorted(view.foreign))}"
    if view.out_of_band:
        return (
            f"gross exposure {view.gross:.3f}x is outside "
            f"{view.effective_target:.2f}x +/- {view.band:.2f}"
        )
    return None


# ----------------------------------------------------------------------
# Execution (TradeProfile hook)
# ----------------------------------------------------------------------

def _record(result: Order, order: Order) -> dict:
    return {
        "time": datetime.now().isoformat(),
        "symbol": result.symbol,
        "side": result.side,
        "qty": float(getattr(result, "filled_quantity", 0) or 0),
        "requested_qty": float(getattr(result, "requested_quantity", None) or order.quantity),
        "status": result.status,
        "price": result.filled_price,
        "signal_price": result.signal_price,
        "order_id": result.order_id,
        "client_order_id": getattr(result, "client_order_id", ""),
        "reject_reason": result.reject_reason,
    }


def _skipped(symbol: str, side: str, qty: float, price: float, reason: str,
             status: str = "not_submitted") -> dict:
    return {
        "time": datetime.now().isoformat(),
        "symbol": symbol,
        "side": side,
        "qty": 0.0,
        "requested_qty": float(qty),
        "status": status,
        "price": None,
        "signal_price": price,
        "order_id": "",
        "client_order_id": "",
        "reject_reason": reason,
    }


def _flag_unfinished(record: dict):
    """A ``STAND_DOWN:`` marker for an order the broker refused or cancelled
    without a fill.  The cycle's bookkeeping treats a refusal as final and
    the band trigger tries again on the next in-session run, so without the
    marker an account left in cash (the switch's buy refused) would look
    like a quiet green run every time."""
    status = str(record.get("status") or "")
    if status == "rejected":
        kind = "rejected"
    elif status == "cancelled" and float(record.get("qty") or 0) <= 0:
        kind = "unfilled"
    else:
        return
    reason = record.get("reject_reason") or "no reason given"
    logger.error("%s %s %s: %s", record.get("side"), record.get("symbol"), kind, reason)
    print(f"STAND_DOWN:{record.get('side')}_{kind} {record.get('symbol')}: {reason}")


def _buying_power_refusal(record: dict, capped: bool) -> bool:
    """Whether a refused buy is worth one smaller attempt: it was cut to the
    account's buying power, or the broker said buying power."""
    if record.get("status") != "rejected":
        return False
    return capped or "buying power" in str(record.get("reject_reason") or "").lower()


def _wait_for_sells(broker, expected: dict, timeout: float = 15.0) -> bool:
    """Wait until the broker's positions show the filled sells (each symbol
    at or below the quantity expected after them); the purchase is sized on
    the account after the sales, so it must not read a stale book."""
    if not expected:
        return True
    sleep = getattr(broker, "_sleep", time.sleep)
    deadline = time.monotonic() + timeout
    while True:
        positions = broker.get_positions()
        if all(float(positions.get(sym, 0.0) or 0.0) <= qty + 1e-9 for sym, qty in expected.items()):
            return True
        if time.monotonic() >= deadline:
            return False
        sleep(1.0)


def _print_target(banner: str, view: BookView, margin: dict, params: MomentumParams):
    sym = view.symbol
    target_value = view.effective_target * view.equity
    # The holdings outside the book are sold before the buy, so the target is the whole gross.
    shares = int(math.floor(max(0.0, target_value) / view.symbol_price + 1e-9))
    print(f"\n{'=' * 65}")
    print(f"  {banner}  |  Equity: ${view.equity:,.0f}")
    print(f"{'=' * 65}")
    print(f"  {sym:<8} target {view.effective_target * 100:>6.1f}% ${target_value:>11,.0f} "
          f"{shares:>7d} sh @ ${view.symbol_price:,.2f}")
    print(f"  held     {view.symbol_qty:>14.0f} sh  = ${view.symbol_value:>11,.0f}")
    if view.foreign:
        print(f"  outside the book: {len(view.foreign)} holding(s), ${view.other_value:,.0f} "
              f"({', '.join(sorted(view.foreign))})")
    print(f"  {view.describe()}")
    power = available_buying_power(margin)
    cap = overnight_gross_cap(margin)
    print(
        "  account: multiplier "
        + (f"{margin['multiplier']:g}" if margin.get("multiplier") is not None else "unknown")
        + (f", overnight limit {cap:g}x" if cap is not None else "")
        + (f", buying power ${power:,.0f}" if power is not None else ", buying power unknown")
    )
    if view.effective_target < params.gross_target - 1e-9:
        print(f"  ** the account cannot carry {params.gross_target:.2f}x overnight; "
              f"aiming at {view.effective_target:.2f}x **")
    print(f"{'=' * 65}")


def run_momentum_rebalance(
    strategy,
    broker,
    config: dict,
    dry_run: bool = False,
    banner: str = "MOMENTUM TARGET",
    exec_logger_cls=None,
    order_result_callback: Optional[Callable[[dict], None]] = None,
    batch_id: str = "",
    events_log: str = EVENTS_LOG,
    target_callback: Optional[Callable[[pd.Series], None]] = None,
    sell_settle_timeout: float = 15.0,
    **_unused,
):
    """Bring the account to the momentum book's target, sells before buys.

    Same contract as paper_trade_common.run_rebalance: ``(None, None)`` when
    nothing was attempted (market closed, missing quotes, too little of the
    session left), ``(None, target)`` for a dry run, ``([], target)`` when
    the book is already at its target, else the trade records.  The resumed
    target of an unfinished attempt is not used: the target is always the
    configured gross of the equity the broker reports now.
    """
    params: MomentumParams = strategy.params
    sym = params.symbol
    exec_log = (exec_logger_cls or ExecutionLogger)(events_log)

    if not dry_run and hasattr(broker, "is_market_open") and not broker.is_market_open():
        logger.error("Market is closed (holiday or off-hours) — aborting rebalance "
                     "instead of queueing orders for the next open.")
        return None, None

    margin = read_margin(broker)
    try:
        view, positions, prices = read_book(broker, params, margin)
    except ValueError as exc:
        logger.error("Rebalance aborted: %s", exc)
        print("STAND_DOWN:quotes_unavailable")
        return None, None

    target_weights = pd.Series({sym: view.effective_target}, dtype=float)
    _print_target(banner, view, margin, params)
    if view.effective_target < params.gross_target - 1e-9:
        logger.warning("Account cannot carry %.2fx overnight; aiming at %.2fx",
                       params.gross_target, view.effective_target)
        print(f"GROSS_CAPPED: account limit {view.effective_target:.2f}x")
    if target_callback is not None:
        target_callback(target_weights)

    # The kill-switch: on a day already down by more than the limit, nothing
    # that adds exposure goes out.  Sales still do: on a levered book a bad
    # day raises the gross exposure, and selling is what brings it down.
    buy_block = ""
    if hasattr(broker, "get_daily_pnl"):
        daily_pnl = broker.get_daily_pnl()
        if daily_pnl is not None:
            checker = PreTradeCheck(SafetyConfig.from_config(config))
            ok, reason = checker.check_daily_loss_limit(
                unrealised_pnl=daily_pnl, equity=view.equity - float(daily_pnl),
            )
            if not ok:
                buy_block = f"daily loss limit: {reason}"
                logger.error("Purchases held back today (%s); sales still allowed", reason)

    min_usd, min_fraction = common.min_trade_settings(config)
    floor = min_trade_notional(view.equity, min_usd, min_fraction)
    sells = sell_plan(view, floor)

    # What the target asks to buy once the sales have filled at today's
    # quotes (sell_plan sells every holding outside the book in full).  The
    # live purchase is sized again after the sales, from the account as it
    # then is and within its buying power; this figure is not cut by it.
    sold_value = sum(q * float(prices[s]) for s, q, _ in sells)
    trimmed = sum(q for s, q, _ in sells if s == sym)
    preview = buy_size(
        replace(
            view,
            other_value=0.0,
            foreign={},
            symbol_qty=view.symbol_qty - trimmed,
            symbol_value=view.symbol_value - trimmed * view.symbol_price,
        ),
        None, params, floor, cash_fallback=float("inf"),
    )

    print(f"\n  TRADES TO EXECUTE (sells first; the buy is sized after they fill):")
    print(f"  {'-' * 50}")
    for s, q, why in sells:
        print(f"  SELL {s:<8} {q:>8.0f} shares (~${q * float(prices[s]):>11,.0f})  {why}")
    if preview.shares > 0:
        print(f"  BUY  {sym:<8} ~{preview.shares:>7d} shares (~${preview.value:>11,.0f})  "
              f"to {view.effective_target:.2f}x")
    print(f"  {'-' * 50}")
    print(f"  Sells ~${sold_value:,.0f}, buy ~${preview.value:,.0f} "
          "(live: sized after the sells fill, within the buying power then)")
    if buy_block and preview.shares > 0:
        print(f"  ** {buy_block}: the buy would be held back **")

    if dry_run:
        print("\n  ** DRY RUN - no orders submitted **\n")
        return None, target_weights

    if not sells and preview.shares <= 0:
        print("\n  No trades needed - book already at target.")
        return [], target_weights

    # Same late-session guard as the other books (see run_rebalance).
    close_reason = ""
    if hasattr(broker, "is_market_open") and not broker.is_market_open():
        close_reason = "the market closed while the target was computed"
    elif hasattr(broker, "minutes_to_close"):
        left = broker.minutes_to_close()
        floor_minutes = common.min_minutes_to_close(config)
        if isinstance(left, (int, float)) and math.isfinite(left) and left < floor_minutes:
            close_reason = f"{left:.1f} minute(s) of the session left (minimum {floor_minutes:g})"
    if close_reason:
        logger.error("Rebalance not started: %s", close_reason)
        print("STAND_DOWN:near_close")
        return None, None

    adv_map = strategy.data.fetch_adv(sorted({s for s, _, _ in sells} | {sym}))
    exec_log.log_rebalance_start(view.equity, len(sells) + (1 if preview.shares > 0 else 0))
    print("\n  Executing trades...")

    filled: list[dict] = []
    n_filled = n_rejected = n_not_submitted = 0
    value_traded = 0.0

    def checkpoint(record: dict):
        filled.append(record)
        if order_result_callback is not None:
            order_result_callback(record)

    # Phase 1: sales.
    halt = ""
    expected_after: dict[str, float] = {}
    for index, (s, q, why) in enumerate(sells):
        order = Order(symbol=s, side="sell", quantity=q, order_type="market",
                      signal_price=float(prices[s]), batch=batch_id)
        result = broker.submit_order(order, avg_daily_volume=adv_map.get(s))
        record = _record(result, order)
        checkpoint(record)
        got = float(record["qty"] or 0)
        if got > 0:
            n_filled += 1
            value_traded += got * float(result.filled_price or 0)
            expected_after[s] = float(positions.get(s, 0.0)) - got
        if result.status == "rejected":
            n_rejected += 1
        _flag_unfinished(record)
        if result.status in OPEN_STATUSES:
            halt = (f"sell {s} finished with status {result.status!r} and may still be "
                    "working at the broker")
            for s2, q2, _ in sells[index + 1:]:
                checkpoint(_skipped(s2, "sell", q2, float(prices[s2]), halt))
                n_not_submitted += 1
            break

    # Phase 2: the purchase, sized on the account after the sales.
    buy_status = ""
    if halt:
        logger.error("Buy phase skipped: %s", halt)
        if preview.shares > 0:
            checkpoint(_skipped(sym, "buy", preview.shares, view.symbol_price, halt))
            n_not_submitted += 1
    else:
        if expected_after and not _wait_for_sells(broker, expected_after, sell_settle_timeout):
            halt = "the broker's positions did not show the filled sells in time"
        if halt:
            logger.error("Buy phase skipped: %s", halt)
            if preview.shares > 0:
                checkpoint(_skipped(sym, "buy", preview.shares, view.symbol_price, halt))
                n_not_submitted += 1
        else:
            margin_after = read_margin(broker)
            try:
                after, _, _ = read_book(broker, params, margin_after)
            except ValueError as exc:
                after = None
                logger.error("Buy phase skipped: %s", exc)
                if preview.shares > 0:
                    checkpoint(_skipped(sym, "buy", preview.shares, view.symbol_price,
                                        f"account unreadable after the sales: {exc}"))
                    n_not_submitted += 1
            if after is not None:
                plan = buy_size(after, margin_after, params, floor,
                                cash_fallback=_cash(broker, margin_after))
                logger.info(
                    "After the sales: %s; buy %d sh ($%.0f of $%.0f wanted)",
                    after.describe(), plan.shares, plan.value, plan.wanted_value,
                )
                if plan.capped:
                    reached = (after.long_value + plan.value) / after.equity
                    logger.warning(
                        "%.2fx is not affordable now (%s): buying $%.0f, gross %.2fx",
                        after.effective_target, plan.cap_reason, plan.value, reached,
                    )
                    print(f"GROSS_CAPPED: {plan.cap_reason}; buying ${plan.value:,.0f} of "
                          f"${plan.wanted_value:,.0f}, gross about {reached:.2f}x")
                if plan.shares > 0 and buy_block:
                    checkpoint(_skipped(sym, "buy", plan.shares, after.symbol_price, buy_block))
                    n_not_submitted += 1
                    print("STAND_DOWN:daily_loss_limit")
                elif plan.shares > 0:
                    shares = plan.shares
                    for attempt in (1, 2):
                        order = Order(symbol=sym, side="buy", quantity=shares,
                                      order_type="market", signal_price=after.symbol_price,
                                      batch=batch_id)
                        result = broker.submit_order(order, avg_daily_volume=adv_map.get(sym))
                        record = _record(result, order)
                        checkpoint(record)
                        buy_status = result.status
                        got = float(record["qty"] or 0)
                        if got > 0:
                            n_filled += 1
                            value_traded += got * float(result.filled_price or 0)
                        if result.status == "rejected":
                            n_rejected += 1
                        smaller = int(math.floor(shares * BUY_RETRY_FRACTION))
                        if (attempt == 1 and _buying_power_refusal(record, plan.capped)
                                and smaller > 0 and smaller * after.symbol_price >= floor):
                            # A different quantity is a different client order id,
                            # so the retry cannot be matched to the refusal.
                            logger.warning(
                                "Buy of %d %s refused (%s); trying %d once",
                                shares, sym, record["reject_reason"], smaller,
                            )
                            shares = smaller
                            continue
                        break
                    _flag_unfinished(record)

    exec_log.log_rebalance_complete(n_filled, n_rejected, value_traded)
    print(f"\n  Results: {n_filled} filled, {n_rejected} rejected, "
          f"{n_not_submitted} not submitted, ${value_traded:,.0f} traded"
          + (f" (buy {buy_status})" if buy_status else ""))
    return filled, target_weights


# ----------------------------------------------------------------------
# Profile and the thin wrappers tests and operators patch
# ----------------------------------------------------------------------

def _scheduled_due(state: dict, now: datetime) -> Optional[str]:
    from quant.utils.config import load_config
    return scheduled_due(state, now, MomentumParams.from_config(load_config(CONFIG_FILE)))


PROFILE = TradeProfile(
    name="momentum",
    description="Momentum-book paper trading with Alpaca (SPMO at a fixed gross)",
    status_banner="MOMENTUM PAPER TRADING STATUS",
    portfolio_banner="MOMENTUM TARGET",
    state_file=STATE_FILE,
    lock_file=LOCK_FILE,
    log_prefix="paper_trade_momentum",
    strategy_factory=_strategy_factory,
    api_key_env="ALPACA_MOMENTUM_API_KEY",
    secret_key_env="ALPACA_MOMENTUM_SECRET_KEY",
    config_file=CONFIG_FILE,
    events_log=EVENTS_LOG,
    rebalance_trigger=band_trigger,
    scheduled_due=_scheduled_due,
    execute_rebalance=run_momentum_rebalance,
    drawdown_gate=False,
)


def load_state() -> dict:
    return common.load_state(STATE_FILE)


def save_state(state: dict):
    common.save_state(STATE_FILE, state)


def show_status(broker):
    common.show_status(broker, PROFILE.status_banner)


def main():
    common.run_main(PROFILE)


if __name__ == "__main__":
    main()
