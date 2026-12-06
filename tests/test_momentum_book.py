"""The momentum book: SPMO at a fixed gross exposure, offline.

Covers the pure sizing and schedule rules (quant/momentum_strategy.py), the
runner's hooks and the two-phase execution driven end to end through
``paper_trade_common.run_main`` against an in-memory margin broker
(paper_trade_momentum.py), the safety limits scaled by equity, the split
guard on an ETF (reverse splits included), the backtest simulator, the
dashboard's history split, the config validator and the workflows.
"""

import copy
import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

import paper_trade_common as common
import paper_trade_momentum as pm
from paper_trade_common import TradeProfile
from quant.data.corporate_actions import (
    StockSplit,
    UnresolvedCorporateActionError,
    assert_corporate_actions_reconciled,
    classify_split_positions,
    looks_presplit,
)
from quant.execution.broker import Order
from quant.execution.safety import PreTradeCheck, SafetyConfig
from quant.momentum_strategy import (
    MomentumParams,
    MomentumStrategy,
    assess_book,
    band_breached,
    book_start_from_state,
    buy_size,
    effective_target,
    next_quarter_start,
    performance_metrics,
    quarter_start,
    quarterly_alignment_due,
    sell_plan,
    simulate_levered_hold,
    target_shares,
)
from quant.utils.config import load_config, validate_config
from site_common import split_book_history
from tests.test_runner_e2e import FakeBroker, FrozenDatetime, _markers

REPO = Path(__file__).resolve().parents[1]
WORKFLOWS = REPO / ".github" / "workflows"
PARAMS = MomentumParams()           # SPMO, 1.3x, band 0.10, quarterly, 2% buffer
# A Monday in session (15:30 UTC is 10:30 in New York in December).
FROZEN = datetime(2026, 12, 7, 15, 30)


# ----------------------------------------------------------------------
# Sizing, band and schedule
# ----------------------------------------------------------------------

def test_target_shares_follow_equity_and_round_down():
    assert target_shares(100_000, 100.0, 1.3) == 1300
    assert target_shares(87_163.40, 97.31, 1.3) == int(1.3 * 87_163.40 / 97.31)
    # Holdings outside the book count toward the gross.
    assert target_shares(100_000, 100.0, 1.3, other_value=30_000) == 1000
    assert target_shares(100_000, 0.0, 1.3) == 0


def test_assess_book_measures_gross_against_live_equity():
    view = assess_book(
        100_000, pd.Series({"SPMO": 1_200.0, "AAPL": 10.0}), {"SPMO": 100.0, "AAPL": 200.0}, PARAMS,
        {"multiplier": 4.0},
    )
    assert view.symbol_value == 120_000 and view.other_value == 2_000
    assert view.gross == pytest.approx(1.22)
    assert view.foreign == {"AAPL": 10.0}
    assert view.effective_target == pytest.approx(1.3)
    assert not view.out_of_band
    with pytest.raises(ValueError, match="quote"):
        assess_book(100_000, pd.Series({"SPMO": 1.0}), {}, PARAMS)
    with pytest.raises(ValueError, match="positive"):
        assess_book(0, pd.Series(dtype=float), {"SPMO": 100.0}, PARAMS)


@pytest.mark.parametrize("gross, inside", [
    (1.3, True), (1.2, True), (1.4, True), (1.1999, False), (1.4001, False), (0.0, False),
])
def test_band_is_inclusive_of_its_edges(gross, inside):
    assert band_breached(gross, 1.3, 0.10) is (not inside)


@pytest.mark.parametrize("margin, expected", [
    ({"multiplier": 4.0}, 1.3),      # day-trading account: overnight still Reg-T 2x
    ({"multiplier": 2.0}, 1.3),
    ({"multiplier": 1.0}, 0.98),     # cash account: 1x less the buffer
    ({}, 1.3),                       # unknown: the configured target
])
def test_effective_target_respects_the_account_multiplier(margin, expected):
    assert effective_target(PARAMS, margin) == pytest.approx(expected)


def test_quarterly_alignment_is_owed_from_the_quarters_first_session_until_done():
    assert quarter_start(date(2027, 2, 15)) == date(2027, 1, 1)
    assert next_quarter_start(date(2026, 12, 7)) == date(2027, 1, 1)
    assert next_quarter_start(date(2027, 5, 1)) == date(2027, 7, 1)
    assert quarterly_alignment_due(date(2026, 12, 10), date(2027, 1, 4))
    assert quarterly_alignment_due(date(2026, 12, 10), date(2027, 1, 8))      # a missed first session
    assert not quarterly_alignment_due(date(2027, 1, 4), date(2027, 1, 8))    # already traded this quarter
    assert not quarterly_alignment_due(date(2026, 12, 10), date(2026, 12, 31))
    assert quarterly_alignment_due(None, date(2026, 12, 31))


def test_scheduled_due_reasons():
    utc = timezone.utc
    assert "first run" in pm.scheduled_due({"last_rebalance": None}, datetime(2026, 12, 7, 15, tzinfo=utc))
    pending = {"last_rebalance": "2026-12-07T15:00:00", "pending_rebalance": {"attempts": 1}}
    assert "unfinished" in pm.scheduled_due(pending, datetime(2026, 12, 8, 15, tzinfo=utc))
    state = {"last_rebalance": "2026-12-07T15:00:00"}
    assert pm.scheduled_due(state, datetime(2026, 12, 31, 15, tzinfo=utc)) is None
    assert "quarterly" in pm.scheduled_due(state, datetime(2027, 1, 4, 15, tzinfo=utc))
    # 2027-01-01 03:00 UTC is still 2026-12-31 in New York.
    assert pm.scheduled_due(state, datetime(2027, 1, 1, 3, tzinfo=utc)) is None
    off = MomentumParams(quarterly_alignment=False)
    assert pm.scheduled_due(state, datetime(2027, 1, 4, 15, tzinfo=utc), off) is None


def test_sell_plan_exits_every_foreign_holding_and_trims_the_excess():
    view = assess_book(100_000, pd.Series({"SPMO": 1_500.0, "AAPL": 5.0}),
                       {"SPMO": 100.0, "AAPL": 200.0}, PARAMS, {"multiplier": 4.0})
    sells = sell_plan(view, floor=300)
    assert sells == [("AAPL", 5.0, "outside the book"), ("SPMO", 200.0, "above the target")]
    # An excess under the floor is not traded.
    small = assess_book(100_000, pd.Series({"SPMO": 1_302.0}), {"SPMO": 100.0}, PARAMS)
    assert sell_plan(small, floor=300) == []


def test_buy_size_is_cut_to_buying_power_and_the_overnight_limit():
    view = assess_book(100_000, pd.Series(dtype=float), {"SPMO": 100.0}, PARAMS, {"multiplier": 4.0})
    plan = buy_size(view, {"multiplier": 4.0, "buying_power": 400_000, "regt_buying_power": 200_000},
                    PARAMS, floor=300)
    assert (plan.shares, plan.capped) == (1300, False)
    tight = buy_size(view, {"multiplier": 4.0, "buying_power": 400_000, "regt_buying_power": 90_000},
                     PARAMS, floor=300)
    assert tight.capped and tight.shares == int(90_000 * 0.98 / 100)
    assert "buying power" in tight.cap_reason
    # No buying-power figure: cash only, never levered blind.
    blind = buy_size(view, {}, PARAMS, floor=300, cash_fallback=50_000)
    assert blind.capped and blind.shares == int(50_000 * 0.98 / 100)
    # A shortfall under the floor buys nothing.
    near = assess_book(100_000, pd.Series({"SPMO": 1_298.0}), {"SPMO": 100.0}, PARAMS)
    assert buy_size(near, {"multiplier": 4.0, "buying_power": 1e6}, PARAMS, floor=300).shares == 0


# ----------------------------------------------------------------------
# End to end through run_main
# ----------------------------------------------------------------------

class MarginBroker(FakeBroker):
    """FakeBroker with Alpaca's margin figures: Reg-T buying power is
    2 x (equity - 50% of the long value), computed on the book as it is
    when asked, so a purchase sized before the sales would see the smaller
    figure.  ``multiplier`` 1 is a cash account (buying power = cash);
    ``buying_power`` fixes both figures instead."""

    def __init__(self, prices, *, multiplier=4.0, buying_power=None, **kwargs):
        super().__init__(prices, **kwargs)
        self.multiplier = multiplier
        self.fixed_buying_power = buying_power
        self.margin_reads: list[dict] = []

    def get_margin_info(self):
        equity = self.get_portfolio_value()
        lmv = sum(q * self.prices[s] for s, q in self.positions.items())
        if self.fixed_buying_power is not None:
            bp = regt = float(self.fixed_buying_power)
        elif self.multiplier < 2:
            bp = regt = max(0.0, self.cash)
        else:
            regt = max(0.0, 2.0 * (equity - 0.5 * lmv))
            bp = regt
        self.margin_reads.append(dict(self.positions))
        return {
            "equity": equity, "last_equity": equity - self.daily_pnl, "cash": self.cash,
            "buying_power": bp, "regt_buying_power": regt, "multiplier": self.multiplier,
            "long_market_value": lmv,
        }

    def assert_corporate_actions_reconciled(self):
        # FakeBroker's guard dates itself at its own module's frozen day.
        self.corporate_action_checks += 1
        if not self.splits:
            return {}
        records = self.entry_record_lookup() if self.entry_record_lookup else {}
        return assert_corporate_actions_reconciled(
            self.get_position_details(), as_of=FrozenDatetime.frozen.date(),
            extra_splits=self.splits, entry_prices=records.get("entry_prices"),
            entry_dates=records.get("entry_dates"), reconciled=records.get("split_reconciled"),
        )

    def gross(self):
        lmv = sum(q * self.prices[s] for s, q in self.positions.items())
        return lmv / self.get_portfolio_value()


@pytest.fixture
def book(tmp_path, monkeypatch):
    """The momentum book's files under tmp_path and a way to run it."""
    monkeypatch.chdir(tmp_path)
    cfg_path = tmp_path / "config_momentum.yaml"
    cfg_path.write_text((REPO / "config_momentum.yaml").read_text())
    config = load_config(cfg_path)
    strategy = MomentumStrategy(config)
    # No network: the liquidity lookup and the split lookup are stubbed.
    strategy.data = SimpleNamespace(
        fetch_adv=lambda symbols, window=30: {},
        fetch_recent_splits=lambda symbols, lookback_days=90: {},
        benchmark="SPY", symbols=["SPMO"],
    )
    state_file = tmp_path / "logs" / "state.json"
    events = tmp_path / "logs" / "events.jsonl"

    def profile():
        return TradeProfile(
            name="momentum-e2e", description="momentum e2e", status_banner="MOM STATUS",
            portfolio_banner="MOM TARGET", state_file=state_file,
            lock_file=tmp_path / "logs" / "mom.lock", log_prefix="mom",
            strategy_factory=lambda cfg: strategy,
            api_key_env="MOM_KEY", secret_key_env="MOM_SECRET",
            config_file=str(cfg_path), events_log=str(events),
            rebalance_trigger=pm.band_trigger,
            scheduled_due=lambda state, now: pm.scheduled_due(state, now, strategy.params),
            execute_rebalance=pm.run_momentum_rebalance,
            drawdown_gate=False,
        )

    def run(broker, *, now=FROZEN, argv=()):
        FrozenDatetime.frozen = now
        monkeypatch.setattr(common, "datetime", FrozenDatetime)
        monkeypatch.setattr(pm, "datetime", FrozenDatetime)
        monkeypatch.setattr(common, "setup_logging", lambda prefix: None)
        monkeypatch.setattr("quant.execution.alpaca_broker.AlpacaBroker", broker.construct)
        monkeypatch.setattr(sys, "argv", ["paper_trade_momentum.py", *argv])
        common.run_main(profile())

    def state():
        return json.loads(state_file.read_text())

    def write_state(value):
        common.save_state(state_file, value)

    return SimpleNamespace(run=run, state=state, write_state=write_state, config=config,
                           strategy=strategy, state_file=state_file)


EARNINGS_BOOK = {"AAAA": 300.0, "BBBB": 500.0, "CCCC": 1_000.0}   # 30k + 25k + 45k = 100k
QUOTES = {"AAAA": 100.0, "BBBB": 50.0, "CCCC": 45.0, "SPMO": 100.0}


def _switch_broker(**kwargs):
    return MarginBroker(QUOTES, cash=0.0, positions=dict(EARNINGS_BOOK), **kwargs)


def test_profile_wires_the_momentum_hooks():
    p = pm.PROFILE
    assert p.drawdown_gate is False
    assert p.execute_rebalance is pm.run_momentum_rebalance
    assert p.rebalance_trigger is pm.band_trigger
    assert p.scheduled_due is not None
    assert str(p.state_file) == "logs/paper_trade_momentum_state.json"
    assert p.events_log == "logs/trade_events_momentum.jsonl"
    assert p.config_file == "config_momentum.yaml"
    # The earnings book's files are not reused.
    assert "earnings" not in str(p.state_file) and "earnings" not in p.events_log


def test_first_run_switches_sells_first_then_buys_on_the_freed_buying_power(book, capsys):
    broker = _switch_broker()
    book.run(broker)

    sides = [(o.side, o.symbol) for o in broker.submitted]
    assert sides == [("sell", "AAAA"), ("sell", "BBBB"), ("sell", "CCCC"), ("buy", "SPMO")]
    # Before the sales Reg-T buying power was 2 x (100k - 50k) = 100k, which
    # caps a purchase at 0.98x; sized after them it is 200k and 1.3x fits.
    assert broker.margin_reads[-1] == {}
    [buy] = [o for o in broker.submitted if o.side == "buy"]
    assert buy.quantity == 1300
    assert broker.positions == {"SPMO": 1300.0}
    assert broker.gross() == pytest.approx(1.3)
    assert broker.cash == pytest.approx(-30_000.0)

    out = capsys.readouterr().out
    assert "GROSS_CAPPED" not in out
    assert _markers(out) == []
    state = book.state()
    assert state["last_rebalance"] == FROZEN.isoformat()
    assert "pending_rebalance" not in state
    [batch] = state["trade_history"]
    assert batch["completed"] is True
    assert [t["symbol"] for t in batch["trades"]] == ["AAAA", "BBBB", "CCCC", "SPMO"]
    assert state["entry_prices"] == {"SPMO": 100.0}
    # No drawdown gate: no equity snapshot, no peak.
    assert "equity_history" not in state and "peak_equity" not in state
    assert book_start_from_state(state) == FROZEN.date().isoformat()


def test_a_cash_account_buys_what_it_can_with_a_warning(book, capsys):
    broker = _switch_broker(multiplier=1.0)
    book.run(broker)
    out = capsys.readouterr().out
    assert "GROSS_CAPPED" in out
    [buy] = [o for o in broker.submitted if o.side == "buy"]
    assert buy.quantity == int(0.98 * 100_000 / 100.0)
    assert broker.gross() == pytest.approx(0.98)
    state = book.state()
    assert state["trade_history"][-1]["completed"] is True   # capped, not failed


def test_short_buying_power_caps_the_buy_without_failing(book, capsys):
    broker = _switch_broker(buying_power=60_000.0)
    book.run(broker)
    out = capsys.readouterr().out
    assert "GROSS_CAPPED: buying power $60,000" in out
    [buy] = [o for o in broker.submitted if o.side == "buy"]
    assert buy.quantity == int(60_000 * 0.98 / 100.0)
    assert book.state()["trade_history"][-1]["completed"] is True


def test_an_uncertain_sell_holds_the_buy_back_and_keeps_the_switch_pending(book, capsys):
    broker = _switch_broker()
    broker.fail_once["BBBB"] = "unknown"
    book.run(broker)
    assert [(o.side, o.symbol) for o in broker.submitted] == [("sell", "AAAA"), ("sell", "BBBB")]
    state = book.state()
    assert state["pending_rebalance"]["status"] == "incomplete"
    statuses = {(t["symbol"], t["side"]): t["status"] for t in state["pending_rebalance"]["trades"]}
    assert statuses[("CCCC", "sell")] == "not_submitted"
    assert statuses[("SPMO", "buy")] == "not_submitted"
    assert state["last_rebalance"] is None

    # The next run finishes the switch.
    broker.submitted.clear()
    book.run(broker, now=FROZEN + timedelta(hours=2))
    assert [o.side for o in broker.submitted][-1] == "buy"
    assert set(broker.positions) == {"SPMO"}
    assert "pending_rebalance" not in book.state()


class BuyingPowerCheckBroker(MarginBroker):
    """Refuses a buy whose value at ``markup`` over the quote exceeds the
    buying power, as a broker that checks a market buy at the far side of
    the quote plus a price collar might (the size of Alpaca's is unknown)."""

    def __init__(self, *args, markup=0.03, **kwargs):
        super().__init__(*args, **kwargs)
        self.markup = markup

    def submit_order(self, order, avg_daily_volume=None):
        if order.side == "buy":
            power = self.get_margin_info()["buying_power"]
            if order.quantity * self.prices[order.symbol] * (1 + self.markup) > power:
                self.submitted.append(order)
                order.status = "rejected"
                order.reject_reason = "insufficient buying power"
                return order
        return super().submit_order(order, avg_daily_volume)


def test_a_capped_buy_refused_for_buying_power_is_retried_smaller(book, capsys):
    broker = BuyingPowerCheckBroker(QUOTES, cash=0.0, positions=dict(EARNINGS_BOOK),
                                    buying_power=60_000.0)
    book.run(broker)
    # 588 shares is 98% of the buying power at the quote, 101% at a 3% markup.
    assert [o.quantity for o in broker.submitted if o.side == "buy"] == [588, 558]
    assert broker.positions == {"SPMO": 558.0}
    out = capsys.readouterr().out
    assert "GROSS_CAPPED" in out
    assert _markers(out) == []          # it got through: nothing to flag
    batch = book.state()["trade_history"][-1]
    assert batch["completed"] is True
    assert [t["status"] for t in batch["trades"] if t["side"] == "buy"] == ["rejected", "filled"]


def test_a_refused_buy_is_flagged_and_the_band_tries_again(book, capsys):
    broker = _switch_broker()
    broker.fail_once["SPMO"] = "rejected"
    book.run(broker)
    out = capsys.readouterr().out
    # The account sold everything and holds cash: the run must not be quiet.
    assert _markers(out) == ["STAND_DOWN:buy_rejected"]
    assert broker.positions == {}
    # Not cut to the buying power and no buying-power reason: no retry.
    assert [o.quantity for o in broker.submitted if o.side == "buy"] == [1300]
    assert book.state()["last_rebalance"] == FROZEN.isoformat()

    # The refusal closed the cycle; the band trigger buys on the next run.
    broker.submitted.clear()
    book.run(broker, now=FROZEN + timedelta(hours=2))
    out = capsys.readouterr().out
    assert _markers(out) == []
    assert [(o.side, o.quantity) for o in broker.submitted] == [("buy", 1300)]
    assert broker.positions == {"SPMO": 1300.0}


def test_a_buy_cancelled_unfilled_is_flagged_and_stays_pending(book, capsys):
    broker = _switch_broker()
    broker.fail_once["SPMO"] = "cancelled"
    book.run(broker)
    assert _markers(capsys.readouterr().out) == ["STAND_DOWN:buy_unfilled"]
    state = book.state()
    assert state["last_rebalance"] is None
    assert state["pending_rebalance"]["status"] == "incomplete"


def test_a_refused_sell_is_flagged_and_the_buy_still_sized_after_it(book, capsys):
    broker = _switch_broker()
    broker.fail_once["BBBB"] = "rejected"
    book.run(broker)
    assert _markers(capsys.readouterr().out) == ["STAND_DOWN:sell_rejected"]
    # BBBB (25k) stays; the buy brings the gross to 1.3x with it counted.
    assert broker.positions == {"BBBB": 500.0, "SPMO": 1050.0}


def _held_book(price=100.0, shares=1300.0, cash=-30_000.0, **kwargs):
    return MarginBroker({"SPMO": price}, cash=cash, positions={"SPMO": shares}, **kwargs)


def _after_switch(book, day=FROZEN):
    book.write_state({
        "last_rebalance": day.replace(hour=15).isoformat(), "trade_history": [],
        "entry_prices": {"SPMO": 100.0}, "entry_dates": {"SPMO": day.date().isoformat()},
    })


def test_inside_the_band_nothing_trades(book, capsys):
    _after_switch(book, FROZEN - timedelta(days=3))
    broker = _held_book(price=104.0)            # gross 1.3*104/(135.2-30) = 1.285
    book.run(broker)
    assert broker.submitted == []
    out = capsys.readouterr().out
    assert "Not time to rebalance yet" in out
    assert _markers(out) == []


def test_outside_the_band_the_book_is_brought_back_to_target(book, capsys):
    _after_switch(book, FROZEN - timedelta(days=3))
    broker = _held_book(price=80.0)             # equity 74k, gross 104k/74k = 1.405
    assert broker.gross() > 1.4
    book.run(broker)
    [sell] = broker.submitted
    assert (sell.side, sell.symbol) == ("sell", "SPMO")
    assert broker.gross() == pytest.approx(1.3, abs=0.002)
    assert book.state()["last_rebalance"] == FROZEN.isoformat()


def test_a_rally_out_of_the_band_buys_back_up(book):
    _after_switch(book, FROZEN - timedelta(days=3))
    broker = _held_book(price=140.0)            # equity 152k, gross 182k/152k = 1.197
    book.run(broker)
    [buy] = broker.submitted
    assert buy.side == "buy"
    assert broker.gross() == pytest.approx(1.3, abs=0.002)


def test_the_first_session_of_a_quarter_aligns_inside_the_band(book):
    _after_switch(book, datetime(2026, 12, 10, 15))
    broker = _held_book(price=104.0)            # inside the band
    book.run(broker, now=datetime(2027, 1, 4, 15, 30))
    [buy] = broker.submitted
    assert buy.side == "buy"
    assert broker.gross() == pytest.approx(1.3, abs=0.002)
    # Done for the quarter: a later run in January is quiet.
    broker.submitted.clear()
    book.run(broker, now=datetime(2027, 1, 6, 15, 30))
    assert broker.submitted == []


def test_the_daily_loss_limit_holds_purchases_back_but_lets_sales_through(book, capsys):
    broker = _switch_broker()
    broker.daily_pnl = -9_000.0                 # 9% of the day's opening 109k > 8%
    book.run(broker)
    out = capsys.readouterr().out
    assert "STAND_DOWN:daily_loss_limit" in _markers(out)
    assert [o.side for o in broker.submitted] == ["sell", "sell", "sell"]
    state = book.state()
    assert state["pending_rebalance"]["trades"][-1]["status"] == "not_submitted"


def test_no_drawdown_gate_even_far_below_the_peak(book, capsys):
    book.write_state({
        "last_rebalance": None, "trade_history": [],
        "equity_history": {"2026-11-01": 250_000.0}, "peak_equity": 250_000.0,
    })
    broker = _switch_broker()
    book.run(broker)
    out = capsys.readouterr().out
    assert "drawdown_gate" not in out
    assert [o.side for o in broker.submitted][-1] == "buy"


def test_a_dry_run_previews_the_switch_without_orders(book, capsys):
    broker = _switch_broker()
    book.run(broker, argv=("--dry-run", "--force"))
    assert broker.submitted == []
    out = capsys.readouterr().out
    assert "SELL AAAA" in out and "BUY  SPMO" in out and "DRY RUN" in out
    assert not book.state_file.exists()


# ----------------------------------------------------------------------
# Safety limits scaled by equity
# ----------------------------------------------------------------------

def _order(side, qty, symbol="SPMO"):
    return Order(symbol=symbol, side=side, quantity=qty, order_type="market")


def test_momentum_safety_lets_the_switch_through_and_blocks_a_sizing_error():
    safety = SafetyConfig.from_config(load_config(REPO / "config_momentum.yaml"))
    equity = 87_000.0
    assert safety.single_order_limit(equity) == pytest.approx(1.5 * equity)
    checker = PreTradeCheck(safety)
    ok, _ = checker.validate(_order("buy", 1_150), 100.0, equity, {})           # 1.32x
    assert ok
    ok, reason = checker.validate(_order("buy", 1_400), 100.0, equity, {})      # 1.61x
    assert not ok and "exceeds max" in reason
    # A split left unreconciled would turn the same dollars into 25x the shares.
    ok, _ = checker.validate(_order("buy", 1_150 * 25), 4.0, equity, {})
    assert not ok


def test_daily_loss_limit_is_a_fraction_of_the_opening_equity():
    safety = SafetyConfig(max_daily_loss=1_000_000, max_daily_loss_fraction=0.08)
    checker = PreTradeCheck(safety)
    assert checker.check_daily_loss_limit(-7_000, equity=100_000)[0]
    assert not checker.check_daily_loss_limit(-8_500, equity=100_000)[0]
    # Without an equity the dollar limit stands alone.
    assert checker.check_daily_loss_limit(-8_500)[0]


def test_scaled_limits_only_tighten_and_the_other_books_are_unchanged():
    loose = SafetyConfig(max_single_order_value=50_000, max_single_order_equity_multiple=10.0)
    assert loose.single_order_limit(100_000) == 50_000
    for name in ("config.yaml", "config_earnings.yaml"):
        safety = SafetyConfig.from_config(load_config(REPO / name))
        assert safety.max_single_order_equity_multiple is None
        assert safety.single_order_limit(100_000) == safety.max_single_order_value
        assert safety.daily_loss_limit(100_000) == safety.max_daily_loss
    with pytest.raises(ValueError):
        SafetyConfig(max_position_pct_of_portfolio=2.5)
    with pytest.raises(ValueError):
        SafetyConfig(max_daily_loss_fraction=1.2)
    SafetyConfig(max_position_pct_of_portfolio=1.5)


# ----------------------------------------------------------------------
# Split guard on the ETF
# ----------------------------------------------------------------------

AS_OF = date(2026, 12, 7)
SPLIT_DAY = date(2026, 11, 20)


def _etf_split(ratio):
    return {"SPMO": StockSplit("SPMO", ratio, SPLIT_DAY, SPLIT_DAY)}


RECORDS = {"entry_prices": {"SPMO": 100.0}, "entry_dates": {"SPMO": "2026-11-02"}}


@pytest.mark.parametrize("ratio", [2.0, 3.0, 0.5, 0.25, 0.1])
def test_stale_etf_units_fail_closed_for_splits_and_reverse_splits(ratio):
    stale = [{"symbol": "SPMO", "qty": 1300.0, "avg_entry_price": 100.0, "current_price": 100.0 / ratio}]
    with pytest.raises(UnresolvedCorporateActionError, match="SPMO"):
        assert_corporate_actions_reconciled(stale, as_of=AS_OF, extra_splits=_etf_split(ratio), **RECORDS)
    # Without the runner's records the price-scale test catches it too.
    with pytest.raises(UnresolvedCorporateActionError):
        assert_corporate_actions_reconciled(stale, as_of=AS_OF, extra_splits=_etf_split(ratio))


@pytest.mark.parametrize("ratio", [2.0, 0.5, 0.25, 0.1])
@pytest.mark.parametrize("move", [0.8, 1.2])
def test_adjusted_etf_units_pass_and_ask_for_a_rescale(ratio, move):
    adjusted = [{"symbol": "SPMO", "qty": 1300.0 * ratio, "avg_entry_price": 100.0 / ratio,
                 "current_price": 100.0 / ratio * move}]
    unresolved, rescale = classify_split_positions(
        adjusted, as_of=AS_OF, extra_splits=_etf_split(ratio), **RECORDS,
    )
    assert unresolved == [] and list(rescale) == ["SPMO"]
    assert not looks_presplit(100.0 / ratio, 100.0 / ratio * move, ratio)


def test_reverse_split_rescales_the_stop_base_up():
    state = {"entry_prices": {"SPMO": 100.0}}
    common.apply_split_rescales(state, _etf_split(0.25))
    assert state["entry_prices"]["SPMO"] == pytest.approx(400.0)


def test_split_guard_stops_the_momentum_run_before_any_order(book):
    _after_switch(book, datetime(2026, 11, 2, 15))
    # Alpaca left 1:4 reverse-split units: 1300 old shares, quote on the new scale.
    broker = _held_book(price=400.0, cash=-30_000.0)
    broker.avg_entry = {"SPMO": 100.0}
    broker.splits = _etf_split(0.25)
    with pytest.raises(UnresolvedCorporateActionError, match="SPMO"):
        book.run(broker)
    assert broker.submitted == []
    assert broker.corporate_action_checks == 1


def test_split_lookup_reports_reverse_splits(monkeypatch):
    from quant.data import market_data as md

    recent = pd.Timestamp(datetime.now().date() - timedelta(days=10))
    old = pd.Timestamp("2020-01-02")
    splits = {"SPMO": pd.Series([0.25], index=[recent]), "XYZ": pd.Series([4.0], index=[old])}
    monkeypatch.setattr(md.yf, "Ticker", lambda sym: SimpleNamespace(splits=splits.get(sym, pd.Series(dtype=float))))
    data = md.MarketData({"universe": {"symbols": ["SPMO"], "benchmark": "SPY"},
                          "data": {"lookback_years": 1, "frequency": "1d"}})
    found = data.fetch_recent_splits(["SPMO", "XYZ"])
    assert set(found) == {"SPMO"} and found["SPMO"].ratio == 0.25


def test_runner_wires_the_etf_into_the_split_lookup():
    strategy = MomentumStrategy(load_config(REPO / "config_momentum.yaml"))
    assert callable(strategy.data.fetch_recent_splits)
    assert strategy.optimizer.stop_loss_pct == 0.0


# ----------------------------------------------------------------------
# Backtest simulator
# ----------------------------------------------------------------------

def _path(days=900, seed=3, drift=0.0004, vol=0.015, start="2019-01-01"):
    idx = pd.bdate_range(start, periods=days)
    rng = np.random.default_rng(seed)
    return pd.Series(100 * np.exp(np.cumsum(rng.normal(drift, vol, days))), index=idx)


def test_simulator_keeps_gross_in_band_and_aligns_every_quarter():
    prices = _path()
    result = simulate_levered_hold(prices, 1.3, 0.10, cost_bps=10, margin_annual_rate=0.065)
    assert result.gross.max() <= 1.4 + 1e-9 and result.gross.min() >= 1.2 - 1e-9
    quarters = {(d.year, (d.month - 1) // 3) for d in prices.index}
    rebalanced = {(d.year, (d.month - 1) // 3) for d in result.rebalance_dates}
    assert quarters == rebalanced
    # Back to the target, less the trade's own cost (10 bp of the trade).
    for d in result.rebalance_dates[1:]:
        assert result.gross.loc[d] == pytest.approx(1.3, abs=1e-3)
    assert result.interest > 0 and result.costs > 0


def test_simulator_without_alignment_trades_only_on_band_breaches():
    prices = _path()
    result = simulate_levered_hold(prices, 1.3, 0.10, quarterly=False)
    gross = result.gross
    for d in result.rebalance_dates[1:]:
        assert gross.loc[d] == pytest.approx(1.3, abs=1e-3)
    # Every other day the book was left alone, and only a breach moved it.
    traded = set(result.rebalance_dates)
    for prev, day in zip(prices.index[:-1], prices.index[1:]):
        if day in traded:
            drifted = gross.loc[prev] * (prices.loc[day] / prices.loc[prev])
            drifted /= 1 + gross.loc[prev] * (prices.loc[day] / prices.loc[prev] - 1)
            assert band_breached(drifted, 1.3, 0.10)
    assert len(result.rebalance_dates) > 1
    one = simulate_levered_hold(prices, 1.0, float("inf"), quarterly=False, margin_annual_rate=0)
    assert len(one.rebalance_dates) == 1
    assert one.equity.iloc[-1] / one.equity.iloc[0] == pytest.approx(
        prices.iloc[-1] / prices.iloc[0], rel=2e-3)


def test_margin_interest_is_charged_per_calendar_day_on_the_loan():
    flat = pd.Series(100.0, index=pd.bdate_range("2026-01-05", periods=6))   # Mon..Mon
    result = simulate_levered_hold(flat, 1.3, 0.10, quarterly=False, cost_bps=0,
                                   margin_annual_rate=0.072, day_count=360)
    # A 30k loan at 0.02% a calendar day: four one-day gaps and the weekend's
    # three days, each charged on the loan as it stands.
    assert result.interest == pytest.approx(30_000 * ((1 + 0.0002) ** 4 * (1 + 0.0006) - 1), rel=1e-9)


def test_paper_basis_trails_the_dividend_basis():
    econ = _path(days=500)
    paper = econ * np.exp(-0.015 * np.arange(len(econ)) / 252)     # no 1.5% yield
    e = simulate_levered_hold(econ, 1.3, 0.1)
    p = simulate_levered_hold(paper, 1.3, 0.1)
    assert p.equity.iloc[-1] < e.equity.iloc[-1]
    m = performance_metrics(e.equity, 0.04)
    assert set(m) >= {"cagr", "sharpe", "max_drawdown", "calmar", "volatility", "total_return"}
    assert m["max_drawdown"] <= 0


# ----------------------------------------------------------------------
# Dashboard: history split at the switch
# ----------------------------------------------------------------------

def test_split_book_history_starts_the_page_at_the_switch():
    rows = [{"date": d, "equity": e} for d, e in [
        ("2026-10-22", 92_700.0), ("2026-10-23", 94_000.0), ("2026-12-04", 87_163.0),
        ("2026-12-07", 88_000.0), ("2026-12-08", 89_000.0),
    ]]
    spy = [{"date": r["date"], "equity": v} for r, v in zip(rows, [100, 101, 99, 100, 102])]
    full = {"portfolio_history": rows, "spy_history": spy, "account": {"equity": 89_000.0},
            "rebalances": [{"date": "2026-12-07", "trades": []}, {"date": "2026-11-23", "trades": []}]}
    out = split_book_history(full, "2026-12-07")
    assert [r["date"] for r in out["portfolio_history"]] == ["2026-12-04", "2026-12-07", "2026-12-08"]
    assert [r["date"] for r in out["prior"]["portfolio_history"]][-1] == "2026-12-04"
    assert out["spy_history"][0]["equity"] == pytest.approx(87_163.0)
    assert out["spy_history"][-1]["equity"] == pytest.approx(87_163.0 * 102 / 99, abs=0.01)
    assert [r["date"] for r in out["rebalances"]] == ["2026-12-07"]
    assert [r["date"] for r in out["prior"]["rebalances"]] == ["2026-11-23"]
    # Before the switch the page has no curve of its own.
    before = split_book_history(full, None)
    assert before["portfolio_history"] == [] and len(before["prior"]["portfolio_history"]) == 5


def test_book_start_is_the_first_fill():
    state = {"trade_history": [
        {"date": "2026-12-07T15:00:00", "trades": [{"status": "not_submitted", "qty": 0, "time": "2026-12-07T15:00:00"}]},
        {"date": "2026-12-08T15:00:00", "trades": [{"status": "filled", "qty": 3, "time": "2026-12-08T15:01:00"}]},
    ]}
    assert book_start_from_state(state) == "2026-12-08"
    assert book_start_from_state({}) is None


# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------

def _raw():
    return yaml.safe_load((REPO / "config_momentum.yaml").read_text())


def test_config_momentum_validates_and_matches_the_owners_choice():
    config = load_config(REPO / "config_momentum.yaml")
    params = MomentumParams.from_config(config)
    assert (params.symbol, params.gross_target, params.rebalance_band) == ("SPMO", 1.3, 0.10)
    assert params.quarterly_alignment is True
    bt = config["backtest"]
    assert bt["commission_bps"] == 5 and bt["slippage_bps"] == 5
    assert bt["margin_annual_rate"] == 0.065 and bt["margin_day_count"] == 360
    # Not verified on the paper account yet: the dashboard reads its INT record.
    assert bt["paper_margin_annual_rate"] is None
    assert str(bt["start_date"]).startswith("2015-10")


@pytest.mark.parametrize("path, value, message", [
    (("momentum", "gross_target"), 2.5, "gross_target"),
    (("momentum", "rebalance_band"), 1.5, "rebalance_band"),
    (("momentum", "rebalance_bnad"), 0.1, "unknown key"),
    (("momentum", "symbol"), "MTUM", "universe.symbols"),
    (("risk", "stop_loss_pct"), 0.2, "no fixed stop"),
    (("risk", "max_drawdown_limit"), 0.3, "no drawdown gate"),
    (("safety", "max_position_pct_of_portfolio"), 1.0, "max_position_pct_of_portfolio"),
    (("safety", "max_single_order_equity_multiple"), 1.0, "max_single_order_equity_multiple"),
    (("backtest", "margin_day_count"), 300, "margin_day_count"),
    (("backtest", "paper_margin_annual_rate"), -0.01, "paper_margin_annual_rate"),
])
def test_bad_momentum_values_are_rejected(path, value, message):
    raw = _raw()
    raw[path[0]][path[1]] = value
    with pytest.raises(ValueError, match=message):
        validate_config(raw)


# ----------------------------------------------------------------------
# Workflows
# ----------------------------------------------------------------------

def _workflow(name):
    data = yaml.safe_load((WORKFLOWS / name).read_text())
    return data, data.get("on", data.get(True))


def test_momentum_workflow_parses_with_its_slots_and_the_accounts_group():
    data, on = _workflow("rebalance-momentum.yml")
    [cron] = [entry["cron"] for entry in on["schedule"]]
    assert cron == "17 1,3,5,7,9,11,13,15,17,19 * * 1-5"
    minutes = {}
    for name in ("rebalance.yml", "rebalance-lgbm.yml"):
        _, other = _workflow(name)
        minutes[name] = {entry["cron"].split()[0] for entry in other["schedule"]}
    assert minutes == {"rebalance.yml": {"47"}, "rebalance-lgbm.yml": {"37"}}
    assert cron.split()[1:] == next(
        entry["cron"] for entry in _workflow("rebalance.yml")[1]["schedule"]
    ).split()[1:]
    assert set(on["workflow_dispatch"]["inputs"]["mode"]["options"]) >= {"dry-run-force", "live"}
    # One lock per account: the earnings workflow's group, under the name a
    # run created from its older definition (before the switch) still uses.
    earnings, _ = _workflow("rebalance-earnings.yml")
    assert data["concurrency"]["group"] == earnings["concurrency"]["group"]
    assert data["concurrency"]["group"] == "paper-trading-earnings-${{ github.repository }}"
    assert data["concurrency"]["cancel-in-progress"] is False
    text = (WORKFLOWS / "rebalance-momentum.yml").read_text()
    assert "python paper_trade_momentum.py" in text
    assert "logs/paper_trade_momentum_state.json logs/trade_events_momentum.jsonl" in text
    assert "paper_trade_earnings_state" not in text
    assert "secrets.ALPACA_TREND_API_KEY || secrets.ALPACA_CLAUDE_API_KEY" in text
    steps = data["jobs"]["rebalance"]["steps"]
    commit = next(s for s in steps if s.get("name") == "Commit trade logs")
    assert "refs/heads/main" in commit["if"] and "dry-run-force" in commit["if"]


def test_earnings_workflow_is_retired_but_dispatchable():
    data, on = _workflow("rebalance-earnings.yml")
    assert "schedule" not in on
    assert set(on["workflow_dispatch"]["inputs"]["book"]["options"]) == {"earnings", "momentum"}
    text = (WORKFLOWS / "rebalance-earnings.yml").read_text()
    assert "Retired 2026-12" in text
    flags = next(s for s in data["jobs"]["rebalance"]["steps"] if s.get("id") == "flags")["run"]
    assert 'if [ "$MODE" = "live" ]; then' in flags and "exit 2" in flags


@pytest.mark.parametrize("module", ["paper_trade_earnings", "paper_trade_trend"])
def test_retired_books_refuse_to_trade_in_code(module, monkeypatch, tmp_path, capsys):
    """A run of an older workflow definition has no YAML refusal but runs
    the newest script: the script must refuse before it builds a broker."""
    import importlib

    entry = importlib.import_module(module)
    assert entry.PROFILE.retired
    monkeypatch.chdir(tmp_path)
    built = []

    def no_broker(**kwargs):
        built.append(kwargs)
        raise AssertionError("a retired book built a broker")

    monkeypatch.setattr("quant.execution.alpaca_broker.AlpacaBroker", no_broker)
    for argv in ([], ["--force"], ["--reconcile"]):
        monkeypatch.setattr(sys, "argv", [f"{module}.py", *argv])
        entry.main()
    out = capsys.readouterr().out
    assert _markers(out) == ["STAND_DOWN:book_retired"]
    assert out.count("STAND_DOWN:book_retired") == 3
    assert built == [] and not (tmp_path / "logs").exists()


def test_a_retired_profile_still_previews_and_shows_status(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    broker = MarginBroker({"SPMO": 100.0}, cash=1_000.0, positions={"SPMO": 10.0})
    profile = TradeProfile(
        name="old", description="old", status_banner="OLD STATUS", portfolio_banner="OLD",
        state_file=tmp_path / "logs" / "old.json", lock_file=tmp_path / "logs" / "old.lock",
        log_prefix="old", strategy_factory=lambda cfg: SimpleNamespace(data=SimpleNamespace()),
        config_file=str(REPO / "config_momentum.yaml"), retired="test",
    )
    monkeypatch.setattr(common, "setup_logging", lambda prefix: None)
    monkeypatch.setattr("quant.execution.alpaca_broker.AlpacaBroker", broker.construct)
    monkeypatch.setattr(sys, "argv", ["old.py", "--status"])
    common.run_main(profile)
    out = capsys.readouterr().out
    assert "OLD STATUS" in out and _markers(out) == []
    assert len(broker.constructed_with) == 1


def test_update_site_generates_momentum_and_archives_earnings():
    data, on = _workflow("update-site.yml")
    runs = "\n".join(str(s.get("run", "")) for s in data["jobs"]["generate"]["steps"])
    assert "python generate_site_momentum.py" in runs
    assert "generate_site_earnings.py" not in runs
    assert "FETCH_HEAD:earnings/data/$f.json" in runs
    assert "generate_site_momentum.py" in on["push"]["paths"]
    steps = data["jobs"]["generate"]["steps"]
    archive = next(i for i, s in enumerate(steps) if "earnings/data" in str(s.get("run", "")))
    deploy = next(i for i, s in enumerate(steps) if "actions-gh-pages" in str(s.get("uses", "")))
    assert archive < deploy


def test_profile_schedule_reads_the_repository_config():
    now = datetime(2027, 1, 4, 15, tzinfo=timezone.utc)
    assert "first run" in pm.PROFILE.scheduled_due({"last_rebalance": None}, now)
    assert "quarterly" in pm.PROFILE.scheduled_due({"last_rebalance": "2026-12-08T15:00:00"}, now)


def test_dashboard_payloads_from_synthetic_closes():
    """The page's builders on made-up closes (nothing is downloaded)."""
    import generate_site_momentum as gsm

    config = load_config(REPO / "config_momentum.yaml")
    strategy = MomentumStrategy(config)
    idx = pd.bdate_range("2015-10-09", "2026-12-04")
    etf = _path(days=len(idx), seed=5, start="2015-10-09")
    etf.index = idx
    spy = _path(days=len(idx), seed=6, drift=0.0003, start="2015-10-09")
    spy.index = idx
    econ = pd.DataFrame({"SPMO": etf, "SPY": spy})
    paper = econ * np.exp(-0.012 * np.arange(len(idx)) / 252)[:, None]
    payload = gsm.backtest_payload({"paper": paper, "econ": econ}, strategy, config,
                                   live_start="2026-12-07", live_equity=87_000.0)
    assert set(payload["series"]) == {"lev_paper", "lev_econ", "etf_paper", "etf_econ", "spy_paper", "spy_econ"}
    assert all(len(v) == len(payload["dates"]) for v in payload["series"].values())
    assert payload["metrics"]["lev_paper"]["cagr"] < payload["metrics"]["lev_econ"]["cagr"]
    assert payload["params"]["cost_bps_each_way"] == 10.0
    ref = payload["live_reference"]
    assert ref["basis"] == "paper" and ref["start"] == "2026-12-04" and ref["equity"][0] == pytest.approx(87_000.0, rel=2e-3)
    # Without a paper rate both bases charge the published one.
    assert payload["params"]["paper_margin_annual_rate"] == payload["params"]["margin_annual_rate"] == 0.065
    assert ref["margin_annual_rate"] == 0.065
    json.dumps(payload)

    # A paper account that charges no interest: the paper basis (the table
    # row and the live reference) charges none, the economic one still does.
    closes = {"paper": paper, "econ": econ}
    charged = gsm.backtest_payload(closes, strategy, config, live_start="2026-06-01", live_equity=87_000.0)
    free = gsm.backtest_payload(closes, strategy, config, live_start="2026-06-01", live_equity=87_000.0,
                                paper_margin_rate=0.0)
    assert free["params"]["paper_margin_annual_rate"] == 0.0
    assert free["params"]["margin_annual_rate"] == 0.065
    assert free["interest_paid"]["lev_paper"] == 0.0
    assert free["interest_paid"]["lev_econ"] == charged["interest_paid"]["lev_econ"] > 0
    assert free["metrics"]["lev_paper"]["cagr"] > charged["metrics"]["lev_paper"]["cagr"]
    assert free["metrics"]["lev_econ"] == charged["metrics"]["lev_econ"]
    assert charged["live_reference"]["interest_charged"] > 0
    assert free["live_reference"]["interest_charged"] == 0.0
    assert free["live_reference"]["equity"][-1] > charged["live_reference"]["equity"][-1]

    trades = {"account": {"equity": 87_000.0, "cash": -26_100.0, "buying_power": 100_000.0,
                          "regt_buying_power": 120_000.0, "multiplier": 4.0},
              "positions": [{"symbol": "SPMO", "qty": 1131.0, "current_price": 100.0, "market_value": 113_100.0}]}
    state = {"last_rebalance": "2026-12-07T15:00:00", "trade_history": [
        {"date": "2026-12-07T15:00:00", "trades": [{"status": "filled", "qty": 1131, "time": "2026-12-07T15:00:00"}]}]}
    portfolio = gsm.portfolio_payload(trades, state, strategy)
    assert portfolio["gross"] == pytest.approx(1.3) and portfolio["in_band"] is True
    assert portfolio["target_shares"] == 1131 and portfolio["book_start"] == "2026-12-07"
    assert portfolio["holdings_outside_book"] == []


class ActivitiesClient:
    """TradingClient.get stand-in serving /account/activities in pages."""

    def __init__(self, records, page_size=100, fail=None):
        self.records = records
        self.page_size = page_size
        self.fail = fail
        self.queries = []

    def get(self, path, params):
        assert path == "/account/activities"
        self.queries.append(dict(params))
        if self.fail:
            raise self.fail
        start = 0
        if params.get("page_token"):
            start = next(i for i, r in enumerate(self.records) if r["id"] == params["page_token"]) + 1
        return self.records[start:start + params["page_size"]]


def test_income_activities_are_read_from_the_books_start():
    import generate_site_momentum as gsm

    records = [
        {"id": "a1", "activity_type": "DIV", "date": "2026-11-15", "net_amount": "12.50", "description": "earnings-book stock"},
        {"id": "a2", "activity_type": "INT", "date": "2026-12-31", "net_amount": "-152.31", "description": "margin interest"},
        {"id": "a3", "activity_type": "DIV", "date": "2027-01-04", "net_amount": "40.00", "symbol": "SPMO"},
    ] + [{"id": f"p{i}", "activity_type": "INT", "date": "2027-02-01", "net_amount": "-1.00"} for i in range(150)]
    client = ActivitiesClient(records)
    income = gsm.fetch_income_activities(client, "2026-12-07")
    assert income["fetched"] is True and income["since"] == "2026-12-07"
    assert client.queries[0]["activity_types"] == "INT,DIV" and len(client.queries) == 2
    assert [r["date"] for r in income["dividends"]] == ["2027-01-04"]     # the November one predates the book
    assert len(income["interest"]) == 151
    assert income["interest_total"] == pytest.approx(-302.31)
    assert income["dividend_total"] == pytest.approx(40.0)
    json.dumps(income)

    failed = gsm.fetch_income_activities(ActivitiesClient([], fail=RuntimeError("403")), "2026-12-07")
    assert failed["fetched"] is False and failed["interest"] == [] and "403" in failed["error"]
    assert gsm.fetch_income_activities(client, None)["fetched"] is False


def test_paper_interest_basis_follows_the_accounts_record():
    import generate_site_momentum as gsm

    bt = {"margin_annual_rate": 0.065, "paper_margin_annual_rate": None}
    start = "2026-12-07"
    none_posted = {"fetched": True, "interest": [], "interest_total": 0.0}
    posted = {"fetched": True, "interest": [{"date": "2026-12-31", "amount": -152.31}], "interest_total": -152.31}

    # Before the first month end has had time to post: the published rate, unverified.
    early = gsm.paper_interest_basis(bt, start, none_posted, date(2027, 1, 7))
    assert early == {"rate": 0.065, "status": "unverified", "verified": False}
    # A week past it with nothing posted: the paper account does not charge.
    late = gsm.paper_interest_basis(bt, start, none_posted, date(2027, 1, 8))
    assert late["rate"] == 0.0 and late["status"] == "not_charged" and late["checked_through"] == "2026-12-31"
    # Posted interest: the published rate, and the posted total beside it.
    charged = gsm.paper_interest_basis(bt, start, posted, date(2027, 1, 3))
    assert charged["rate"] == 0.065 and charged["status"] == "charged" and charged["posted"] == -152.31
    # A failed read or no start yet decides nothing.
    assert gsm.paper_interest_basis(bt, start, {"fetched": False, "interest": []}, date(2027, 3, 1))["status"] == "unverified"
    assert gsm.paper_interest_basis(bt, None, none_posted, date(2027, 3, 1))["status"] == "unverified"
    # A rate set in the config wins.
    fixed = gsm.paper_interest_basis(dict(bt, paper_margin_annual_rate=0.0), start, posted, date(2027, 3, 1))
    assert fixed == {"rate": 0.0, "status": "configured", "verified": True}
