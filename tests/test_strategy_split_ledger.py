"""The recorded pre-split sales behind the dashboards' split correction
(review 2026-11-21, F5): the BKNG credit must not depend on the 2026-04-28
order staying among the newest 500 closed orders Alpaca returns.  And it
belongs to the account that sold the shares (review 2026-12-06): the
multi-factor book never held BKNG, yet a ledger entry copied from its event
log, which has LightGBM's fills in it, put $12,628.80 on its dashboard."""

import json

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

import site_common
from site_common import (
    _split_history_adjustments,
    _split_sold_credit,
    _state_trade_history,
    _validated_presplit_sales,
    parse_local_trade_logs,
    presplit_sales_of_this_account,
)

ROOT = Path(__file__).resolve().parents[1]
DASHBOARD = yaml.safe_load((ROOT / "config.yaml").read_text())["dashboard"]


def _order(side, qty, price, filled_at):
    return SimpleNamespace(
        symbol="BKNG", side=side, filled_qty=str(qty), filled_avg_price=str(price),
        filled_at=filled_at, submitted_at=None,
    )


SALE = _order("sell", 3, 175.4, "2026-04-28T15:48:10-04:00")
LATER_BUY = _order("buy", 4, 190.0, "2026-06-02T11:00:00-04:00")
LATER_SELL = _order("sell", 4, 200.0, "2026-07-01T11:00:00-04:00")


@pytest.mark.parametrize("book", ["lgbm"])
def test_credit_is_the_same_with_and_without_the_order(book):
    ledger = DASHBOARD["split_presplit_sales"][book]
    with_order = _split_sold_credit([SALE, LATER_BUY, LATER_SELL], presplit_sales=ledger)
    without = _split_sold_credit([LATER_BUY, LATER_SELL], presplit_sales=ledger)
    assert with_order == pytest.approx(12_628.80)
    assert without == pytest.approx(with_order)
    # Without the record the credit lived only as long as the order did.
    assert _split_sold_credit([SALE]) == pytest.approx(12_628.80)
    assert _split_sold_credit([]) == 0.0


@pytest.mark.parametrize("book", ["lgbm"])
def test_history_adjustment_is_the_same_with_and_without_the_order(book, monkeypatch):
    prices = pd.DataFrame(
        {"Close": [176.0, 175.4, 177.0, 181.0]},
        index=pd.to_datetime(["2026-04-27", "2026-04-28", "2026-04-29", "2026-05-01"]),
    )
    monkeypatch.setattr("yfinance.download", lambda *args, **kwargs: prices)
    history = [{"date": d, "equity": 1_000_000.0}
               for d in ("2026-04-27", "2026-04-28", "2026-04-29", "2026-05-01")]
    ledger = DASHBOARD["split_presplit_sales"][book]
    with_order = _split_history_adjustments(history, [], [SALE], presplit_sales=ledger)
    without = _split_history_adjustments(history, [], [], presplit_sales=ledger)
    assert with_order == pytest.approx(without)
    # Before the sale: the 3 stale shares are marked at the post-split price;
    # from the sale on: the missing proceeds.
    assert without["2026-04-27"] == pytest.approx(24 * 3 * 176.0)
    assert without["2026-04-28"] == pytest.approx(12_628.80)
    assert without["2026-05-01"] == pytest.approx(12_628.80)
    assert _split_history_adjustments(history, [], [SALE]) == pytest.approx(with_order)


def test_orders_after_the_record_are_still_matched():
    ledger = {"BKNG": [{"date": "2026-04-28", "quantity": 3, "price": 175.4}]}
    stale_sell = _order("sell", 2, 200.0, "2026-07-01T11:00:00-04:00")  # no buy to cover it
    assert _split_sold_credit([stale_sell], presplit_sales=ledger) == pytest.approx(
        12_628.80 + 24 * 2 * 200.0
    )
    # A recorded holding of post-split shares covers a later sale of them.
    seeded = {"BKNG": [{"date": "2026-04-28", "quantity": 3, "price": 175.4,
                        "post_split_shares_held": 2}]}
    assert _split_sold_credit([stale_sell], presplit_sales=seeded) == pytest.approx(12_628.80)


@pytest.mark.parametrize("bad, message", [
    ({"XYZ": [{"date": "2026-04-28", "quantity": 3, "price": 1.0}]}, "Unknown"),
    ({"BKNG": []}, "non-empty list"),
    ({"BKNG": [{"date": "28/04/2026", "quantity": 3, "price": 1.0}]}, "YYYY-MM-DD"),
    ({"BKNG": [{"date": "2026-04-01", "quantity": 3, "price": 1.0}]}, "precedes the split"),
    ({"BKNG": [{"date": "2026-04-28", "quantity": 0, "price": 1.0}]}, "positive"),
])
def test_bad_records_are_rejected(bad, message):
    with pytest.raises(ValueError, match=message):
        _validated_presplit_sales(bad)


# --- The credit belongs to the account that sold the shares ---------------

# The multi-factor entry 2026-11-21 put in config.yaml, which 2026-12-06 removed.
OLD_MULTIFACTOR_ENTRY = {"BKNG": [{"date": "2026-04-28", "quantity": 3, "price": 175.4}]}
STATE_FILES = {"multifactor": "logs/paper_trade_state.json", "lgbm": "logs/paper_trade_lgbm_state.json"}


def _trade(symbol, side, qty, price, time, status="filled", order_id="x"):
    return {"time": time, "symbol": symbol, "side": side, "qty": qty,
            "status": status, "price": price, "order_id": order_id}


# How the runner recorded the sale: its clock is the runner's UTC.
LGBM_HISTORY = [{"date": "2026-04-28T19:48:52.791099", "trades": [
    _trade("BKNG", "sell", 3.0, 175.4, "2026-04-28T19:48:10.701443",
           order_id="4eda4601-b0dc-4701-8923-c3277c5af323"),
    _trade("ZS", "buy", 10.0, 200.0, "2026-04-28T19:48:20"),
]}]
MULTI_HISTORY = [{"date": "2026-04-29T15:44:50", "trades": [
    _trade("TGT", "buy", 30.0, 95.0, "2026-04-29T15:44:40"),
    _trade("C", "sell", 28.0, 107.7, "2026-04-29T15:44:41"),
]}]


def test_a_recorded_sale_counts_only_for_the_account_that_made_it(monkeypatch):
    # The LightGBM account sold the shares: the entry stands on its own
    # record even after the order aged out of Alpaca's 500.
    lgbm = presplit_sales_of_this_account(OLD_MULTIFACTOR_ENTRY, trade_history=LGBM_HISTORY)
    assert lgbm == _validated_presplit_sales(OLD_MULTIFACTOR_ENTRY)
    assert _split_sold_credit([], presplit_sales=lgbm) == pytest.approx(12_628.80)

    # The multi-factor account never held BKNG: the same entry credits nothing,
    # neither today's equity nor any day of its history.
    multi = presplit_sales_of_this_account(OLD_MULTIFACTOR_ENTRY, trade_history=MULTI_HISTORY)
    assert multi == {}
    assert _split_sold_credit([], presplit_sales=multi) == 0.0
    monkeypatch.setattr("yfinance.download", lambda *a, **k: pytest.fail("no BKNG prices needed"))
    history = [{"date": d, "equity": 100_000.0} for d in ("2026-04-06", "2026-04-28", "2026-05-01")]
    assert _split_history_adjustments(history, [], [], presplit_sales=multi) == {}

    # The account's own closed orders are a record too.
    assert presplit_sales_of_this_account(OLD_MULTIFACTOR_ENTRY, filled_orders=[SALE]) == lgbm
    # A sale that day of another symbol, a buy of BKNG, or an order that never
    # filled is not the sale.
    other_records = [{"date": "2026-04-28T20:00:00", "trades": [
        _trade("BKNG", "buy", 3.0, 175.4, "2026-04-28T19:48:10"),
        _trade("BKNG", "sell", 3.0, None, "2026-04-28T19:49:10", status="rejected"),
        _trade("MU", "sell", 3.0, 90.0, "2026-04-28T19:50:10"),
    ]}]
    assert presplit_sales_of_this_account(OLD_MULTIFACTOR_ENTRY, trade_history=other_records) == {}
    # The runner's clock is UTC; the ledger's date is New York's.
    late = [{"date": "x", "trades": [_trade("BKNG", "sell", 3.0, 175.4, "2026-04-29T01:30:00")]}]
    assert presplit_sales_of_this_account(OLD_MULTIFACTOR_ENTRY, trade_history=late) == lgbm


def test_every_ledger_entry_is_the_books_own_recorded_sale():
    """config.yaml lists a pre-split sale only under the book whose state file
    records it; the multi-factor book has none."""
    ledgers = DASHBOARD["split_presplit_sales"]
    assert ledgers["multifactor"] == {}
    for book, state_file in STATE_FILES.items():
        history = _state_trade_history(ROOT / state_file)
        assert history, f"{state_file} has no trade history"
        ledger = ledgers.get(book) or {}
        assert presplit_sales_of_this_account(ledger, trade_history=history) == (
            _validated_presplit_sales(ledger)
        ), f"{book}: a recorded pre-split sale is not in {state_file}"
    # The removed entry would not survive the multi-factor book's own record.
    multi_history = _state_trade_history(ROOT / STATE_FILES["multifactor"])
    assert presplit_sales_of_this_account(OLD_MULTIFACTOR_ENTRY, trade_history=multi_history) == {}


class _FakeTradingClient:
    """The calls site_common._fetch_trades_from_alpaca makes, for one account."""

    orders: list = []

    def __init__(self, *args, **kwargs):
        pass

    def get_account(self):
        return SimpleNamespace(equity="100000", cash="100000", buying_power="200000")

    def get_portfolio_history(self, request):
        days = [pd.Timestamp(d, tz="America/New_York")
                for d in ("2026-04-27", "2026-04-28", "2026-04-29", "2026-05-01")]
        return SimpleNamespace(timestamp=[int(d.timestamp()) for d in days],
                               equity=[100_000.0] * 4, profit_loss=[0.0] * 4)

    def get_all_positions(self):
        return []

    def get_orders(self, request):
        return list(self.orders)

    def get_clock(self):
        return SimpleNamespace(is_open=False)


@pytest.mark.parametrize("history, expected_credit", [
    (MULTI_HISTORY, 0.0),       # the multi-factor account: never held BKNG
    (LGBM_HISTORY, 12_628.80),  # the account that sold the pre-split shares
])
def test_dashboard_fetch_credits_the_sale_only_to_its_account(
    tmp_path, monkeypatch, history, expected_credit,
):
    pytest.importorskip("alpaca")
    state_file = tmp_path / "state.json"
    state_file.write_text(json.dumps({"trade_history": history}))
    other = SimpleNamespace(symbol="TGT", side="buy", filled_qty="30", filled_avg_price="95",
                            filled_at="2026-04-29T11:44:40-04:00", submitted_at=None,
                            status="filled")
    monkeypatch.setattr(_FakeTradingClient, "orders", [other])
    monkeypatch.setattr("alpaca.trading.client.TradingClient", _FakeTradingClient)
    monkeypatch.setattr(site_common, "_fetch_spy_closes", lambda *a, **k: {
        "2026-04-27": 500.0, "2026-04-28": 501.0, "2026-04-29": 502.0, "2026-05-01": 503.0,
    })
    prices = pd.DataFrame(
        {"Close": [176.0, 175.4, 177.0, 181.0]},
        index=pd.to_datetime(["2026-04-27", "2026-04-28", "2026-04-29", "2026-05-01"]),
    )
    monkeypatch.setattr("yfinance.download", lambda *args, **kwargs: prices)

    trades = site_common._fetch_trades_from_alpaca(
        "key", "secret", str(state_file), split_presplit_sales=OLD_MULTIFACTOR_ENTRY,
    )

    assert trades["source"] == "alpaca"
    assert trades["account"]["equity"] == pytest.approx(100_000.0 + expected_credit)
    adjustments = trades["corporate_action_adjustments"]
    if expected_credit:
        assert adjustments["2026-04-28"] == pytest.approx(expected_credit)
        assert adjustments["2026-04-27"] == pytest.approx(24 * 3 * 176.0)
    else:
        assert adjustments == {}
        assert {row["equity"] for row in trades["portfolio_history"]} == {100_000.0}


def test_local_fallback_leaves_out_the_other_books_fills(tmp_path, monkeypatch):
    """logs/trade_events_multi.jsonl has LightGBM's fills of 2026-04-28 to
    09-08 in it; the keyless fallback must not show them as the multi-factor
    book's."""
    monkeypatch.chdir(tmp_path)
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "paper_trade_state.json").write_text(json.dumps({"trade_history": [
        {"date": "2026-04-29T15:44:50", "trades": [_trade("TGT", "buy", 30.0, 95.0, "t", order_id="m1")]},
    ]}))
    (logs / "paper_trade_lgbm_state.json").write_text(json.dumps({"trade_history": LGBM_HISTORY}))
    events = [
        {"event": "rebalance_start", "timestamp": "2026-04-28T19:48:02Z", "portfolio_value": 92390.83},
        {"event": "order_filled", "symbol": "BKNG", "side": "sell", "quantity": 3.0,
         "filled_price": 175.4, "slippage_bps": 5.41,
         "order_id": "4eda4601-b0dc-4701-8923-c3277c5af323", "timestamp": "2026-04-28T19:48:10Z"},
        {"event": "rebalance_start", "timestamp": "2026-04-29T15:44:34Z", "portfolio_value": 105282.02},
        {"event": "order_filled", "symbol": "TGT", "side": "buy", "quantity": 30.0,
         "filled_price": 95.0, "slippage_bps": None, "order_id": "m1",
         "timestamp": "2026-04-29T15:44:40Z"},
    ]
    (logs / "trade_events_multi.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))

    parsed = parse_local_trade_logs("logs/paper_trade_state.json")

    assert parsed["source"] == "local"
    assert [(r["date"], [t["symbol"] for t in r["trades"]]) for r in parsed["rebalances"]] == [
        ("2026-04-29", ["TGT"]),
    ]
