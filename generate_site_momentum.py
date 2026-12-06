#!/usr/bin/env python3
"""Generate static dashboard data for the momentum book.

Produces JSON data files in site/momentum/data/ that site/momentum/index.html
loads.  Runs nightly in update-site.yml, never locally against the live
account (it reads the Alpaca account and downloads prices from Yahoo).

The account traded the earnings book from 2026-10-23 until the momentum book
took it over.  The page starts at the momentum book's first fill (read from
logs/paper_trade_momentum_state.json) and shows the earnings stretch before
it as a separate, labelled curve that is not counted as the momentum book's.

Outputs:
  - portfolio.json — the book now: gross exposure against the target and the
                     band, the target in shares, margin figures, the next
                     quarterly alignment
  - backtest.json  — SPMO at the target gross with the band and the quarterly
                     alignment, from SPMO's first close (2015-10), on two
                     bases: "paper" (closes adjusted for splits only: Alpaca's
                     paper account credits no dividends) and "econ" (dividends
                     reinvested); SPMO and SPY at 1x on both bases for
                     comparison; and the paper-basis curve from the book's
                     own start, the one the live account is compared with
  - trades.json    — the account's equity, fills and positions from Alpaca,
                     split at the book's start (the earlier book under "prior")
"""

import json
import logging
import math
import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from quant.momentum_strategy import (
    MomentumStrategy,
    book_start_from_state,
    next_quarter_start,
    performance_metrics,
    simulate_levered_hold,
    target_shares,
)
from quant.utils.config import load_config
from site_common import fetch_trade_history, split_book_history

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

OUTPUT_DIR = Path("site/momentum/data")
STATE_FILE = "logs/paper_trade_momentum_state.json"
MARKET_TZ = ZoneInfo("America/New_York")
API_KEY_ENV = "ALPACA_MOMENTUM_API_KEY"
SECRET_KEY_ENV = "ALPACA_MOMENTUM_SECRET_KEY"


def _clean(value):
    if isinstance(value, (float, np.floating)):
        return round(float(value), 6) if math.isfinite(float(value)) else None
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    return value


def _weekly(series: pd.Series) -> pd.Series:
    return series.resample("W").last().dropna()


def backtest_payload(closes: dict, strategy: MomentumStrategy, config: dict,
                     live_start: str | None = None, live_equity: float | None = None) -> dict:
    """The page's backtest: the book's rule on both bases, the 1x comparisons
    and, once the book has started, the paper-basis curve from its start."""
    params = strategy.params
    bt = config["backtest"]
    sym, bench = params.symbol, strategy.data.benchmark
    cost_bps = float(bt["commission_bps"]) + float(bt["slippage_bps"])
    margin = dict(
        margin_annual_rate=float(bt["margin_annual_rate"]),
        day_count=float(bt["margin_day_count"]),
    )
    capital = float(bt["initial_capital"])
    rf = float(bt.get("risk_free_rate", 0.0))

    def levered(prices):
        return simulate_levered_hold(
            prices, params.gross_target, params.rebalance_band,
            quarterly=params.quarterly_alignment, cost_bps=cost_bps,
            initial_capital=capital, **margin,
        )

    def held(prices):
        # 1x, bought once and held: no band, no alignment, no loan.
        return simulate_levered_hold(
            prices, 1.0, float("inf"), quarterly=False, cost_bps=cost_bps,
            initial_capital=capital, **margin,
        )

    runs = {}
    for basis in ("paper", "econ"):
        frame = closes[basis]
        runs[f"lev_{basis}"] = levered(frame[sym])
        runs[f"etf_{basis}"] = held(frame[sym])
        runs[f"spy_{basis}"] = held(frame[bench])

    weekly = {name: _weekly(run.equity) for name, run in runs.items()}
    index = weekly["lev_paper"].index
    for curve in weekly.values():
        index = index.intersection(curve.index)
    drawdown = {
        name: _weekly(runs[name].equity / runs[name].equity.cummax() - 1.0).reindex(index)
        for name in ("lev_paper", "lev_econ")
    }
    payload = {
        "params": {
            "symbol": sym,
            "benchmark": bench,
            "gross_target": params.gross_target,
            "rebalance_band": params.rebalance_band,
            "quarterly_alignment": params.quarterly_alignment,
            "cost_bps_each_way": cost_bps,
            "margin_annual_rate": margin["margin_annual_rate"],
            "margin_day_count": margin["day_count"],
            "initial_capital": capital,
            "risk_free_rate": rf,
        },
        "dates": [d.strftime("%Y-%m-%d") for d in index],
        "series": {name: [round(float(v), 2) for v in curve.reindex(index).values]
                   for name, curve in weekly.items()},
        "drawdown": {name: [round(float(v), 4) for v in dd.values] for name, dd in drawdown.items()},
        "gross": [round(float(v), 4) for v in _weekly(runs["lev_paper"].gross).reindex(index).values],
        "metrics": {name: _clean(performance_metrics(run.equity, rf)) for name, run in runs.items()},
        "rebalances": {name: len(runs[name].rebalance_dates) for name in ("lev_paper", "lev_econ")},
        "interest_paid": {name: round(runs[name].interest, 2) for name in ("lev_paper", "lev_econ")},
        "costs_paid": {name: round(runs[name].costs, 2) for name in ("lev_paper", "lev_econ")},
        "live_reference": None,
    }

    if live_start and live_equity:
        paper = closes["paper"][sym]
        before = paper[paper.index < pd.Timestamp(live_start)]
        if not before.empty:
            window = paper.loc[before.index[-1]:]
            ref = simulate_levered_hold(
                window, params.gross_target, params.rebalance_band,
                quarterly=params.quarterly_alignment, cost_bps=cost_bps,
                initial_capital=float(live_equity), **margin,
            )
            payload["live_reference"] = {
                "basis": "paper",
                "start": window.index[0].strftime("%Y-%m-%d"),
                "dates": [d.strftime("%Y-%m-%d") for d in ref.equity.index],
                "equity": [round(float(v), 2) for v in ref.equity.values],
            }
    return payload


def portfolio_payload(trades: dict, state: dict, strategy: MomentumStrategy) -> dict:
    """The book now, from the account the trades payload read."""
    params = strategy.params
    account = trades.get("account") or {}
    equity = float(account.get("equity") or 0.0)
    positions = trades.get("positions") or []
    long_value = sum(float(p.get("market_value") or 0.0) for p in positions)
    etf = next((p for p in positions if str(p.get("symbol", "")).upper() == params.symbol), None)
    price = float(etf["current_price"]) if etf else None
    today = datetime.now(MARKET_TZ).date()
    gross = long_value / equity if equity > 0 else None
    lo, hi = params.gross_target - params.rebalance_band, params.gross_target + params.rebalance_band
    return {
        "updated_at": datetime.now(MARKET_TZ).strftime("%Y-%m-%d %H:%M %Z"),
        "symbol": params.symbol,
        "gross_target": params.gross_target,
        "rebalance_band": params.rebalance_band,
        "band": [round(lo, 4), round(hi, 4)],
        "gross": round(gross, 4) if gross is not None else None,
        "in_band": (lo <= gross <= hi) if gross is not None else None,
        "equity": round(equity, 2),
        "long_value": round(long_value, 2),
        "cash": account.get("cash"),
        "buying_power": account.get("buying_power"),
        "regt_buying_power": account.get("regt_buying_power"),
        "multiplier": account.get("multiplier"),
        "etf_shares": float(etf["qty"]) if etf else 0.0,
        "etf_price": price,
        "target_shares": (
            target_shares(equity, price, params.gross_target) if price and equity > 0 else None
        ),
        "holdings_outside_book": sorted(
            str(p.get("symbol")) for p in positions
            if str(p.get("symbol", "")).upper() != params.symbol
        ),
        "last_rebalance": state.get("last_rebalance"),
        "book_start": book_start_from_state(state),
        "next_quarterly_alignment": (
            next_quarter_start(today).isoformat() if params.quarterly_alignment else None
        ),
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    config = load_config("config_momentum.yaml")
    strategy = MomentumStrategy(config)
    dashboard = config.get("dashboard") or {}

    state_path = Path(STATE_FILE)
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    book_start = book_start_from_state(state)
    logger.info("Momentum book start: %s", book_start or "not yet traded")

    # The whole stretch since the earnings book took the account over; split
    # below at the momentum book's first fill.
    full = fetch_trade_history(
        API_KEY_ENV, SECRET_KEY_ENV, STATE_FILE,
        split_cash_compensations={},
        since=dashboard.get("prior_since"),
        split_presplit_sales={},
    )
    if full.get("source") == "local":
        raise RuntimeError(
            f"No Alpaca keys for the momentum book ({API_KEY_ENV} / {SECRET_KEY_ENV}); "
            "refusing to publish local logs as its trade history"
        )
    if os.environ.get(API_KEY_ENV) and (full.get("account") or {}).get("equity") is None:
        raise RuntimeError("Alpaca account fetch failed; refusing to publish")
    trades = split_book_history(full, book_start)
    trades["annual_risk_free_rate"] = float(config["backtest"].get("risk_free_rate", 0.0))
    trades["prior"]["book"] = dashboard.get("prior_book", "earnings")
    trades["prior"]["since"] = dashboard.get("prior_since")

    portfolio = portfolio_payload(trades, state, strategy)

    logger.info("Generating backtest data...")
    closes = strategy.fetch_backtest_closes(str(config["backtest"]["start_date"]),
                                            config["backtest"].get("end_date"))
    own = [r for r in trades.get("portfolio_history") or [] if r.get("equity") is not None]
    backtest = backtest_payload(
        closes, strategy, config,
        live_start=book_start, live_equity=own[0]["equity"] if own else None,
    )

    for name, data in [("portfolio", portfolio), ("backtest", backtest), ("trades", trades)]:
        path = OUTPUT_DIR / f"{name}.json"
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str))
        logger.info("Wrote %s (%d bytes)", path, path.stat().st_size)


if __name__ == "__main__":
    main()
