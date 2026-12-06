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
                     split at the book's start (the earlier book under "prior"),
                     and the interest and dividends Alpaca posted since that
                     start (account activities INT and DIV, under "income")

Margin interest on the paper basis.  Whether Alpaca's paper account charges
margin interest, and at what rate, has not been verified (its documentation
says it credits no dividends and is silent on interest).  The paper basis
charges backtest.paper_margin_annual_rate when that is set; while it is null
the account's own record decides (paper_interest_basis): interest posted
since the book began, the published rate (margin_annual_rate); none posted
after the first month end the book borrowed through (Alpaca posts interest
monthly), zero; before then, the published rate, and the page says the
assumption is unverified.  The economic basis always charges
margin_annual_rate, a fixed rate also through the near-zero rates of
2015-2021, so its early years are understated.
"""

import calendar
import json
import logging
import math
import os
from datetime import date, datetime, timedelta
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
# Alpaca posts the month's margin interest at its end; a posting is looked
# for this many days past the first month end before none counts as none.
INTEREST_POSTING_GRACE_DAYS = 7


def _clean(value):
    if isinstance(value, (float, np.floating)):
        return round(float(value), 6) if math.isfinite(float(value)) else None
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    return value


def _weekly(series: pd.Series) -> pd.Series:
    return series.resample("W").last().dropna()


def fetch_income_activities(client, since: str | None, max_pages: int = 50) -> dict:
    """The interest (INT) and dividends (DIV) Alpaca posted to the account
    on or after ``since``, from its account activities.  ``client`` is an
    alpaca-py TradingClient (anything with its ``get(path, params)``).  A
    failed read gives ``fetched: False`` rather than failing the page."""
    out = {"since": since, "fetched": False, "interest": [], "dividends": [],
           "interest_total": 0.0, "dividend_total": 0.0}
    if not since:
        return out
    records: list = []
    token = None
    try:
        for _ in range(max_pages):
            query = {"activity_types": "INT,DIV", "direction": "asc", "page_size": 100}
            if token:
                query["page_token"] = token
            page = client.get("/account/activities", query) or []
            if not isinstance(page, list):
                raise ValueError(f"unexpected activities response: {type(page).__name__}")
            records.extend(page)
            if len(page) < 100:
                break
            token = page[-1].get("id")
            if not token:
                break
    except Exception as exc:
        logger.warning("Could not read the account's INT/DIV activities: %s", exc)
        out["error"] = str(exc)[:200]
        return out
    for rec in records:
        day = str(rec.get("date") or rec.get("transaction_time") or "")[:10]
        if not day or day < since:
            continue
        try:
            amount = float(rec.get("net_amount") or 0.0)
        except (TypeError, ValueError):
            continue
        kind = str(rec.get("activity_type") or "").upper()
        row = {"date": day, "amount": round(amount, 2), "type": kind,
               "description": str(rec.get("description") or "")[:120]}
        key = "interest" if kind.startswith("INT") else "dividends" if kind.startswith("DIV") else None
        if key:
            out[key].append(row)
    out["interest_total"] = round(sum(r["amount"] for r in out["interest"]), 2)
    out["dividend_total"] = round(sum(r["amount"] for r in out["dividends"]), 2)
    out["fetched"] = True
    return out


def paper_interest_basis(backtest_config: dict, book_start: str | None,
                         income: dict | None, today: date) -> dict:
    """The margin rate the paper basis charges, and why (see the module
    docstring).  ``status`` is ``configured``, ``charged`` (the account has
    posted margin interest), ``not_charged`` (none posted after a month end
    the book borrowed through) or ``unverified``."""
    published = float(backtest_config["margin_annual_rate"])
    configured = backtest_config.get("paper_margin_annual_rate")
    if configured is not None:
        return {"rate": float(configured), "status": "configured", "verified": True}
    income = income or {}
    if any(r["amount"] < 0 for r in income.get("interest", [])):
        return {"rate": published, "status": "charged", "verified": True,
                "posted": income.get("interest_total")}
    if book_start and income.get("fetched"):
        start = date.fromisoformat(str(book_start)[:10])
        month_end = date(start.year, start.month, calendar.monthrange(start.year, start.month)[1])
        if today > month_end + timedelta(days=INTEREST_POSTING_GRACE_DAYS):
            return {"rate": 0.0, "status": "not_charged", "verified": True,
                    "checked_through": month_end.isoformat()}
    return {"rate": published, "status": "unverified", "verified": False}


def backtest_payload(closes: dict, strategy: MomentumStrategy, config: dict,
                     live_start: str | None = None, live_equity: float | None = None,
                     paper_margin_rate: float | None = None) -> dict:
    """The page's backtest: the book's rule on both bases, the 1x comparisons
    and, once the book has started, the paper-basis curve from its start.
    The paper basis charges ``paper_margin_rate`` (default: the economic
    basis's ``margin_annual_rate``) on its loan."""
    params = strategy.params
    bt = config["backtest"]
    sym, bench = params.symbol, strategy.data.benchmark
    cost_bps = float(bt["commission_bps"]) + float(bt["slippage_bps"])
    econ_rate = float(bt["margin_annual_rate"])
    paper_rate = econ_rate if paper_margin_rate is None else float(paper_margin_rate)
    day_count = float(bt["margin_day_count"])
    margin = {
        "paper": dict(margin_annual_rate=paper_rate, day_count=day_count),
        "econ": dict(margin_annual_rate=econ_rate, day_count=day_count),
    }
    capital = float(bt["initial_capital"])
    rf = float(bt.get("risk_free_rate", 0.0))

    def levered(prices, basis):
        return simulate_levered_hold(
            prices, params.gross_target, params.rebalance_band,
            quarterly=params.quarterly_alignment, cost_bps=cost_bps,
            initial_capital=capital, **margin[basis],
        )

    def held(prices, basis):
        # 1x, bought once and held: no band, no alignment, no loan.
        return simulate_levered_hold(
            prices, 1.0, float("inf"), quarterly=False, cost_bps=cost_bps,
            initial_capital=capital, **margin[basis],
        )

    runs = {}
    for basis in ("paper", "econ"):
        frame = closes[basis]
        runs[f"lev_{basis}"] = levered(frame[sym], basis)
        runs[f"etf_{basis}"] = held(frame[sym], basis)
        runs[f"spy_{basis}"] = held(frame[bench], basis)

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
            "margin_annual_rate": econ_rate,
            "paper_margin_annual_rate": paper_rate,
            "margin_day_count": day_count,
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
                initial_capital=float(live_equity), **margin["paper"],
            )
            payload["live_reference"] = {
                "basis": "paper",
                "start": window.index[0].strftime("%Y-%m-%d"),
                "dates": [d.strftime("%Y-%m-%d") for d in ref.equity.index],
                "equity": [round(float(v), 2) for v in ref.equity.values],
                "margin_annual_rate": paper_rate,
                # Set against what Alpaca posted (trades.json "income").
                "interest_charged": round(ref.interest, 2),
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

    # What Alpaca posted since the book began decides the paper basis's
    # margin rate while backtest.paper_margin_annual_rate is null.
    income = {"since": book_start, "fetched": False, "interest": [], "dividends": [],
              "interest_total": 0.0, "dividend_total": 0.0}
    if book_start and os.environ.get(API_KEY_ENV) and os.environ.get(SECRET_KEY_ENV):
        from alpaca.trading.client import TradingClient
        client = TradingClient(os.environ[API_KEY_ENV], os.environ[SECRET_KEY_ENV], paper=True)
        income = fetch_income_activities(client, book_start)
    trades["income"] = income
    basis = paper_interest_basis(config["backtest"], book_start, income,
                                 datetime.now(MARKET_TZ).date())
    logger.info("Paper-basis margin interest: %.4f (%s)", basis["rate"], basis["status"])

    logger.info("Generating backtest data...")
    closes = strategy.fetch_backtest_closes(str(config["backtest"]["start_date"]),
                                            config["backtest"].get("end_date"))
    own = [r for r in trades.get("portfolio_history") or [] if r.get("equity") is not None]
    backtest = backtest_payload(
        closes, strategy, config,
        live_start=book_start, live_equity=own[0]["equity"] if own else None,
        paper_margin_rate=basis["rate"],
    )
    backtest["params"]["paper_interest"] = basis

    for name, data in [("portfolio", portfolio), ("backtest", backtest), ("trades", trades)]:
        path = OUTPUT_DIR / f"{name}.json"
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str))
        logger.info("Wrote %s (%d bytes)", path, path.stat().st_size)


if __name__ == "__main__":
    main()
