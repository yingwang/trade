"""The momentum book: one momentum ETF held at a fixed gross exposure.

The owner chose this in December 2026 for the account the earnings book had
(and the trend book before it): SPMO, the S&P 500 momentum ETF, held at
about 1.3 times equity on margin, for good.  There is no timing, no stop and
no moving average.  The research behind the choice (research/index_timing.py
and research/ear_study.py, Actions runs 47659862608 and 47660146675):

  - every timing overlay tried on this exposure, the 200-day average and
    volatility targeting alone or together, lost to holding the same average
    exposure throughout, after costs, on the paper basis and the economic one;
  - the earnings signals behind the earnings book trailed their own universe
    by about 1.6 points a year over 2007-2022 (and the event study's
    pre-registered verdict was FAIL), and the book was the weakest of the
    three on paper.

What the book does, live and in the backtest alike:

  - the target is ``gross_target`` (1.3) times equity in ``symbol``; the rest
    is a negative cash balance (a margin loan);
  - nothing trades while the actual gross exposure stays within
    ``rebalance_band`` (0.10) of the target; outside it the book is brought
    back to the target;
  - on the first session of each calendar quarter it is brought back to the
    target even inside the band, so a slow drift (margin interest, a long
    rally) does not persist;
  - on margin the overnight limit is Reg-T's 2x; an account whose multiplier
    says it cannot borrow holds at most 1x, and a purchase is never larger
    than the account's buying power (see ``buy_size``).

The drawdown this accepts is large: SPMO at 1.5x fell about 44% from its peak
in the backtest since 2016; at 1.3x the fall is smaller but of the same kind.

The live runner is paper_trade_momentum.py; the pure pieces are here so that
the runner, the dashboard and the tests share one definition.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from types import SimpleNamespace
from typing import Mapping, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Reg-T overnight margin: long positions up to twice equity.
REG_T_GROSS = 2.0


# ----------------------------------------------------------------------
# Parameters
# ----------------------------------------------------------------------

@dataclass(frozen=True)
class MomentumParams:
    symbol: str = "SPMO"
    gross_target: float = 1.3
    rebalance_band: float = 0.10
    quarterly_alignment: bool = True
    # Held back from the account's buying power and from the overnight
    # margin limit when sizing a purchase: the order fills at a price a
    # little different from the quote it was sized on.
    buying_power_buffer: float = 0.02

    @classmethod
    def from_config(cls, config: dict) -> "MomentumParams":
        section = (config or {}).get("momentum") or {}
        return cls(
            symbol=str(section.get("symbol", cls.symbol)).strip().upper(),
            gross_target=float(section.get("gross_target", cls.gross_target)),
            rebalance_band=float(section.get("rebalance_band", cls.rebalance_band)),
            quarterly_alignment=bool(section.get("quarterly_alignment", cls.quarterly_alignment)),
            buying_power_buffer=float(section.get("buying_power_buffer", cls.buying_power_buffer)),
        )


# ----------------------------------------------------------------------
# Schedule and band
# ----------------------------------------------------------------------

def quarter_start(day: date) -> date:
    """The first calendar day of ``day``'s quarter."""
    return date(day.year, 3 * ((day.month - 1) // 3) + 1, 1)


def quarterly_alignment_due(last_rebalance: Optional[date], today: date) -> bool:
    """Whether the quarter's alignment is still owed on ``today``.

    It is owed from the quarter's first session until the book has traded in
    the quarter: a run that misses the first session (the scheduler is often
    hours late) catches up on the next one, and a band rebalance already
    made in the quarter counts.  No earlier rebalance means it is owed.
    """
    if last_rebalance is None:
        return True
    return last_rebalance < quarter_start(today)


def band_breached(gross: float, target: float, band: float) -> bool:
    """Whether ``gross`` lies outside ``target`` plus or minus ``band``."""
    return abs(float(gross) - float(target)) > float(band) + 1e-9


def overnight_gross_cap(margin: Optional[Mapping]) -> Optional[float]:
    """The most gross exposure the account may carry overnight, from Alpaca's
    ``multiplier``: 1 for a cash account, Reg-T's 2 for any margin account
    (a multiplier of 4 is intraday buying power only).  None when unknown."""
    multiplier = (margin or {}).get("multiplier")
    if multiplier is None:
        return None
    try:
        multiplier = float(multiplier)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(multiplier) or multiplier <= 0:
        return None
    return 1.0 if multiplier < 2 else REG_T_GROSS


def effective_target(params: MomentumParams, margin: Optional[Mapping] = None) -> float:
    """The gross exposure the book aims for on this account: the configured
    target, unless the account cannot carry it overnight, in which case the
    most it can carry less the buffer (and a warning, from the caller)."""
    cap = overnight_gross_cap(margin)
    if cap is None:
        return float(params.gross_target)
    return min(float(params.gross_target), cap * (1.0 - float(params.buying_power_buffer)))


def available_buying_power(margin: Optional[Mapping]) -> Optional[float]:
    """The buying power a purchase held overnight may use: the smaller of
    Alpaca's ``buying_power`` (which with a multiplier of 4 is day-trading
    power) and ``regt_buying_power``.  None when the account gave neither."""
    values = []
    for key in ("buying_power", "regt_buying_power"):
        raw = (margin or {}).get(key)
        if raw is None:
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            continue
        if math.isfinite(value):
            values.append(max(0.0, value))
    return min(values) if values else None


# ----------------------------------------------------------------------
# The book as the broker reports it
# ----------------------------------------------------------------------

@dataclass
class BookView:
    """The account through the book's eyes at one moment."""
    equity: float
    symbol: str
    symbol_qty: float
    symbol_price: float
    symbol_value: float
    other_value: float          # holdings other than the book's ETF (the switch's leftovers)
    foreign: dict               # those holdings: symbol -> quantity
    gross: float                # long market value over equity
    target: float               # the configured gross target
    effective_target: float     # what this account can carry (see effective_target)
    band: float

    @property
    def long_value(self) -> float:
        return self.symbol_value + self.other_value

    @property
    def out_of_band(self) -> bool:
        return band_breached(self.gross, self.effective_target, self.band)

    def describe(self) -> str:
        lo = self.effective_target - self.band
        hi = self.effective_target + self.band
        text = (
            f"gross {self.gross:.3f}x of equity ${self.equity:,.0f} "
            f"(target {self.effective_target:.2f}x, band {lo:.2f}-{hi:.2f})"
        )
        if self.foreign:
            text += f"; {len(self.foreign)} holding(s) outside the book"
        return text


def assess_book(
    equity: float,
    positions: Mapping[str, float],
    prices: Mapping[str, float],
    params: MomentumParams,
    margin: Optional[Mapping] = None,
) -> BookView:
    """The book's gross exposure from the broker's equity, positions and
    quotes.  Raises ValueError when equity is not positive or a held name,
    or the book's ETF, has no usable quote: nothing may be sized then."""
    try:
        equity = float(equity)
    except (TypeError, ValueError) as exc:
        raise ValueError("account equity is not numeric") from exc
    if not math.isfinite(equity) or equity <= 0:
        raise ValueError(f"account equity {equity} is not positive")

    def quote(sym: str) -> float:
        raw = prices.get(sym)
        try:
            value = float(raw)
        except (TypeError, ValueError):
            value = float("nan")
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"no usable quote for {sym}")
        return value

    sym = params.symbol
    price = quote(sym)
    qty = 0.0
    other_value = 0.0
    foreign: dict[str, float] = {}
    for name, raw_qty in dict(positions).items():
        held = float(raw_qty or 0.0)
        if held == 0:
            continue
        if held < 0:
            raise ValueError(f"short position in {name}; the book only holds long")
        if str(name).upper() == sym:
            qty = held
        else:
            foreign[str(name)] = held
            other_value += held * quote(str(name))
    symbol_value = qty * price
    return BookView(
        equity=equity,
        symbol=sym,
        symbol_qty=qty,
        symbol_price=price,
        symbol_value=symbol_value,
        other_value=other_value,
        foreign=foreign,
        gross=(symbol_value + other_value) / equity,
        target=float(params.gross_target),
        effective_target=effective_target(params, margin),
        band=float(params.rebalance_band),
    )


def target_shares(equity: float, price: float, gross: float, other_value: float = 0.0) -> int:
    """Whole shares of the ETF that make the book's gross ``gross`` with
    ``other_value`` held besides (rounded down)."""
    if price <= 0 or equity <= 0:
        return 0
    value = max(0.0, gross * equity - other_value)
    return int(math.floor(value / price + 1e-9))


def sell_plan(view: BookView, floor: float) -> list[tuple[str, float, str]]:
    """``(symbol, quantity, why)`` sells that bring the book to its target:
    every holding outside the book in full, then the ETF's excess over the
    target (only when it is worth at least ``floor``)."""
    sells: list[tuple[str, float, str]] = [
        (name, qty, "outside the book") for name, qty in sorted(view.foreign.items())
    ]
    target_value = view.effective_target * view.equity
    excess = view.symbol_value - target_value
    if excess > 0 and excess >= floor:
        qty = int(math.floor(excess / view.symbol_price + 1e-9))
        qty = min(qty, int(view.symbol_qty))
        if qty > 0:
            sells.append((view.symbol, float(qty), "above the target"))
    return sells


@dataclass
class BuyPlan:
    shares: int
    value: float            # shares times the quote
    wanted_value: float     # what the target asks for
    capped: bool            # True when buying power or the margin limit cut it
    cap_reason: str = ""


def buy_size(view: BookView, margin: Optional[Mapping], params: MomentumParams,
             floor: float, *, cash_fallback: Optional[float] = None) -> BuyPlan:
    """How much of the ETF to buy now, from the account after its sells.

    The target asks for ``effective_target * equity`` of gross exposure; the
    purchase is the shortfall, cut to the account's buying power and to the
    overnight margin limit (each less the buffer).  Without any buying-power
    figure from the broker the purchase is cut to the cash on hand, so an
    account whose margin cannot be confirmed is not levered blind.  A
    shortfall under ``floor`` buys nothing.
    """
    price = view.symbol_price
    wanted = view.effective_target * view.equity - view.long_value
    if wanted < max(floor, price):
        return BuyPlan(0, 0.0, max(0.0, wanted), False)
    buffer = float(params.buying_power_buffer)
    limits: list[tuple[float, str]] = []
    power = available_buying_power(margin)
    if power is None:
        cash = max(0.0, float(cash_fallback or 0.0))
        limits.append((cash * (1.0 - buffer), "buying power unknown; cash only"))
    else:
        limits.append((power * (1.0 - buffer), f"buying power ${power:,.0f}"))
    cap = overnight_gross_cap(margin)
    if cap is not None:
        room = cap * (1.0 - buffer) * view.equity - view.long_value
        limits.append((room, f"overnight margin limit {cap:g}x"))
    value = wanted
    reason = ""
    for limit, why in limits:
        if limit < value:
            value, reason = max(0.0, limit), why
    shares = int(math.floor(value / price + 1e-9))
    capped = shares * price < wanted - price
    return BuyPlan(shares, shares * price, wanted, capped, reason if capped else "")


# ----------------------------------------------------------------------
# Backtest
# ----------------------------------------------------------------------

@dataclass
class LeveredHoldResult:
    equity: pd.Series
    gross: pd.Series
    rebalance_dates: list = field(default_factory=list)
    traded_value: float = 0.0
    costs: float = 0.0
    interest: float = 0.0


def simulate_levered_hold(
    prices: pd.Series,
    gross_target: float,
    band: float,
    *,
    quarterly: bool = True,
    cost_bps: float = 10.0,
    margin_annual_rate: float = 0.065,
    day_count: float = 360.0,
    initial_capital: float = 100_000.0,
) -> LeveredHoldResult:
    """The book's rule on a daily close series.

    The book buys ``gross_target`` times capital at the first close.  Each
    later close it marks the holding, charges margin interest on a negative
    cash balance for the calendar days since the previous close
    (``margin_annual_rate / day_count`` a day; cash above zero earns
    nothing, as on Alpaca's paper account), and trades back to the target
    when the gross exposure is outside ``gross_target +/- band`` or, with
    ``quarterly``, at the first close of a calendar quarter.  The trade
    happens at that close, as a live run trades at the price it measured the
    book at.  ``cost_bps`` is charged on every dollar traded, each way
    (commission and slippage together).  Fractional shares.

    The series decides the basis: a dividend-adjusted close gives the
    economic return, a close adjusted for splits only gives what an Alpaca
    paper account (which credits no dividends) can earn.
    """
    series = pd.Series(prices, dtype=float).dropna()
    series = series[series > 0]
    if series.empty:
        raise ValueError("no prices to simulate on")
    cost = float(cost_bps) / 10_000.0
    daily_rate = float(margin_annual_rate) / float(day_count)

    dates = series.index
    values = series.to_numpy(dtype=float)
    equity_out = np.empty(len(values))
    gross_out = np.empty(len(values))
    rebalance_dates: list = []
    traded = 0.0
    costs = 0.0
    interest = 0.0

    def trade_to(target_value: float, price: float, shares: float, cash: float):
        nonlocal traded, costs
        delta = target_value / price - shares
        notional = abs(delta) * price
        fee = notional * cost
        traded += notional
        costs += fee
        return shares + delta, cash - delta * price - fee

    shares, cash = trade_to(gross_target * initial_capital, values[0], 0.0, float(initial_capital))
    rebalance_dates.append(dates[0])
    last_rebalance = pd.Timestamp(dates[0]).date()
    wiped = False
    for i, price in enumerate(values):
        if i > 0:
            days = max(1, (pd.Timestamp(dates[i]) - pd.Timestamp(dates[i - 1])).days)
            if cash < 0:
                charge = -cash * daily_rate * days
                cash -= charge
                interest += charge
        equity = shares * price + cash
        if wiped or equity <= 0:
            wiped = True
            equity_out[i:] = 0.0
            gross_out[i:] = np.nan
            break
        gross = shares * price / equity
        if i > 0:
            today = pd.Timestamp(dates[i]).date()
            due = band_breached(gross, gross_target, band) or (
                quarterly and quarterly_alignment_due(last_rebalance, today)
            )
            if due:
                shares, cash = trade_to(gross_target * equity, price, shares, cash)
                equity = shares * price + cash
                gross = shares * price / equity
                rebalance_dates.append(dates[i])
                last_rebalance = today
        equity_out[i] = equity
        gross_out[i] = gross
    return LeveredHoldResult(
        equity=pd.Series(equity_out, index=dates),
        gross=pd.Series(gross_out, index=dates),
        rebalance_dates=rebalance_dates,
        traded_value=traded,
        costs=costs,
        interest=interest,
    )


def performance_metrics(equity: pd.Series, risk_free_rate: float = 0.0) -> dict:
    """Total return, CAGR, volatility, Sharpe, max drawdown and Calmar of a
    daily equity curve (annualized on 252 sessions; CAGR on calendar time)."""
    curve = pd.Series(equity, dtype=float).dropna()
    if len(curve) < 2 or curve.iloc[0] <= 0:
        return {}
    start, end = pd.Timestamp(curve.index[0]), pd.Timestamp(curve.index[-1])
    years = max((end - start).days / 365.25, 1e-9)
    total = float(curve.iloc[-1] / curve.iloc[0] - 1.0)
    cagr = float((curve.iloc[-1] / curve.iloc[0]) ** (1.0 / years) - 1.0) if curve.iloc[-1] > 0 else -1.0
    returns = curve.pct_change().dropna()
    vol = float(returns.std(ddof=0) * math.sqrt(252)) if len(returns) else float("nan")
    daily_rf = (1.0 + float(risk_free_rate)) ** (1.0 / 252) - 1.0
    excess = returns - daily_rf
    sharpe = (
        float(excess.mean() / returns.std(ddof=0) * math.sqrt(252))
        if len(returns) and returns.std(ddof=0) > 0 else float("nan")
    )
    drawdown = curve / curve.cummax() - 1.0
    max_dd = float(drawdown.min())
    calmar = float(cagr / abs(max_dd)) if max_dd < 0 else float("nan")
    return {
        "start": start.strftime("%Y-%m-%d"),
        "end": end.strftime("%Y-%m-%d"),
        "total_return": total,
        "cagr": cagr,
        "volatility": vol,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "calmar": calmar,
    }


def book_start_from_state(state: Optional[Mapping]) -> Optional[str]:
    """The New York date of the book's first fill (YYYY-MM-DD), from the
    runner's trade history, or None before it has traded.  The runner stamps
    each attempt with the runner's clock, which during the session (where
    every live order goes out) carries New York's date."""
    days = []
    for entry in (state or {}).get("trade_history") or []:
        for trade in entry.get("trades") or []:
            if trade.get("status") in {"filled", "partial_fill", "partial_fill_open"} and float(
                trade.get("qty") or 0
            ) > 0:
                stamp = str(trade.get("time") or entry.get("date") or "")[:10]
                if stamp:
                    days.append(stamp)
    return min(days) if days else None


def next_quarter_start(day: date) -> date:
    start = quarter_start(day)
    month = start.month + 3
    return date(start.year + (month > 12), (month - 1) % 12 + 1, 1)


# ----------------------------------------------------------------------
# Strategy object the runner and the dashboard use
# ----------------------------------------------------------------------

class MomentumStrategy:
    """What paper_trade_common.run_main expects of a strategy, for this book.

    ``data`` is the shared MarketData (the runner's broker reads its
    ``fetch_recent_splits`` for the split guard, and ``fetch_adv`` for the
    liquidity check); ``optimizer.stop_loss_pct`` is 0, so the runner's
    fixed stop never fires.  The live sizing itself lives in
    paper_trade_momentum.py and uses the broker's quotes and equity, not
    Yahoo's prices.
    """

    def __init__(self, config: dict):
        from quant.data.market_data import MarketData

        self.config = config
        self.params = MomentumParams.from_config(config)
        self.data = MarketData(config)
        self.optimizer = SimpleNamespace(stop_loss_pct=0.0)
        self.last_prices_: Optional[pd.DataFrame] = None
        self.last_decision_: Optional[dict] = None
        self.last_scores_ = None

    def target_weights(self, margin: Optional[Mapping] = None) -> pd.Series:
        return pd.Series({self.params.symbol: effective_target(self.params, margin)}, dtype=float)

    def _latest_close(self) -> float:
        start = (datetime.now() - timedelta(days=14)).strftime("%Y-%m-%d")
        prices = self.data.fetch_prices(start=start)
        self.last_prices_ = prices
        series = prices[self.params.symbol].dropna()
        if series.empty:
            raise ValueError(f"no recent close for {self.params.symbol}")
        return float(series.iloc[-1])

    def get_current_portfolio(self, capital: float = None, prev_weights=None,
                              prices: Optional[Mapping] = None, **_context) -> pd.DataFrame:
        """The target as the other books publish theirs (used by the runner's
        --reconcile and by nothing on the trading path)."""
        sym = self.params.symbol
        price = float((prices or {}).get(sym) or self._latest_close())
        weight = float(self.params.gross_target)
        capital = float(capital or self.config.get("backtest", {}).get("initial_capital", 100_000))
        dollars = weight * capital
        self.last_decision_ = {"gross_target": weight, "band": self.params.rebalance_band}
        return pd.DataFrame(
            {
                "score": [np.nan],
                "weight": [weight],
                "weight_pct": [round(weight * 100, 2)],
                "dollars": [round(dollars, 2)],
                "shares": [target_shares(capital, price, weight)],
                "price": [round(price, 2)],
            },
            index=pd.Index([sym]),
        )

    # -- dashboard only (pulls Yahoo prices; never on the trading path) --

    def fetch_backtest_closes(self, start: str, end: Optional[str] = None) -> dict:
        """``{"paper": closes adjusted for splits only, "econ": dividend-adjusted
        closes}`` for the ETF and the benchmark, from one Yahoo download."""
        import yfinance as yf
        from quant.data.market_data import MarketData

        symbols = [self.params.symbol, self.data.benchmark]
        raw = yf.download(
            symbols, start=start, end=MarketData._exclusive_download_end(end),
            auto_adjust=False, progress=False,
        )
        if raw is None or raw.empty:
            raise RuntimeError("Yahoo returned no prices for the momentum backtest")
        paper = raw["Close"].reindex(columns=symbols)
        econ = raw["Adj Close"].reindex(columns=symbols)
        first = paper[self.params.symbol].first_valid_index()
        paper = paper.loc[first:].dropna(how="any")
        econ = econ.loc[first:].dropna(how="any")
        self.last_prices_ = econ
        return {"paper": paper, "econ": econ}
