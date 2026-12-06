"""Candidate one of the 2026-12-06 review: a leveraged index trend switch with
volatility targeting, and its variants 1b, 1c and 1d (research only).

Rule (every signal at the close of T, on total-return prices):
  trend   on when P > SMA200 * 1.01, off when P < SMA200 * 0.99, else unchanged
  vol     sigma_hat = max(sigma20, sigma63), daily std * sqrt(252)
  target  E = 1{trend on} * min(cap, 18% / sigma_hat), cap 2.0
  book    E <= 1: SPY E + BIL 1-E;  1 < E <= 2: SSO E-1 + SPY 2-E;  off: BIL
  trades  only when the trend state changes, when |E - E_held| >= 0.15, or on
          the forced alignment every 5 sessions (anchored on 2000-01-03)
Variants:
  1b  at each month start, the one of SPY / QQQ / IWM / EFA with the best
      252-day return over BIL (2x legs SSO / QLD / UWM, EFA 1x only), same rule
  1c  the rule on a momentum index.  Research series: Ken French's daily
      big-cap winners (Big-High of the 2x3 size / momentum sort, from 1926)
      less 1% a year.  Live instrument: SPMO (the proxy before 2015-10), levered
      on margin (cap 1.5, 6.5%/360 on the borrowed part) or topped up with SSO
  1d  as main, but with the trend off 50% IEF + 50% BIL while IEF is above its
      own 200-day average
Everything the reviewer required is here: four-way attribution (buy-and-hold
at the same average exposure, the vol target alone, the 200-day switch alone,
both), T+1 close as the main fill with T+2 / T+4 and a Monte Carlo dropping 25%
of sessions, an economic and a paper caliber (Alpaca paper credits no
dividends and pays nothing on cash), margin at 6.5%/360, parameters frozen
before any result with a registered grid and its deflated Sharpe, a book-own
drawdown gate (halve, re-open after the trend turns back on), and stress
windows on French data back to 1929.

Runs on Actions only (research.yml).  It downloads Yahoo prices and two zip
files from the Ken French data library; never run it on a local machine.

    python research/index_timing.py --variant all --mc 200
"""
from __future__ import annotations

import argparse
import hashlib
import io
import itertools
import math
import re
import sys
import time
import urllib.request
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from statistics import NormalDist
from typing import Callable

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Registration.  Frozen on 2026-12-06 before any output of this script was
# seen.  The grid only shows how sensitive the frozen choice is; nothing is
# picked from it.  Decision rules registered at the same time:
#   R1  2016 on (post-publication), if "both" has a Calmar no higher than
#       "vol target alone", drop the trend switch (reviewer, change 2).
#   R2  2016 on, if "both" beats buy-and-hold at the same average exposure on
#       neither Sharpe nor Calmar, the rule has stopped working (design).
#   R3  if the main book's 2007-2015 max drawdown is worse than -30%, sigma*
#       goes from 18% to 15%, no stop-loss is added (design).
# ----------------------------------------------------------------------------
REGISTERED_ON = "2026-12-06"
FROZEN = {"sma": 200, "hysteresis": 0.01, "sigma_target": 0.18, "vol_window": "max", "cap": 2.0}
FROZEN_1C = {**FROZEN, "cap": 1.5}
NO_TRADE_BAND = 0.15
ALIGN_EVERY = 5
ALIGN_ANCHOR = "2000-01-03"
COST_PER_SIDE = 0.0010          # 5 bp per side plus 5 bp slippage, every asset
MAIN_LAG = 1                    # signal at the close of T, fill at the close of T+1
LAGS = (1, 2, 4)
MC_DROP = 0.25                  # share of sessions without a run
MC_RUNS = 200
SEED = 20261206
GATE_DRAWDOWN = 0.25
GATE_CUT = 0.5
ALPACA_MARGIN = 0.065           # per year, 360-day basis, on the borrowed part
RF_SPREAD = 0.015               # margin sensitivity: T-bill + 1.5%
BENCH_MARGIN = 0.06             # levered benchmarks, as research/benchmarks.py
SYN2X_SPREAD = 0.004            # r2x = 2r - (rf + 0.4%) - 0.9%, per year
SYN2X_FEE = 0.009
BIL_FEE = 0.001354
BIG_HIGH_COST = 0.01
RF_SHARPE = 0.04
MOM_LOOKBACK_1B = 252
IEF_SMA_1D = 200
GRID = {
    "sma": (150, 200, 250),
    "hysteresis": (0.0, 0.01, 0.02),
    "sigma_target": (0.15, 0.18, 0.22),
    "vol_window": ("max", "20", "63"),
    "cap": (1.5, 2.0),
}

YAHOO_START = "1993-01-01"
YAHOO_TICKERS = ["SPY", "SSO", "BIL", "IEF", "QQQ", "QLD", "IWM", "UWM", "EFA", "SPMO", "MTUM", "^IRX"]
YAHOO_REQUIRED = ["SPY", "SSO", "BIL", "IEF", "QQQ", "QLD", "IWM", "UWM", "EFA", "SPMO", "^IRX"]
FRENCH_BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FRENCH_MOM_ZIP = FRENCH_BASE + "6_Portfolios_ME_Prior_12_2_Daily_CSV.zip"
FRENCH_FF_ZIP = FRENCH_BASE + "F-F_Research_Data_Factors_daily_CSV.zip"
STATIC_START = "2007-01-01"
OUT_DIR = Path("research/out")

FIVE_YEAR_START = "2021-10-22"
SEGMENT_STARTS = [
    ("2007", "2007 起", "2007-01-01"),
    ("2010", "2010 起", "2010-01-01"),
    ("2016", "2016 起（发表后）", "2016-01-01"),
    ("5y", "2021-10-22 起（五年窗）", FIVE_YEAR_START),
]
CRISES = [
    ("1929-09 至 1932-07", "1929-09-01", "1932-07-31"),
    ("1987 股灾（8–12 月）", "1987-08-01", "1987-12-31"),
    ("2000-03 至 2002-10", "2000-03-01", "2002-10-31"),
    ("2007-10 至 2009-03", "2007-10-01", "2009-03-31"),
    ("2009 动量崩盘（3–6 月）", "2009-03-01", "2009-06-30"),
    ("2020-02 至 03", "2020-02-01", "2020-03-31"),
    ("2022", "2022-01-01", "2022-12-31"),
    ("2025-03 至 04", "2025-03-01", "2025-04-30"),
]
CALS = ("经济", "纸面")
CAL_ID = {"经济": "econ", "纸面": "paper"}


# ----------------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------------
class Report:
    def __init__(self):
        self.lines: list[str] = []

    def __call__(self, text: str = "") -> None:
        print(text, flush=True)
        self.lines.append(text)

    def table(self, headers, rows) -> None:
        out = ["| " + " | ".join(str(h) for h in headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
        out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
        self("\n".join(out))

    def save(self, path: Path) -> None:
        path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")


def _ok(x) -> bool:
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def pct(x, d: int = 1) -> str:
    return f"{float(x) * 100:.{d}f}%" if _ok(x) else "—"


def f2(x) -> str:
    return f"{float(x):.2f}" if _ok(x) else "—"


def pp(x) -> str:
    return f"{float(x) * 100:+.1f}" if _ok(x) else "—"


def day(ts) -> str:
    return pd.Timestamp(ts).strftime("%Y-%m-%d")


def digest(values) -> str:
    arr = np.round(np.asarray(values, dtype=float), 6)
    return hashlib.sha256(arr.tobytes()).hexdigest()[:12]


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def http_get(url: str, tries: int = 4) -> bytes:
    last = None
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; research-script)"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                return resp.read()
        except Exception as exc:  # network hiccup: wait and retry
            last = exc
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"download failed: {url}: {last}")


def zip_csv_text(blob: bytes) -> tuple[str, str]:
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if len(names) != 1:
            raise ValueError(f"expected one CSV in the zip, found {zf.namelist()}")
        return names[0], zf.read(names[0]).decode("latin-1")


def _is_date8(cell: str) -> bool:
    return len(cell) == 8 and cell.isdigit()


def parse_french(text: str, section: str | None = None) -> pd.DataFrame:
    """One daily table of a Ken French CSV, in decimals.

    ``section`` is a regular expression for the title line of the wanted table
    (case ignored), e.g. r"value\\s*weight"; without it the first table is
    read.  The header is the line just above the first YYYYMMDD row; the
    table ends at the first line that is not a dated row.  -99.99 / -999 mean
    missing.
    """
    lines = text.splitlines()
    i = 0
    if section is not None:
        pattern = re.compile(section, re.IGNORECASE)
        while i < len(lines) and not pattern.search(lines[i]):
            i += 1
        if i == len(lines):
            raise ValueError(f"section {section!r} not found in the French file")
        i += 1
    header = None
    while i + 1 < len(lines):
        cells = [c.strip() for c in lines[i].split(",")]
        nxt = lines[i + 1].split(",")[0].strip()
        if _is_date8(nxt) and not _is_date8(cells[0]) and len(cells) >= 2:
            header = [c for c in cells[1:]]
            break
        i += 1
    if header is None:
        raise ValueError("no table header found in the French file")
    while header and header[-1] == "":
        header.pop()
    dates, rows = [], []
    for line in lines[i + 1:]:
        cells = [c.strip() for c in line.split(",")]
        if _is_date8(cells[0]):
            vals = [float(x) if x else math.nan for x in cells[1:1 + len(header)]]
            vals += [math.nan] * (len(header) - len(vals))
            dates.append(cells[0])
            rows.append(vals)
        elif rows:
            break
    if not rows:
        raise ValueError("empty French table")
    df = pd.DataFrame(rows, index=pd.to_datetime(dates, format="%Y%m%d"), columns=header)
    df = df.where(df > -99.0)
    return df / 100.0


def big_high_column(cols) -> str:
    norm = {c: re.sub(r"[^A-Z0-9]", "", str(c).upper()) for c in cols}
    hits = [c for c, k in norm.items() if k.startswith("BIG") and "HI" in k]
    if len(hits) != 1:
        hits = [c for c, k in norm.items() if k.startswith("ME2") and "HI" in k]
    if len(hits) != 1:
        raise ValueError(f"cannot find the Big-High column among {list(cols)}")
    return hits[0]


def _field(df, name: str, tickers: list[str]):
    if df is None or len(df) == 0:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        if name not in df.columns.get_level_values(0):
            return None
        out = df[name]
    else:
        if name not in df.columns:
            return None
        out = df[[name]].rename(columns={name: tickers[0]})
    out = out.copy()
    idx = pd.DatetimeIndex(out.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    out.index = idx.normalize()
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out.reindex(columns=list(tickers)).astype(float)


def yahoo_prices(tickers, start: str, end_excl: str, need_adj: bool = True):
    """(adjusted closes, unadjusted closes); Yahoo's Close is split-adjusted only."""
    import yfinance as yf

    tickers = list(tickers)

    def get(tks, auto):
        last = None
        for attempt in range(3):
            try:
                return yf.download(tks, start=start, end=end_excl, auto_adjust=auto, actions=False,
                                   progress=False, threads=True)
            except Exception as exc:  # rate limit or a dropped connection
                last = exc
                time.sleep(20 * (attempt + 1))
        raise RuntimeError(f"Yahoo download failed for {len(tks)} tickers: {last}")

    df = get(tickers, False)
    close = _field(df, "Close", tickers)
    adj = _field(df, "Adj Close", tickers) if need_adj else None
    if close is None:
        close = pd.DataFrame(columns=tickers, dtype=float)
    missing = [t for t in tickers if t not in close or close[t].dropna().empty]
    if missing:
        time.sleep(15)
        df2 = get(missing, False)
        c2 = _field(df2, "Close", missing)
        if c2 is not None:
            close = close.combine_first(c2)
        if need_adj:
            a2 = _field(df2, "Adj Close", missing)
            if a2 is not None:
                adj = a2 if adj is None else adj.combine_first(a2)
    if need_adj and (adj is None or any(t not in adj or adj[t].dropna().empty for t in tickers)):
        a3 = _field(get(tickers, True), "Close", tickers)
        if a3 is not None:
            adj = a3 if adj is None else adj.combine_first(a3)
    close = close.reindex(columns=tickers)
    if adj is not None:
        adj = adj.reindex(columns=tickers)
    return adj, close


@dataclass
class Data:
    adj: pd.DataFrame
    raw: pd.DataFrame
    ff: pd.DataFrame
    mom: pd.DataFrame
    bh_col: str
    ew_econ: pd.Series
    ew_paper: pd.Series


def load_data(rep: Report, end: str | None) -> Data:
    from quant.data.market_data import MarketData
    from quant.utils.config import load_config
    from research.factor_lab import fetch_universe

    end_excl = MarketData._exclusive_download_end(end)
    rep("## 数据来源（起止日期、行数、内容哈希，用于复现）\n")
    adj, raw = yahoo_prices(YAHOO_TICKERS, YAHOO_START, end_excl)
    bad = [t for t in YAHOO_REQUIRED if raw[t].dropna().empty or (t != "^IRX" and adj[t].dropna().empty)]
    if bad:
        raise RuntimeError(f"Yahoo returned nothing for {bad}")
    rows = []
    for t in YAHOO_TICKERS:
        s = raw[t].dropna()
        a = adj[t].dropna()
        if s.empty:
            rows.append([t, "—", "—", 0, "—", "—"])
            continue
        rows.append([t, day(s.index[0]), day(s.index[-1]), len(s), digest(a.to_numpy()) if len(a) else "—",
                     digest(s.to_numpy())])
    rep(f"Yahoo 日线（yfinance，下载截止 {end_excl} 前一日；复权列 = Adj Close，不复权列 = Close，只做拆股调整）：\n")
    rep.table(["代码", "起", "止", "行数", "复权哈希", "不复权哈希"], rows)

    blob = http_get(FRENCH_MOM_ZIP)
    mom_name, mom_text = zip_csv_text(blob)
    mom = parse_french(mom_text, r"value\s*weight")
    bh_col = big_high_column(mom.columns)
    blob2 = http_get(FRENCH_FF_ZIP)
    ff_name, ff_text = zip_csv_text(blob2)
    ff = parse_french(ff_text)
    ff.columns = [c.strip() for c in ff.columns]
    for need in ("Mkt-RF", "RF"):
        if need not in ff.columns:
            raise ValueError(f"French factors file has no {need} column: {list(ff.columns)}")
    bh = mom[bh_col].dropna()
    rep("\nKen French 数据（Dartmouth 数据库）：\n")
    rep.table(["文件", "取用", "起", "止", "行数", "哈希"], [
        [f"{FRENCH_MOM_ZIP.rsplit('/', 1)[-1]} → {mom_name}", f"Value Weighted 段，列 {bh_col!r}",
         day(bh.index[0]), day(bh.index[-1]), len(bh), digest(bh.to_numpy())],
        [f"{FRENCH_FF_ZIP.rsplit('/', 1)[-1]} → {ff_name}", "Mkt-RF、RF",
         day(ff.index[0]), day(ff.index[-1]), len(ff), digest(ff[["Mkt-RF", "RF"]].to_numpy())],
    ])

    config = load_config("config.yaml")
    closes, _, _, _bench, symbols, _, _ = fetch_universe(config, "static", STATIC_START, end)
    ew_econ = closes[symbols].pct_change(fill_method=None).mean(axis=1)
    _, raw_u = yahoo_prices(symbols, STATIC_START, end_excl, need_adj=False)
    ew_paper = raw_u.reindex(columns=symbols).pct_change(fill_method=None).mean(axis=1)
    rep(f"\n静态 100 只等权（research/factor_lab.fetch_universe，config.yaml，与 benchmarks.py 相同）："
        f"{len(symbols)} 只，复权 {day(closes.index[0])} 至 {day(closes.index[-1])} 共 {len(closes)} 行"
        f"（哈希 {digest(ew_econ.dropna().to_numpy())}）；不复权 {len(raw_u)} 行"
        f"（哈希 {digest(ew_paper.dropna().to_numpy())}）。幸存者偏差照旧存在。")
    return Data(adj=adj, raw=raw, ff=ff, mom=mom, bh_col=bh_col, ew_econ=ew_econ, ew_paper=ew_paper)


# ----------------------------------------------------------------------------
# Return sets
# ----------------------------------------------------------------------------
def calendar_days(dates: pd.DatetimeIndex) -> np.ndarray:
    d = np.diff(dates.values.astype("datetime64[D]")).astype(float)
    return np.concatenate([[1.0], d])


def anchor_days(dates: pd.DatetimeIndex, every: int = ALIGN_EVERY) -> np.ndarray:
    bd = np.busday_count(np.datetime64(ALIGN_ANCHOR), dates.values.astype("datetime64[D]"))
    return np.mod(bd, every) == 0


def density_ann(dates: pd.DatetimeIndex) -> np.ndarray:
    """Sessions per year from the trailing 365 days only (Saturdays traded before 1952)."""
    cnt = pd.Series(1.0, index=dates).rolling("365D").sum().to_numpy()
    elapsed = (dates - dates[0]).days.to_numpy().astype(float) + 1.0
    return cnt * 365.0 / np.minimum(365.0, elapsed)


def splice(real: pd.Series, synthetic: pd.Series) -> pd.Series:
    """The real series from its first valid return on, the synthetic one before."""
    first = real.first_valid_index()
    if first is None:
        return synthetic
    return synthetic.where(synthetic.index < first, real)


def levered(r: pd.Series, lev: float, days: pd.Series) -> pd.Series:
    """Daily rebalanced at ``lev``, 6% a year on the borrowed part."""
    d = days.reindex(r.index)
    return lev * r - (lev - 1.0) * BENCH_MARGIN * d / 365.0


@dataclass
class Book:
    """Asset returns of one caliber on one calendar; 'CASH' is the cash asset."""
    label: str
    returns: pd.DataFrame
    borrow: np.ndarray          # per-session rate on a negative cash balance
    cash_cost: bool             # the cash asset is a traded ETF (BIL) and pays costs
    anchor: np.ndarray          # forced-alignment sessions

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.returns.index


@dataclass
class FrenchSet:
    dates: pd.DatetimeIndex
    book: Book
    px: dict
    ann: np.ndarray
    borrow: dict
    benches: dict
    days: pd.Series


@dataclass
class YahooSet:
    dates: pd.DatetimeIndex
    books: dict
    px: dict
    bil_level: pd.Series
    borrow: dict
    benches: dict
    spmo_first: pd.Timestamp
    tracking: list


def build_french(data: Data) -> FrenchSet:
    dates = data.ff.index.intersection(data.mom.index).sort_values()
    ff = data.ff.loc[dates]
    days = pd.Series(calendar_days(dates), index=dates)
    rf = ff["RF"].fillna(0.0)
    mkt = ff["Mkt-RF"] + rf
    bh = data.mom.loc[dates, data.bh_col] - BIG_HIGH_COST * days / 365.0
    fee = (SYN2X_SPREAD + SYN2X_FEE) * days / 365.0
    rets = pd.DataFrame({"MKT": mkt, "MKT2X": 2.0 * mkt - rf - fee, "BH": bh, "CASH": rf}, index=dates)
    borrow = {"rf+1.5%": (rf + RF_SPREAD * days / 365.0).to_numpy(),
              "6.5%/360": (ALPACA_MARGIN * days / 360.0).to_numpy()}
    book = Book("French 经济", rets, borrow["rf+1.5%"], True, anchor_days(dates))
    px = {"MKT": (1.0 + mkt.fillna(0.0)).cumprod(), "BH": (1.0 + bh.fillna(0.0)).cumprod()}
    benches = {
        "BH−1%": (bh, 1.0),
        "BH−1% 1.5x": (levered(bh, 1.5, days), 1.5),
        "French 市场": (mkt, 1.0),
        "French 市场 1.5x": (levered(mkt, 1.5, days), 1.5),
    }
    return FrenchSet(dates, book, px, density_ann(dates), borrow, benches, days)


def build_yahoo(data: Data, F: FrenchSet) -> YahooSet:
    dates = data.adj["SPY"].dropna().index
    adj = data.adj.reindex(dates).ffill()
    raw = data.raw.reindex(dates).ffill()
    days = pd.Series(calendar_days(dates), index=dates)
    # T-bill accrual for session t uses the ^IRX yield known at the close of t-1.
    rf = (raw["^IRX"].shift(1) / 100.0 * days / 360.0).fillna(0.0)

    def acc(rate: float) -> pd.Series:
        return rate * days / 365.0

    ra = adj.pct_change(fill_method=None)
    rr = raw.pct_change(fill_method=None)

    def syn(r: pd.Series) -> pd.Series:
        return 2.0 * r - rf - acc(SYN2X_SPREAD) - acc(SYN2X_FEE)

    bh_lvl = F.px["BH"]
    bh_y = bh_lvl.reindex(dates, method="ffill").pct_change(fill_method=None)
    bh_y = bh_y.where(dates <= bh_lvl.index[-1])
    bil_syn = rf - acc(BIL_FEE)
    econ = pd.DataFrame({
        "SPY": ra["SPY"], "SSO": splice(ra["SSO"], syn(ra["SPY"])),
        "QQQ": ra["QQQ"], "QLD": splice(ra["QLD"], syn(ra["QQQ"])),
        "IWM": ra["IWM"], "UWM": splice(ra["UWM"], syn(ra["IWM"])),
        "EFA": ra["EFA"], "IEF": ra["IEF"],
        "SPMO": splice(ra["SPMO"], bh_y),
        "CASH": splice(ra["BIL"], bil_syn),
    }, index=dates)
    paper = pd.DataFrame({
        "SPY": rr["SPY"], "SSO": splice(rr["SSO"], syn(rr["SPY"])),
        "QQQ": rr["QQQ"], "QLD": splice(rr["QLD"], syn(rr["QQQ"])),
        "IWM": rr["IWM"], "UWM": splice(rr["UWM"], syn(rr["IWM"])),
        "EFA": rr["EFA"], "IEF": rr["IEF"],
        "SPMO": splice(rr["SPMO"], bh_y),
        "CASH": 0.0,
    }, index=dates)
    borrow = {"6.5%/360": (ALPACA_MARGIN * days / 360.0).to_numpy(),
              "rf+1.5%": (rf + acc(RF_SPREAD)).to_numpy()}
    anchor = anchor_days(dates)
    books = {"经济": Book("Yahoo 经济", econ, borrow["6.5%/360"], True, anchor),
             "纸面": Book("Yahoo 纸面", paper, borrow["6.5%/360"], False, anchor)}
    px = {t: adj[t] for t in ("SPY", "QQQ", "IWM", "EFA", "IEF")}
    px["SPMO"] = (1.0 + econ["SPMO"].fillna(0.0)).cumprod()
    bil_level = (1.0 + econ["CASH"].fillna(0.0)).cumprod()
    spmo_first = ra["SPMO"].first_valid_index()

    benches = {}
    for cal, r_spy, r_spmo, ew, spliced in (
        ("经济", ra["SPY"], ra["SPMO"], data.ew_econ.reindex(dates), econ["SPMO"]),
        ("纸面", rr["SPY"], rr["SPMO"], data.ew_paper.reindex(dates), paper["SPMO"].where(dates >= spmo_first)),
    ):
        benches[cal] = {
            "SPY": (r_spy, 1.0),
            "SPY 1.5x": (levered(r_spy, 1.5, days), 1.5),
            "SPMO": (r_spmo, 1.0),
            "SPMO 1.5x": (levered(r_spmo, 1.5, days), 1.5),
            "SPMO←BH 1.5x": (levered(spliced, 1.5, days), 1.5),
            "等权100": (ew, 1.0),
            "等权100 1.5x": (levered(ew, 1.5, days), 1.5),
        }
    tracking = [
        ("BIL 合成（^IRX − 0.135%）vs BIL，经济", bil_syn, ra["BIL"], None, None),
        ("SSO 合成 vs SSO，经济（复权）", syn(ra["SPY"]), ra["SSO"], None, None),
        ("SSO 合成 vs SSO，纸面（不复权）", syn(rr["SPY"]), rr["SSO"], None, None),
        ("QLD 合成 vs QLD，经济", syn(ra["QQQ"]), ra["QLD"], None, None),
        ("UWM 合成 vs UWM，经济", syn(ra["IWM"]), ra["UWM"], None, None),
        ("Big-High − 1% vs SPMO，经济", bh_y, ra["SPMO"], None, None),
        ("Big-High − 1% vs MTUM，经济", bh_y, ra["MTUM"], None, None),
        ("Big-High − 1% vs MTUM，2013-04 至 2015-10", bh_y, ra["MTUM"], "2013-04-01", "2015-10-31"),
        ("French 市场 vs SPY，经济", F.px["MKT"].reindex(dates, method="ffill").pct_change(fill_method=None)
         .where(dates <= F.dates[-1]), ra["SPY"], None, None),
    ]
    return YahooSet(dates, books, px, bil_level, borrow, benches, spmo_first, tracking)


# ----------------------------------------------------------------------------
# Signals
# ----------------------------------------------------------------------------
def trend_state(px: np.ndarray, sma: np.ndarray, band: float) -> np.ndarray:
    """Hysteresis switch, advanced one session at a time on data up to that session."""
    out = np.zeros(len(px), dtype=bool)
    on = False
    up, dn = 1.0 + band, 1.0 - band
    for i, (p, m) in enumerate(zip(px.tolist(), sma.tolist())):
        if p == p and m == m:
            if on:
                if p < m * dn:
                    on = False
            elif p > m * up:
                on = True
        out[i] = on
    return out


def vol_estimate(px: pd.Series, window: str) -> np.ndarray:
    """Daily return std over the trailing window ending at the session itself."""
    r = px.pct_change(fill_method=None)
    s20 = r.rolling(20).std()
    s63 = r.rolling(63).std()
    if window == "max":
        s = pd.concat([s20, s63], axis=1).max(axis=1, skipna=False)
    elif window == "20":
        s = s20
    elif window == "63":
        s = s63
    else:
        raise ValueError(window)
    return s.to_numpy(dtype=float)


@dataclass
class Signal:
    on: np.ndarray
    ehat: np.ndarray
    valid: np.ndarray
    first: int


def make_signal(px: pd.Series, p: dict, ann) -> Signal:
    arr = px.to_numpy(dtype=float)
    sma = px.rolling(int(p["sma"])).mean().to_numpy(dtype=float)
    on = trend_state(arr, sma, float(p["hysteresis"]))
    sig = vol_estimate(px, p["vol_window"]) * np.sqrt(ann)
    valid = np.isfinite(sma) & np.isfinite(sig) & (sig > 0)
    if not valid.any():
        raise ValueError("the signal is never defined")
    safe = np.where(valid, sig, 1.0)
    ehat = np.where(valid, np.minimum(float(p["cap"]), float(p["sigma_target"]) / safe), 0.0)
    return Signal(on & valid, ehat, valid, int(np.argmax(valid)))


@dataclass
class Plan:
    assets: list
    lev: list
    key: list          # regime code per signal session; a change forces a trade
    E: list            # target notional exposure per signal session
    on: list           # trend on (for the drawdown gate's re-opening)
    first: int         # first signal session with a target
    weights: Callable


def pair_weights(assets: list, one: str, two: str | None) -> Callable:
    """E <= 1: one E + cash; E > 1: two E-1 + one 2-E; without a 2x leg the rest is margin."""
    k = len(assets)
    i1 = assets.index(one)
    i2 = assets.index(two) if two else None
    c = assets.index("CASH")

    def w(E: float, key: int) -> list:
        out = [0.0] * k
        if key <= 0 or E <= 0.0:
            out[c] = 1.0
        elif E <= 1.0 or i2 is None:
            out[i1] = E
            out[c] = 1.0 - E
        else:
            out[i2] = E - 1.0
            out[i1] = 2.0 - E
        return out

    return w


def plan_from(sig: Signal, assets: list, lev: list, wfn: Callable, mode: str = "both",
              level: float | None = None) -> Plan:
    v = sig.valid
    if mode == "both":
        on = sig.on & v
        E = np.where(on, sig.ehat, 0.0)
    elif mode == "vol":
        on = v.copy()
        E = np.where(v, sig.ehat, 0.0)
    elif mode == "trend":
        on = sig.on & v
        E = np.where(on, float(level), 0.0)
    elif mode == "const":
        on = v.copy()
        E = np.where(v, float(level), 0.0)
    else:
        raise ValueError(mode)
    E = np.nan_to_num(E)
    return Plan(list(assets), list(lev), on.astype(int).tolist(), E.tolist(), on.tolist(), sig.first, wfn)


def plan_1b(Y: YahooSet, params: dict = FROZEN) -> Plan:
    idx = [("SPY", "SSO", 2.0), ("QQQ", "QLD", 2.0), ("IWM", "UWM", 2.0), ("EFA", None, 1.0)]
    assets = ["SPY", "SSO", "QQQ", "QLD", "IWM", "UWM", "EFA", "CASH"]
    lev = [1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 0.0]
    sigs = [make_signal(Y.px[a], {**params, "cap": min(params["cap"], cap)}, 252.0) for a, _, cap in idx]
    px = np.column_stack([Y.px[a].to_numpy(dtype=float) for a, _, _ in idx])
    bil = Y.bil_level.to_numpy(dtype=float)
    dates = Y.dates
    n = len(dates)
    month = dates.month.to_numpy()
    month_start = np.r_[True, month[1:] != month[:-1]]
    valid_all = np.all(np.column_stack([s.valid for s in sigs]), axis=1)
    L = MOM_LOOKBACK_1B
    sel, first = -1, None
    key, E, on = [0] * n, [0.0] * n, [False] * n
    for t in range(n):
        if month_start[t] and t >= L and valid_all[t]:
            past = px[t - L]
            if np.all(np.isfinite(past)) and np.all(np.isfinite(px[t])):
                score = px[t] / past - bil[t] / bil[t - L]
                sel = int(np.argmax(score))
                if first is None:
                    first = t
        if sel >= 0 and valid_all[t] and sigs[sel].on[t]:
            E[t] = float(sigs[sel].ehat[t])
            key[t] = sel + 1
            on[t] = True
    if first is None:
        raise ValueError("1b never had all four indices")
    pairs = [(assets.index(a), assets.index(b) if b else None) for a, b, _ in idx]
    c = assets.index("CASH")

    def w(Ev: float, k: int) -> list:
        out = [0.0] * len(assets)
        if k <= 0 or Ev <= 0.0:
            out[c] = 1.0
            return out
        i1, i2 = pairs[k - 1]
        if Ev <= 1.0 or i2 is None:
            e = min(Ev, 1.0) if i2 is None else Ev
            out[i1] = e
            out[c] = 1.0 - e
        else:
            out[i2] = Ev - 1.0
            out[i1] = 2.0 - Ev
        return out

    return Plan(assets, lev, key, E, on, first, w)


def plan_1d(Y: YahooSet, sig: Signal) -> Plan:
    assets = ["SPY", "SSO", "IEF", "CASH"]
    lev = [1.0, 2.0, 0.0, 0.0]
    ief = Y.px["IEF"]
    sma = ief.rolling(IEF_SMA_1D).mean()
    ief_on = ((ief > sma) & sma.notna()).to_numpy()
    valid = sig.valid & sma.notna().to_numpy()
    on = sig.on & valid
    key = np.where(on, 1, np.where(valid & ief_on, 2, 0))
    E = np.where(on, sig.ehat, 0.0)
    base = pair_weights(assets, "SPY", "SSO")
    i, c = assets.index("IEF"), assets.index("CASH")

    def w(Ev: float, k: int) -> list:
        if k == 2:
            out = [0.0] * len(assets)
            out[i] = 0.5
            out[c] = 0.5
            return out
        return base(Ev, k)

    return Plan(assets, lev, key.astype(int).tolist(), E.tolist(), on.tolist(), int(np.argmax(valid)), w)


# ----------------------------------------------------------------------------
# Engine
# ----------------------------------------------------------------------------
@dataclass
class SimResult:
    ret: pd.Series        # NAV return per session, NaN before the first trade
    exp: pd.Series        # notional exposure held during the session
    turn: pd.Series       # one-sided turnover traded at the close
    maxtrade: pd.Series   # largest single-asset trade / NAV at the close
    flip: pd.Series       # trend state changed at this close
    trades: int


def simulate(book: Book, plan: Plan, lag: int = MAIN_LAG, band: float = NO_TRADE_BAND,
             cost: float = COST_PER_SIDE, drop=None, gate: bool = False, borrow=None,
             align: bool = True) -> SimResult:
    """Trade at the close of session t on the target of session t - lag.

    Holdings drift with the returns of session t, then the run of session t
    (unless ``drop`` says there was none) compares the newest target it can
    see (signal session t - lag) with the drifted book: a regime change, a
    drift of at least ``band`` in exposure or a due forced alignment trades to
    the target.  A dropped forced alignment stays due until the next run.
    Target weights apply to NAV after costs; a negative cash weight is margin
    debt charged at ``borrow``.  With ``gate`` the target is halved from the
    run after NAV closes 25% under its peak, and the gate lifts at the next
    fresh trend entry (trend on while the book is off), which also resets
    the peak.  Nothing at or after session t+1 is read at session t.
    """
    R = np.nan_to_num(book.returns[plan.assets].to_numpy(dtype=float), nan=0.0)
    n, k = R.shape
    rows = R.tolist()
    c = plan.assets.index("CASH")
    costs = [cost] * k
    if not book.cash_cost:
        costs[c] = 0.0
    lev = [float(x) for x in plan.lev]
    bor = np.nan_to_num(np.asarray(book.borrow if borrow is None else borrow, dtype=float)).tolist()
    anchor = book.anchor.tolist() if align else [False] * n
    key, E, on, wfn = plan.key, plan.E, plan.on, plan.weights
    nan = float("nan")
    ret, expo = [nan] * n, [nan] * n
    turn, mxt, flip = [0.0] * n, [0.0] * n, [False] * n
    start = plan.first + lag
    h = [0.0] * k
    h[c] = 1.0
    f = 0.0
    nav_prev = 1.0
    exp_hold = 0.0
    held_key = None
    held_on = False
    gate_on = False
    peak = 1.0
    due = False
    trades = 0
    for t in range(start, n):
        if t > start:
            rt = rows[t]
            for i in range(k):
                h[i] *= 1.0 + rt[i]
            if f < 0.0:
                f *= 1.0 + bor[t]
        nav = f
        for x in h:
            nav += x
        expo[t] = exp_hold
        if anchor[t]:
            due = True
        if drop is None or not drop[t]:
            s = t - lag
            tk, te, ton = key[s], E[s], on[s]
            if gate_on and ton and not held_on:
                gate_on = False
                peak = nav
            eff = te * GATE_CUT if gate_on else te
            cur = 0.0
            for i in range(k):
                cur += h[i] * lev[i]
            cur /= nav
            if held_key is None or tk != held_key or due or abs(eff - cur) >= band:
                w = wfn(eff, tk)
                old_cash = h[c] + f
                # Weights apply to NAV after costs; three passes settle the costs.
                base = nav
                tc = 0.0
                new = [0.0] * k
                for _ in range(3):
                    tc = 0.0
                    for i in range(k):
                        tgt = w[i] * base
                        if i == c and tgt < 0.0:
                            tgt = 0.0
                        new[i] = tgt
                        tc += costs[i] * abs(tgt - h[i])
                    base = nav - tc
                gross = big = 0.0
                for i in range(k):
                    if i != c:
                        d = abs(new[i] - h[i])
                        gross += d
                        if d > big:
                            big = d
                f = nav - tc - sum(new)          # margin debt when w[c] < 0, else ~0
                gross += abs(new[c] + f - old_cash)
                h = new
                if gross > 1e-12:
                    trades += 1
                turn[t] = 0.5 * gross / nav
                mxt[t] = big / nav
                if held_key is not None and ton != held_on:
                    flip[t] = True
                held_key, held_on = tk, ton
                due = False
                nav = f
                for x in h:
                    nav += x
        ret[t] = nav / nav_prev - 1.0
        cur = 0.0
        for i in range(k):
            cur += h[i] * lev[i]
        exp_hold = cur / nav
        if gate:
            if nav > peak:
                peak = nav
            elif not gate_on and nav < peak * (1.0 - GATE_DRAWDOWN):
                gate_on = True
        nav_prev = nav
    idx = book.dates
    return SimResult(pd.Series(ret, index=idx), pd.Series(expo, index=idx), pd.Series(turn, index=idx),
                     pd.Series(mxt, index=idx), pd.Series(flip, index=idx), trades)


def masked(res: SimResult, start) -> SimResult:
    """Hide everything before ``start`` (paper caliber before SPMO existed)."""
    if start is None:
        return res
    keep = res.ret.index >= pd.Timestamp(start)
    return SimResult(res.ret.where(keep), res.exp.where(keep), res.turn.where(keep, 0.0),
                     res.maxtrade.where(keep, 0.0), res.flip & keep, res.trades)


def sim(book: Book, plan: Plan, mask_start=None, **kw) -> SimResult:
    return masked(simulate(book, plan, **kw), mask_start)


# ----------------------------------------------------------------------------
# Metrics and tables
# ----------------------------------------------------------------------------
def window(r: pd.Series | None, start, end, tol: int = 10):
    """r inside [start, end] if r covers the whole window, else None."""
    if r is None:
        return None
    a, b = pd.Timestamp(start), pd.Timestamp(end)
    s = r.loc[a:b]
    v = s.dropna()
    if v.empty or v.index[0] > a + pd.Timedelta(days=tol) or v.index[-1] < b - pd.Timedelta(days=tol):
        return None
    return s.loc[v.index[0]:v.index[-1]].fillna(0.0)


def perf(r: pd.Series | None, start, end, min_obs: int = 60, rf: float = RF_SHARPE):
    s = window(r, start, end)
    if s is None or len(s) < min_obs:
        return None
    idx = r.index
    pos = idx.get_loc(s.index[0])
    base = idx[pos - 1] if pos > 0 else s.index[0] - pd.Timedelta(days=1)
    years = max((s.index[-1] - base).days, 1) / 365.25
    eq = (1.0 + s).cumprod()
    final = float(eq.iloc[-1])
    cagr = final ** (1.0 / years) - 1.0 if final > 0 else -1.0
    ppy = len(s) / years
    sd = float(s.std())
    rfd = (1.0 + rf) ** (1.0 / ppy) - 1.0
    sharpe = (float(s.mean()) - rfd) / sd * math.sqrt(ppy) if sd > 0 else math.nan
    eq0 = pd.concat([pd.Series([1.0], index=[base]), eq])
    dd = eq0 / eq0.cummax() - 1.0
    trough = dd.idxmin()
    mdd = float(dd.min())
    peak = eq0.loc[:trough].idxmax()
    return {"total": final - 1.0, "cagr": cagr, "vol": sd * math.sqrt(ppy), "sharpe": sharpe, "mdd": mdd,
            "peak": peak, "trough": trough, "calmar": cagr / -mdd if mdd < 0 else math.nan,
            "years": years, "start": s.index[0], "end": s.index[-1], "n": len(s), "ppy": ppy}


def segments(full_start, end, full_label: str = "全样本") -> list:
    out = [("full", f"{full_label}（{pd.Timestamp(full_start):%Y-%m} 起）", pd.Timestamp(full_start), pd.Timestamp(end))]
    out += [(sid, label, pd.Timestamp(s), pd.Timestamp(end)) for sid, label, s in SEGMENT_STARTS]
    return out


def segment_table(rep: Report, title: str, a, b, rows: list, benches: dict) -> dict:
    """rows: (id, label, SimResult); benches: name -> (returns, leverage)."""
    bm = {}
    for name, (r, lev) in benches.items():
        m = perf(r, a, b)
        if m:
            bm[name] = (m, lev)
    names = list(bm)
    headers = ["名称", "CAGR", "年化波动", "夏普", "最大回撤", "回撤起止", "Calmar", "平均敞口", "年换手"]
    headers += [f"超额 vs {n}" for n in names]
    out, body = {}, []
    for rid, label, res in rows:
        m = perf(res.ret, a, b)
        if not m:
            body.append([label] + ["—"] * (len(headers) - 1))
            continue
        e = res.exp.loc[m["start"]:m["end"]]
        m["exp"] = float(e.mean())
        m["time_in"] = float((e > 1e-9).mean())
        m["turnover"] = float(res.turn.loc[m["start"]:m["end"]].sum()) / m["years"]
        m["label"] = label
        out[rid] = m
        body.append([label, pct(m["cagr"]), pct(m["vol"]), f2(m["sharpe"]), pct(m["mdd"]),
                     f"{day(m['peak'])}→{day(m['trough'])}", f2(m["calmar"]), f2(m["exp"]), pct(m["turnover"], 0)]
                    + [pp(m["cagr"] - bm[nm][0]["cagr"]) for nm in names])
    for nm in names:
        m, lev = bm[nm]
        m["exp"], m["label"] = lev, nm
        out[nm] = m
        body.append([nm, pct(m["cagr"]), pct(m["vol"]), f2(m["sharpe"]), pct(m["mdd"]),
                     f"{day(m['peak'])}→{day(m['trough'])}", f2(m["calmar"]), f2(lev), "—"] + [""] * len(names))
    rep(f"\n### {title}（{day(a)} → {day(b)}）\n")
    rep.table(headers, body)
    return out


def yearly_table(rep: Report, title: str, cols: list, a, b) -> None:
    data = {}
    for label, r in cols:
        if r is None:
            continue
        s = r.loc[pd.Timestamp(a):pd.Timestamp(b)].dropna()
        if s.empty:
            continue
        data[label] = (1.0 + s).groupby(s.index.year).prod() - 1.0
    if not data:
        return
    df = pd.DataFrame(data).sort_index()
    rep(f"\n### {title}（逐年收益；首尾年份可能不完整）\n")
    rep.table(["年份"] + list(df.columns), [[str(y)] + [pct(v) for v in df.loc[y]] for y in df.index])


def risk_table(rep: Report, title: str, runs: list, a, b) -> None:
    headers = ["名称", "在场时间", "趋势翻转/年", "平均敞口", "年换手", "单笔最大成交/净值", "最坏 1 日", "最坏 5 日",
               "日亏>5% 天数", "日亏>10% 天数"]
    body = []
    for label, res in runs:
        m = perf(res.ret, a, b)
        if not m:
            body.append([label] + ["—"] * (len(headers) - 1))
            continue
        s = window(res.ret, a, b)
        i0, i1 = m["start"], m["end"]
        e = res.exp.loc[i0:i1]
        w5 = float(np.expm1(np.log1p(s).rolling(5).sum()).min())
        body.append([label, pct((e > 1e-9).mean(), 0), f"{res.flip.loc[i0:i1].sum() / m['years']:.1f}",
                     f2(e.mean()), pct(res.turn.loc[i0:i1].sum() / m["years"], 0),
                     pct(res.maxtrade.loc[i0:i1].max(), 0), pct(s.min()), pct(w5),
                     int((s < -0.05).sum()), int((s < -0.10).sum())])
    rep(f"\n### {title}（{day(a)} → {day(b)}）\n")
    rep.table(headers, body)


def worst(res: SimResult, a, b):
    s = window(res.ret, a, b)
    if s is None:
        return math.nan, math.nan
    return float(s.min()), float(np.expm1(np.log1p(s).rolling(5).sum()).min())


def sensitivity_table(rep: Report, title: str, book: Book, plan: Plan, wins: list, extra: list = (),
                      base_kw: dict | None = None) -> dict:
    base_kw = dict(base_kw or {})
    variants = [("T+1 收盘（主口径）", {}), ("T+2 收盘", {"lag": 2}), ("T+4 收盘", {"lag": 4}),
                ("两倍成本（每边 20 bp）", {"cost": 2 * COST_PER_SIDE}),
                (f"回撤闸门 {GATE_DRAWDOWN:.0%}：敞口减半，趋势重开后恢复", {"gate": True})] + list(extra)
    headers = ["执行与风控"]
    for _, wl, _, _ in wins:
        headers += [f"{wl} CAGR", f"{wl} 最大回撤", f"{wl} 夏普", f"{wl} 最坏1日", f"{wl} 最坏5日"]
    body, out = [], {}
    for label, kw in variants:
        res = sim(book, plan, **{**base_kw, **kw})
        row = [label]
        for wid, _, a, b in wins:
            m = perf(res.ret, a, b)
            w1, w5 = worst(res, a, b)
            out[(label, wid)] = m
            row += [pct(m["cagr"]) if m else "—", pct(m["mdd"]) if m else "—", f2(m["sharpe"]) if m else "—",
                    pct(w1), pct(w5)]
        body.append(row)
    rep(f"\n### {title}\n")
    rep.table(headers, body)
    return out


def stress_table(rep: Report, title: str, cols: list) -> None:
    headers = ["区间"] + [f"{label}（收益 / 区间内最大回撤）" for label, _ in cols]
    body = []
    for label, a, b in CRISES:
        row = [f"{label}（{a} → {b}）"]
        any_ok = False
        for _, r in cols:
            m = perf(r, a, b, min_obs=15)
            any_ok |= m is not None
            row.append(f"{pct(m['total'])} / {pct(m['mdd'])}" if m else "—")
        if any_ok:
            body.append(row)
    rep(f"\n### {title}（T+1 收盘执行）\n")
    rep.table(headers, body)


def tracking_report(rep: Report, Y: YahooSet) -> list:
    body = []
    for name, syn, real, a, b in Y.tracking:
        df = pd.concat([syn, real], axis=1, keys=["s", "r"]).dropna()
        if a is not None:
            df = df.loc[pd.Timestamp(a):pd.Timestamp(b)]
        if len(df) < 60:
            body.append([name, "—", "—", len(df), "—", "—", "—", "—", "—"])
            continue
        years = max((df.index[-1] - df.index[0]).days, 1) / 365.25
        ann_s = float((1 + df["s"]).prod() ** (1 / years) - 1)
        ann_r = float((1 + df["r"]).prod() ** (1 / years) - 1)
        diff = df["s"] - df["r"]
        body.append([name, day(df.index[0]), day(df.index[-1]), len(df), pct(ann_s), pct(ann_r),
                     pp(ann_s - ann_r), pct(diff.std() * math.sqrt(252), 2), f2(df["s"].corr(df["r"]))])
    rep("\n## 合成与代理序列的跟踪误差（重叠期）\n")
    rep("2 倍 ETF 上市前用 r2x = 2·r − (rf + 0.4%/年) − 0.9%/年 合成，rf 取前一日 ^IRX；"
        "BIL 上市前用 ^IRX 减 BIL 费率合成；SPMO 上市前用 French Big-High 减 1%/年。\n")
    rep.table(["对象", "起", "止", "行数", "合成/代理年化", "真实年化", "年化差（点）", "跟踪误差（年化）", "日相关"], body)
    return body


# ----------------------------------------------------------------------------
# Grid with deflated Sharpe, Monte Carlo
# ----------------------------------------------------------------------------
def deflated_sharpe(sr: float, var_trials: float, n_trials: int, T: int, skew: float, kurt: float):
    """Bailey and Lopez de Prado (2014); sr per period, kurt Pearson (normal = 3)."""
    nd = NormalDist()
    g = 0.5772156649015329
    sr0 = math.sqrt(max(var_trials, 0.0)) * ((1 - g) * nd.inv_cdf(1 - 1 / n_trials)
                                              + g * nd.inv_cdf(1 - 1 / (n_trials * math.e)))
    denom = math.sqrt(max(1e-12, 1 - skew * sr + (kurt - 1) / 4 * sr * sr))
    return nd.cdf((sr - sr0) * math.sqrt(T - 1) / denom), sr0


def grid_section(ctx: "Ctx", gid: str, title: str, book: Book, px: pd.Series, ann, assets: list, lev: list,
                 wfn: Callable, frozen: dict, wins: list, borrow=None) -> None:
    rep = ctx.rep
    rows, frozen_ret = [], {}
    keys = list(GRID)
    for combo in itertools.product(*GRID.values()):
        p = dict(zip(keys, combo))
        res = simulate(book, plan_from(make_signal(px, p, ann), assets, lev, wfn, "both"), borrow=borrow)
        row = dict(p)
        is_frozen = all(p[q] == frozen[q] for q in keys)
        for wid, _, a, b in wins:
            m = perf(res.ret, a, b)
            s = window(res.ret, a, b)
            rfd = (1 + RF_SHARPE) ** (1 / m["ppy"]) - 1
            ex = s - rfd
            row.update({f"{wid}_cagr": m["cagr"], f"{wid}_mdd": m["mdd"], f"{wid}_sharpe": m["sharpe"],
                        f"{wid}_calmar": m["calmar"], f"{wid}_sr_pp": float(ex.mean() / ex.std()),
                        f"{wid}_n": len(s)})
            if is_frozen:
                frozen_ret[wid] = ex
        row["frozen"] = is_frozen
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / f"index_timing_grid_{gid}.csv", index=False, float_format="%.6f")
    fr = df[df["frozen"]].iloc[0]
    rep(f"\n### {title}：{len(df)} 格稳健性网格（均线 × 带宽 × σ* × 波动窗口 × 上限），登记版本 = "
        f"{frozen['sma']} 日 / {frozen['hysteresis']:.0%} / σ* {frozen['sigma_target']:.0%} / "
        f"{frozen['vol_window']} / 上限 {frozen['cap']}\n")
    body = []
    for wid, wl, a, b in wins:
        col = f"{wid}_sharpe"
        rank = int((df[col] > fr[col]).sum()) + 1
        ex = frozen_ret[wid]
        dsr, sr0 = deflated_sharpe(float(fr[f"{wid}_sr_pp"]), float(df[f"{wid}_sr_pp"].var(ddof=1)), len(df),
                                   len(ex), float(ex.skew()), float(ex.kurt()) + 3.0)
        q = df[col].quantile([0.1, 0.5, 0.9])
        body.append([f"{wl}（{day(a)} → {day(b)}）", f2(fr[col]), f"{rank}/{len(df)}", f2(q[0.1]), f2(q[0.5]),
                     f2(q[0.9]), f2(sr0 * math.sqrt(float(len(ex)) / ((pd.Timestamp(b) - pd.Timestamp(a)).days / 365.25))),
                     f"{dsr:.2f}", pct(fr[f"{wid}_cagr"]), pct(fr[f"{wid}_mdd"])])
        ctx.grid_lines.append(f"{title} · {wl}：登记版本夏普 {f2(fr[col])}，{len(df)} 格中排第 {rank}，"
                              f"DSR {dsr:.2f}")
    rep.table(["窗口", "登记版本夏普", "排名", "全部格 10% 分位", "中位", "90% 分位", "多重检验门槛 SR0（年化）",
               "DSR", "登记版本 CAGR", "登记版本最大回撤"], body)
    dev, post = wins[0][0], wins[1][0]
    best = df.loc[df[f"{dev}_sharpe"].idxmax()]
    rep(f"\n开发期夏普最高的格：均线 {int(best['sma'])}、带宽 {best['hysteresis']:.0%}、σ* {best['sigma_target']:.0%}、"
        f"波动窗口 {best['vol_window']}、上限 {best['cap']}；开发期夏普 {f2(best[f'{dev}_sharpe'])}，"
        f"发表后夏普 {f2(best[f'{post}_sharpe'])}（登记版本 {f2(fr[f'{post}_sharpe'])}）。")
    marg = []
    for q in keys:
        g = df.groupby(q)[[f"{dev}_sharpe", f"{post}_sharpe", f"{post}_calmar"]].mean()
        for val, r in g.iterrows():
            marg.append([q, str(val), f2(r[f"{dev}_sharpe"]), f2(r[f"{post}_sharpe"]), f2(r[f"{post}_calmar"])])
    rep("\n各维度取值下的平均表现（对其余维度取平均）：\n")
    rep.table(["维度", "取值", f"{wins[0][1]} 夏普", f"{wins[1][1]} 夏普", f"{wins[1][1]} Calmar"], marg)


def mc_block(ctx: "Ctx", label: str, cal: str, book: Book, plan: Plan, wins: list, borrow=None,
             mask_start=None) -> None:
    if ctx.mc_runs <= 0:
        return
    seed = (SEED + zlib.crc32(f"{label}|{cal}".encode("utf-8"))) % (2 ** 32)
    rng = np.random.default_rng(seed)
    n = len(book.dates)
    base = sim(book, plan, borrow=borrow, mask_start=mask_start)
    recs = []
    for i in range(ctx.mc_runs):
        drop = (rng.random(n) < MC_DROP).tolist()
        res = sim(book, plan, borrow=borrow, drop=drop, mask_start=mask_start)
        for wid, wl, a, b in wins:
            m = perf(res.ret, a, b)
            recs.append({"variant": label, "caliber": cal, "window": wl, "run": i, "seed": seed,
                         "cagr": m["cagr"] if m else math.nan, "mdd": m["mdd"] if m else math.nan})
    df = pd.DataFrame(recs)
    ctx.mc_frames.append(df)
    for wid, wl, a, b in wins:
        m0 = perf(base.ret, a, b)
        d = df[df["window"] == wl]
        qc = d["cagr"].quantile([0.05, 0.25, 0.5, 0.75, 0.95])
        qm = d["mdd"].quantile([0.05, 0.5, 0.95])
        ctx.mc_rows.append([label, cal, wl, pct(m0["cagr"]) if m0 else "—", pct(qc[0.05]), pct(qc[0.25]),
                            pct(qc[0.5]), pct(qc[0.75]), pct(qc[0.95]), pct(m0["mdd"]) if m0 else "—",
                            pct(qm[0.05]), pct(qm[0.5]), pct(qm[0.95]), seed])


# ----------------------------------------------------------------------------
# Sections
# ----------------------------------------------------------------------------
@dataclass
class Ctx:
    rep: Report
    want: dict
    mc_runs: int
    metrics: dict = field(default_factory=dict)
    nav: dict = field(default_factory=dict)
    checks: list = field(default_factory=list)
    grid_lines: list = field(default_factory=list)
    grid_jobs: list = field(default_factory=list)
    mc_jobs: list = field(default_factory=list)
    mc_rows: list = field(default_factory=list)
    mc_frames: list = field(default_factory=list)
    tracking_rows: list = field(default_factory=list)


def nav_cols(runs: dict, benches: dict | None = None) -> dict:
    out = {}
    for name, res in runs.items():
        v = res.ret.dropna()
        out[name] = (1.0 + v).cumprod()
        out[f"{name}|exposure"] = res.exp.loc[v.index]
    for name, (r, _) in (benches or {}).items():
        v = r.dropna()
        out[name] = (1.0 + v).cumprod()
    return out


def rule_checks(ctx: Ctx, fam: str, cal: str, m16: dict) -> None:
    if not all(k in m16 for k in ("both", "vol", "match")):
        return
    b, v, h = m16["both"], m16["vol"], m16["match"]
    keep = b["calmar"] > v["calmar"]
    ctx.checks.append(f"R1 {fam}·{cal}口径·2016 起：两者都做 Calmar {f2(b['calmar'])}，只做波动目标 {f2(v['calmar'])} → "
                      + ("保留趋势开关" if keep else "按事先规则删掉趋势开关"))
    edge = b["sharpe"] > h["sharpe"] or b["calmar"] > h["calmar"]
    ctx.checks.append(f"R2 {fam}·{cal}口径·2016 起：两者都做 夏普 {f2(b['sharpe'])} / Calmar {f2(b['calmar'])}，"
                      f"同敞口持有（E={f2(h['exp'])}）夏普 {f2(h['sharpe'])} / Calmar {f2(h['calmar'])} → "
                      + ("仍有优势" if edge else "没有优势，按事先规则判定失效、不应上线"))


def yahoo_section(ctx: Ctx, Y: YahooSet) -> None:
    rep, want = ctx.rep, ctx.want
    assets, lev = ["SPY", "SSO", "CASH"], [1.0, 2.0, 0.0]
    wfn = pair_weights(assets, "SPY", "SSO")
    sig = make_signal(Y.px["SPY"], FROZEN, 252.0)
    p_both = plan_from(sig, assets, lev, wfn, "both")
    runs = {cal: {"both": simulate(Y.books[cal], p_both)} for cal in CALS}
    full_start = runs["经济"]["both"].ret.first_valid_index()
    end = Y.dates[-1]
    e = runs["经济"]["both"].exp.loc[full_start:end]
    L = float(min(FROZEN["cap"], e.mean() / max(float((e > 1e-9).mean()), 1e-9)))
    plans = {"both": p_both}
    if want["main"]:
        plans["vol"] = plan_from(sig, assets, lev, wfn, "vol")
        plans["trend"] = plan_from(sig, assets, lev, wfn, "trend", level=L)
    if want["1b"]:
        plans["1b"] = plan_1b(Y)
    if want["1d"]:
        plans["1d"] = plan_1d(Y, sig)
    for cal in CALS:
        for pid, pl in plans.items():
            if pid != "both":
                runs[cal][pid] = simulate(Y.books[cal], pl)
    labels = {"both": "主版本（均线+波动）", "vol": "只做波动目标", "trend": f"只做 200 日线（开时 {L:.2f} 倍）",
              "1b": "1b 宽基轮动", "1d": "1d 关时持 IEF"}
    cache = {}

    def matched(cal: str, level: float) -> SimResult:
        k = (cal, round(level, 4))
        if k not in cache:
            cache[k] = simulate(Y.books[cal], plan_from(sig, assets, lev, wfn, "const", level=round(level, 4)))
        return cache[k]

    rep("\n## 主版本族：SPY/SSO + 200 日线 + 波动率目标（Yahoo，1993 起；SSO 上市前用合成 2 倍）\n")
    rep("经济口径：复权价，现金持 BIL（上市前用 ^IRX 合成）并计入其交易成本。纸面口径：不复权价，现金零利率且不计成本，"
        "不记分红（Alpaca 纸面账户的做法）；SSO 上市前的纸面合成用 SPY 价格收益。所有行都在 T 日收盘出信号、T+1 收盘成交，"
        "每边 10 bp。1d 的 IEF 不计入股票敞口。「只做 200 日线」在开时持有固定倍数，取主版本全样本的在场平均敞口，"
        "「同敞口持有」逐段取主版本在该段的平均敞口，两者都用同一套 ETF 与不交易带。")
    segs = segments(full_start, end)
    for cal in CALS:
        for sid, slabel, a, b in segs:
            rows = [("both", labels["both"], runs[cal]["both"])]
            if want["main"]:
                Em = float(runs[cal]["both"].exp.loc[a:b].mean())
                rows += [("vol", labels["vol"], runs[cal]["vol"]), ("trend", labels["trend"], runs[cal]["trend"]),
                         ("match", f"同敞口持有（E={Em:.2f}）", matched(cal, Em))]
            for v in ("1b", "1d"):
                if v in runs[cal]:
                    rows.append((v, labels[v], runs[cal][v]))
            ctx.metrics[("main", cal, sid)] = segment_table(rep, f"主版本族 · {cal}口径 · {slabel}", a, b, rows,
                                                            Y.benches[cal])
    a07 = pd.Timestamp("2007-01-01")
    yc = [("主版本 经济", runs["经济"]["both"].ret), ("主版本 纸面", runs["纸面"]["both"].ret)]
    for v in ("vol", "trend", "1b", "1d"):
        if v in runs["经济"]:
            yc.append((f"{labels[v]} 经济", runs["经济"][v].ret))
    for nm in ("SPY", "SPY 1.5x", "SPMO←BH 1.5x", "等权100 1.5x"):
        yc.append((f"{nm} 经济", Y.benches["经济"][nm][0]))
    yearly_table(rep, "主版本族逐年", yc, full_start, end)
    for cal in CALS:
        risk_table(rep, f"主版本族风险细节 · {cal}口径 · 2007 起",
                   [(labels[pid], runs[cal][pid]) for pid in runs[cal]], a07, end)
    wins = [("2007", "2007 起", a07, end), ("5y", "五年窗", pd.Timestamp(FIVE_YEAR_START), end)]
    if want["main"]:
        for cal in CALS:
            sensitivity_table(rep, f"主版本 · {cal}口径 · 执行时点、成本与回撤闸门", Y.books[cal], p_both, wins)
        stress_table(rep, "主版本（Yahoo）危机区间", [
            ("主版本", runs["经济"]["both"].ret), ("只做波动目标", runs["经济"]["vol"].ret),
            ("只做 200 日线", runs["经济"]["trend"].ret), ("SPY", Y.benches["经济"]["SPY"][0]),
            ("SPY 1.5x", Y.benches["经济"]["SPY 1.5x"][0])])
        for cal in CALS:
            rule_checks(ctx, "主版本", cal, ctx.metrics[("main", cal, "2016")])
        dev = perf(runs["经济"]["both"].ret, "2007-01-01", "2015-12-31")
        if dev is not None:
            if dev["mdd"] < -0.30:
                alt = simulate(Y.books["经济"], plan_from(make_signal(Y.px["SPY"], {**FROZEN, "sigma_target": 0.15}, 252.0),
                                                          assets, lev, wfn, "both"))
                m1, m2 = perf(alt.ret, "2007-01-01", end), perf(alt.ret, "2016-01-01", end)
                ctx.checks.append(f"R3 主版本 2007–2015 最大回撤 {pct(dev['mdd'])}，超过 30%：按事先规定 σ* 改 15%；"
                                  f"σ* 15% 的 2007 起 CAGR {pct(m1['cagr'])}、回撤 {pct(m1['mdd'])}，"
                                  f"2016 起 CAGR {pct(m2['cagr'])}、回撤 {pct(m2['mdd'])}")
            else:
                ctx.checks.append(f"R3 主版本 2007–2015 最大回撤 {pct(dev['mdd'])}，未超过 30%：σ* 保持 18%")
    for v in ("1b", "1d"):
        if v in plans:
            sensitivity_table(rep, f"{labels[v]} · 经济口径 · 执行时点、成本与回撤闸门", Y.books["经济"], plans[v], wins)
    for cal in CALS:
        cols = {"main_both": runs[cal]["both"]}
        for pid, nm in (("vol", "main_vol_only"), ("trend", "main_trend_only"), ("1b", "v1b"), ("1d", "v1d")):
            if pid in runs[cal]:
                cols[nm] = runs[cal][pid]
        ascii_name = {"SPY": "SPY", "SPY 1.5x": "SPY_1.5x", "SPMO": "SPMO", "SPMO 1.5x": "SPMO_1.5x",
                      "SPMO←BH 1.5x": "SPMO_from_BH_1.5x", "等权100": "EW100", "等权100 1.5x": "EW100_1.5x"}
        bench_ascii = {ascii_name.get(k, k): v for k, v in Y.benches[cal].items()}
        ctx.nav[f"main_{CAL_ID[cal]}_nav"] = nav_cols(cols, bench_ascii)
    mc_w = [("2007", "2007 起", a07, end), ("5y", "五年窗", pd.Timestamp(FIVE_YEAR_START), end)]
    for pid in ("both", "1b", "1d"):
        if pid not in plans or (pid == "both" and not want["main"]):
            continue
        for cal in (CALS if pid == "both" else ("经济",)):
            ctx.mc_jobs.append((labels[pid], cal, Y.books[cal], plans[pid], mc_w, None, None))
    if want["main"]:
        ctx.grid_jobs.append(("main", "主版本（SPY，经济口径）", Y.books["经济"], Y.px["SPY"], 252.0, assets, lev, wfn,
                              FROZEN, [("dev", "开发期", pd.Timestamp("1999-04-01"), pd.Timestamp("2015-12-31")),
                                       ("post", "发表后", pd.Timestamp("2016-01-01"), end),
                                       ("2007", "2007 起", a07, end)], None))


def french_main_section(ctx: Ctx, F: FrenchSet) -> None:
    rep = ctx.rep
    assets, lev = ["MKT", "MKT2X", "CASH"], [1.0, 2.0, 0.0]
    wfn = pair_weights(assets, "MKT", "MKT2X")
    sig = make_signal(F.px["MKT"], FROZEN, F.ann)
    p = plan_from(sig, assets, lev, wfn, "both")
    both = simulate(F.book, p)
    full_start, end = both.ret.first_valid_index(), F.dates[-1]
    e = both.exp.loc[full_start:end]
    L = float(min(FROZEN["cap"], e.mean() / max(float((e > 1e-9).mean()), 1e-9)))
    vol = simulate(F.book, plan_from(sig, assets, lev, wfn, "vol"))
    trend = simulate(F.book, plan_from(sig, assets, lev, wfn, "trend", level=L))
    Em = float(e.mean())
    match = simulate(F.book, plan_from(sig, assets, lev, wfn, "const", level=round(Em, 4)))
    rep("\n## 主版本 · French 市场长样本（压力测试；市场组合 = Mkt-RF + RF，2 倍腿合成，现金 = RF）\n")
    rep("这一段只用于压力测试与长期对照，不进主结论。1952 年以前周六也交易，波动年化按过去 365 天的实际交易日数折算。")
    for sid, slabel, a, b in [s for s in segments(full_start, end) if s[0] in ("full", "2007", "2016")]:
        rows = [("both", "主版本（均线+波动）", both), ("vol", "只做波动目标", vol),
                ("trend", f"只做 200 日线（开时 {L:.2f} 倍）", trend)]
        Ems = float(both.exp.loc[a:b].mean())
        rows.append(("match", f"同敞口持有（E={Ems:.2f}）",
                     match if abs(Ems - Em) < 1e-9 else
                     simulate(F.book, plan_from(sig, assets, lev, wfn, "const", level=round(Ems, 4)))))
        ctx.metrics[("french_main", "经济", sid)] = segment_table(
            rep, f"主版本 · French 市场 · {slabel}", a, b, rows,
            {k: v for k, v in F.benches.items() if k.startswith("French")})
    stress_table(rep, "主版本 · French 市场长样本危机区间", [
        ("主版本", both.ret), ("只做波动目标", vol.ret), ("只做 200 日线", trend.ret),
        (f"同敞口持有 E={Em:.2f}", match.ret), ("市场 1x", F.benches["French 市场"][0])])
    sensitivity_table(rep, "主版本 · French 市场 · 执行时点、成本与回撤闸门", F.book, p,
                      [("full", "全样本", full_start, end), ("2007", "2007 起", pd.Timestamp("2007-01-01"), end)])
    ctx.nav["french_main_econ_nav"] = nav_cols({"main_both": both, "main_vol_only": vol, "main_trend_only": trend,
                                                "main_bh_matched": match},
                                               {"French_mkt": F.benches["French 市场"]})


def one_c_section(ctx: Ctx, Y: YahooSet, F: FrenchSet) -> None:
    rep = ctx.rep
    # --- long sample on Big-High less 1%, margin at T-bill + 1.5% -------------
    aM, lM = ["BH", "CASH"], [1.0, 0.0]
    wM = pair_weights(aM, "BH", None)
    aS, lS = ["BH", "MKT2X", "CASH"], [1.0, 2.0, 0.0]
    wS = pair_weights(aS, "BH", "MKT2X")
    sig = make_signal(F.px["BH"], FROZEN_1C, F.ann)
    p_both = plan_from(sig, aM, lM, wM, "both")
    both = simulate(F.book, p_both)
    full_start, end = both.ret.first_valid_index(), F.dates[-1]
    e = both.exp.loc[full_start:end]
    L = float(min(FROZEN_1C["cap"], e.mean() / max(float((e > 1e-9).mean()), 1e-9)))
    vol = simulate(F.book, plan_from(sig, aM, lM, wM, "vol"))
    trend = simulate(F.book, plan_from(sig, aM, lM, wM, "trend", level=L))
    alt = simulate(F.book, p_both, borrow=F.borrow["6.5%/360"])
    sso = simulate(F.book, plan_from(sig, aS, lS, wS, "both"))
    cache = {}

    def matched(level: float) -> SimResult:
        k = round(level, 4)
        if k not in cache:
            cache[k] = simulate(F.book, plan_from(sig, aM, lM, wM, "const", level=k))
        return cache[k]

    rep("\n## 1c · 动量指数择时，研究序列 = French Big-High − 1%/年（1926 起）\n")
    rep("上限 1.5 倍，超出 1 倍的部分借保证金，默认按 T-bill + 1.5% 计息（另列 Alpaca 公布的 6.5%/360）；"
        "「2 倍市场补杠杆」是不借保证金的版本：超出 1 倍时持 (2−E) 的动量组合与 (E−1) 的 2 倍市场。"
        "French 数据只有含息收益，这一段只有经济口径；它的末日就是各段的末日。")
    bench = dict(F.benches)
    for nm in ("SPY 1.5x", "SPMO 1.5x", "等权100 1.5x"):
        bench[nm] = Y.benches["经济"][nm]
    for sid, slabel, a, b in segments(full_start, end):
        Em = float(both.exp.loc[a:b].mean())
        rows = [("both", "1c（均线+波动，保证金 rf+1.5%）", both), ("vol", "只做波动目标", vol),
                ("trend", f"只做 200 日线（开时 {L:.2f} 倍）", trend), ("match", f"同敞口持有（E={Em:.2f}）", matched(Em)),
                ("alt", "1c 保证金按 6.5%/360", alt), ("sso", "1c 用 2 倍市场补杠杆", sso)]
        ctx.metrics[("1c_bh", "经济", sid)] = segment_table(rep, f"1c · Big-High · {slabel}", a, b, rows, bench)
    rule_checks(ctx, "1c Big-High", "经济", ctx.metrics[("1c_bh", "经济", "2016")])
    yearly_table(rep, "1c · Big-High 逐年", [("1c", both.ret), ("只做波动目标", vol.ret), ("只做 200 日线", trend.ret),
                                          ("BH−1%", F.benches["BH−1%"][0]), ("BH−1% 1.5x", F.benches["BH−1% 1.5x"][0]),
                                          ("French 市场", F.benches["French 市场"][0])], full_start, end)
    risk_table(rep, "1c · Big-High 风险细节 · 全样本", [("1c", both), ("只做波动目标", vol), ("只做 200 日线", trend),
                                                 ("1c 用 2 倍市场补杠杆", sso)], full_start, end)
    wins = [("full", "全样本", full_start, end), ("2007", "2007 起", pd.Timestamp("2007-01-01"), end)]
    sensitivity_table(rep, "1c · Big-High · 执行时点、成本与回撤闸门", F.book, p_both, wins,
                      extra=[("保证金按 6.5%/360", {"borrow": F.borrow["6.5%/360"]})])
    stress_table(rep, "1c · Big-High 危机区间", [
        ("1c", both.ret), ("只做波动目标", vol.ret), ("只做 200 日线", trend.ret),
        (f"同敞口持有 E={float(e.mean()):.2f}", matched(float(e.mean())).ret),
        ("BH−1% 1x", F.benches["BH−1%"][0]), ("市场 1x", F.benches["French 市场"][0])])
    ctx.nav["1c_bighigh_econ_nav"] = nav_cols({"c1_both": both, "c1_vol_only": vol, "c1_trend_only": trend,
                                               "c1_margin_6.5": alt, "c1_sso_topup": sso},
                                              {"BH_less_1pct": F.benches["BH−1%"], "French_mkt": F.benches["French 市场"]})
    ctx.mc_jobs.append(("1c Big-High", "经济", F.book, p_both, wins, None, None))
    ctx.grid_jobs.append(("1c", "1c（Big-High，经济口径）", F.book, F.px["BH"], F.ann, aM, lM, wM, FROZEN_1C,
                          [("dev", "开发期", pd.Timestamp("1928-01-01"), pd.Timestamp("2015-12-31")),
                           ("post", "发表后", pd.Timestamp("2016-01-01"), end)], None))

    # --- live caliber: SPMO (proxy before listing), margin 6.5%/360 ----------
    aL, lL = ["SPMO", "CASH"], [1.0, 0.0]
    wL = pair_weights(aL, "SPMO", None)
    aLS, lLS = ["SPMO", "SSO", "CASH"], [1.0, 2.0, 0.0]
    wLS = pair_weights(aLS, "SPMO", "SSO")
    sigL = make_signal(Y.px["SPMO"], FROZEN_1C, 252.0)
    pL = plan_from(sigL, aL, lL, wL, "both")
    a07 = pd.Timestamp("2007-01-01")
    endY = Y.dates[-1]
    eL = simulate(Y.books["经济"], pL).exp.loc[a07:endY]
    LL = float(min(FROZEN_1C["cap"], eL.mean() / max(float((eL > 1e-9).mean()), 1e-9)))
    live = {}
    for cal in CALS:
        mk = Y.spmo_first if cal == "纸面" else None
        bk = Y.books[cal]
        live[cal] = {
            "both": sim(bk, pL, mask_start=mk),
            "vol": sim(bk, plan_from(sigL, aL, lL, wL, "vol"), mask_start=mk),
            "trend": sim(bk, plan_from(sigL, aL, lL, wL, "trend", level=LL), mask_start=mk),
            "sso": sim(bk, plan_from(sigL, aLS, lLS, wLS, "both"), mask_start=mk),
            "alt": sim(bk, pL, borrow=Y.borrow["rf+1.5%"], mask_start=mk),
        }
    rep("\n## 1c · 实盘口径：SPMO（2015-10 上市前用 Big-High − 1% 回填），保证金 6.5%/360\n")
    rep("纸面口径只从 SPMO 上市后算起：回填段只有含息收益，没有可比的纸面价格。")
    segsL = [s for s in segments(a07, endY) if s[0] != "full"]
    for cal in CALS:
        for sid, slabel, a, b in segsL:
            if cal == "纸面" and sid in ("2007", "2010"):
                continue
            r = live[cal]
            Em = float(r["both"].exp.loc[a:b].mean())
            mk = Y.spmo_first if cal == "纸面" else None
            rows = [("both", "1c 实盘口径（均线+波动，保证金）", r["both"]), ("vol", "只做波动目标", r["vol"]),
                    ("trend", f"只做 200 日线（开时 {LL:.2f} 倍）", r["trend"]),
                    ("match", f"同敞口持有（E={Em:.2f}）",
                     sim(Y.books[cal], plan_from(sigL, aL, lL, wL, "const", level=round(Em, 4)), mask_start=mk)),
                    ("sso", "1c 用 SSO 补杠杆（不借保证金）", r["sso"]), ("alt", "保证金按 rf+1.5%", r["alt"])]
            ctx.metrics[("1c_live", cal, sid)] = segment_table(rep, f"1c 实盘口径 · {cal}口径 · {slabel}", a, b, rows,
                                                               Y.benches[cal])
        rule_checks(ctx, "1c SPMO", cal, ctx.metrics[("1c_live", cal, "2016")])
    yearly_table(rep, "1c 实盘口径逐年", [("1c 经济", live["经济"]["both"].ret), ("1c 纸面", live["纸面"]["both"].ret),
                                     ("1c SSO 补杠杆 经济", live["经济"]["sso"].ret),
                                     ("SPMO←BH 1.5x 经济", Y.benches["经济"]["SPMO←BH 1.5x"][0]),
                                     ("SPMO 1.5x 纸面", Y.benches["纸面"]["SPMO 1.5x"][0])], a07, endY)
    for cal in CALS:
        a = a07 if cal == "经济" else pd.Timestamp("2016-01-01")
        risk_table(rep, f"1c 实盘口径风险细节 · {cal}口径", [("1c", live[cal]["both"]), ("1c 用 SSO 补杠杆", live[cal]["sso"])],
                   a, endY)
    wins16 = [("2016", "2016 起", pd.Timestamp("2016-01-01"), endY), ("5y", "五年窗", pd.Timestamp(FIVE_YEAR_START), endY)]
    for cal in CALS:
        mk = Y.spmo_first if cal == "纸面" else None
        sensitivity_table(rep, f"1c 实盘口径 · {cal}口径 · 执行时点、成本与回撤闸门", Y.books[cal], pL, wins16,
                          extra=[("保证金按 rf+1.5%", {"borrow": Y.borrow["rf+1.5%"]})], base_kw={"mask_start": mk})
        ctx.mc_jobs.append(("1c SPMO", cal, Y.books[cal], pL, wins16, None, mk))
        ctx.nav[f"1c_spmo_{CAL_ID[cal]}_nav"] = nav_cols(
            {"c1_both": live[cal]["both"], "c1_vol_only": live[cal]["vol"], "c1_trend_only": live[cal]["trend"],
             "c1_sso_topup": live[cal]["sso"], "c1_margin_rf_1.5": live[cal]["alt"]},
            {"SPMO": Y.benches[cal]["SPMO"], "SPMO_1.5x": Y.benches[cal]["SPMO 1.5x"],
             "SPMO_from_BH_1.5x": Y.benches[cal]["SPMO←BH 1.5x"]})


# ----------------------------------------------------------------------------
# Summary
# ----------------------------------------------------------------------------
def summary(ctx: Ctx, Y: YahooSet, F: FrenchSet | None, t0: float) -> None:
    rep = ctx.rep
    rep("\n## 摘要\n")
    wins = [("2007", "2007 起"), ("2016", "2016 起"), ("5y", "五年窗")]
    headers = ["版本", "口径"] + [f"{wl} CAGR / 回撤 / Calmar" for _, wl in wins] + \
              ["五年窗 超额 vs SPY 1.5x", "五年窗 超额 vs SPMO 1.5x", "2007 起 超额 vs SPMO←BH 1.5x"]
    body = []

    def cell(m):
        return f"{pct(m['cagr'])} / {pct(m['mdd'])} / {f2(m['calmar'])}" if m else "—"

    def ex(m, bm):
        return pp(m["cagr"] - bm["cagr"]) if m and bm else "—"

    picks = []
    if ctx.want["main"] or ctx.want["1b"] or ctx.want["1d"]:
        picks.append(("main", "both", "主版本"))
    if ctx.want["main"]:
        picks += [("main", "vol", "只做波动目标"), ("main", "trend", "只做 200 日线"), ("main", "match", "同敞口持有")]
    if ctx.want["1b"]:
        picks.append(("main", "1b", "1b 宽基轮动"))
    if ctx.want["1d"]:
        picks.append(("main", "1d", "1d 关时持 IEF"))
    if ctx.want["1c"]:
        picks += [("1c_live", "both", "1c 实盘口径（SPMO，保证金）"), ("1c_live", "sso", "1c SSO 补杠杆"),
                  ("1c_bh", "both", "1c Big-High（截至 French 末日）")]
    for fam, rid, label in picks:
        for cal in CALS:
            ms = {wid: ctx.metrics.get((fam, cal, wid), {}).get(rid) for wid, _ in wins}
            if not any(ms.values()):
                continue
            b5 = ctx.metrics.get((fam, cal, "5y"), {})
            b07 = ctx.metrics.get((fam, cal, "2007"), {})
            body.append([label, cal] + [cell(ms[w]) for w, _ in wins]
                        + [ex(ms["5y"], b5.get("SPY 1.5x")), ex(ms["5y"], b5.get("SPMO 1.5x")),
                           ex(ms["2007"], b07.get("SPMO←BH 1.5x"))])
    for nm in ("SPY 1.5x", "SPMO 1.5x", "SPMO←BH 1.5x", "等权100 1.5x"):
        for cal in CALS:
            ms = {}
            for wid, _ in wins:
                for fam in ("main", "1c_live"):
                    got = ctx.metrics.get((fam, cal, wid), {}).get(nm)
                    if got:
                        ms[wid] = got
                        break
            if ms:
                body.append([f"基准 {nm}", cal] + [cell(ms.get(w)) for w, _ in wins] + ["", "", ""])
    rep.table(headers, body)
    longs = []
    for fam, title, extra in (("1c_bh", "1c Big-High 长样本", ("BH−1%", "BH−1% 1.5x", "French 市场 1.5x")),
                              ("french_main", "主版本 French 市场长样本", ("French 市场", "French 市场 1.5x"))):
        m = ctx.metrics.get((fam, "经济", "full"))
        if not m:
            continue
        parts = [f"{x['label']} {pct(x['cagr'])} / {pct(x['mdd'])} / 夏普 {f2(x['sharpe'])} / Calmar {f2(x['calmar'])}"
                 for x in (m.get(r) for r in ("both", "vol", "trend", "match") + extra) if x]
        start = m["both"]["start"] if "both" in m else None
        longs.append(f"{title}（{day(start) if start is not None else '—'} 起，CAGR / 回撤 / 夏普 / Calmar）：" + "；".join(parts))
    if longs:
        rep("\n长样本（经济口径）：\n")
        for line in longs:
            rep(f"- {line}")
    keep = [r for r in ctx.tracking_rows if r[0].startswith(("Big-High − 1% vs SPMO", "SSO 合成 vs SSO，经济"))]
    if keep:
        rep("\n代理与合成的跟踪误差：\n")
        for r in keep:
            rep(f"- {r[0]}（{r[1]} → {r[2]}）：年化差 {r[6]} 点，跟踪误差 {r[7]}，日相关 {r[8]}")
    if ctx.checks:
        rep("\n事先登记的判定规则：\n")
        for line in ctx.checks:
            rep(f"- {line}")
    if ctx.grid_lines:
        rep("\n网格与 deflated Sharpe：\n")
        for line in ctx.grid_lines:
            rep(f"- {line}")
    rep(f"\n纸面口径 = Alpaca 纸面账户能看到的数（不复权、现金零利率、不记分红），实盘只和它比；经济口径是真钱账户的数。"
        f"保证金一律按 6.5%/360 扣（1c 实盘口径）或另列。蒙特卡洛 {ctx.mc_runs} 次，种子基数 {SEED}。")
    rep(f"运行耗时 {time.time() - t0:.0f} 秒。输出文件在 {OUT_DIR}/index_timing_*。")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--variant", choices=["main", "1b", "1c", "1d", "all"], default="all")
    ap.add_argument("--end", default=None, help="last session, inclusive (default: latest completed session)")
    ap.add_argument("--mc", type=int, default=MC_RUNS, help="Monte Carlo runs (default 200)")
    ap.add_argument("--no-mc", action="store_true", help="skip the Monte Carlo")
    args = ap.parse_args(argv)
    t0 = time.time()
    np.random.seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rep = Report()
    want = {v: args.variant in (v, "all") for v in ("main", "1b", "1c", "1d")}
    ctx = Ctx(rep=rep, want=want, mc_runs=0 if args.no_mc else max(0, args.mc))
    rep(f"# research/index_timing.py --variant {args.variant} --end {args.end or '最近收盘日'} "
        f"--mc {ctx.mc_runs}\n")
    rep(f"参数登记于 {REGISTERED_ON}，看到任何结果之前冻结：均线 {FROZEN['sma']} 日、滞回 ±{FROZEN['hysteresis']:.0%}、"
        f"σ* {FROZEN['sigma_target']:.0%}、σ̂ = max(σ20, σ63)、上限 {FROZEN['cap']} 倍（1c {FROZEN_1C['cap']} 倍）、"
        f"不交易带 {NO_TRADE_BAND}、每 {ALIGN_EVERY} 个交易日强制对齐（锚 {ALIGN_ANCHOR}）、每边成本 "
        f"{COST_PER_SIDE * 1e4:.0f} bp、T+{MAIN_LAG} 收盘成交、1b 回看 {MOM_LOOKBACK_1B} 日、1d IEF {IEF_SMA_1D} 日线、"
        f"回撤闸门 {GATE_DRAWDOWN:.0%} 减半、保证金 {ALPACA_MARGIN:.1%}/360、杠杆基准 {BENCH_MARGIN:.0%}/年。"
        f"判定规则 R1–R3 见脚本头注。\n")
    data = load_data(rep, args.end)
    F = build_french(data)
    Y = build_yahoo(data, F)
    ctx.tracking_rows = tracking_report(rep, Y)
    if want["main"] or want["1b"] or want["1d"]:
        yahoo_section(ctx, Y)
    if want["1c"]:
        one_c_section(ctx, Y, F)
    if want["main"]:
        french_main_section(ctx, F)
    if ctx.grid_jobs:
        rep("\n## 稳健性网格与 deflated Sharpe（Bailey 与 López de Prado 2014）\n")
        rep("挑参数只能看开发期；这里只报告，不据此改参数。完整网格写在 research/out/index_timing_grid_*.csv。")
        for job in ctx.grid_jobs:
            gid, title, book, px, ann, assets, lev, wfn, frozen, wins, borrow = job
            grid_section(ctx, gid, title, book, px, ann, assets, lev, wfn, frozen, wins, borrow)
    if ctx.mc_runs > 0 and ctx.mc_jobs:
        for label, cal, book, plan, wins, borrow, mk in ctx.mc_jobs:
            mc_block(ctx, label, cal, book, plan, wins, borrow=borrow, mask_start=mk)
        rep(f"\n## 蒙特卡洛：每次按 {MC_DROP:.0%} 的概率随机抽掉交易日（那天不交易，信号顺延到下一次运行），"
            f"{ctx.mc_runs} 次\n")
        rep.table(["版本", "口径", "窗口", "确定性 CAGR", "CAGR 5%", "25%", "50%", "75%", "95%", "确定性回撤",
                   "回撤 5%", "50%", "95%", "种子"], ctx.mc_rows)
        pd.concat(ctx.mc_frames).to_csv(OUT_DIR / "index_timing_mc_runs.csv", index=False, float_format="%.6f")
    for name, cols in ctx.nav.items():
        pd.DataFrame(cols).sort_index().to_csv(OUT_DIR / f"index_timing_{name}.csv", float_format="%.6f",
                                               index_label="date")
    summary(ctx, Y, F, t0)
    rep.save(OUT_DIR / "index_timing_report.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
