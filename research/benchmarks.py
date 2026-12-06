"""What does plain beta earn, with and without leverage, over the README windows?

The books' backtests beat SPY by a wide margin, but they run 1.5x to 1.9x
gross on a hand-picked universe.  This prints, for SPY, QQQ, the equal-weighted
static universe and the equal-weighted point-in-time S&P 500 (survivors only),
the total return, CAGR, Sharpe (4% risk-free), max drawdown and the same at
1.5x and 1.8x daily-rebalanced leverage with 6% a year charged on the borrowed
part: the number a model has to beat before it has added anything.

It also carries the rows a hedge-fund-style book should be held against: RSP
(equal-weight S&P 500), GVIP and GURU (13F hedge-fund replication), DBMF and
KMLM (managed futures), RPAR and ALLW (risk parity, all weather), and Ken
French's daily Big-High portfolio (big caps in the top 30% of 12-2 momentum,
value-weighted, from 1926; see fetch_french_big_high).  A row whose data start
or end inside a window is computed over the dates it has and labelled
"[from <first close>]" or "[to <last date>]".

Two bases.  Economic: adjusted closes, dividends reinvested; the leverage table
of each window is this basis, as before.  Paper: split-adjusted closes without
dividends, what an Alpaca paper account that never credits a dividend shows;
the 1.0x table under each window puts the two side by side, and
research/out/benchmarks.csv has every series, leverage, window and basis.
French publishes total returns only, so its paper columns are empty.

--start adds the window [start, end] ahead of 5y/3y/1y.
"""
import argparse
import hashlib
import io
import os
import re
import sys
import time
import urllib.request
import zipfile

import numpy as np
import pandas as pd
import yfinance as yf

# Ken French data library, "6 Portfolios Formed on Size and Momentum (2 x 3)
# [Daily]": NYSE-median size split crossed with 30/40/30 NYSE breakpoints of
# the return from day -250 to day -21, rebuilt monthly, CRSP total returns in
# percent.  Big-High is the big-cap winners.
FRENCH_SIZE_MOM_DAILY_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "6_Portfolios_ME_Prior_12_2_Daily_CSV.zip"
)
FRENCH_MISSING = -99.99  # the library marks missing returns -99.99 or -999
FRENCH_LABEL = "French Big-High (2x3 size/mom, VW)"

ETFS = {
    "QQQ": "QQQ (Nasdaq-100)",
    "IWM": "IWM (Russell 2000)",
    "MTUM": "MTUM (momentum ETF)",
    "QUAL": "QUAL (quality ETF)",
    "SPMO": "SPMO (S&P momentum ETF)",
    "RSP": "RSP (S&P 500 equal weight)",
    "GVIP": "GVIP (GS hedge fund VIP)",
    "GURU": "GURU (Global X guru 13F)",
    "DBMF": "DBMF (iMGP DBi managed futures)",
    "KMLM": "KMLM (KFA Mount Lucas managed fut.)",
    "RPAR": "RPAR (risk parity)",
    "ALLW": "ALLW (SPDR Bridgewater All Weather)",
}

_FRENCH_DATA_LINE = re.compile(r"^\s*(\d{8})\s*,(.*)$")


def download_french_zip(url: str = FRENCH_SIZE_MOM_DAILY_URL, timeout: float = 120.0,
                        attempts: int = 3) -> bytes:
    """Raw bytes of a Ken French data-library zip; retried, raises after the last attempt."""
    last = None
    for attempt in range(1, attempts + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research script)"})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except Exception as exc:  # URLError, HTTPError, timeouts
            last = exc
            if attempt < attempts:
                time.sleep(5 * attempt)
    raise RuntimeError(f"could not download {url}: {last}") from last


def french_csv_text(raw: bytes) -> tuple[str, str]:
    """(member name, text) of the CSV inside a French zip."""
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
        if not names:
            raise ValueError("French zip is empty")
        csvs = [n for n in names if n.lower().endswith(".csv")]
        name = (csvs or names)[0]
        return name, zf.read(name).decode("latin-1")


def parse_french_daily_csv(text: str) -> list[dict]:
    """Every table of a Ken French daily CSV, in file order.

    The file is free text, then one block per table: a title line (such as
    "Average Value Weighted Returns -- Daily"), a header line (",SMALL
    LoPRIOR,...,BIG HiPRIOR": its first cell, the date column, is empty) and
    YYYYMMDD rows in percent until the first line that is not a data row.  A
    header is any non-data line with a comma that a data row follows.
    Returns dicts with the title, the column names and a frame of decimal
    returns indexed by date; -99.99 and -999 become NaN.
    """
    lines = text.splitlines()
    blocks = []
    title = ""
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        is_header = (
            "," in line
            and not _FRENCH_DATA_LINE.match(line)
            and i + 1 < len(lines)
            and _FRENCH_DATA_LINE.match(lines[i + 1])
        )
        if is_header:
            columns = [c.strip() for c in line.split(",")[1:]]
            while columns and not columns[-1]:
                columns.pop()
            dates, values = [], []
            j = i + 1
            while j < len(lines):
                match = _FRENCH_DATA_LINE.match(lines[j])
                if not match:
                    break
                cells = [c.strip() for c in match.group(2).split(",")]
                while len(cells) > len(columns) and not cells[-1]:
                    cells.pop()
                if len(cells) != len(columns):
                    raise ValueError(f"French CSV line {j + 1}: {len(cells)} values for {len(columns)} columns")
                dates.append(match.group(1))
                values.append([float(c) if c else np.nan for c in cells])
                j += 1
            if dates:
                frame = pd.DataFrame(values, index=pd.to_datetime(dates, format="%Y%m%d"), columns=columns)
                frame = frame.mask(frame <= FRENCH_MISSING) / 100.0
                frame.index.name = "date"
                blocks.append({"title": title, "columns": columns, "returns": frame})
            title = ""
            i = j
            continue
        if line:
            title = line
        i += 1
    return blocks


def pick_french_table(blocks: list[dict], weighting: str = "value") -> dict:
    """The value- or equal-weighted returns table; the library lists value-weighted first."""
    key = {"value": "value weight", "equal": "equal weight"}[weighting]
    for block in blocks:
        if key in block["title"].lower():
            return block
    if weighting == "value" and blocks:
        return {**blocks[0], "title": f"(first table; no title matched) {blocks[0]['title']}"}
    raise ValueError(f"no {weighting}-weighted table among {[b['title'] for b in blocks]}")


def french_big_high_column(columns: list[str]) -> tuple[str, str]:
    """Name of the Big-High column ("BIG HiPRIOR") and how it was found."""
    hits = [c for c in columns if re.search(r"big", c, re.I) and re.search(r"hi", c, re.I)]
    if len(hits) == 1:
        return hits[0], "by name"
    if len(columns) == 6:
        # 2x3 order: small low/mid/high momentum, then big low/mid/high.
        return columns[5], "by position, 6th of 6"
    raise ValueError(f"no Big-High column in {columns}")


def fetch_french_big_high(url: str = FRENCH_SIZE_MOM_DAILY_URL, weighting: str = "value",
                          raw: bytes | None = None) -> tuple[pd.Series, dict]:
    """Daily decimal total returns of French's Big-High portfolio, and their provenance.

    Download (or take ``raw``), open the zip, parse every table, keep the
    value-weighted one (``weighting="equal"`` for the other) and its Big-High
    column.  The meta dict carries the URL, the zip's sha256, the CRSP vintage
    line from the file header, the table and column used, and first/last
    date and row count, so a run can be matched to the exact file.
    """
    raw = download_french_zip(url) if raw is None else raw
    member, text = french_csv_text(raw)
    table = pick_french_table(parse_french_daily_csv(text), weighting)
    column, how = french_big_high_column(table["columns"])
    returns = table["returns"][column].rename(FRENCH_LABEL)
    if returns.index.has_duplicates or not returns.index.is_monotonic_increasing:
        raise ValueError("French Big-High dates are not strictly increasing")
    vintage = next((ln.strip() for ln in text.splitlines()[:30] if "CRSP" in ln), "")
    meta = {
        "url": url, "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw), "member": member,
        "vintage": vintage, "table": table["title"], "column": column, "column_match": how,
        "first": returns.first_valid_index(), "last": returns.last_valid_index(),
        "rows": int(returns.notna().sum()),
    }
    return returns, meta


def levered(returns: pd.Series, lev: float, margin_rate: float = 0.06) -> pd.Series:
    borrow = max(0.0, lev - 1.0)
    return lev * returns - borrow * margin_rate / 252.0


def stats(returns: pd.Series, rf: float = 0.04) -> dict:
    r = returns.dropna()
    if len(r) < 50:
        return {}
    equity = (1 + r).cumprod()
    years = len(r) / 252.0
    total = equity.iloc[-1] - 1
    cagr = equity.iloc[-1] ** (1 / years) - 1
    excess = r - ((1 + rf) ** (1 / 252) - 1)
    sharpe = excess.mean() / r.std() * np.sqrt(252) if r.std() > 0 else np.nan
    dd = (equity / equity.cummax() - 1).min()
    return {"total": total, "cagr": cagr, "sharpe": sharpe, "maxdd": dd}


def window_label(name: str, returns: pd.Series, calendar: pd.Index,
                 slack: pd.Timedelta = pd.Timedelta(days=5)) -> str:
    """``name`` plus "[from <first close>]" / "[to <last date>]" when the data miss part of the window."""
    held = returns.dropna().index
    if len(held) == 0 or len(calendar) == 0:
        return name
    notes = []
    if held[0] > calendar[0] + slack:
        # The first return is earned from the previous close: the listing day's.
        pos = int(returns.index.searchsorted(held[0]))
        base = returns.index[pos - 1] if pos > 0 else held[0]
        notes.append(f"from {base.date()}")
    if held[-1] < calendar[-1] - slack:
        notes.append(f"to {held[-1].date()}")
    return f"{name} [{', '.join(notes)}]" if notes else name


def _returns(frame: pd.DataFrame, ticker: str) -> pd.Series:
    """Daily returns of one ticker over its own priced dates (first one NaN, the listing day)."""
    if ticker not in frame.columns:
        return pd.Series(np.nan, index=frame.index, dtype=float)
    return frame[ticker].dropna().pct_change(fill_method=None)


def main():
    from quant.utils.config import load_config
    from research.factor_lab import fetch_universe

    ap = argparse.ArgumentParser()
    ap.add_argument("--end", default="2026-10-22")
    ap.add_argument("--start", default=None, help="also report the window [start, end] (YYYY-MM-DD)")
    args = ap.parse_args()
    end = pd.Timestamp(args.end)
    windows = {}
    if args.start:
        start = pd.Timestamp(args.start)
        if start >= end:
            ap.error("--start must be before --end")
        windows["custom"] = start
    windows.update({"5y": end - pd.DateOffset(years=5), "3y": end - pd.DateOffset(years=3), "1y": end - pd.DateOffset(years=1)})
    data_start = min(pd.Timestamp("2007-01-01"), min(windows.values()) - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    download_end = (end + pd.Timedelta(days=1)).strftime("%Y-%m-%d")  # yfinance's end is exclusive

    config = load_config("config.yaml")
    closes, opens, volumes, bench, symbols, mask, _ = fetch_universe(config, "static", data_start, args.end)
    static_ew = closes[symbols].pct_change(fill_method=None).mean(axis=1)
    spy = closes[bench].pct_change(fill_method=None)
    closes2, _, _, _, symbols2, mask2, _ = fetch_universe(config, "sp500", data_start, args.end)
    sp_ew = closes2[symbols2].pct_change(fill_method=None).where(mask2).mean(axis=1)

    # One unadjusted download gives both bases: "Adj Close" is what
    # auto_adjust=True returns as "Close", "Close" is split-adjusted only.
    etf = yf.download([bench] + list(ETFS), start=data_start, end=download_end, auto_adjust=False, progress=False)
    etf_adj, etf_raw = etf["Adj Close"], etf["Close"]
    # The baskets' paper basis: the same names and membership, unadjusted closes.
    basket = sorted(set(symbols) | set(symbols2))
    basket_raw = yf.download(basket, start=data_start, end=download_end, auto_adjust=False, progress=False)["Close"]
    static_raw = basket_raw.reindex(index=closes.index, columns=symbols).pct_change(fill_method=None)
    static_paper = static_raw.mean(axis=1)
    sp_raw = basket_raw.reindex(index=closes2.index, columns=symbols2).pct_change(fill_method=None).where(mask2)
    sp_paper = sp_raw.mean(axis=1)

    try:
        french, french_meta = fetch_french_big_high()
    except Exception as exc:
        french, french_meta = None, {"error": str(exc)}

    series = {"SPY": (spy, _returns(etf_raw, bench))}
    for ticker, name in ETFS.items():
        series[name] = (_returns(etf_adj, ticker), _returns(etf_raw, ticker))
    if french is not None:
        series[FRENCH_LABEL] = (french, None)
    series["static 100 EW"] = (static_ew, static_paper)
    series["S&P 500 PIT EW (survivors)"] = (sp_ew, sp_paper)

    print(f"Data sources (yfinance {yf.__version__}, pandas {pd.__version__}; prices requested "
          f"{data_start} -> {end.date()}; rows = daily returns with a value):")
    for name, (econ, paper) in series.items():
        for basis, r in (("econ", econ), ("paper", paper)):
            if r is None:
                continue
            r = r.dropna()
            span = f"{r.index[0].date()} -> {r.index[-1].date()}  {len(r)} rows" if len(r) else "NO DATA"
            print(f"  {name:<44} {basis:<5}  {span}")
    econ_days = int(closes[symbols].pct_change(fill_method=None).notna().to_numpy().sum())
    sp_econ_days = int(closes2[symbols2].pct_change(fill_method=None).where(mask2).notna().to_numpy().sum())
    print(f"  basket paper coverage: static {int(static_raw.notna().to_numpy().sum())}/{econ_days} name-days, "
          f"S&P PIT {int(sp_raw.notna().to_numpy().sum())}/{sp_econ_days} name-days of the economic basis")
    if french is not None:
        m = french_meta
        print(f"  French: {m['url']}\n    sha256 {m['sha256']} ({m['bytes']} bytes), member {m['member']}\n"
              f"    vintage: {m['vintage'] or '(no CRSP line)'}\n    table: {m['table']}; column {m['column']} "
              f"({m['column_match']}); {m['first'].date()} -> {m['last'].date()}, {m['rows']} rows")
    else:
        print(f"  French Big-High UNAVAILABLE, row omitted: {french_meta['error']}")

    rows = []
    for w, start in windows.items():
        calendar = spy.loc[start:end].dropna().index
        for name, (econ, paper) in series.items():
            label = window_label(name, econ.loc[start:end], calendar)
            for basis, r in (("econ", econ), ("paper", paper)):
                if r is None:
                    continue
                part = r.loc[start:end]
                held = part.dropna().index
                for lev in (1.0, 1.5, 1.8):
                    s = stats(levered(part, lev))
                    if s:
                        rows.append({"series": label, "name": name, "lev": lev, "window": w, "basis": basis,
                                     "window_start": start.date(), "end": end.date(),
                                     "first": held[0].date(), "last": held[-1].date(), "days": len(held), **s})
    table = pd.DataFrame(rows)
    os.makedirs("research/out", exist_ok=True)
    table.to_csv("research/out/benchmarks.csv", index=False)
    pd.set_option("display.width", 200)
    metrics = ["total", "cagr", "sharpe", "maxdd"]
    for w in windows:
        in_window = table[table["window"] == w]
        sub = in_window[in_window["basis"] == "econ"].pivot(index="series", columns="lev", values=metrics)
        print(f"\n== {w} window ({windows[w].date()} -> {end.date()}), columns = leverage; 6%/yr on the borrowed part\n")
        print((sub * 100).round(1).to_string() if False else sub.round(3).to_string())
        both = in_window[in_window["lev"] == 1.0].pivot(index="series", columns="basis", values=metrics)
        print(f"\n-- {w} window at 1.0x: econ = adjusted closes, dividends reinvested; "
              f"paper = split-adjusted closes, no dividends\n")
        print(both.round(3).to_string())
    print("\nFor reference, README windows ending 2026-10-22: multi-factor 5y +151.8% (neutralized: +127.5%), LGBM +137.6%, trend +200.1%; SPY +82.4%.")
    print("[from D] / [to D]: the series has data only from the close of D / up to D inside that window; its numbers cover those dates.")
    print("French Big-High: CRSP total returns before costs; the library has no price-only series, so its paper columns are empty.")
    print("Every series, leverage, window and basis: research/out/benchmarks.csv.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
