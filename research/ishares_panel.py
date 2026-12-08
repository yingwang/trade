"""Point-in-time S&P 600 / 400 panel from the published holdings of three index funds.

Studies 2 and 3 of docs/research/2026-12-08-prereg-midsmall-longshort.md need
the members of the S&P 600 and 400 as they were, with a price for every
member, dead or alive.  Yahoo keeps neither.  The funds that hold the indexes
publish their holdings for any business day since 2006-09-29, with an ISIN, a
closing price (``unitPrice``, unadjusted) and the units held for every line:

    IJR (portfolio 239774)  S&P SmallCap 600     the pool
    IJH (portfolio 239763)  S&P MidCap 400       the pool
    IVV (portfolio 239726)  S&P 500              only to follow promoted names

What this module does, in the order a run does it:

1. ``download_holdings``: one JSON document per fund and month-end (last
   business day; an empty table means step back one business day, at most
   ``MAX_STEP_BACK`` times).  Every dated request passes
   ``HoldoutGuard.check`` before its URL exists.  User-Agent "Mozilla/5.0"
   and nothing else, at least 1.5 s between requests, bounded retries, and a
   SystemExit after ``MAX_REFUSALS`` refusals in a row.  The month-ends of
   ``REGISTERED_GAP`` (amendment 1: no table exists for 2017-01 .. 2017-06)
   are never asked for.
2. ``parse_holdings``: equity lines only.  Cash, money market, futures and
   collateral have another asset class; warrants have no price.  A swap line
   cannot be told from the physical line in this JSON (verified on the
   2022-12-30 document: same ISIN, ticker, price and asset class, only the
   units differ), so lines with one identifier are merged and their units
   summed; a name held through a swap only is an ordinary single line.  Two
   lines with one identifier and different prices (an accrual line) are
   never added up.
3. ``link_securities``: the ISIN is the security (CUSIP, then SEDOL, when a
   line has none).  A new identifier continues a security that vanished in
   the same month when they share a CUSIP or SEDOL or the CUSIP's issuer
   code; from 2015 on also when they share the ticker and a matching name.
   Tickers, names and exchanges of files dated before 2014 (2014 itself is
   unverified) are later values (``AROPQ``, ``AGL.1``, German codes): they
   are used only for the exit classes and to find the Yahoo symbol, and
   before 2015 an ISIN change is continued without them (units and price of
   the only matching pair in one fund).
4. ``build_panel``: month x security matrices of price, units and
   membership; splits from the month-to-month ratio of units held divided by
   the fund's median ratio (creations and redemptions move every line
   alike), snapped to a usual ratio and confirmed by the price moving the
   other way; a step across funds from the price ratio alone.  The gap's
   month-ends are rows without data, so rows stay consecutive months and
   nothing (return, split, exit, Yahoo comparison) spans the gap.
5. ``attach_market``: a Yahoo series is accepted for a security only when its
   monthly returns agree with the file's, and then settles the split factors
   of its steps (splits the units missed, stock dividends, false splits);
   a member with no file price next
   month is an exit, measured from the verified Yahoo price when there is
   one and otherwise given the scenario return of its class (merger: the
   Tiingo ticker list ends right after the exit; failure: Q suffix,
   over-the-counter tag or a fall of more than 60% over 12 months; else
   unknown).
6. ``panel_fingerprint`` / ``save_bundle`` / ``load_bundle``: the panel is
   fund-company data and is not committed.  A run saves it under
   research/out/panel/ (the run's artifact); a later run that finds one
   under research/in/panel/ loads it instead of downloading, and both check
   the fingerprint.  The holdings, fetch log and ticker list are saved there
   first, before any Yahoo request, as a partial panel (``save_partial``):
   a run that fails at Yahoo still leaves them in its artifact, and a later
   run that finds them checks them (``load_partial``) and asks only Yahoo.

Yahoo is asked in equal batches of at most ``YAHOO_CHUNK`` symbols (the
ETFs first), ``YAHOO_PAUSE`` seconds apart.  yfinance's stated reason for
each symbol without bars is read from its log (``YahooDownload``): a rate
limit marks the batch throttled, and its symbols without bars are asked
again after a growing wait, the answers merged; a batch that passed
narrowly asks once more at the end; the time spent on Yahoo is bounded,
also from the script's start (``load_yahoo``).

``SyntheticWorld`` at the bottom is a made-up universe served through the
same interfaces, for the unit tests and the studies' ``--selftest``.
Nothing here is run locally against the real endpoints.
"""
from __future__ import annotations

import gzip
import hashlib
import http.client
import io
import json
import logging
import math
import os
import re
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from pandas.tseries.holiday import GoodFriday, USMemorialDay

from research import prereg_common as pc

PROCESS_START = time.monotonic()     # the studies import this module first: the script's start, for YAHOO_DEADLINE

# -- registered (the pre-registration states these) ---------------------
FUNDS = {"IJR": 239774, "IJH": 239763, "IVV": 239726}     # IVV's id was verified on 2026-12-08
POOL_FUNDS = ("IJR", "IJH")
PANEL_START = pd.Timestamp("2006-09-29")                  # verified: all three funds answer from this day
HOLDOUT_END = pd.Timestamp("2026-11-30")                  # last month-end of the holdout period
YAHOO_TOL = 0.01                                          # file and Yahoo monthly returns "agree" within 1%
FAILURE_DROP = -0.60                                      # a fall of more than 60% over the prior 12 months
FALL_MONTHS = 12                                          # ... those 12 months
SCENARIOS = ("base", "optimistic", "adverse_held", "adverse_bench")
#                     base  optimistic  adverse, held  adverse, only in the benchmark
EXIT_RETURNS = {
    "merger": (0.00, 0.05, -0.05, 0.05),
    "failure": (-0.30, 0.00, -1.00, 0.00),
    "unknown": (-0.10, 0.05, -1.00, 0.05),
}
# Amendment 1 (修订一, 2026-12-08): IJR and IJH serve no holdings table for any day of these months.  Their
# month-ends are never requested, stay out of the snapshot gate, and are rows without data in the panel, so
# the rows remain consecutive calendar months and no step, lag or exit reaches across them.
REGISTERED_GAP = ("2017-01", "2017-06")                    # first and last month, inclusive

# -- left open by the pre-registration, fixed here before the first run --
USER_AGENT = "Mozilla/5.0"
MIN_INTERVAL = 1.5            # seconds between two requests
MAX_STEP_BACK = 3             # business days stepped back from a month-end with an empty table
MAX_TRIES = 3                 # attempts per URL
RETRY_WAIT = 10.0             # seconds x attempt after a network error or a 5xx
REFUSAL_WAIT = 60.0           # seconds, doubled each time, after a 403 or 429
MAX_REFUSALS = 3              # refusals in a row: stop asking, SystemExit
MAX_FAILURES_IN_A_ROW = 6     # URLs given up in a row: SystemExit
MAX_FORMAT_ERRORS = 3         # documents that do not have the known layout: SystemExit
MAX_TABLELESS_MONTHS = 3      # month-ends in a row on which no fund gives a table: SystemExit
SPLIT_MIN_JUMP = 1.2          # units held move by 20% against the fund's median before a split is considered
SPLIT_SNAP_TOL = 0.04         # a units ratio within 4% of a strong split ratio (>= 3:2, <= 1:2) takes that ratio
SPLIT_TIGHT_TOL = 0.01        # ... within 1% of a weak one (5:4, 4:3, 3:4, 2:3)
SPLIT_AGAINST = 0.25          # the raw price moved against the units by at least a quarter of log(ratio)
SPLIT_ADJ_BAND = (0.40, 2.50)  # the split-free return of the month lies within -60% .. +150%
CROSS_FUND_TOL = 0.05         # a step across funds: a strong ratio whose split-free return is within 5% of zero
SPLIT_MIN_NAMES = 20          # lines needed for a fund's median units ratio
SPLIT_RATIOS = tuple(sorted({5 / 4, 4 / 3, 3 / 2, 5 / 3, 2.0, 5 / 2, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 15.0, 20.0,
                             3 / 4, 2 / 3} | {1.0 / n for n in (2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 25, 30, 40, 50)}))
STOCK_DIVIDENDS = (1.02, 1.03, 1.05, 1.10)     # Yahoo records a stock dividend as a split of this ratio
YAHOO_SPLIT_TOL = 0.01        # a verified Yahoo series sets the factor: file over Yahoo within 1% of a split ratio
YAHOO_DIVIDEND_TOL = 0.003    # ... within 0.3% of a stock-dividend ratio
FUND_RANK = {"IJR": 0, "IJH": 1, "IVV": 2}      # small to large: a move up is a promotion
YAHOO_MIN_MONTHS = 6          # overlapping monthly returns needed to accept a Yahoo series
YAHOO_VERIFY_SHARE = 0.80     # share of them that must agree within YAHOO_TOL
YAHOO_CHUNK = 200             # symbols per Yahoo batch
MERGER_AFTER_BDAYS = 10       # the ticker's last day is at most this many business days after the first file without it
MERGER_BEFORE_BDAYS = 5       # ... and at most this many before the last file with it
PRICE_CONFLICT_TOL = 0.005    # two lines or funds quoting one security on one day further apart than this
LABELS_FROM = pd.Timestamp("2015-01-01")       # files from here on carry point-in-time tickers and names
LINK_UNITS_TOL = 0.01         # before LABELS_FROM: units of the two lines agree within 1% (after the fund median)
LINK_PRICE_TOL = 0.20         # ... and their prices within 20%
YAHOO_BATCH_MIN_SIZE = 100    # batches this large are compared with each other
YAHOO_BATCH_FLOOR = 0.5       # a batch with bars for less than half the best batch's share: throttled
YAHOO_PAUSE = 45.0            # seconds between two Yahoo asks
YAHOO_BACKOFF = (120.0, 300.0, 600.0)   # waits before asking a throttled batch again; then SystemExit
YAHOO_RECHECK = 0.8           # at the end, a batch below 80% of the best batch's share is asked once more
YAHOO_TIME_LIMIT = 5400.0     # seconds of Yahoo (requests and waits) per panel: a wait that would pass it, SystemExit
YAHOO_DEADLINE = 9000.0       # ... or that would pass this many seconds since the script started
YAHOO_TZ = "America/New_York"   # the exchange timezone yfinance is given for every symbol instead of asking Yahoo
OTC_TAG = re.compile(r"non-nms|nnqs|otc|pink|grey|no market|unlisted", re.IGNORECASE)

HOLDINGS_URL = ("https://www.blackrock.com/varnish-api/blk-one01-product-data/product-data/api/v2/get-product-data"
                "?appSubType=ISHARES&appType=PRODUCT_PAGE&component=holdings.all&locale=en_US&portfolioId={pid}"
                "&targetSite=us-ishares&userType=individual&excludeContent=true&asOfDate={day}&includeConfig=true")
TIINGO_URL = "https://apimedia.tiingo.com/docs/tiingo/daily/supported_tickers.zip"
OUT_DIR = Path("research/out/panel")
IN_DIR = Path("research/in/panel")
PANEL_FORMAT = 2
HOLDINGS_COLUMNS = ["month", "date", "fund", "key", "isin", "cusip", "sedol", "ticker", "name", "exchange",
                    "price", "units"]
TEXT_COLUMNS = ["month", "fund", "key", "isin", "cusip", "sedol", "ticker", "name", "exchange"]
LOG_COLUMNS = ["month", "fund", "day", "asof", "status", "rows", "merged", "steps", "conflicts", "mismatch"]
YAHOO_COLUMNS = ["date", "symbol", "close", "adj"]
TIINGO_COLUMNS = ["ticker", "exchange", "start", "end"]

CONSTANTS = {
    "FUNDS": ", ".join(f"{k} {v}" for k, v in FUNDS.items()) + f"; pool {' + '.join(POOL_FUNDS)}; from {PANEL_START.date()}",
    "MONTH_END": f"last weekday that is not Good Friday or Memorial Day; an empty table steps back one business "
                 f"day, at most {MAX_STEP_BACK} times; the first pool fund that answers fixes the day for the month",
    "REQUESTS": f"User-Agent {USER_AGENT!r} only, {MIN_INTERVAL}s apart, {MAX_TRIES} tries per URL (a cut-off body "
                f"is retried like a network error), stop after {MAX_REFUSALS} refusals (403/429), "
                f"{MAX_FAILURES_IN_A_ROW} failed URLs in a row or {MAX_TABLELESS_MONTHS} month-ends in a row "
                "without any table; the ticker list is fetched before the holdings",
    "REGISTERED_GAP": f"{REGISTERED_GAP[0]} .. {REGISTERED_GAP[1]} (amendment 1): never requested, logged 'gap', "
                      "not in the snapshot count; the tableless stop counts requested month-ends only; rows "
                      "without data, so no return, split, exit, Yahoo check or 12-month fall spans it",
    "EQUITY_LINES": "asset class Equity (or none), an identifier, a positive price and positive units; lines "
                    "with one identifier are merged, units summed (a swap line is not marked in this JSON); two "
                    f"such lines priced more than {PRICE_CONFLICT_TOL:.1%} apart are not added up: the one worth "
                    "more stays",
    "LINK": "ISIN, else CUSIP, else SEDOL; a new identifier continues a security that vanished that month when "
            "exactly one shares its CUSIP or SEDOL, else the issuer part of its CUSIP (first six characters), "
            f"else, in files from {LABELS_FROM.date()} on, the ticker and a matching name (same words, or same "
            "first word); in earlier files (later labels) no label is used: the only pair of the month in one "
            f"fund whose units agree within {LINK_UNITS_TOL:.0%} after the fund's median ratio and whose prices "
            f"agree within {LINK_PRICE_TOL:.0%}",
    "SPLIT": f"units ratio / fund median ratio moves by >= {SPLIT_MIN_JUMP:g} either way and lies within "
             f"{SPLIT_SNAP_TOL:.0%} of a strong ratio (>= 3:2 or <= 1:2) or {SPLIT_TIGHT_TOL:.0%} of a weak one "
             f"(5:4, 4:3, 3:4, 2:3); the raw price moved against the units by >= {SPLIT_AGAINST:g} x log(ratio) "
             f"and the split-free return lies within {SPLIT_ADJ_BAND[0] - 1:+.0%} .. {SPLIT_ADJ_BAND[1] - 1:+.0%}; "
             "no other ratio is taken from the units; a step across funds (no units ratio): a strong ratio in "
             f"the direction of the move whose split-free return is within {CROSS_FUND_TOL:.0%} of zero",
    "SPLIT_FROM_YAHOO": "a verified Yahoo symbol settles every step it covers: (Yahoo / file price ratio) within "
                        f"{YAHOO_TOL:.0%} of 1 is no split, within {YAHOO_SPLIT_TOL:.0%} of a split ratio or "
                        f"{YAHOO_DIVIDEND_TOL:.1%} of a stock dividend ({', '.join(f'{d:g}' for d in STOCK_DIVIDENDS)}) "
                        "is that factor; anything else keeps the factor from the units; the steps Yahoo changed "
                        "are left out of the Yahoo gate",
    "YAHOO_VERIFIED": f"a symbol is the security when >= {YAHOO_VERIFY_SHARE:.0%} of at least {YAHOO_MIN_MONTHS} "
                      f"overlapping monthly returns agree with the file within {YAHOO_TOL:.0%}, months whose "
                      "ratio is a split or stock-dividend ratio not counted",
    "YAHOO_BATCHES": f"the ETFs first, then the rest in order, in equal batches of at most {YAHOO_CHUNK}, "
                     f"{YAHOO_PAUSE:.0f}s between two asks (a download that raises: 3 tries, {YAHOO_PAUSE:.0f} / "
                     f"{2 * YAHOO_PAUSE:.0f}s apart); yfinance gets the timezone {YAHOO_TZ} (no latest-bar request) "
                     "and its stated reason for each symbol without bars is read; a batch is throttled when a "
                     f"symbol was refused with a rate limit, when its >= {YAHOO_BATCH_MIN_SIZE} symbols have no bar, "
                     f"or with bars for less than {YAHOO_BATCH_FLOOR:.0%} of the best batch's share: its symbols "
                     f"without bars are asked again after {' / '.join(f'{w:.0f}' for w in YAHOO_BACKOFF)}s, answers "
                     "merged symbol by symbol, then no verdict; symbols without bars and without Yahoo's 'no data' "
                     f"are asked once more; at the end a batch below {YAHOO_RECHECK:.0%} of the best share asks its "
                     f"symbols without bars once more after {YAHOO_BACKOFF[0]:.0f}s, and the floor applies to every "
                     f"batch; a wait that would pass {YAHOO_TIME_LIMIT / 60:.0f} minutes of Yahoo or "
                     f"{YAHOO_DEADLINE / 60:.0f} minutes since the script started: no verdict",
    "EXIT": "in IJR or IJH at t and no file price at t+1 in any of the three funds; measured from the verified "
            "Yahoo close on both month-ends, else by class: failure (ticker of 5 letters ending in Q, exchange "
            f"tag matching over-the-counter, or split-free price down more than {-FAILURE_DROP:.0%} over 12 "
            f"months) before merger (a Tiingo stock ticker whose last day lies between {MERGER_BEFORE_BDAYS} "
            f"business days before the last file with the name and {MERGER_AFTER_BDAYS} after the first without "
            "it), else unknown",
    "FINGERPRINT": "sha256 over the sorted lines date,fund,identifier,price,units dated up to the end of the "
                   "development period (labels and Yahoo data are not in it: both change between downloads); "
                   "a saved panel also records digests of its labels, Yahoo/Tiingo tables and fetch log, "
                   "checked when it is loaded; the holdings, fetch log and ticker list are saved before the first "
                   "Yahoo request as a partial panel (no Yahoo table), which a later run checks the same way and "
                   "completes by asking Yahoo only; it is never loaded as a complete panel",
}


class PanelFormatError(ValueError):
    """A holdings document that does not have the layout this module knows."""


# ----------------------------------------------------------------------
# Calendar
# ----------------------------------------------------------------------

def previous_business_day(day: pd.Timestamp) -> pd.Timestamp:
    day = pd.Timestamp(day).normalize() - pd.Timedelta(days=1)
    while day.weekday() >= 5:
        day -= pd.Timedelta(days=1)
    return day


def month_end_days(start, end) -> list[pd.Timestamp]:
    """The last business day of every month between ``start`` and ``end``
    (both inclusive; a month whose last business day lies outside is left
    out).  Weekends, Good Friday and Memorial Day are skipped: no other
    exchange holiday can end a month."""
    start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    lo, hi = start - pd.Timedelta(days=45), end + pd.Timedelta(days=45)
    closed = set(GoodFriday.dates(lo, hi)) | set(USMemorialDay.dates(lo, hi))
    days = []
    for period in pd.period_range(start, end, freq="M"):
        day = period.end_time.normalize()
        while day.weekday() >= 5 or day in closed:
            day -= pd.Timedelta(days=1)
        if start <= day <= end:
            days.append(day)
    return days


def nominal_month_end(month: str) -> pd.Timestamp:
    """The last business day of a month given as YYYY-MM."""
    period = pd.Period(month, freq="M")
    return month_end_days(period.start_time, period.end_time)[0]


def gap_months(gap=None) -> list[str]:
    """The registered gap as YYYY-MM strings.  ``gap`` (first, last) stands
    in for ``REGISTERED_GAP``, which is read when called; ``()`` is no gap."""
    gap = REGISTERED_GAP if gap is None else gap
    if not gap:
        return []
    return [p.strftime("%Y-%m") for p in pd.period_range(gap[0], gap[1], freq="M")]


def _month_numbers(dates) -> np.ndarray:
    index = pd.DatetimeIndex(dates)
    return np.asarray(index.year * 12 + index.month - 1, dtype=np.int64)


def in_gap(dates, gap=None) -> np.ndarray:
    """Per row: its month is a month of the registered gap."""
    months = set(gap_months(gap))
    return np.array([pd.Timestamp(d).strftime("%Y-%m") in months for d in dates], dtype=bool)


def gap_free(dates, back: int, ahead: int = 0, gap=None) -> np.ndarray:
    """Per row t: none of the calendar months m(t) - ``back`` .. m(t) +
    ``ahead`` is a month of the registered gap.  Calendar months, not rows,
    so the answer holds whatever rows the panel has."""
    m = _month_numbers(dates)
    g = _month_numbers([pd.Timestamp(f"{month}-01") for month in gap_months(gap)])
    if not len(g) or not len(m):
        return np.ones(len(m), dtype=bool)
    lo, hi = m - back, m + ahead
    return ~((g[None, :] >= lo[:, None]) & (g[None, :] <= hi[:, None])).any(axis=1)


def adjacent_steps(dates, gap=None) -> np.ndarray:
    """Per step from row k to row k + 1 (T - 1 values): the two month-ends
    are consecutive calendar months and neither lies in the registered gap.
    Only such a pair of month-ends gives a return, a split, an exit or a
    linkage count."""
    if len(dates) < 2:
        return np.zeros(0, dtype=bool)
    gapped = in_gap(dates, gap)
    return (np.diff(_month_numbers(dates)) == 1) & ~gapped[:-1] & ~gapped[1:]


def step_rows(dates, gap=None) -> np.ndarray:
    """Per row k (T values): the step from k - 1 into k is ``adjacent_steps``."""
    return np.r_[False, adjacent_steps(dates, gap)] if len(dates) else np.zeros(0, dtype=bool)


# ----------------------------------------------------------------------
# Parsing one holdings document
# ----------------------------------------------------------------------

_REQUIRED = ("asOfDate", "ticker", "issueName", "assetClass", "isin", "cusip", "sedol", "exchange", "unitPrice",
             "unitsHeld")
_NOT_STOCK = re.compile(r"\b(WARRANTS?|WTS|RIGHTS?|RTS|ESCROW|CVR)\s*$|\bPRVT\b|\bVESTING\b", re.IGNORECASE)


def _text(value) -> str:
    if value is None:
        return ""
    text = " ".join(str(value).split())
    return "" if text in ("-", "nan", "None") else text


def _number(value) -> float:
    if isinstance(value, dict):
        value = value.get("raw")
    try:
        x = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return x if math.isfinite(x) else float("nan")


def holdings_url(portfolio_id: int, day) -> str:
    return HOLDINGS_URL.format(pid=int(portfolio_id), day=pd.Timestamp(day).strftime("%Y%m%d"))


def parse_holdings(payload, day) -> tuple[pd.DataFrame | None, dict]:
    """Equity lines of one holdings document: (rows, counts).

    ``rows`` is None when the table is empty: the endpoint answers a day
    without holdings (a weekend, a holiday, a day before the history) with
    HTTP 200, every column null and ``asOfDate`` set to the latest day.  A
    document whose ``asOfDate`` is not ``day`` is treated the same way and
    its lines are never read.  Raises PanelFormatError when the layout is not
    the known one.
    """
    if isinstance(payload, (bytes, bytearray)):
        payload = json.loads(bytes(payload).decode("utf-8-sig"))
    try:
        points = payload["componentsByNameMap"]["holdings"]["containersByNameMap"]["all"]["dataPointsByNameMap"]
    except (KeyError, TypeError) as exc:
        raise PanelFormatError(f"no holdings table in the document ({exc!r})") from exc
    if not isinstance(points, dict):
        raise PanelFormatError("the holdings table is not an object")
    missing = [name for name in _REQUIRED if name not in points]
    if missing:
        raise PanelFormatError(f"columns missing from the holdings table: {missing}")

    def column(name):
        node = points[name]
        return node.get("value") if isinstance(node, dict) else node

    counts = {"raw": 0, "equity": 0, "merged": 0, "non_equity": 0, "no_identifier": 0, "no_price": 0,
              "no_units": 0, "not_stock": 0, "unlabelled": 0, "price_conflict": 0, "asof_mismatch": 0}
    prices = column("unitPrice")
    if not isinstance(prices, list) or not prices:
        return None, counts
    wanted = int(pd.Timestamp(day).strftime("%Y%m%d"))
    asof = column("asOfDate")
    if isinstance(asof, dict):
        asof = asof.get("raw")
    try:
        asof = int(asof)
    except (TypeError, ValueError):
        asof = None
    if asof != wanted:
        counts["asof_mismatch"] = 1
        return None, counts
    cols = {name: column(name) for name in _REQUIRED if name != "asOfDate"}
    n = len(prices)
    for name, values in cols.items():
        if not isinstance(values, list) or len(values) != n:
            raise PanelFormatError(f"column {name} does not have {n} values")
    counts["raw"] = n

    merged: dict[str, dict] = {}
    for i in range(n):
        asset = _text(cols["assetClass"][i])
        if asset and asset != "Equity":
            counts["non_equity"] += 1
            continue
        isin, cusip, sedol = (_text(cols[c][i]).upper() for c in ("isin", "cusip", "sedol"))
        key = isin or (f"C:{cusip}" if cusip else (f"S:{sedol}" if sedol else ""))
        if not key:
            counts["no_identifier"] += 1
            continue
        price, units = _number(cols["unitPrice"][i]), _number(cols["unitsHeld"][i])
        if not price > 0:
            counts["no_price"] += 1          # warrants and other unpriced lines
            continue
        if not units > 0:
            counts["no_units"] += 1
            continue
        name, exchange = _text(cols["issueName"][i]), _text(cols["exchange"][i])
        if _NOT_STOCK.search(name):
            counts["not_stock"] += 1
            continue
        if not asset:
            counts["unlabelled"] += 1        # e.g. the FactSet line of the 2006 files: identifiers and price, no class
        ticker = _text(cols["ticker"][i]).upper()
        row = merged.get(key)
        if row is None:
            merged[key] = {"key": key, "isin": isin, "cusip": cusip, "sedol": sedol, "ticker": ticker, "name": name,
                           "exchange": exchange, "price": price, "units": units, "_top": units}
            continue
        counts["merged"] += 1                # the swap line of a name also held physically (or the reverse)
        if abs(price / row["price"] - 1.0) > PRICE_CONFLICT_TOL:
            # Not a swap twin (those carry the same price): an accrual or a when-issued line under the
            # same identifier.  The two are never added up; the line worth more (units x price) stays.
            counts["price_conflict"] += 1
            if units * price > row["units"] * row["price"]:
                row.update(ticker=ticker or row["ticker"], name=name or row["name"],
                           exchange=exchange or row["exchange"], price=price, units=units, _top=units)
            continue
        if units > row["_top"]:              # labels and price come from the larger line
            row.update(ticker=ticker or row["ticker"], name=name or row["name"],
                       exchange=exchange or row["exchange"], price=price, _top=units)
        row["units"] += units
    counts["equity"] = len(merged)
    rows = pd.DataFrame([{k: v for k, v in row.items() if k != "_top"} for row in merged.values()],
                        columns=["key", "isin", "cusip", "sedol", "ticker", "name", "exchange", "price", "units"])
    return rows, counts


# ----------------------------------------------------------------------
# Fetching
# ----------------------------------------------------------------------

def http_get(url: str, timeout: float = 60.0) -> tuple[int, bytes]:
    """(status, body) of one GET that sends a User-Agent and nothing else of
    its own (no cookies are kept between calls).  A network error is status 0,
    which the callers retry: a refused connection, a timeout, and a body cut
    off in transit (``http.client.IncompleteRead``, ``BadStatusLine``: they
    derive from ``HTTPException``, not from ``OSError``)."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return int(response.status), response.read()
    except urllib.error.HTTPError as exc:
        return int(exc.code), b""
    except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException):
        return 0, b""


class Fetcher:
    """Paces and bounds the requests to the holdings endpoint.

    ``snapshot(fund, day)`` passes ``day`` through the guard before a URL is
    built.  ``transport(url) -> (status, body)``, ``sleep`` and ``clock`` are
    replaced in tests.
    """

    def __init__(self, guard: pc.HoldoutGuard, transport: Callable[[str], tuple[int, bytes]] | None = None,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic) -> None:
        self.guard, self.transport, self.sleep, self.clock = guard, transport or http_get, sleep, clock
        self.urls: list[str] = []        # every URL asked, in order
        self.refusals = 0                # 403/429 answers in a row
        self.failures = 0                # URLs given up in a row
        self.format_errors = 0
        self._last: float | None = None

    @property
    def requests(self) -> int:
        return len(self.urls)

    def get(self, url: str) -> bytes | None:
        """Body of ``url``, or None after ``MAX_TRIES`` attempts.  Ends the run
        when the host keeps refusing or keeps failing."""
        for attempt in range(MAX_TRIES):
            if self._last is not None:
                wait = MIN_INTERVAL - (self.clock() - self._last)
                if wait > 0:
                    self.sleep(wait)
            self.urls.append(url)
            status, body = self.transport(url)
            self._last = self.clock()
            if status == 200:
                self.refusals = self.failures = 0
                return body
            if status in (403, 429):
                self.refusals += 1
                if self.refusals >= MAX_REFUSALS:
                    raise SystemExit(f"The holdings endpoint refused {self.refusals} requests in a row (HTTP "
                                     f"{status}); stopped asking after {self.requests} requests. No verdict")
                self.sleep(REFUSAL_WAIT * 2 ** (self.refusals - 1))
            else:
                self.sleep(RETRY_WAIT * (attempt + 1))
        self.failures += 1
        if self.failures >= MAX_FAILURES_IN_A_ROW:
            raise SystemExit(f"{self.failures} holdings requests in a row failed after {MAX_TRIES} tries each; "
                             f"stopped after {self.requests} requests. No verdict")
        return None

    def snapshot(self, fund: str, day) -> tuple[str, pd.DataFrame | None, dict]:
        """One fund on one day: ("ok", rows, counts), ("empty", None, counts)
        or ("failed", None, counts)."""
        day = self.guard.check(day)              # before the URL exists
        body = self.get(holdings_url(FUNDS[fund], day))
        if body is None:
            return "failed", None, {}
        try:
            rows, counts = parse_holdings(body, day)
        except ValueError as exc:                # PanelFormatError and a body that is not JSON
            self.format_errors += 1
            if self.format_errors >= MAX_FORMAT_ERRORS:
                raise SystemExit(f"{self.format_errors} holdings documents did not have the known layout "
                                 f"(last: {exc}). No verdict") from exc
            return "failed", None, {"error": str(exc)[:200]}
        if rows is None:
            return "empty", None, counts
        return "ok", rows, counts


def empty_holdings() -> pd.DataFrame:
    frame = pd.DataFrame({name: pd.Series(dtype=float if name in ("price", "units") else str)
                          for name in HOLDINGS_COLUMNS})
    frame["date"] = pd.to_datetime(frame["date"])
    return frame


def download_holdings(guard: pc.HoldoutGuard, end, fetcher: Fetcher, known: pd.DataFrame | None = None,
                      say: Callable[[str], None] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every fund on every month-end from ``PANEL_START`` to ``end``.

    Returns (holdings, log).  ``known`` holds months already in hand (a
    loaded development panel): a month present there for a fund is not asked
    again.  ``end`` goes through the guard before the first URL is built.
    """
    end = guard.check(end)
    have: set[tuple[str, str]] = set()
    parts: list[pd.DataFrame] = []
    if known is not None and len(known):
        have = set(zip(known["month"], known["fund"]))
        parts.append(known[HOLDINGS_COLUMNS])
    log: list[dict] = []

    def take(month: str, fund: str, nominal: pd.Timestamp, day: pd.Timestamp, steps: int) -> str:
        status, rows, counts = fetcher.snapshot(fund, day)
        if status == "ok":
            rows = rows.assign(month=month, date=day, fund=fund)
            parts.append(rows[HOLDINGS_COLUMNS])
        log.append({"month": month, "fund": fund, "day": nominal, "asof": day if status == "ok" else pd.NaT,
                    "status": status, "rows": counts.get("equity", 0), "merged": counts.get("merged", 0),
                    "steps": steps, "conflicts": counts.get("price_conflict", 0),
                    "mismatch": counts.get("asof_mismatch", 0)})
        return status

    days = month_end_days(PANEL_START, end)
    known_until = max((month for month, _ in have), default="")
    known_date = {} if known is None else dict(zip(known["month"], known["date"]))
    skipped = set(gap_months())
    tableless = 0                                # requested month-ends in a row on which no fund gave a table
    for number, nominal in enumerate(days):
        month = nominal.strftime("%Y-%m")
        asof: pd.Timestamp | None = None
        if month in skipped:                     # the registered gap: never asked, not in the snapshot gate,
            for fund in FUNDS:                   # and neither counts toward nor resets the tableless stop
                log.append({"month": month, "fund": fund, "day": nominal, "asof": pd.NaT, "status": "gap",
                            "rows": 0, "merged": 0, "steps": 0, "conflicts": 0, "mismatch": 0})
            continue
        if month <= known_until:                 # a month of the known bundle: kept as it is, never asked again
            for fund in FUNDS:
                reused = (month, fund) in have
                log.append({"month": month, "fund": fund, "day": nominal,
                            "asof": known_date.get(month, pd.NaT) if reused else pd.NaT,
                            "status": "reused" if reused else "absent", "rows": 0, "merged": 0, "steps": 0,
                            "conflicts": 0, "mismatch": 0})
            continue
        for fund in FUNDS:
            if asof is not None:
                take(month, fund, nominal, asof, 0)
                continue
            day = nominal                        # this fund looks for the month's day
            for step in range(MAX_STEP_BACK + 1):
                status = take(month, fund, nominal, day, step)
                if status == "ok":
                    asof = day
                if status != "empty" or step == MAX_STEP_BACK:
                    break
                log.pop()                        # only the last try of a month is kept in the log
                day = previous_business_day(day)
        tableless = 0 if asof is not None else tableless + 1
        if tableless >= MAX_TABLELESS_MONTHS:
            asked = [e for e in log if e["status"] != "gap"]
            mismatched = sum(int(e.get("mismatch", 0)) for e in asked[-len(FUNDS) * tableless:])
            raise SystemExit(f"No fund gave a holdings table on {tableless} month-ends in a row (last {month}; "
                             f"{mismatched} answers were dated another day): the endpoint no longer serves the "
                             f"history; stopped after {fetcher.requests} requests. No verdict")
        if say is not None and (number + 1) % 24 == 0:
            say(f"  holdings: {number + 1}/{len(days)} month-ends, {fetcher.requests} requests")
    # One more round for what failed (a dropped connection), on the day the month settled on.
    for entry in [e for e in log if e["status"] == "failed"]:
        settled = [e["asof"] for e in log if e["month"] == entry["month"] and e["status"] in ("ok", "reused")]
        if not settled:
            continue
        log.remove(entry)
        take(entry["month"], entry["fund"], entry["day"], pd.Timestamp(settled[0]), 0)
    holdings = pd.concat(parts, ignore_index=True) if parts else empty_holdings()
    holdings["date"] = pd.to_datetime(holdings["date"])
    frame = pd.DataFrame(log, columns=LOG_COLUMNS)
    return holdings.sort_values(["date", "fund", "key"], kind="stable").reset_index(drop=True), frame


def snapshot_coverage(log: pd.DataFrame) -> tuple[int, int]:
    """(snapshots in hand, snapshots expected) of a fetch log.  The month-ends
    of the registered gap (status "gap") are in neither count."""
    counted = log[log["status"] != "gap"]
    return int(counted["status"].isin(["ok", "reused"]).sum()), int(len(counted))


# ----------------------------------------------------------------------
# Tiingo ticker list
# ----------------------------------------------------------------------

def parse_tiingo(body: bytes) -> pd.DataFrame:
    """Stock rows of the supported-tickers archive: ticker, exchange, start, end."""
    try:
        with zipfile.ZipFile(io.BytesIO(body)) as archive:
            names = [n for n in archive.namelist() if n.lower().endswith(".csv")]
            if not names:
                raise ValueError("no CSV in the archive")
            raw = pd.read_csv(io.BytesIO(archive.read(names[0])), dtype=str, keep_default_na=False)
    except (zipfile.BadZipFile, ValueError, KeyError) as exc:
        raise SystemExit(f"The Tiingo ticker list is unusable: {exc}. No verdict") from exc
    need = {"ticker", "assetType", "startDate", "endDate"}
    if not need <= set(raw.columns):
        raise SystemExit(f"The Tiingo ticker list lacks the columns {sorted(need - set(raw.columns))}. No verdict")
    raw = raw[raw["assetType"] == "Stock"]
    out = pd.DataFrame({
        "ticker": raw["ticker"].str.upper().str.strip(),
        "exchange": raw["exchange"] if "exchange" in raw.columns else "",
        "start": pd.to_datetime(raw["startDate"], errors="coerce"),
        "end": pd.to_datetime(raw["endDate"], errors="coerce"),
    })
    return out.reset_index(drop=True)


def clip_tiingo(guard: pc.HoldoutGuard, table: pd.DataFrame) -> pd.DataFrame:
    """The list cannot be asked for an end date: while the guard is locked,
    tickers that start after the development period are dropped and last
    days after it become unknown."""
    if guard.limit is None or not len(table):
        return table
    table = table[table["start"].isna() | (table["start"] <= guard.limit)].copy()
    table["end"] = guard.censor(table["end"])
    return table.reset_index(drop=True)


def load_tiingo(guard: pc.HoldoutGuard, transport: Callable[[str], tuple[int, bytes]] | None = None,
                sleep: Callable[[float], None] = time.sleep) -> pd.DataFrame:
    transport = transport or http_get
    for attempt in range(MAX_TRIES):
        status, body = transport(TIINGO_URL)
        if status == 200 and body:
            return clip_tiingo(guard, parse_tiingo(body))
        sleep(RETRY_WAIT * (attempt + 1))
    raise SystemExit(f"The Tiingo ticker list could not be fetched (last HTTP status {status}). No verdict")


# ----------------------------------------------------------------------
# Linking securities across months
# ----------------------------------------------------------------------

_NAME_NOISE = {"INC", "INCORPORATED", "CORP", "CORPORATION", "CO", "COMPANY", "COS", "LTD", "LIMITED", "PLC", "LP",
               "LLC", "NV", "SA", "AG", "HOLDINGS", "HOLDING", "HLDGS", "GROUP", "GRP", "TRUST", "REIT", "THE",
               "OLD", "NEW", "COM", "CLASS", "CL", "A", "B", "C", "SHS", "ORD", "AND", "OF"}


def name_words(name: str) -> tuple[str, ...]:
    words = re.sub(r"[^A-Z0-9 ]", " ", str(name).upper().replace("&", " AND ")).split()
    core = tuple(w for w in words if w not in _NAME_NOISE)
    return core or tuple(words)


def names_match(a: str, b: str) -> bool:
    """Same words once company suffixes are dropped, or the same first word
    (at least four letters), or one first word beginning with the other
    (at least five letters: SPARTAN STORES and SPARTANNASH)."""
    ka, kb = name_words(a), name_words(b)
    if not ka or not kb:
        return False
    if ka == kb:
        return True
    x, y = ka[0], kb[0]
    if len(x) >= 4 and x == y:
        return True
    short, long_ = (x, y) if len(x) <= len(y) else (y, x)
    return len(short) >= 5 and long_.startswith(short)


def cusip_issuer(cusip: str) -> str:
    """The issuer part of a nine-character CUSIP (its first six), "" otherwise."""
    cusip = str(cusip or "")
    return cusip[:6] if len(cusip) == 9 else ""


LINK_COLUMNS = ["date", "sid", "new_key", "how", "ticker", "old_name", "new_name"]


def link_securities(holdings: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Give every line a security number ``sid``: (holdings with sid, links, stats).

    An identifier seen before keeps its number.  A new identifier takes over
    the number of a security that was present in the previous month and is
    gone in this one when exactly one such security

    1. shares its CUSIP or SEDOL, or else
    2. shares the issuer part of its CUSIP (the first six characters), or else
    3. in files dated from ``LABELS_FROM`` on: has the same ticker and a
       matching name;
       in earlier files, whose tickers and names are later values (a
       company that failed years afterwards carries its Q ticker, a renamed
       one its new name), labels are not used: the two must be the only
       pair of that month, in one fund, whose units held agree within
       ``LINK_UNITS_TOL`` (after the fund's median units ratio) and whose
       prices agree within ``LINK_PRICE_TOL``.

    Numbers are given in order of first appearance, so adding later months
    never changes an earlier number.  ``links`` lists every continuation
    and, for audit, the earlier-file pairs that the labels alone would have
    linked (``how`` "labels only, not used").
    """
    order = {fund: i for i, fund in enumerate(FUNDS)}
    h = holdings.assign(_o=holdings["fund"].map(order)).sort_values(["date", "_o", "key"], kind="stable")
    h = h.drop(columns="_o").reset_index(drop=True)
    key_sid: dict[str, int] = {}
    last: dict[int, tuple[str, str, str, str]] = {}      # sid -> ticker, name, cusip, sedol
    held: dict[int, dict[str, tuple[float, float]]] = {}  # sid -> fund -> (units, price) on its last month
    previous: set[int] = set()
    sid_col = np.empty(len(h), dtype=np.int64)
    links: list[dict] = []
    stats = {"securities": 0, "by_identifier": 0, "by_issuer": 0, "by_units": 0, "by_ticker_name": 0,
             "ambiguous": 0, "ticker_only_refused": 0, "labels_not_used": 0}
    cols = [h[c].tolist() for c in ("key", "ticker", "name", "cusip", "sedol", "fund", "units", "price")]
    units_tol, price_tol = math.log(1.0 + LINK_UNITS_TOL), math.log(1.0 + LINK_PRICE_TOL)

    def link(date, key, sid, how, month) -> None:
        ticker, name = month[key][0], month[key][1]
        key_sid[key] = sid
        present[key] = sid
        taken.add(sid)
        stats[{"identifier": "by_identifier", "issuer": "by_issuer", "units": "by_units",
               "ticker+name": "by_ticker_name"}[how]] += 1
        links.append({"date": date, "sid": sid, "new_key": key, "how": how, "ticker": ticker,
                      "old_name": last[sid][1], "new_name": name})

    for date, idx in sorted(h.groupby("date", sort=True).indices.items()):
        month: dict[str, tuple[str, str, str, str]] = {}
        lines: dict[str, dict[str, tuple[float, float]]] = {}
        for i in idx:
            key = cols[0][i]
            month.setdefault(key, (cols[1][i], cols[2][i], cols[3][i], cols[4][i]))
            lines.setdefault(key, {})[cols[5][i]] = (float(cols[6][i]), float(cols[7][i]))
        present = {key: key_sid[key] for key in month if key in key_sid}
        taken = set(present.values())
        fresh = sorted(key for key in month if key not in key_sid)
        vanished = [sid for sid in sorted(previous) if sid not in taken]
        labelled = pd.Timestamp(date) >= LABELS_FROM
        if fresh and vanished:
            by_cusip: dict[str, set[int]] = {}
            by_sedol: dict[str, set[int]] = {}
            by_issuer: dict[str, set[int]] = {}
            by_ticker: dict[str, set[int]] = {}
            for sid in vanished:
                ticker, _, cusip, sedol = last[sid]
                for table, value in ((by_cusip, cusip), (by_sedol, sedol), (by_issuer, cusip_issuer(cusip)),
                                     (by_ticker, ticker)):
                    if value:
                        table.setdefault(value, set()).add(sid)
            rest: list[str] = []
            for key in fresh:
                ticker, name, cusip, sedol = month[key]
                found = (by_cusip.get(cusip, set()) | by_sedol.get(sedol, set())) - taken
                how = "identifier"
                if not found:
                    found = by_issuer.get(cusip_issuer(cusip), set()) - taken if cusip_issuer(cusip) else set()
                    how = "issuer"
                if len(found) > 1:
                    stats["ambiguous"] += 1
                elif found:
                    link(date, key, found.pop(), how, month)
                else:
                    rest.append(key)
            if labelled:
                for key in rest:
                    ticker, name = month[key][0], month[key][1]
                    same = by_ticker.get(ticker, set()) - taken if ticker else set()
                    found = {sid for sid in same if names_match(name, last[sid][1])}
                    stats["ticker_only_refused"] += len(same) - len(found)
                    if len(found) > 1:
                        stats["ambiguous"] += 1
                    elif found:
                        link(date, key, found.pop(), "ticker+name", month)
            elif rest:
                # The fund's median units ratio over the securities present on both month-ends.
                ratios: dict[str, list[float]] = {}
                for key, sid in present.items():
                    if sid in previous:
                        for fund, (units, _) in lines[key].items():
                            before = held.get(sid, {}).get(fund)
                            if before and before[0] > 0:
                                ratios.setdefault(fund, []).append(units / before[0])
                median = {fund: float(np.median(v)) for fund, v in ratios.items() if len(v) >= SPLIT_MIN_NAMES}
                pairs: dict[str, set[int]] = {}
                back: dict[int, set[str]] = {}
                for key in rest:
                    for sid in vanished:
                        if sid in taken:
                            continue
                        for fund, (units, price) in lines[key].items():
                            before = held.get(sid, {}).get(fund)
                            if not before or fund not in median or min(before) <= 0 or units <= 0 or price <= 0:
                                continue
                            q = units / before[0] / median[fund]
                            if abs(math.log(q)) <= units_tol and abs(math.log(price / before[1])) <= price_tol:
                                pairs.setdefault(key, set()).add(sid)
                                back.setdefault(sid, set()).add(key)
                for key in rest:
                    found = pairs.get(key, set())
                    if len(found) == 1 and len(back[next(iter(found))]) == 1:
                        link(date, key, next(iter(found)), "units", month)
                    elif found:
                        stats["ambiguous"] += 1
                for key in rest:                 # what the later labels would have done: recorded, not used
                    if key in key_sid:
                        continue
                    ticker, name = month[key][0], month[key][1]
                    same = by_ticker.get(ticker, set()) - taken if ticker else set()
                    found = {sid for sid in same if names_match(name, last[sid][1])}
                    if len(found) == 1:
                        sid = next(iter(found))
                        stats["labels_not_used"] += 1
                        links.append({"date": date, "sid": sid, "new_key": key, "how": "labels only, not used",
                                      "ticker": ticker, "old_name": last[sid][1], "new_name": name})
        for key in fresh:
            if key not in key_sid:           # a security not seen before: the next number
                key_sid[key] = stats["securities"]
                stats["securities"] += 1
                present[key] = key_sid[key]
        for key, sid in present.items():
            last[sid] = month[key]
            held[sid] = lines[key]
        previous = set(present.values())
        for i in idx:
            sid_col[i] = key_sid[cols[0][i]]
    h["sid"] = sid_col
    frame = pd.DataFrame(links, columns=LINK_COLUMNS)
    return h, frame, stats


# ----------------------------------------------------------------------
# The panel: matrices, splits
# ----------------------------------------------------------------------

@dataclass
class Panel:
    holdings: pd.DataFrame                  # equity lines with sid
    dates: pd.DatetimeIndex                 # month-ends on which both pool funds have a file
    sids: np.ndarray
    price: pd.DataFrame                     # file price, unadjusted (dates x sids)
    units: dict[str, pd.DataFrame]          # units held, per fund
    member: dict[str, pd.DataFrame]         # in the fund's file, per fund
    factor: pd.DataFrame                    # split factor of the step into the date (2.0 = two for one)
    adj: pd.DataFrame                       # split-free price
    ret: pd.DataFrame                       # file return of the step into the date
    info: pd.DataFrame                      # per sid: last key, ticker, name, exchange, all tickers
    links: pd.DataFrame
    splits: pd.DataFrame
    stats: dict
    fingerprint: str
    labels: dict = field(default_factory=dict)      # (date, sid) -> (ticker, name, exchange) as filed that day
    split_candidates: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=SPLIT_CANDIDATE_COLUMNS))
    # filled by attach_market
    yahoo_symbol: pd.Series | None = None   # sid -> accepted Yahoo symbol, "" when none
    yret: pd.DataFrame | None = None        # Yahoo price return of the step into the date (accepted symbols)
    ytot: pd.DataFrame | None = None        # the same with dividends
    yahoo_stats: dict = field(default_factory=dict)
    exits: pd.DataFrame | None = None
    scenario: dict[str, pd.DataFrame] | None = None
    etf_close: pd.DataFrame | None = None
    etf_adj: pd.DataFrame | None = None

    @property
    def pool(self) -> pd.DataFrame:
        """Member of IJR or IJH (dates x sids)."""
        return self.member[POOL_FUNDS[0]] | self.member[POOL_FUNDS[1]]

    def weights(self, fund: str) -> pd.DataFrame:
        """Fund weights from units x price, summing to one on every date."""
        value = self.units[fund] * self.price
        return value.div(value.sum(axis=1), axis=0)


def is_strong_ratio(r: float) -> bool:
    """3-for-2 and more, or 1-for-2 and less: unit changes this large are
    rarely anything but a split.  5/4, 4/3, 3/4 and 2/3 are weak ratios: a
    share issue, a buy-back or a stock merger can move the units as much."""
    return r >= 1.5 - 1e-9 or r <= 0.5 + 1e-9


def split_decision(q: float, p: float) -> tuple[float, str]:
    """(factor, reason) for a units ratio ``q`` (already divided by the
    fund's median ratio) and a raw price ratio ``p``; factor 1.0 when it is
    not taken as a split.

    Taken when ``q`` lies within ``SPLIT_SNAP_TOL`` of a strong ratio r
    (``SPLIT_TIGHT_TOL`` of a weak one: a real split moves the units by
    exactly r, an issue or a buy-back by any amount), the raw price moved
    against the units by at least ``SPLIT_AGAINST`` of log r (so units that
    doubled while the price stood still are not a split), and the split-free
    return p x r lies within ``SPLIT_ADJ_BAND``.  A ratio near no usual one
    is never taken from the units alone (a verified Yahoo series may still
    show it, ``refine_splits``)."""
    if not (np.isfinite(q) and np.isfinite(p) and q > 0 and p > 0):
        return 1.0, "no ratio"
    lq, lp = math.log(q), math.log(p)
    if abs(lq) < math.log(SPLIT_MIN_JUMP):
        return 1.0, "units barely moved"
    r = min(SPLIT_RATIOS, key=lambda x: abs(math.log(q / x)))
    tol = SPLIT_SNAP_TOL if is_strong_ratio(r) else SPLIT_TIGHT_TOL
    if abs(math.log(q / r)) > math.log(1.0 + tol):
        return 1.0, "near no usual ratio"
    lr = math.log(r)
    if -lp * math.copysign(1.0, lr) < SPLIT_AGAINST * abs(lr):
        return 1.0, "price did not move against the units"
    if not SPLIT_ADJ_BAND[0] <= p * r <= SPLIT_ADJ_BAND[1]:
        return 1.0, "split-free return out of band"
    return float(r), "units"


def split_factor(q: float, p: float) -> float:
    """The factor of ``split_decision``."""
    return split_decision(q, p)[0]


def cross_fund_factor(p: float, promoted: bool) -> float:
    """The split factor of a step on which the security changed fund (no
    units ratio exists): only a strong ratio in the direction of the move (a
    forward split for a promotion, a reverse one for a demotion) whose
    split-free return p x r lies within ``CROSS_FUND_TOL`` of zero."""
    if not (np.isfinite(p) and p > 0):
        return 1.0
    ratios = [r for r in SPLIT_RATIOS if is_strong_ratio(r) and (r > 1.0) == promoted]
    r = min(ratios, key=lambda x: abs(math.log(p * x)))
    return float(r) if abs(math.log(p * r)) <= math.log(1.0 + CROSS_FUND_TOL) else 1.0


SPLIT_EVENT_COLUMNS = ["date", "sid", "fund", "factor", "units_ratio", "price_ratio", "source"]
SPLIT_CANDIDATE_COLUMNS = ["date", "sid", "fund", "units_ratio", "price_ratio", "reason"]


def detect_splits(price: pd.DataFrame, units: dict[str, pd.DataFrame],
                  candidates: list | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(factor, events).  For a security in the same fund on two consecutive
    month-ends, its units ratio over the fund's median units ratio is the
    candidate split ratio and ``split_decision`` decides.  A security that
    changed fund between the two (IJR to IJH, IJH to IVV, or back) has no
    units ratio; ``cross_fund_factor`` looks at its price ratio alone.
    Candidates that were not taken are appended to ``candidates``.  Only
    pairs of consecutive month-ends outside the registered gap are steps: a
    split inside the gap is never looked for (nothing spans it)."""
    P = price.to_numpy(dtype=float)
    T, N = P.shape
    factor = np.ones((T, N))
    events: list[dict] = []
    seen = np.zeros((T - 1, N), dtype=bool) if T > 1 else np.zeros((0, N), dtype=bool)
    rank = np.full((T, N), -1)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = P[1:] / P[:-1]
        p[~adjacent_steps(price.index)] = np.nan
        for number, (fund, frame) in enumerate(units.items()):
            U = frame.to_numpy(dtype=float)
            rank = np.where(np.isfinite(U), np.maximum(rank, FUND_RANK.get(fund, number)), rank)
            u = U[1:] / U[:-1]
            u[~np.isfinite(p)] = np.nan
            seen |= np.isfinite(u)
            enough = np.isfinite(u).sum(axis=1) >= SPLIT_MIN_NAMES
            median = np.full(T - 1, np.nan)
            if enough.any():
                median[enough] = np.nanmedian(u[enough], axis=1)
            q = u / median[:, None]
            jump = np.isfinite(q) & np.isfinite(p) & (np.abs(np.log(np.where(q > 0, q, 1.0))) >= math.log(SPLIT_MIN_JUMP))
            for k, j in zip(*np.nonzero(jump)):
                if factor[k + 1, j] != 1.0:
                    continue                 # an earlier fund already settled this step
                f, reason = split_decision(float(q[k, j]), float(p[k, j]))
                if f != 1.0:
                    factor[k + 1, j] = f
                    events.append({"date": price.index[k + 1], "sid": price.columns[j], "fund": fund, "factor": f,
                                   "units_ratio": float(q[k, j]), "price_ratio": float(p[k, j]), "source": "units"})
                elif candidates is not None:
                    candidates.append({"date": price.index[k + 1], "sid": price.columns[j], "fund": fund,
                                       "units_ratio": float(q[k, j]), "price_ratio": float(p[k, j]),
                                       "reason": reason})
        moved = ~seen & np.isfinite(p) & (rank[:-1] >= 0) & (rank[1:] >= 0) & (rank[:-1] != rank[1:])
        names = {FUND_RANK.get(fund, n): fund for n, fund in enumerate(units)}
        for k, j in zip(*np.nonzero(moved)):
            promoted = bool(rank[k + 1, j] > rank[k, j])
            f = cross_fund_factor(float(p[k, j]), promoted)
            if f != 1.0:
                factor[k + 1, j] = f
                events.append({"date": price.index[k + 1], "sid": price.columns[j],
                               "fund": f"{names.get(rank[k, j], '?')}>{names.get(rank[k + 1, j], '?')}",
                               "factor": f, "units_ratio": float("nan"), "price_ratio": float(p[k, j]),
                               "source": "cross-fund"})
    frame = pd.DataFrame(events, columns=SPLIT_EVENT_COLUMNS)
    return pd.DataFrame(factor, index=price.index, columns=price.columns), frame


def panel_fingerprint(holdings: pd.DataFrame) -> str:
    """16 hex digits over the lines date,fund,identifier,price,units dated up
    to the end of the development period, sorted.  Labels are left out: the
    files dated before 2014 carry later tickers and names, which change."""
    h = holdings[holdings["date"] <= pc.DEV_END]
    lines = sorted(f"{d:%Y%m%d},{f},{k},{p:.6f},{u:.2f}"
                   for d, f, k, p, u in zip(h["date"], h["fund"], h["key"], h["price"], h["units"]))
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()[:16]


def build_panel(holdings: pd.DataFrame) -> Panel:
    """Everything that follows from the holdings alone.

    The month-ends of the registered gap that lie inside the panel are rows
    without data (no price, no units, no member), so the rows stay
    consecutive calendar months; lines dated in the gap (never requested)
    would be ignored.  The fingerprint is over all the lines given."""
    if not len(holdings):
        raise SystemExit("No holdings in hand: the panel cannot be built. No verdict")
    gapped = set(gap_months())
    in_the_gap = holdings["month"].isin(gapped).to_numpy()
    linked, links, stats = link_securities(holdings[~in_the_gap] if in_the_gap.any() else holdings)
    stats["gap_lines_ignored"] = int(in_the_gap.sum())
    funds_by_month = linked.groupby("month")["fund"].agg(set)
    months = sorted(m for m, funds in funds_by_month.items() if set(POOL_FUNDS) <= funds)
    if len(months) < 14:
        raise SystemExit(f"Only {len(months)} month-ends have both pool funds; 14 are needed for one signal. "
                         "No verdict")
    stats["months_without_pool_fund"] = int(len(funds_by_month) - len(months))
    cal = linked[linked["month"].isin(months)]
    order = {fund: i for i, fund in enumerate(FUNDS)}
    cal = cal.assign(_o=cal["fund"].map(order)).sort_values(["month", "_o", "sid"], kind="stable")
    month_date = cal[cal["fund"] == POOL_FUNDS[0]].groupby("month")["date"].first().reindex(months)
    stats["off_date_lines"] = int((cal["date"] != cal["month"].map(month_date)).sum())
    cal = cal[cal["date"] == cal["month"].map(month_date)]
    blank = sorted(m for m in gapped if months[0] < m < months[-1])          # rows without data
    stats["gap_months"] = blank
    if blank:
        month_date = pd.concat([month_date, pd.Series({m: nominal_month_end(m) for m in blank})]).sort_index()
        months = list(month_date.index)
    dates = pd.DatetimeIndex(pd.to_datetime(month_date.to_numpy()), name="date")
    sids = np.sort(cal["sid"].unique())
    per_fund = cal.groupby(["month", "fund", "sid"], sort=False).agg(price=("price", "first"), units=("units", "sum"))
    per_fund = per_fund.reset_index()
    spread = per_fund.groupby(["month", "sid"])["price"].agg(["min", "max"])
    stats["price_conflicts"] = int((spread["max"] / spread["min"] - 1.0 > PRICE_CONFLICT_TOL).sum())

    def wide(frame: pd.DataFrame, value: str) -> pd.DataFrame:
        table = frame.pivot(index="month", columns="sid", values=value).reindex(index=months, columns=sids)
        table.index = dates
        return table.astype(float)

    price = wide(per_fund.drop_duplicates(["month", "sid"]), "price")
    units = {fund: wide(per_fund[per_fund["fund"] == fund], "units") for fund in FUNDS}
    member = {fund: units[fund].notna() for fund in FUNDS}
    rejected: list[dict] = []
    factor, splits = detect_splits(price, units, rejected)
    adj = price * factor.cumprod(axis=0)
    ret = step_returns(adj)
    stats["missing_months"] = missing_months(dates, dates[0], dates[-1])

    first_last = cal.groupby("sid")["date"].agg(["min", "max"])
    tail = cal.sort_values(["date", "_o"], ascending=[True, False], kind="stable").drop_duplicates("sid", keep="last")
    tail = tail.set_index("sid")
    tickers = cal[cal["ticker"] != ""].groupby("sid")["ticker"].agg(lambda s: "|".join(dict.fromkeys(s)))
    info = pd.DataFrame({
        "key": tail["key"], "ticker": tail["ticker"], "name": tail["name"], "exchange": tail["exchange"],
        "tickers": tickers.reindex(tail.index).fillna(""), "first": first_last["min"], "last": first_last["max"],
    }).reindex(sids)
    first_rows = cal.drop_duplicates(["date", "sid"])
    labels = {(d, s): (t, n, e) for d, s, t, n, e in zip(first_rows["date"], first_rows["sid"], first_rows["ticker"],
                                                         first_rows["name"], first_rows["exchange"])}
    stats["split_events"] = int(len(splits))
    stats["split_cross_fund"] = int((splits["source"] == "cross-fund").sum())
    stats["split_rejected"] = len(rejected)
    return Panel(holdings=linked, dates=dates, sids=sids, price=price, units=units, member=member, factor=factor,
                 adj=adj, ret=ret, info=info, links=links, splits=splits, stats=stats,
                 fingerprint=panel_fingerprint(holdings), labels=labels,
                 split_candidates=pd.DataFrame(rejected, columns=SPLIT_CANDIDATE_COLUMNS))


def step_returns(adj: pd.DataFrame) -> pd.DataFrame:
    """Return of the step into each month-end, only where the step joins two
    consecutive months outside the registered gap (``step_rows``)."""
    ret = adj / adj.shift(1) - 1.0
    ret.iloc[~step_rows(adj.index)] = np.nan
    return ret


def missing_months(dates, start, end) -> list[str]:
    """Calendar months from ``start`` to ``end`` (inclusive) without a
    month-end in ``dates``, as YYYY-MM.  The studies read the panel's rows as
    consecutive months, so a hole there shifts every lagged price."""
    have = {pd.Timestamp(d).strftime("%Y-%m") for d in dates}
    months = pd.period_range(pd.Timestamp(start), pd.Timestamp(end), freq="M")
    return [m.strftime("%Y-%m") for m in months if m.strftime("%Y-%m") not in have]


# ----------------------------------------------------------------------
# Yahoo: symbols, month-end table, verification
# ----------------------------------------------------------------------

def base_ticker(ticker: str) -> str:
    """A file ticker without the vendor's marks: AAPL* -> AAPL, AGL.1 -> AGL, CAPA. -> CAPA."""
    return re.sub(r"\.\d*$", "", str(ticker).strip().upper().rstrip("*"))


def ticker_forms(ticker: str, name: str = "") -> list[str]:
    """Spellings of one file ticker as a listing service may have it: the
    plain form and the dashed class form (MOGA / MOG-A, BRK.B / BRK-B)."""
    t = base_ticker(ticker)
    forms: list[str] = []
    if re.fullmatch(r"[A-Z]{1,5}", t):
        forms.append(t)
        cls = re.search(r"\bCL(?:ASS)?\s+([A-Z])\b", str(name).upper())
        if cls and len(t) >= 2 and t.endswith(cls.group(1)):
            forms.append(f"{t[:-1]}-{t[-1]}")
    elif re.fullmatch(r"[A-Z]{1,4}[./-][A-Z]", t):
        forms.append(f"{t[:-2]}-{t[-1]}")
    return forms


def yahoo_candidates(panel: Panel) -> dict[int, list[str]]:
    """Per security, the Yahoo symbols worth asking for: the forms of its
    last file ticker, unless the vendor marked that ticker as dead (AGL.1)."""
    out: dict[int, list[str]] = {}
    for sid, ticker, name in zip(panel.info.index, panel.info["ticker"], panel.info["name"]):
        raw = str(ticker).strip().upper().rstrip("*")
        if not raw or re.search(r"\.\d*$", raw):
            continue
        forms = ticker_forms(raw, name)
        if forms:
            out[int(sid)] = forms
    return out


def batch_throttled(asked: int, got: int, best: float | None) -> bool:
    """The comparison every Yahoo batch must pass: a batch of at least
    ``YAHOO_BATCH_MIN_SIZE`` symbols without a single bar, or with bars for
    less than ``YAHOO_BATCH_FLOOR`` of ``best`` (the best share among the
    other batches; None before there is one), was throttled rather than
    answered.  Smaller batches are never compared."""
    if asked < YAHOO_BATCH_MIN_SIZE:
        return False
    return got == 0 or (best is not None and got / asked < YAHOO_BATCH_FLOOR * best)


_RATE_LIMITED = re.compile(r"rate.?limit|too many requests", re.IGNORECASE)
_SUMMARY_LINE = re.compile(r"\s*\[([^\]]*)\]:\s*(.*)", re.DOTALL)        # "['A', 'B']: reason"
_TICKER_LINE = re.compile(r".*ticker '([^']+)' reason: (.*)", re.DOTALL)  # a failed timezone request
_REASON_RANK = {"absent": 0, "unclear": 1, "limited": 2}


def yahoo_failures(messages: list[str]) -> dict[str, str]:
    """yfinance's stated reason for each symbol of one download that came
    back without bars, read from what it logged at ERROR: its summary lines
    ("['A', 'B']: reason") and the per-ticker line of a timezone request
    that failed ("... ticker 'A' reason: ...").  "limited": a rate limit
    (Yahoo throttled the request); "absent": Yahoo answered that it has no
    data for the symbol (its own error text, or no timezone without a
    failed request); "unclear": anything else (a network error, an answer
    that was not Yahoo's).  A symbol keeps the gravest reason it was given;
    a symbol yfinance gave no reason for is not in the result."""
    out: dict[str, str] = {}

    def put(symbol: str, kind: str) -> None:
        symbol = symbol.strip().upper()
        if symbol and _REASON_RANK[kind] > _REASON_RANK.get(out.get(symbol, ""), -1):
            out[symbol] = kind

    for text in messages:
        line = _SUMMARY_LINE.match(text)
        if line:
            reason = line.group(2)
            if _RATE_LIMITED.search(reason):
                kind = "limited"
            elif "possibly delisted" in reason and ("no timezone found" in reason or "Yahoo error" in reason):
                kind = "absent"
            else:
                kind = "unclear"
            for symbol in re.findall(r"'([^']+)'", line.group(1)):
                put(symbol, kind)
            continue
        line = _TICKER_LINE.match(text)
        if line:
            put(line.group(1), "limited" if _RATE_LIMITED.search(line.group(2)) else "unclear")
    return out


class _Captured(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.ERROR)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.messages.append(record.getMessage())
        except Exception:               # a message that cannot be formatted gives no reason
            pass


class YahooDownload:
    """``yfinance.download`` (or the stand-in ``download``) that keeps the
    reasons yfinance gives for the symbols it returns without bars: during
    a call the "yfinance" logger is set to ERROR, kept from printing, and
    read by ``yahoo_failures`` into ``reasons`` (the last call's)."""

    def __init__(self, download: Callable | None = None) -> None:
        self.download = download
        self.reasons: dict[str, str] = {}

    def __call__(self, tickers, *args, **kwargs):
        download = self.download
        if download is None:
            import yfinance as yf

            download = yf.download
        logger = logging.getLogger("yfinance")
        captured = _Captured()
        level, propagate = logger.level, logger.propagate
        logger.addHandler(captured)
        logger.setLevel(logging.ERROR)
        logger.propagate = False
        try:
            return download(tickers, *args, **kwargs)
        finally:
            logger.removeHandler(captured)
            logger.setLevel(level)
            logger.propagate = propagate
            self.reasons = yahoo_failures(captured.messages)


def seed_yahoo_timezones(symbols: list[str]) -> int:
    """yfinance's timezone cache given ``YAHOO_TZ`` for every symbol it has
    none for, so that it does not ask Yahoo for each symbol's latest bar to
    learn the exchange's timezone (one request less per listed symbol, and
    no bar after the period is requested).  Returns how many symbols have
    ``YAHOO_TZ`` there now; 0 when the cache cannot be used (yfinance then
    asks as before)."""
    try:
        from yfinance import cache as yf_cache

        store = yf_cache.get_tz_cache()
        for symbol in symbols:
            if store.lookup(symbol) is None:
                store.store(symbol, YAHOO_TZ)
        return sum(store.lookup(symbol) == YAHOO_TZ for symbol in symbols)
    except Exception:
        return 0


def yahoo_batches(symbols: list[str]) -> list[list[str]]:
    """``symbols`` in their order, cut into the fewest batches of at most
    ``YAHOO_CHUNK``, of equal size within one symbol (no short last batch
    escapes the comparison)."""
    if not symbols:
        return []
    count = math.ceil(len(symbols) / YAHOO_CHUNK)
    size, extra = divmod(len(symbols), count)
    out, a = [], 0
    for k in range(count):
        b = a + size + (1 if k < extra else 0)
        out.append(symbols[a:b])
        a = b
    return out


@dataclass
class _YahooBatch:
    names: list[str]
    parts: list[pd.DataFrame] = field(default_factory=list)   # date, symbol, close, adj on the wanted month-ends
    found: set[str] = field(default_factory=set)              # symbols with at least one close
    reasons: dict[str, str] = field(default_factory=dict)     # the latest stated reason of a symbol without bars
    asks: int = 0

    @property
    def asked(self) -> int:
        return len(self.names)

    @property
    def got(self) -> int:
        return len(self.found)

    @property
    def share(self) -> float:
        return self.got / self.asked if self.asked else 0.0

    def missing(self, kind: str | None = None) -> list[str]:
        """The symbols without bars (with that stated reason; none stated is "unclear")."""
        return [n for n in self.names if n not in self.found
                and (kind is None or self.reasons.get(n, "unclear") == kind)]


def load_yahoo(guard: pc.HoldoutGuard, symbols: list[str], dates: pd.DatetimeIndex, end, download=None,
               pause: float | None = None, say: Callable[[str], None] | None = None,
               sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic,
               retried: list[str] | None = None, first: tuple[str, ...] = (), started: float | None = None,
               stats: dict | None = None) -> tuple[pd.DataFrame, int, list[tuple[int, int]]]:
    """Month-end closes from Yahoo: (table date, symbol, close, adj; symbols
    without any bar; per batch (symbols asked, symbols with bars)).  ``Close``
    is split-adjusted and not dividend-adjusted, ``Adj Close`` adds
    dividends.  Only the bars on ``dates`` are kept.

    The symbols in ``first`` (the ETFs) open the first batch, the others
    follow in order, in equal batches (``yahoo_batches``), every ask but the
    first ``pause`` seconds (``YAHOO_PAUSE`` when None) after the one
    before.  Each ask goes through ``YahooDownload``, which keeps yfinance's
    stated reason for every symbol without bars.  A batch is throttled
    rather than answered when one of its symbols was refused with a rate
    limit, or when it fails ``batch_throttled`` against the best other
    batch: its symbols without bars are asked again after each wait of
    ``YAHOO_BACKOFF``, the answers merged symbol by symbol, and only a batch
    still throttled after the last ends the run without a verdict, instead
    of reading the missing names as dead ones.  Symbols without bars and
    without a stated reason that is a rate limit or Yahoo's own "no data"
    are asked once more.  When every batch is in, a batch whose share is
    below ``YAHOO_RECHECK`` of the best batch's (one that passed the floor
    narrowly) asks its symbols without bars once more after the first wait
    of ``YAHOO_BACKOFF``, and the floor is applied to every batch against
    the final best.  A wait that would carry the time spent here past
    ``YAHOO_TIME_LIMIT``, or past ``YAHOO_DEADLINE`` after ``started`` (the
    script's start on ``clock``; this call's when None), ends the run
    without a verdict.  Each extra ask is printed through ``say`` and
    appended to ``retried``; ``stats`` (when given) receives the counts.
    With the real yfinance (``download`` None) its timezone cache is filled
    first (``seed_yahoo_timezones``).  ``sleep`` and ``clock`` are replaced
    in tests."""
    end = guard.check(end)
    pause = YAHOO_PAUSE if pause is None else float(pause)
    say = say or (lambda text: None)
    retried = [] if retried is None else retried
    head = list(dict.fromkeys(first))
    symbols = head + sorted(set(symbols) - set(head))
    start = (pd.Timestamp(dates[0]) - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
    wanted = dates[dates <= end] if end is not None else dates
    batches = [_YahooBatch(names) for names in yahoo_batches(symbols)]
    began = clock()
    started = began if started is None else started
    stop_at = min(began + YAHOO_TIME_LIMIT, started + YAHOO_DEADLINE)
    fetch = YahooDownload(download)
    seeded = None
    if download is None and symbols:
        seeded = seed_yahoo_timezones(symbols)
        say(f"  Yahoo: timezone {YAHOO_TZ} set in yfinance's cache for {seeded}/{len(symbols)} symbols"
            + ("" if seeded else " (the cache could not be used: yfinance asks Yahoo for each timezone)"))

    def minutes() -> float:
        return (clock() - began) / 60

    def wait(seconds: float, why: str) -> None:
        now = clock()
        if now + seconds > stop_at:
            raise SystemExit(f"Yahoo: {(now - began) / 60:.1f} minutes spent ({(now - started) / 60:.0f} since the "
                             f"script started), and {why} ({seconds:.0f}s) would pass the limit of "
                             f"{YAHOO_TIME_LIMIT / 60:.0f} minutes of Yahoo or {YAHOO_DEADLINE / 60:.0f} minutes since "
                             f"the script started, after {len(retried)} extra asks: probably throttled. No verdict")
        if seconds > 0:
            sleep(seconds)

    def ask(number: int, names: list[str], delay: float, why: str) -> None:
        wait(delay, why)
        batch = batches[number]
        batch.asks += 1
        frames, missing = pc.yahoo_daily(
            guard, names, start, end, fields=("Close", "Adj Close"), download=fetch, pause=pause,
            sleep=lambda seconds: wait(seconds, f"the wait inside batch {number + 1}"), second_ask=False)
        close = frames["Close"].reindex(index=wanted, columns=names).to_numpy(dtype=float)
        adj = frames["Adj Close"].reindex(index=wanted, columns=names).to_numpy(dtype=float)
        rows, cols = np.nonzero(np.isfinite(close))
        batch.parts.append(pd.DataFrame({"date": wanted[rows], "symbol": np.asarray(names, dtype=object)[cols],
                                         "close": close[rows, cols], "adj": adj[rows, cols]}))
        lost = set(missing)
        for name in names:
            if name in lost:
                batch.reasons[name] = fetch.reasons.get(name.upper(), "unclear")
            else:
                batch.found.add(name)
                batch.reasons.pop(name, None)

    def tally(batch: _YahooBatch) -> str:
        limited, unclear = len(batch.missing("limited")), len(batch.missing("unclear"))
        return ((f", {limited} refused with a rate limit" if limited else "")
                + (f", {unclear} without a stated reason" if unclear else ""))

    def report(number: int, label: str) -> None:
        batch = batches[number]
        say(f"  Yahoo batch {number + 1}, {label}: {batch.got}/{batch.asked} symbols with bars{tally(batch)}; "
            f"{minutes():.1f} min")

    def note(text: str) -> None:
        retried.append(text)
        say(f"  {text}")

    def best(skip: int | None) -> float | None:
        shares = [b.share for k, b in enumerate(batches) if k != skip and b.asks and b.asked >= YAHOO_BATCH_MIN_SIZE]
        return max(shares) if shares else None

    def throttled(number: int) -> str:
        """Why the batch looks throttled ("" when it does not)."""
        batch = batches[number]
        limited = batch.missing("limited")
        if limited:
            return f"{len(limited)} symbols refused with a rate limit, {batch.got}/{batch.asked} with bars"
        if batch.asked >= YAHOO_BATCH_MIN_SIZE and batch.got == 0:
            return f"no bar for any of its {batch.asked} symbols"
        top = best(number)
        if batch_throttled(batch.asked, batch.got, top):
            return f"bars for {batch.got}/{batch.asked} symbols against {top:.0%} in the best batch"
        return ""

    def settle(number: int) -> None:
        batch = batches[number]
        tries, unclear_asked = 0, False
        while True:
            why = throttled(number)
            if why:
                if tries == len(YAHOO_BACKOFF):
                    raise SystemExit(f"Yahoo batch {number + 1} ({batch.names[0]} .. {batch.names[-1]}): {why}, "
                                     f"asked {batch.asks} times (waits of "
                                     f"{' / '.join(f'{w:.0f}' for w in YAHOO_BACKOFF)}s): probably throttled. "
                                     "No verdict")
                delay = YAHOO_BACKOFF[tries]
                tries += 1
                names = batch.missing()
                note(f"Yahoo batch {number + 1} looks throttled ({why}): its {len(names)} symbols without bars "
                     f"asked again after {delay:.0f}s, retry {tries} of {len(YAHOO_BACKOFF)}")
                ask(number, names, delay, f"the wait before asking batch {number + 1} again")
                report(number, f"retry {tries}")
                continue
            unclear = batch.missing("unclear")
            if unclear and not unclear_asked:
                unclear_asked = True
                note(f"Yahoo batch {number + 1}: {len(unclear)} symbols without bars and without a stated reason "
                     "(neither a rate limit nor Yahoo's 'no data') asked again")
                ask(number, unclear, pause, f"the pause before asking batch {number + 1} again")
                report(number, "asked again")
                continue
            return

    done = 0
    for number, batch in enumerate(batches):
        ask(number, batch.names, pause if number else 0.0, f"the pause before batch {number + 1}")
        done += batch.asked
        say(f"  Yahoo batch {number + 1}: {batch.got}/{batch.asked} symbols with bars ({batch.names[0]} .. "
            f"{batch.names[-1]}); {done}/{len(symbols)} asked{tally(batch)}; {minutes():.1f} min")
        settle(number)
    # A batch that passed the floor only narrowly may have been throttled in part: asked once more, later.
    for number, batch in enumerate(batches):
        top = best(number)
        if top is None or batch.asked < YAHOO_BATCH_MIN_SIZE or batch.share >= YAHOO_RECHECK * top:
            continue
        names = batch.missing()
        note(f"Yahoo batch {number + 1} has {batch.got}/{batch.asked} symbols with bars, below {YAHOO_RECHECK:.0%} "
             f"of the best batch's {top:.0%}: its {len(names)} symbols without bars asked once more after "
             f"{YAHOO_BACKOFF[0]:.0f}s")
        ask(number, names, YAHOO_BACKOFF[0], f"the wait before asking batch {number + 1} once more")
        report(number, "asked once more")
        settle(number)
    for number, batch in enumerate(batches):        # the floor, against the final best
        why = throttled(number)
        if why:
            raise SystemExit(f"Yahoo batch {number + 1} ({batch.names[0]} .. {batch.names[-1]}): {why}: probably "
                             "throttled. No verdict")
    got = sum(batch.got for batch in batches)
    unclear = sum(len(batch.missing("unclear")) for batch in batches)
    say(f"  Yahoo: {len(batches)} batches of up to {max((b.asked for b in batches), default=0)} symbols, "
        f"{got}/{len(symbols)} with bars, {len(retried)} asked again, {unclear} without bars and without a "
        f"stated reason, {minutes():.1f} minutes")
    if stats is not None:
        stats.update({"unclear": unclear, "minutes": round(minutes(), 1), "timezones_seeded": seeded})
    parts = [part for batch in batches for part in batch.parts]
    table = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=YAHOO_COLUMNS)
    table["symbol"] = table["symbol"].astype(str)
    table = table.drop_duplicates(["symbol", "date"], keep="first")
    absent = sum(batch.asked - batch.got for batch in batches)
    return (table[YAHOO_COLUMNS].sort_values(["symbol", "date"], kind="stable").reset_index(drop=True), absent,
            [(batch.asked, batch.got) for batch in batches])


def _wide_yahoo(yahoo: pd.DataFrame, dates: pd.DatetimeIndex, value: str) -> pd.DataFrame:
    if not len(yahoo):
        return pd.DataFrame(index=dates, dtype=float)
    return yahoo.pivot(index="date", columns="symbol", values=value).reindex(dates).astype(float)


def split_like(ratio) -> np.ndarray:
    """True where a ratio of (1 + Yahoo return) over (1 + file return) is a
    split ratio (within ``YAHOO_SPLIT_TOL``) or a stock-dividend ratio (within
    ``YAHOO_DIVIDEND_TOL``): Yahoo's closes are split-adjusted, the file's are
    not, so that is a split the units did not show, not a price that differs."""
    x = np.log(np.where(np.isfinite(ratio) & (np.asarray(ratio, dtype=float) > 0), ratio, np.nan))
    out = np.zeros(x.shape, dtype=bool)
    for r in SPLIT_RATIOS:
        out |= np.abs(x - math.log(r)) <= math.log(1.0 + YAHOO_SPLIT_TOL)
    for d in STOCK_DIVIDENDS:
        out |= np.abs(x - math.log(d)) <= math.log(1.0 + YAHOO_DIVIDEND_TOL)
    return out


def yahoo_factor(implied: float) -> float | None:
    """The split factor a verified Yahoo series shows for one step (file
    price ratio x factor = Yahoo price ratio): 1.0 when the two agree within
    ``YAHOO_TOL``, a split or stock-dividend ratio when the implied factor is
    that close to one, None when it is neither (a price that differs)."""
    if not (np.isfinite(implied) and implied > 0):
        return None
    x = math.log(implied)
    if abs(x) <= math.log(1.0 + YAHOO_TOL):
        return 1.0
    r = min(SPLIT_RATIOS, key=lambda v: abs(x - math.log(v)))
    if abs(x - math.log(r)) <= math.log(1.0 + YAHOO_SPLIT_TOL):
        return float(r)
    d = min(STOCK_DIVIDENDS, key=lambda v: abs(x - math.log(v)))
    if abs(x - math.log(d)) <= math.log(1.0 + YAHOO_DIVIDEND_TOL):
        return float(d)
    return None


def verify_yahoo(panel: Panel, yahoo: pd.DataFrame) -> None:
    """Accept, per security, the Yahoo symbol whose monthly returns agree
    with the file's; fills ``yahoo_symbol``, ``yret``, ``ytot`` and
    ``yahoo_stats`` (the census gate reads ``months_within`` / ``months_compared``).

    The share that must agree is taken over the months that are not
    ``split_like``: a split the units did not show is fixed afterwards by
    ``refine_splits`` and is no reason to reject the series."""
    dates, sids = panel.dates, panel.sids
    close, adj = _wide_yahoo(yahoo, dates, "close"), _wide_yahoo(yahoo, dates, "adj")
    with np.errstate(divide="ignore", invalid="ignore"):
        yr = (close / close.shift(1) - 1.0)
        yt = (adj / adj.shift(1) - 1.0)
    file_ret = panel.ret.to_numpy(dtype=float)
    column = {int(s): j for j, s in enumerate(sids)}
    symbol = pd.Series("", index=sids, dtype=object)
    yret = np.full(file_ret.shape, np.nan)
    ytot = np.full(file_ret.shape, np.nan)
    stats = {"asked": 0, "with_bars": 0, "accepted": 0, "rejected": 0, "too_short": 0, "rejected_split_like": 0}
    for sid, forms in yahoo_candidates(panel).items():
        stats["asked"] += 1
        j = column[sid]
        best: tuple[float, int, str, bool] | None = None
        seen = False
        for form in forms:
            if form not in yr.columns:
                continue
            seen = True
            y = yr[form].to_numpy(dtype=float)
            both = np.isfinite(y) & np.isfinite(file_ret[:, j])
            within = np.abs(y - file_ret[:, j]) <= YAHOO_TOL
            with np.errstate(divide="ignore", invalid="ignore"):
                splits = both & ~within & split_like((1.0 + y) / (1.0 + file_ret[:, j]))
            counted = both & ~splits
            n = int(counted.sum())
            if n < YAHOO_MIN_MONTHS:
                continue
            share = float(within[counted].mean())
            if best is None or share > best[0]:
                best = (share, n, form, bool(splits.any()))
        if not seen:
            continue
        stats["with_bars"] += 1
        if best is None:
            stats["too_short"] += 1
            continue
        if best[0] < YAHOO_VERIFY_SHARE:
            stats["rejected"] += 1
            stats["rejected_split_like"] += int(best[3])
            continue
        stats["accepted"] += 1
        form = best[2]
        symbol.loc[sid] = form
        yret[:, j] = yr[form].to_numpy(dtype=float)
        ytot[:, j] = yt[form].to_numpy(dtype=float) if form in yt.columns else np.nan
    panel.yahoo_symbol = symbol
    panel.yret = pd.DataFrame(yret, index=dates, columns=sids)
    panel.ytot = pd.DataFrame(ytot, index=dates, columns=sids)
    stats.update(yahoo_agreement(panel))
    panel.yahoo_stats = stats


def yahoo_agreement(panel: Panel, exclude: np.ndarray | None = None) -> dict:
    """Pool-member months (a member at both ends of the step) of the accepted
    symbols on which the file and Yahoo returns are both known, and those
    within ``YAHOO_TOL``; steps in ``exclude`` (factors Yahoo itself set) are
    left out."""
    file_ret = panel.ret.to_numpy(dtype=float)
    yret = panel.yret.to_numpy(dtype=float)
    pool = panel.pool.to_numpy()
    in_pool = pool & np.vstack([np.zeros((1, pool.shape[1]), dtype=bool), pool[:-1]])
    both = np.isfinite(yret) & np.isfinite(file_ret) & in_pool & step_rows(panel.dates)[:, None]
    if exclude is not None:
        both &= ~exclude
    return {"months_compared": int(both.sum()),
            "months_within": int((np.abs(yret[both] - file_ret[both]) <= YAHOO_TOL).sum())}


def refine_splits(panel: Panel) -> np.ndarray:
    """Let the verified Yahoo series settle the split factors of their
    securities, on every step with a file price at both ends (a step across
    funds included): Yahoo's closes are split-adjusted, so (Yahoo price
    ratio) / (file price ratio) is the factor.  ``yahoo_factor`` decides; a
    step it cannot read keeps the factor from the holdings.  Recomputes
    ``factor``, ``adj``, ``ret``, ``splits`` and the agreement counts (the
    steps Yahoo changed are not compared with Yahoo).  Returns the mask of
    changed steps."""
    P = panel.price.to_numpy(dtype=float)
    Y = panel.yret.to_numpy(dtype=float)
    F = panel.factor.to_numpy(dtype=float).copy()
    accepted = (panel.yahoo_symbol.to_numpy() != "")
    changed = np.zeros(F.shape, dtype=bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        implied = np.full(F.shape, np.nan)
        implied[1:] = (1.0 + Y[1:]) / (P[1:] / P[:-1])
    implied[~step_rows(panel.dates)] = np.nan            # no factor is read over the registered gap
    look = np.isfinite(implied) & accepted[None, :]
    look &= ~(np.abs(np.log(np.where(implied > 0, implied, np.nan))) <= math.log(1.0 + YAHOO_TOL)) | (F != 1.0)
    added, removed = [], []
    counts = {"yahoo_split_added": 0, "yahoo_split_removed": 0, "yahoo_split_changed": 0,
              "yahoo_split_confirmed": 0, "yahoo_split_unread": 0}
    for k, j in zip(*np.nonzero(look)):
        f = yahoo_factor(float(implied[k, j]))
        date, sid = panel.dates[k], panel.sids[j]
        if f is None:
            counts["yahoo_split_unread"] += 1
            continue
        if f == F[k, j]:
            counts["yahoo_split_confirmed"] += int(f != 1.0)
            continue
        row = {"date": date, "sid": sid, "fund": "yahoo", "factor": f, "units_ratio": float("nan"),
               "price_ratio": float(P[k, j] / P[k - 1, j]), "source": "yahoo"}
        if F[k, j] != 1.0:
            removed.append({"date": date, "sid": sid, "fund": "yahoo", "units_ratio": float("nan"),
                            "price_ratio": row["price_ratio"],
                            "reason": f"factor {F[k, j]:g} replaced by {f:g} from Yahoo"})
            counts["yahoo_split_changed" if f != 1.0 else "yahoo_split_removed"] += 1
        else:
            counts["yahoo_split_added"] += 1
        if f != 1.0:
            added.append(row)
        F[k, j] = f
        changed[k, j] = True
    rows, cols = np.nonzero(changed)
    gone = set(zip(panel.dates[rows], panel.sids[cols]))
    keep = [row for row in panel.splits.to_dict("records") if (row["date"], row["sid"]) not in gone]
    panel.splits = pd.DataFrame(keep + added, columns=SPLIT_EVENT_COLUMNS).sort_values(
        ["date", "sid"], kind="stable").reset_index(drop=True)
    if removed:
        panel.split_candidates = pd.concat([panel.split_candidates, pd.DataFrame(removed, columns=SPLIT_CANDIDATE_COLUMNS)],
                                           ignore_index=True)
    panel.factor = pd.DataFrame(F, index=panel.dates, columns=panel.sids)
    panel.adj = panel.price * panel.factor.cumprod(axis=0)
    panel.ret = step_returns(panel.adj)
    panel.stats.update(counts)
    panel.stats["split_events"] = int(len(panel.splits))
    panel.yahoo_stats.update(yahoo_agreement(panel, changed))
    panel.yahoo_stats["set_by_yahoo"] = int(changed.sum())
    return changed


# ----------------------------------------------------------------------
# Exits and scenario returns
# ----------------------------------------------------------------------

def is_q_ticker(ticker: str) -> bool:
    """Five letters ending in Q: the over-the-counter symbol of a company in bankruptcy."""
    return bool(re.fullmatch(r"[A-Z]{4}Q", base_ticker(ticker)))


def tiingo_index(tiingo: pd.DataFrame) -> dict[str, list[tuple[pd.Timestamp, pd.Timestamp]]]:
    index: dict[str, list[tuple[pd.Timestamp, pd.Timestamp]]] = {}
    if tiingo is None or not len(tiingo):
        return index
    for ticker, start, end in zip(tiingo["ticker"], tiingo["start"], tiingo["end"]):
        index.setdefault(str(ticker), []).append((start, end))
    return index


def merger_end(index: dict, ticker: str, name: str, last_seen: pd.Timestamp, first_absent: pd.Timestamp):
    """The last day of a Tiingo ticker that ends right after the exit, or NaT."""
    lo = last_seen - pd.offsets.BDay(MERGER_BEFORE_BDAYS)
    hi = first_absent + pd.offsets.BDay(MERGER_AFTER_BDAYS)
    for form in ticker_forms(ticker, name):
        for start, end in index.get(form, ()):
            if pd.isna(end) or (not pd.isna(start) and start > first_absent):
                continue
            if lo <= end <= hi:
                return end
    return pd.NaT


def classify_exits(panel: Panel, tiingo: pd.DataFrame) -> pd.DataFrame:
    """One row per exit: a pool member on a month-end with no file price on
    the next one, in any of the three funds.  Needs ``verify_yahoo`` first.

    Only a pair of consecutive month-ends outside the registered gap can
    hold an exit: a member of the last month-end before the gap is not an
    exit for want of a file in the gap, and a name gone by the first one
    after it has no exit return (no book or pool holds anything across the
    gap).  The 12-month fall is read only over 12 calendar months clear of
    the gap."""
    dates = panel.dates
    price = panel.price.to_numpy(dtype=float)
    adj = panel.adj.to_numpy(dtype=float)
    pool = panel.pool.to_numpy()
    yret = panel.yret.to_numpy(dtype=float)
    index = tiingo_index(tiingo)
    gone = pool[:-1] & ~np.isfinite(price[1:]) & adjacent_steps(dates)[:, None]
    months = _month_numbers(dates)
    clear = gap_free(dates, FALL_MONTHS)
    back = FALL_MONTHS
    rows: list[dict] = []
    for k, j in zip(*np.nonzero(gone)):
        sid = int(panel.sids[j])
        ticker, name, exchange = panel.labels.get((dates[k], sid), ("", "", ""))
        row = {"date": dates[k], "next_date": dates[k + 1], "sid": sid, "ticker": ticker, "name": name,
               "exchange": exchange, "source": "class", "cls": "unknown", "value": np.nan,
               "q_suffix": is_q_ticker(ticker), "otc": bool(OTC_TAG.search(exchange or "")), "drop12": np.nan,
               "tiingo_end": pd.NaT}
        if (k >= back and clear[k] and months[k] - months[k - back] == back and np.isfinite(adj[k - back, j])
                and adj[k - back, j] > 0):
            row["drop12"] = float(adj[k, j] / adj[k - back, j] - 1.0)
        if np.isfinite(yret[k + 1, j]):
            row.update(source="yahoo", cls="measured", value=float(yret[k + 1, j]))
        elif row["q_suffix"] or row["otc"] or (np.isfinite(row["drop12"]) and row["drop12"] < FAILURE_DROP):
            row["cls"] = "failure"
        else:
            row["tiingo_end"] = merger_end(index, ticker, name, dates[k], dates[k + 1])
            if not pd.isna(row["tiingo_end"]):
                row["cls"] = "merger"
        rows.append(row)
    return pd.DataFrame(rows, columns=["date", "next_date", "sid", "ticker", "name", "exchange", "source", "cls",
                                       "value", "q_suffix", "otc", "drop12", "tiingo_end"])


def scenario_returns(panel: Panel, exits: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Per scenario, the return of the step into each date: the file return
    where there is one, and for an exit the measured return (the same in
    every scenario) or the value of its class."""
    column = {int(s): j for j, s in enumerate(panel.sids)}
    row_of = {d: k for k, d in enumerate(panel.dates)}
    base = panel.ret.to_numpy(dtype=float)
    out = {}
    for n, name in enumerate(SCENARIOS):
        values = base.copy()
        for next_date, sid, cls, value in zip(exits["next_date"], exits["sid"], exits["cls"], exits["value"]):
            values[row_of[next_date], column[int(sid)]] = value if cls == "measured" else EXIT_RETURNS[cls][n]
        out[name] = pd.DataFrame(values, index=panel.dates, columns=panel.sids)
    return out


def attach_market(panel: Panel, yahoo: pd.DataFrame, tiingo: pd.DataFrame, etfs: tuple[str, ...] = ()) -> Panel:
    """Yahoo verification, split factors settled by Yahoo, exits, scenario
    returns and the ETF month-ends."""
    verify_yahoo(panel, yahoo)
    refine_splits(panel)
    panel.exits = classify_exits(panel, tiingo)
    panel.scenario = scenario_returns(panel, panel.exits)
    close, adj = _wide_yahoo(yahoo, panel.dates, "close"), _wide_yahoo(yahoo, panel.dates, "adj")
    panel.etf_close = close.reindex(columns=list(etfs))
    panel.etf_adj = adj.reindex(columns=list(etfs))
    return panel


# ----------------------------------------------------------------------
# The bundle: what is saved, loaded and fingerprinted
# ----------------------------------------------------------------------

@dataclass
class Bundle:
    """The downloaded inputs of a panel; everything else is recomputed."""
    holdings: pd.DataFrame
    log: pd.DataFrame
    yahoo: pd.DataFrame
    tiingo: pd.DataFrame
    meta: dict = field(default_factory=dict)

    @property
    def fingerprint(self) -> str:
        return panel_fingerprint(self.holdings)


def aux_digest(yahoo: pd.DataFrame, tiingo: pd.DataFrame) -> str:
    """Fingerprint of the Yahoo and Tiingo tables (printed, not registered)."""
    y = yahoo.sort_values(["symbol", "date"], kind="stable").reset_index(drop=True)
    t = tiingo.sort_values(["ticker", "start", "end"], kind="stable").reset_index(drop=True)
    return pc.digest_frame(y) + pc.digest_frame(t)[:8]


def label_digest(holdings: pd.DataFrame) -> str:
    """Fingerprint of the labels (ticker, name, exchange) the files carried up
    to the end of the development period.  Not registered: files dated
    before 2014 carry later labels, which may differ in a new download; the
    linking before 2015, the exit classes and the Yahoo symbols read them."""
    h = holdings[holdings["date"] <= pc.DEV_END]
    lines = sorted(f"{d:%Y%m%d},{f},{k},{t},{n},{e}" for d, f, k, t, n, e in
                   zip(h["date"], h["fund"], h["key"], h["ticker"], h["name"], h["exchange"]))
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()[:16]


def _text_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def tiingo_digest(tiingo: pd.DataFrame) -> str:
    """Fingerprint of a Tiingo table on its own (the partial panel's)."""
    return pc.digest_frame(tiingo[TIINGO_COLUMNS].sort_values(["ticker", "start", "end"], kind="stable")
                           .reset_index(drop=True))


def _write_tables(directory: Path, holdings: pd.DataFrame, log: pd.DataFrame, tiingo: pd.DataFrame,
                  yahoo: pd.DataFrame | None) -> str:
    """The gzip CSV files of a bundle (the Yahoo table only when given);
    returns the fetch log's text, which its digest covers."""
    directory.mkdir(parents=True, exist_ok=True)
    holdings[HOLDINGS_COLUMNS].to_csv(directory / "holdings.csv.gz", index=False, compression="gzip")
    if yahoo is not None:
        yahoo[YAHOO_COLUMNS].to_csv(directory / "yahoo.csv.gz", index=False, compression="gzip")
    tiingo[TIINGO_COLUMNS].to_csv(directory / "tiingo.csv.gz", index=False, compression="gzip")
    log_text = log.reindex(columns=LOG_COLUMNS).to_csv(index=False, lineterminator="\n")
    (directory / "fetch_log.csv.gz").write_bytes(gzip.compress(log_text.encode("utf-8"), mtime=0))
    return log_text


def _holdings_meta(holdings: pd.DataFrame, log_text: str) -> dict:
    return {
        "format": PANEL_FORMAT, "fingerprint": panel_fingerprint(holdings),
        "label_digest": label_digest(holdings),
        "log_digest": _text_digest(log_text),
        "lines": int(len(holdings)),
        "last_date": str(pd.Timestamp(holdings["date"].max()).date()) if len(holdings) else "",
        "saved_by_run": os.environ.get("GITHUB_RUN_ID", ""),
    }


def save_bundle(bundle: Bundle, directory=OUT_DIR) -> dict:
    """Write the bundle as gzip CSV plus meta.json (last); returns the meta.
    A partial panel in ``directory`` is replaced (its meta.json last)."""
    directory = Path(directory)
    log_text = _write_tables(directory, bundle.holdings, bundle.log, bundle.tiingo, bundle.yahoo)
    meta = {k: v for k, v in bundle.meta.items() if k != "tiingo_digest"}
    meta.update(_holdings_meta(bundle.holdings, log_text))
    meta.update({"partial": False, "aux_digest": aux_digest(bundle.yahoo, bundle.tiingo)})
    (directory / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    bundle.meta = meta
    return meta


def save_partial(holdings: pd.DataFrame, log: pd.DataFrame, tiingo: pd.DataFrame, directory=OUT_DIR,
                 meta: dict | None = None) -> dict:
    """The holdings, the fetch log and the whole (clipped) Tiingo list as a
    partial panel, in the files and with the digests of ``save_bundle`` but
    without a Yahoo table: written before the first Yahoo request, so a run
    that fails later still leaves them in its artifact.  Its meta.json says
    ``partial: true`` and has no Yahoo digest; ``load_bundle`` refuses it and
    only ``load_partial`` reads it.  A Yahoo table already in ``directory``
    is removed first.  Returns the meta."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for stale in ("meta.json", "yahoo.csv.gz"):          # never a complete meta.json beside partial tables
        (directory / stale).unlink(missing_ok=True)
    log_text = _write_tables(directory, holdings, log, tiingo, None)
    meta = dict(meta or {})
    meta.update(_holdings_meta(holdings, log_text))
    meta.update({"partial": True, "tiingo_digest": tiingo_digest(tiingo)})
    (directory / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return meta


def bundle_kind(directory) -> str | None:
    """"complete", "partial" or None (no meta.json) for a saved panel.  A
    meta.json that cannot be read counts as complete, so that
    ``load_bundle`` says why it is unusable instead of a silent download."""
    path = Path(directory) / "meta.json"
    if not path.is_file():
        return None
    try:
        meta = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "complete"
    return "partial" if isinstance(meta, dict) and meta.get("partial") is True else "complete"


def has_bundle(directory=IN_DIR) -> bool:
    """A complete saved panel (or an unreadable one) is in ``directory``."""
    return bundle_kind(directory) == "complete"


def has_partial(directory=IN_DIR) -> bool:
    """A partial panel (holdings without Yahoo) is in ``directory``."""
    return bundle_kind(directory) == "partial"


def _read_tables(directory: Path, yahoo: bool) -> tuple[dict, pd.DataFrame, pd.DataFrame | None, pd.DataFrame,
                                                          pd.DataFrame, str]:
    """meta, holdings, Yahoo (None unless ``yahoo``), Tiingo, log, log text."""
    try:
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        if not isinstance(meta, dict) or meta.get("format") != PANEL_FORMAT:
            raise ValueError(f"panel format {meta.get('format') if isinstance(meta, dict) else meta!r}, "
                             f"expected {PANEL_FORMAT}")
        if (meta.get("partial") is True) == yahoo:
            raise SystemExit(f"The saved panel in {directory} holds the holdings only (a partial panel, saved before "
                             "Yahoo was asked): it is not a complete panel. No verdict" if yahoo else
                             f"The saved panel in {directory} is not marked partial: it is not read as one. "
                             "No verdict")
        holdings = pd.read_csv(directory / "holdings.csv.gz", dtype={c: str for c in TEXT_COLUMNS},
                               keep_default_na=False, na_values={"price": [""], "units": [""]},
                               parse_dates=["date"])
        bars = None
        if yahoo:
            bars = pd.read_csv(directory / "yahoo.csv.gz", dtype={"symbol": str}, keep_default_na=False,
                               na_values={"close": [""], "adj": [""]}, parse_dates=["date"])
        tiingo = pd.read_csv(directory / "tiingo.csv.gz", dtype={"ticker": str, "exchange": str},
                             keep_default_na=False, na_values={"start": [""], "end": [""]})
        log_text = gzip.decompress((directory / "fetch_log.csv.gz").read_bytes()).decode("utf-8")
        log = pd.read_csv(io.StringIO(log_text), dtype={"month": str, "fund": str, "status": str},
                          keep_default_na=False, na_values={"day": [""], "asof": [""]})
    except (OSError, ValueError, KeyError, EOFError) as exc:
        raise SystemExit(f"The saved panel in {directory} is unusable: {exc}. No verdict") from exc
    for name in ("start", "end"):
        tiingo[name] = pd.to_datetime(tiingo[name], errors="coerce")
    for name in ("day", "asof"):
        log[name] = pd.to_datetime(log[name], errors="coerce")
    if set(HOLDINGS_COLUMNS) - set(holdings.columns):
        raise SystemExit(f"The saved panel in {directory} lacks columns. No verdict")
    return meta, holdings, bars, tiingo, log, log_text


def _checked(directory: Path, meta: dict, found: dict, guard: pc.HoldoutGuard, holdings: pd.DataFrame,
             log: pd.DataFrame, yahoo: pd.DataFrame, tiingo: pd.DataFrame) -> Bundle:
    """The digests compared before anything is cut off, then the guard's cut
    and the fingerprint."""
    for name, value in found.items():
        if value != meta.get(name):
            raise SystemExit(f"The saved panel in {directory}: {name} {value}, its meta.json says "
                             f"{meta.get(name)}: the files were altered or mixed. No verdict")
    holdings = guard.clip(holdings, column="date").reset_index(drop=True)
    yahoo = guard.clip(yahoo, column="date").reset_index(drop=True)
    if guard.limit is not None:
        log = log[log["day"] <= guard.limit].reset_index(drop=True)
    tiingo = clip_tiingo(guard, tiingo)
    bundle = Bundle(holdings[HOLDINGS_COLUMNS], log, yahoo[YAHOO_COLUMNS], tiingo[TIINGO_COLUMNS], meta)
    if bundle.fingerprint != meta.get("fingerprint"):
        raise SystemExit(f"The saved panel in {directory} has fingerprint {bundle.fingerprint}, its meta.json "
                         f"says {meta.get('fingerprint')}: the files were altered. No verdict")
    return bundle


def empty_yahoo() -> pd.DataFrame:
    return pd.DataFrame({"date": pd.Series(dtype="datetime64[ns]"), "symbol": pd.Series(dtype=str),
                         "close": pd.Series(dtype=float), "adj": pd.Series(dtype=float)})


def load_bundle(directory, guard: pc.HoldoutGuard) -> Bundle:
    """Read a saved complete bundle (a partial one is refused).  While the
    guard is locked everything after the development period is cut off; the
    fingerprint recomputed from the lines must be the one recorded when the
    bundle was saved."""
    directory = Path(directory)
    meta, holdings, yahoo, tiingo, log, log_text = _read_tables(directory, yahoo=True)
    # The registered fingerprint covers prices and units only; the Yahoo and Tiingo tables, the labels and
    # the fetch log were saved with digests of their own, checked here before anything is cut off.
    found = {"aux_digest": aux_digest(yahoo[YAHOO_COLUMNS], tiingo[TIINGO_COLUMNS]),
             "label_digest": label_digest(holdings), "log_digest": _text_digest(log_text)}
    return _checked(directory, meta, found, guard, holdings, log, yahoo, tiingo)


def load_partial(directory, guard: pc.HoldoutGuard) -> Bundle:
    """Read a partial panel (``save_partial``): holdings, fetch log and
    Tiingo list, checked like a complete one (Tiingo against its own digest),
    with an empty Yahoo table.  Only a meta.json marked partial is read."""
    directory = Path(directory)
    meta, holdings, _, tiingo, log, log_text = _read_tables(directory, yahoo=False)
    found = {"tiingo_digest": tiingo_digest(tiingo), "label_digest": label_digest(holdings),
             "log_digest": _text_digest(log_text)}
    return _checked(directory, meta, found, guard, holdings, log, empty_yahoo(), tiingo)


def reduce_tiingo(tiingo: pd.DataFrame, panel: Panel) -> pd.DataFrame:
    """Only the rows whose ticker some panel security ever carried."""
    wanted: set[str] = set()
    for ticker, name in {(ticker, name) for ticker, name, _ in panel.labels.values() if ticker}:
        wanted.update(ticker_forms(ticker, name))
    return tiingo[tiingo["ticker"].isin(wanted)].reset_index(drop=True)


def collect(guard: pc.HoldoutGuard, end, etfs: tuple[str, ...], say: Callable[[str], None] | None = None,
            in_dir=IN_DIR, transport=None, download=None, sleep: Callable[[float], None] = time.sleep,
            clock: Callable[[], float] = time.monotonic, pause: float | None = None,
            known: Bundle | None = None, out_dir=None, started: float | None = None) -> Bundle:
    """The bundle up to ``end``: loaded from ``in_dir`` when a saved one is
    there, downloaded otherwise.  A partial panel there (holdings without
    Yahoo, ``save_partial``) is checked and completed: nothing is asked of
    the holdings endpoint or Tiingo, only Yahoo.  Without ``known``, the
    holdings, fetch log and ticker list are saved as a partial panel under
    ``out_dir`` (when given) before the first Yahoo request (best effort: a
    failure to save is printed, not raised).  ``started`` is the script's
    start on ``clock`` for ``YAHOO_DEADLINE`` (``PROCESS_START`` with the
    real clock, this call's start otherwise, when None).  With ``known``
    (a development bundle, in a holdout run) only the months after it are
    asked of the holdings endpoint, the Yahoo and Tiingo tables are fetched
    afresh for the whole period, and nothing partial is saved.
    """
    say = say or (lambda text: None)
    kind = bundle_kind(in_dir) if known is None and in_dir is not None else None
    if kind == "complete":
        bundle = load_bundle(in_dir, guard)
        bundle.meta = dict(bundle.meta, source=f"saved panel of run {bundle.meta.get('saved_by_run') or '?'}")
        say(f"  panel: loaded from {in_dir} ({len(bundle.holdings)} lines to {bundle.meta.get('last_date')}), "
            "nothing downloaded")
        return bundle
    end = guard.check(end)                       # before any URL, the ticker list's included
    if kind == "partial":
        partial = load_partial(in_dir, guard)
        holdings, log, tiingo_all = partial.holdings, partial.log, partial.tiingo
        holdings_run = str(partial.meta.get("holdings_run") or partial.meta.get("saved_by_run") or "")
        requests = int(partial.meta.get("holdings_requests") or 0)
        source = f"saved holdings of run {holdings_run or '?'}, Yahoo asked in this run"
        say(f"  panel: holdings, fetch log and ticker list loaded from {in_dir} ({len(holdings)} lines to "
            f"{partial.meta.get('last_date')}, saved before Yahoo by run {holdings_run or '?'}; fingerprint "
            f"{partial.fingerprint} and digests checked): no holdings or ticker-list request, only Yahoo is asked")
    else:
        # The ticker list is one request: fetched first, so that its failure costs nothing else.
        tiingo_all = load_tiingo(guard, transport=transport, sleep=sleep)
        fetcher = Fetcher(guard, transport=transport, sleep=sleep, clock=clock)
        holdings, log = download_holdings(guard, end, fetcher, known=None if known is None else known.holdings,
                                          say=say)
        holdings_run, requests, source = os.environ.get("GITHUB_RUN_ID", ""), fetcher.requests, "download"
    got, expected = snapshot_coverage(log)
    by = "" if kind != "partial" else f" (by run {holdings_run or '?'})"
    say(f"  holdings: {requests} requests{by}, {got}/{expected} snapshots, {len(holdings)} equity lines")
    saved = None
    if out_dir is not None and known is None:
        try:
            saved = save_partial(holdings, log, tiingo_all, out_dir, {
                "holdings_run": holdings_run, "holdings_requests": requests, "snapshots": got,
                "snapshots_expected": expected, "end": "" if end is None else str(end.date())})
            say(f"  panel: holdings, fetch log and ticker list saved under {out_dir} before any Yahoo request "
                f"(partial, fingerprint {saved['fingerprint']}); a run given this run's id as panel_run asks "
                "only Yahoo")
        except Exception as exc:                 # best effort: Yahoo is still asked
            saved = None
            say(f"  the holdings could not be saved under {out_dir}: {exc!r}")
    panel = build_panel(holdings)
    tiingo = reduce_tiingo(tiingo_all, panel)
    symbols = sorted({form for forms in yahoo_candidates(panel).values() for form in forms} | set(etfs))
    retried: list[str] = []
    counts: dict = {}
    if started is None and clock is time.monotonic:
        started = PROCESS_START
    try:
        yahoo, absent, batches = load_yahoo(guard, symbols, panel.dates, end, download=download, pause=pause,
                                            say=say, sleep=sleep, clock=clock, retried=retried, first=tuple(etfs),
                                            started=started, stats=counts)
    except SystemExit as exc:
        if saved is None:
            raise
        raise SystemExit(f"{exc} (the holdings are saved under {out_dir}: a run given this run's id as "
                         "panel_run asks only Yahoo)") from exc
    meta = {"source": source, "holdings_requests": requests, "holdings_run": holdings_run,
            "yahoo_symbols": len(symbols), "yahoo_without_bars": absent,
            "yahoo_batches": " ".join(f"{got_}/{n}" for n, got_ in batches), "yahoo_asked_again": len(retried),
            "yahoo_unclear": int(counts.get("unclear", 0)), "snapshots": got, "snapshots_expected": expected}
    return Bundle(holdings, log, yahoo, tiingo, meta)


def assemble(bundle: Bundle, etfs: tuple[str, ...]) -> Panel:
    """The full panel of a bundle."""
    return attach_market(build_panel(bundle.holdings), bundle.yahoo, bundle.tiingo, etfs)


# ----------------------------------------------------------------------
# A synthetic world: unit tests and --selftest only
# ----------------------------------------------------------------------

class SyntheticWorld:
    """A made-up universe served as holdings JSON, a ticker list and Yahoo bars.

    Three funds hold ``n_small`` / ``n_mid`` / ``n_large`` invented companies;
    members leave (merger, failure, dropped but still listed, lost without a
    trace), replacements enter, a few move between funds, a few split their
    shares and a few change their ISIN.  ``premium`` plants a momentum effect:
    next month's expected return is ``premium`` x 2 x the centred rank of the
    12-1 return, so the top sixth earns about 0.83 x ``premium`` a month more
    than the average.  Every fund's units move together each month
    (creations).  Nothing here resembles a real security.

    Like the real endpoint, the funds serve an empty table on every day of
    the months in ``gap`` (by default the registered gap; ``()`` serves
    them), while the companies go on trading, leaving and splitting through
    it.  ``planted_splits`` adds splits ((YYYY-MM, ratio), ...) of steady
    members, for example inside the gap.
    """

    BURN = 13

    def __init__(self, seed: int = 11, start="2006-09-29", end="2022-12-30", n_small: int = 360, n_mid: int = 240,
                 n_large: int = 60, premium: float = 0.0, vol: float = 0.09, exit_rate: float = 0.004,
                 n_splits: int = 8, n_isin_changes: int = 4, closed: tuple[str, ...] = ("2012-10-31",),
                 swaps_from="2021-01-01", exit_odds: tuple[float, float, float, float] = (0.50, 0.15, 0.25, 0.10),
                 gap=None, planted_splits: tuple[tuple[str, float], ...] = ()) -> None:
        rng = np.random.default_rng(seed)
        closed_days = {pd.Timestamp(d) for d in closed}
        nominal = month_end_days(start, end)
        self.nominal = nominal
        self.dates = [previous_business_day(d) if d in closed_days else d for d in nominal]
        self.closed = closed_days
        self.dark = set(gap_months(gap))                      # months served without a table
        self.swaps_from = pd.Timestamp(swaps_from)
        T, B = len(self.dates), self.BURN
        members = n_small + n_mid + n_large
        M = members + int(exit_rate * (n_small + n_mid) * T * 1.5) + 30
        self.T, self.M = T, M

        # --- membership and events, independent of prices -----------------
        fund = np.zeros((T, M), dtype=np.int8)                # 0 none, 1 IJR, 2 IJH, 3 IVV
        fund[0, :n_small], fund[0, n_small:n_small + n_mid], fund[0, n_small + n_mid:members] = 1, 2, 3
        reserve = members
        self.exits: list[tuple[int, int, str]] = []           # (company, last month index, kind)
        exit_at: dict[int, tuple[int, str]] = {}
        kinds, odds = ("merger", "failure", "dropped", "lost"), exit_odds
        for k in range(T - 1):
            fund[k + 1] = fund[k]
            pool = np.nonzero((fund[k] == 1) | (fund[k] == 2))[0]
            leaving = pool[rng.random(len(pool)) < exit_rate] if k >= 1 else pool[:0]
            for i in leaving:
                kind = str(rng.choice(kinds, p=odds))
                self.exits.append((int(i), k, kind))
                exit_at[int(i)] = (k, kind)
                if reserve < M:
                    fund[k + 1, reserve] = fund[k, i]
                    reserve += 1
                fund[k + 1, i] = 0
            stay = lambda code: np.nonzero((fund[k] == code) & (fund[k + 1] == code))[0]    # noqa: E731
            if rng.random() < 0.5 and len(stay(1)) and len(stay(2)):
                a, b = rng.choice(stay(1)), rng.choice(stay(2))
                fund[k + 1, a], fund[k + 1, b] = 2, 1
            if rng.random() < 0.3 and len(stay(2)) and len(stay(3)):
                a, b = rng.choice(stay(2)), rng.choice(stay(3))
                fund[k + 1, a], fund[k + 1, b] = 3, 2
        self.fund = fund
        alive_all = np.nonzero((fund[2:] > 0).all(axis=0) & (fund[2:] == fund[2]).all(axis=0))[0]
        picks = rng.permutation(alive_all)
        ratios = [2.0, 1.5, 3.0, 0.2, 2.0, 0.25, 1.25, 2.0, 0.1, 4.0]
        self.splits: list[tuple[int, int, float]] = []        # (company, month index of the new units, ratio)
        for n in range(min(n_splits, len(picks))):
            self.splits.append((int(picks[n]), int(rng.integers(3, T - 1)), ratios[n % len(ratios)]))
        self.isin_changes: list[tuple[int, int]] = []         # (company, first month index with the new ISIN)
        for n in range(n_splits, min(n_splits + n_isin_changes, len(picks))):
            self.isin_changes.append((int(picks[n]), int(rng.integers(3, T - 1))))
        if self.isin_changes:                                 # one ISIN change comes with a reverse split
            company, month = self.isin_changes[0]
            self.splits.append((company, month, 0.25))
        months = [d.strftime("%Y-%m") for d in self.dates]
        used = {c for c, _, _ in self.splits} | {c for c, _ in self.isin_changes}
        held_all = [int(i) for i in np.nonzero((fund > 0).all(axis=0))[0] if int(i) not in used]
        self.planted_splits: list[tuple[int, int, float]] = []
        for n, (month, ratio) in enumerate(planted_splits):   # in some fund all along, no other event
            self.planted_splits.append((held_all[len(held_all) - 1 - n], months.index(month), float(ratio)))
        self.splits.extend(self.planted_splits)
        split_cum = np.ones((T, M))
        for company, month, ratio in self.splits:
            split_cum[month:, company] *= ratio
        self.split_cum = split_cum

        # --- prices ---------------------------------------------------------
        H = T + B
        level = np.full((H, M), np.nan)
        level[0] = rng.uniform(15.0, 80.0, M)
        market = rng.normal(0.006, 0.04, H)
        true_ret = np.zeros((H, M))
        final = {"merger": 0.0, "failure": -0.30, "lost": -0.10}
        for h in range(H - 1):
            crank = np.zeros(M)
            if h >= 12:
                mom = level[h - 1] / level[h - 12] - 1.0
                crank = (np.argsort(np.argsort(mom)) + 0.5) / M - 0.5
            r = market[h + 1] + premium * 2.0 * crank + vol * rng.standard_normal(M)
            k = h - B                                         # file month index of the step's start
            for company, (last, kind) in exit_at.items():
                if kind == "failure" and last - 6 <= k < last:
                    r[company] = -0.20 + 0.02 * rng.standard_normal()
                if k == last and kind in final:
                    r[company] = final[kind]
            r = np.clip(r, -0.6, 1.5)
            true_ret[h + 1] = r
            level[h + 1] = level[h] * (1.0 + r)
        self.level = level[B:]                                # split-free price on the file dates
        self.true_ret = true_ret[B:]
        self.raw = np.round(self.level / split_cum, 2)        # the file's unitPrice
        self.shares = np.exp(rng.normal(11.0, 0.8, M))
        self.scale = {name: np.exp(np.cumsum(rng.normal(0.01, 0.03, T))) for name in FUNDS}

        # --- identity -------------------------------------------------------
        def letters(i: int) -> str:
            return "".join(chr(65 + (i // 26 ** p) % 26) for p in (2, 1, 0))
        self.ticker = [f"Z{letters(i)}" for i in range(M)]
        self.name = [f"SYNTH {letters(i)}{letters(i * 7 + 3)} CORP" for i in range(M)]
        self.dead_kind = {company: kind for company, _, kind in self.exits}
        planted = {c for c, _, _ in self.planted_splits}
        plain = [int(i) for i in picks[n_splits + n_isin_changes:] if int(i) not in planted]   # no event
        self.no_isin = plain[0] if plain else -1                         # a line that never has an ISIN
        self.unlabelled = plain[1] if len(plain) > 1 else -1             # a line without ticker and asset class
        self.dividend = rng.uniform(0.0, 0.04, M) / 12.0

        # --- fund price returns and Yahoo -----------------------------------
        self.etf: dict[str, np.ndarray] = {}
        for code, name in ((1, "IJR"), (2, "IJH")):
            path = np.full(T, 100.0)
            for k in range(T - 1):
                held = fund[k] == code
                value = self.units(name, k)[held] * self.raw[k, held]
                path[k + 1] = path[k] * (1.0 + float((value / value.sum()) @ self.true_ret[k + 1, held]))
            self.etf[name] = path
        self.etf["SPY"] = 100.0 * np.cumprod(1.0 + market[B:])
        momentum_etf = 50.0 * np.cumprod(1.0 + market[B:] + rng.normal(0.001, 0.01, T))
        listed = np.array([d >= pd.Timestamp("2015-10-30") for d in self.dates])
        for name, shift in (("SPMO", 0.0), ("XSMO", 0.001), ("XMMO", 0.0015)):
            self.etf[name] = np.where(listed, momentum_etf * (1.0 + shift), np.nan)
        dead = {company for company, _, kind in self.exits if kind != "dropped"}
        self.listed = [i for i in range(M) if i not in dead and (fund[:, i] > 0).any()]
        self.reused = next((c for c, _, kind in self.exits if kind == "merger"), -1)   # its ticker now trades as another company
        self.reused_path = 30.0 * np.cumprod(1.0 + rng.normal(0.01, 0.08, T))
        self.requests: list[str] = []
        self.yahoo_calls: list[tuple[str | None, str | None]] = []
        self.yahoo_asked: list[tuple[str, ...]] = []           # the symbols of each call, in the same order
        self.status_queue: list[int] = []                     # statuses served before real answers (tests)

    # --- what the funds publish ------------------------------------------
    def units(self, fund: str, k: int) -> np.ndarray:
        return np.round(self.scale[fund][k] * self.shares * self.split_cum[k])

    def identifiers(self, company: int, k: int) -> tuple[str | None, str, str]:
        """ISIN, CUSIP, SEDOL.  An ISIN change is a new issuer code (a
        renamed or reorganized company), except the first one, which comes
        with a reverse split and keeps the issuer code (a new issue number)."""
        changed = any(c == company and k >= month for c, month in self.isin_changes)
        same_issuer = bool(self.isin_changes) and company == self.isin_changes[0][0]
        issuer = 100_000 + company + (500_000 if changed and not same_issuer else 0)
        cusip = f"{issuer:06d}{'20' if changed and same_issuer else '10'}{company % 10}"
        isin = None if company == self.no_isin else f"US{cusip}{company * 7 % 10}"
        return isin, cusip, f"{2_000_000 + company + (5_000_000 if changed else 0):07d}"

    def labels(self, company: int, day: pd.Timestamp) -> tuple[str | None, str, str]:
        """Ticker and exchange as a file of ``day`` shows them: files dated
        before 2014 carry the later values of a company that failed."""
        if self.dead_kind.get(company) == "failure" and day < pd.Timestamp("2014-01-01"):
            return f"{self.ticker[company]}Q", self.name[company], "Non-Nms Quotation Service (Nnqs)"
        if company == self.unlabelled:
            return None, self.name[company], "NYSE"
        return self.ticker[company], self.name[company], "NYSE" if company % 2 else "NASDAQ"

    def document(self, fund: str, day) -> dict:
        day = pd.Timestamp(day)
        columns = ("ticker", "issueName", "assetClass", "isin", "cusip", "sedol", "exchange", "unitPrice", "unitsHeld")
        latest = int(self.dates[-1].strftime("%Y%m%d"))
        if fund not in FUNDS or day not in self.dates or day.strftime("%Y-%m") in self.dark:
            points = {name: {"value": None} for name in columns}
            points["asOfDate"] = {"value": latest}
        else:
            k = self.dates.index(day)
            code = list(FUNDS).index(fund) + 1
            units = self.units(fund, k)
            lines: list[tuple] = []
            for i in np.nonzero(self.fund[k] == code)[0]:
                isin, cusip, sedol = self.identifiers(int(i), k)
                ticker, name, exchange = self.labels(int(i), day)
                asset = None if int(i) == self.unlabelled else "Equity"
                lines.append((ticker, name, asset, isin, cusip, sedol, exchange, float(self.raw[k, i]), float(units[i])))
            if day >= self.swaps_from and fund == "IJR":      # every tenth name is partly held through a swap
                for line in list(lines[::10]):
                    lines.remove(line)
                    lines.append(line[:8] + (round(line[8] * 0.9),))
                    lines.append(line[:8] + (line[8] - round(line[8] * 0.9),))
                lines.append((None, "SYNTH AAA $15.00 VESTING Prvt", "Equity", "US9999999990", "999999999",
                              "9999999", "NO MARKET (E.G. UNLISTED)", 0.0, 1000.0))
                lines.append(("RTYH9", "SMALL INDEX FUTURE MAR 99", "Futures", None, None, None, "CME", 1770.9, 25.0))
                lines.append(("SWAPCOL", "CASH COLLATERAL USD SWAPCOL", "Cash Collateral and Margins", None, None,
                              None, None, 100.0, 12_510_000.0))
            lines.append(("CASHX", "SYNTH CASH FUND", "Cash", "US0000000001", "000000000", "0000000", None, 1.0,
                          1_000_000.5))
            points = {name: {"value": [line[n] for line in lines]} for n, name in enumerate(columns)}
            points["asOfDate"] = {"value": int(day.strftime("%Y%m%d"))}
        points["dateList"] = {"value": [latest]}
        return {"productId": FUNDS.get(fund), "componentsByNameMap": {"holdings": {"containersByNameMap": {
            "all": {"dataPointsByNameMap": points}}}}}

    def tiingo_zip(self) -> bytes:
        ends: dict[int, pd.Timestamp] = {}
        for company, last, kind in self.exits:
            if kind in ("merger", "failure"):
                ends[company] = self.dates[last] + pd.Timedelta(days=12)
        lines = ["ticker,exchange,assetType,priceCurrency,startDate,endDate"]
        latest = self.dates[-1] + pd.Timedelta(days=5)
        for i in range(self.M):
            if not (self.fund[:, i] > 0).any() or self.dead_kind.get(i) == "lost":
                continue
            lines.append(f"{self.ticker[i]},NYSE,Stock,USD,1995-01-03,{ends.get(i, latest).date()}")
        lines.append("ZZZZX,NMFQS,Mutual Fund,USD,2001-01-02,2010-01-04")
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("supported_tickers.csv", "\n".join(lines) + "\n")
        return buffer.getvalue()

    def transport(self, url: str) -> tuple[int, bytes]:
        """Stands in for ``http_get``."""
        self.requests.append(url)
        if self.status_queue:
            return self.status_queue.pop(0), b""
        if url == TIINGO_URL:
            return 200, self.tiingo_zip()
        found = re.search(r"portfolioId=(\d+).*asOfDate=(\d{8})", url)
        if not found:
            return 404, b""
        fund = next((name for name, pid in FUNDS.items() if pid == int(found.group(1))), "")
        return 200, json.dumps(self.document(fund, pd.Timestamp(found.group(2)))).encode("utf-8")

    def requested_days(self) -> list[pd.Timestamp]:
        return [pd.Timestamp(m.group(1)) for m in (re.search(r"asOfDate=(\d{8})", u) for u in self.requests) if m]

    def download(self, tickers, start=None, end=None, **_ignored) -> pd.DataFrame:
        """Stands in for ``yfinance.download``: bars on the file dates only."""
        self.yahoo_calls.append((start, end))
        tickers = [tickers] if isinstance(tickers, str) else list(tickers)
        self.yahoo_asked.append(tuple(tickers))
        index = pd.DatetimeIndex(self.dates)
        keep = np.ones(len(index), dtype=bool)
        if start is not None:
            keep &= index >= pd.Timestamp(start)
        if end is not None:
            keep &= index < pd.Timestamp(end)
        by_ticker = {self.ticker[i]: i for i in self.listed}
        close, adj = {}, {}
        for ticker in tickers:
            if ticker in self.etf:
                path, dividend = self.etf[ticker], 0.0012
            elif self.reused >= 0 and ticker == self.ticker[self.reused]:
                path, dividend = self.reused_path, 0.0
            elif ticker in by_ticker:
                i = by_ticker[ticker]
                path, dividend = self.level[:, i] / self.split_cum[-1, i], float(self.dividend[i])
            else:
                continue
            ratio = np.ones(len(path))
            ratio[1:] = path[1:] / path[:-1] + dividend
            first = int(np.argmax(np.isfinite(path)))             # an ETF listed later starts with gaps
            total = path[first] * np.cumprod(np.where(np.isfinite(ratio), ratio, 1.0))
            close[ticker] = np.round(path, 4)[keep]
            adj[ticker] = np.where(np.isfinite(path), total, np.nan)[keep]
        if not close:
            return pd.DataFrame()
        return pd.concat({"Close": pd.DataFrame(close, index=index[keep]),
                          "Adj Close": pd.DataFrame(adj, index=index[keep])}, axis=1)

    def collect(self, guard: pc.HoldoutGuard, end, etfs: tuple[str, ...], known: Bundle | None = None,
                in_dir=None, say=None, out_dir=None) -> Bundle:
        """``collect`` against this world: no network, no waiting."""
        clock = _FakeClock()
        return collect(guard, end, etfs, say=say, in_dir=in_dir, transport=self.transport, download=self.download,
                       sleep=clock.sleep, clock=clock, pause=0.0, known=known, out_dir=out_dir)


class _FakeClock:
    """A clock that only moves when something sleeps on it."""

    def __init__(self) -> None:
        self.now = 0.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(float(seconds))
        self.now += float(seconds)
