"""research/ishares_panel.py: the fund-holdings panel of studies 2 and 3.

Offline.  The holdings documents are made up here (hand-built dictionaries in
the layout of the fund company's JSON, and ``SyntheticWorld``); nothing is a
real security and nothing is downloaded.
"""
import gzip
import json
import logging
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from research import ishares_panel as ip
from research import prereg_common as pc

COLUMNS = ("ticker", "issueName", "assetClass", "isin", "cusip", "sedol", "exchange", "unitPrice", "unitsHeld")
ETFS = ("IJR", "IJH", "SPY", "SPMO")
WORLD_END = "2012-12-31"                # the module's world: 76 month-ends from 2006-09-29


def line(ticker, name, isin, price, units, asset="Equity", cusip=None, sedol=None, exchange="NYSE"):
    return {"ticker": ticker, "issueName": name, "assetClass": asset, "isin": isin, "cusip": cusip, "sedol": sedol,
            "exchange": exchange, "unitPrice": price, "unitsHeld": units}


def document(day, lines, asof=None):
    """A holdings document in the layout of the JSON endpoint: parallel arrays."""
    points = {name: {"value": [entry[name] for entry in lines]} for name in COLUMNS}
    points["asOfDate"] = {"value": int(pd.Timestamp(asof or day).strftime("%Y%m%d"))}
    points["dateList"] = {"value": [20261207]}
    return {"productId": 1, "componentsByNameMap": {"holdings": {"containersByNameMap": {
        "all": {"dataPointsByNameMap": points}}}}}


def empty_document(latest="2026-12-07"):
    """What the endpoint answers for a day without holdings: every column null
    and the as-of date of the latest file."""
    points = {name: {"value": None} for name in COLUMNS}
    points["asOfDate"] = {"value": int(pd.Timestamp(latest).strftime("%Y%m%d"))}
    return {"componentsByNameMap": {"holdings": {"containersByNameMap": {"all": {"dataPointsByNameMap": points}}}}}


def holding(day, fund, isin, ticker, name, price=10.0, units=100.0, cusip="", sedol=""):
    day = pd.Timestamp(day)
    return {"month": day.strftime("%Y-%m"), "date": day, "fund": fund, "key": isin, "isin": isin, "cusip": cusip,
            "sedol": sedol, "ticker": ticker, "name": name, "exchange": "NYSE", "price": price, "units": units}


@pytest.fixture(scope="module")
def world():
    return ip.SyntheticWorld(seed=3, n_small=60, n_mid=40, n_large=25, end=WORLD_END, closed=("2009-10-30",),
                             swaps_from="2011-01-01")


@pytest.fixture(scope="module")
def bundle(world):
    return world.collect(pc.HoldoutGuard(), WORLD_END, ETFS)


@pytest.fixture(scope="module")
def panel(bundle):
    return ip.assemble(bundle, ETFS)


def sid_of(panel, world, company):
    """The security number of one of the world's companies (by its name)."""
    found = panel.info.index[panel.info["name"] == world.name[company]]
    assert len(found) == 1, (company, list(found))
    return int(found[0])


# ----------------------------------------------------------------------
# Calendar
# ----------------------------------------------------------------------

def test_month_ends_are_the_last_business_day():
    days = ip.month_end_days("2016-12-01", "2016-12-31")
    assert days == [pd.Timestamp("2016-12-30")]                     # the 31st was a Saturday
    assert ip.month_end_days("2018-03-01", "2018-03-31") == [pd.Timestamp("2018-03-29")]     # Good Friday
    assert ip.month_end_days("2021-05-01", "2021-05-31") == [pd.Timestamp("2021-05-28")]     # Memorial Day
    first = ip.month_end_days(ip.PANEL_START, pc.DEV_END)
    assert first[0] == pd.Timestamp("2006-09-29") and first[-1] == pd.Timestamp("2022-12-30")
    assert len(first) == 196 and len(set(d.strftime("%Y-%m") for d in first)) == 196
    assert ip.previous_business_day(pd.Timestamp("2012-10-29")) == pd.Timestamp("2012-10-26")


# ----------------------------------------------------------------------
# Parsing
# ----------------------------------------------------------------------

def test_swap_duplicates_are_merged_and_only_equity_lines_survive():
    day = "2022-12-30"
    doc = document(day, [
        line("AAA", "ALPHA WIDGETS INC", "US0000000011", 20.0, 900.0),
        line("BBB", "BETA FOODS CORP", "US0000000029", 31.5, 400.0),
        line("AAA", "ALPHA WIDGETS INC", "US0000000011", 20.0, 100.0),          # the swap line of AAA
        line(None, "BETA FOODS $15.00 VESTING Prvt", "US0000000037", 0.0, 50.0,
             exchange="NO MARKET (E.G. UNLISTED)"),                              # warrant: no price
        line("RTYH3", "INDEX FUTURE MAR 23", None, 1770.9, 12.0, asset="Futures"),
        line("USD", "USD CASH", None, 100.0, 5_000_000.0, asset="Cash"),
        line("XTSLA", "TREASURY MONEY FUND", "US0000000045", 1.0, 9_000_000.0, asset="Money Market"),
        line("SWAPCOL", "CASH COLLATERAL USD", None, 100.0, 1_000.0, asset="Cash Collateral and Margins"),
        line(None, "GAMMA RESEARCH SYSTEMS INC", "US0000000052", 44.0, 70.0, asset=None),   # unlabelled old line
        line("DDD", "DELTA FREIGHT INC", None, 7.25, 300.0, cusip="123456789"),             # no ISIN
        line("EEE", "EPSILON RIGHTS", "US0000000060", 0.4, 10.0),                           # a rights line
        line("FFF", "NO IDENTIFIER CO", None, 5.0, 10.0),
        line("GGG", "ZERO UNITS CO", "US0000000078", 5.0, 0.0),
    ])
    rows, counts = ip.parse_holdings(doc, day)
    assert list(rows["key"]) == ["US0000000011", "US0000000029", "US0000000052", "C:123456789"]
    assert rows["key"].is_unique
    merged = rows.set_index("key")
    assert merged.loc["US0000000011", "units"] == 1000.0 and merged.loc["US0000000011", "price"] == 20.0
    assert merged.loc["US0000000052", "ticker"] == "" and merged.loc["C:123456789", "isin"] == ""
    assert counts["raw"] == 13 and counts["equity"] == 4 and counts["merged"] == 1
    assert counts["non_equity"] == 4 and counts["no_price"] == 1 and counts["not_stock"] == 1
    assert counts["no_identifier"] == 1 and counts["no_units"] == 1 and counts["unlabelled"] == 1
    # the same document as the bytes the endpoint sends
    again, _ = ip.parse_holdings(json.dumps(doc).encode("utf-8"), day)
    pd.testing.assert_frame_equal(again, rows)


def test_merged_lines_take_labels_and_price_from_the_larger_line():
    day = "2022-12-30"
    doc = document(day, [line("AAA", "ALPHA SWAP", "US0000000011", 20.0, 100.0),
                         line("AAA", "ALPHA WIDGETS INC", "US0000000011", 20.0, 900.0)])
    rows, counts = ip.parse_holdings(doc, day)
    assert len(rows) == 1 and rows.loc[0, "units"] == 1000.0
    assert rows.loc[0, "name"] == "ALPHA WIDGETS INC" and rows.loc[0, "price"] == 20.0
    assert counts["merged"] == 1 and counts["price_conflict"] == 0


@pytest.mark.parametrize("accrual_first", [False, True])
def test_a_line_priced_apart_on_the_same_identifier_is_never_added_up(accrual_first):
    """An accrual line under the identifier of the stock (0.45 dollars a unit
    against 17.74) must neither double the units nor replace the price, in
    whichever order the two lines come, even when it has more units."""
    day = "2024-12-31"
    stock = line("OOO", "OMEGA OUTDOOR MEDIA INC", "US0000000094", 17.74, 8_895_041.0)
    accrual = line("OOO", "OMEGA OUTDOOR MEDIA INC CASH ACCRUAL", "US0000000094", 0.45, 9_100_000.0)
    swap = line("OOO", "OMEGA OUTDOOR MEDIA INC", "US0000000094", 17.74, 1_000.0)
    lines = [accrual, stock, swap] if accrual_first else [stock, accrual, swap]
    rows, counts = ip.parse_holdings(document(day, lines), day)
    assert len(rows) == 1
    assert rows.loc[0, "price"] == 17.74 and rows.loc[0, "units"] == 8_896_041.0      # the swap twin is still added
    assert rows.loc[0, "name"] == "OMEGA OUTDOOR MEDIA INC"
    assert counts["price_conflict"] == 1 and counts["merged"] == 2


def test_an_empty_table_and_a_document_of_another_day_give_no_rows():
    rows, counts = ip.parse_holdings(empty_document(), "2016-12-31")
    assert rows is None and counts["raw"] == 0 and counts["asof_mismatch"] == 0
    # a filled document whose as-of date is not the day asked for is never read
    doc = document("2016-12-30", [line("AAA", "ALPHA WIDGETS INC", "US0000000011", 20.0, 900.0)])
    rows, counts = ip.parse_holdings(doc, "2016-12-29")
    assert rows is None and counts["asof_mismatch"] == 1
    rows, _ = ip.parse_holdings(doc, "2016-12-30")
    assert len(rows) == 1


@pytest.mark.parametrize("damage", ["no_table", "no_column", "ragged", "not_json"])
def test_an_unknown_layout_is_an_error_not_an_empty_table(damage):
    doc = document("2016-12-30", [line("AAA", "ALPHA WIDGETS INC", "US0000000011", 20.0, 900.0)])
    points = doc["componentsByNameMap"]["holdings"]["containersByNameMap"]["all"]["dataPointsByNameMap"]
    if damage == "no_table":
        doc = {"componentsByNameMap": {}}
    elif damage == "no_column":
        del points["unitsHeld"]
    elif damage == "ragged":
        points["isin"]["value"] = []
    with pytest.raises(ValueError):
        ip.parse_holdings(b"<html>blocked</html>" if damage == "not_json" else doc, "2016-12-30")
    if damage != "not_json":
        with pytest.raises(ip.PanelFormatError):
            ip.parse_holdings(doc, "2016-12-30")


# ----------------------------------------------------------------------
# Requests
# ----------------------------------------------------------------------

def test_http_get_sends_the_user_agent_and_nothing_else(monkeypatch):
    seen = []

    class Answer:
        status = 200

        def read(self):
            return b"{}"

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_urlopen(request, timeout=None):
        seen.append(request)
        return Answer()

    monkeypatch.setattr(ip.urllib.request, "urlopen", fake_urlopen)
    assert ip.http_get(ip.holdings_url(239774, "2010-01-29")) == (200, b"{}")
    assert ip.USER_AGENT == "Mozilla/5.0"
    assert seen[0].header_items() == [("User-agent", "Mozilla/5.0")]
    assert seen[0].get_method() == "GET" and seen[0].data is None
    assert "asOfDate=20100129" in seen[0].full_url and "portfolioId=239774" in seen[0].full_url


def test_http_get_turns_every_network_failure_into_a_retryable_status(monkeypatch):
    import http.client
    import urllib.error

    class Cut:
        status = 200

        def read(self):
            raise http.client.IncompleteRead(b"{\"partial", 200_000)      # the body breaks off in transit

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    failures = {
        "cut": lambda request, timeout=None: Cut(),
        "bad status": lambda request, timeout=None: (_ for _ in ()).throw(http.client.BadStatusLine("")),
        "refused": lambda request, timeout=None: (_ for _ in ()).throw(urllib.error.URLError("refused")),
        "timeout": lambda request, timeout=None: (_ for _ in ()).throw(TimeoutError()),
        "reset": lambda request, timeout=None: (_ for _ in ()).throw(ConnectionResetError()),
    }
    for name, fake in failures.items():
        monkeypatch.setattr(ip.urllib.request, "urlopen", fake)
        assert ip.http_get("https://example.invalid/x") == (0, b""), name
    assert not issubclass(http.client.IncompleteRead, OSError)        # why it needs its own except clause

    def forbidden(request, timeout=None):
        raise urllib.error.HTTPError(request.full_url, 429, "Too Many Requests", {}, None)

    monkeypatch.setattr(ip.urllib.request, "urlopen", forbidden)
    assert ip.http_get("https://example.invalid/x") == (429, b"")
    # through the Fetcher a cut-off body is retried, and the next answer is read
    answers = iter([Cut(), None])

    class Whole(Cut):
        def read(self):
            return json.dumps(document("2010-01-29", [line("AAA", "ALPHA WIDGETS INC", "US0000000011", 20.0,
                                                           900.0)])).encode("utf-8")

    monkeypatch.setattr(ip.urllib.request, "urlopen", lambda request, timeout=None: next(answers) or Whole())
    clock = ip._FakeClock()
    fetcher = ip.Fetcher(pc.HoldoutGuard(), sleep=clock.sleep, clock=clock)
    status, rows, _ = fetcher.snapshot("IJR", "2010-01-29")
    assert status == "ok" and len(rows) == 1 and fetcher.requests == 2


def test_fetcher_paces_the_requests(world):
    clock = ip._FakeClock()
    fetcher = ip.Fetcher(pc.HoldoutGuard(), transport=world.transport, sleep=clock.sleep, clock=clock)
    for day in ("2010-01-29", "2010-02-26", "2010-03-31"):
        status, rows, counts = fetcher.snapshot("IJR", day)
        assert status == "ok" and len(rows) == 60 and counts["non_equity"] == 1      # the cash line
    assert ip.MIN_INTERVAL >= 1.5 and clock.slept == [ip.MIN_INTERVAL, ip.MIN_INTERVAL]
    assert fetcher.requests == 3


def test_fetcher_stops_asking_after_repeated_refusals():
    clock, asked = ip._FakeClock(), []

    def refusing(url):
        asked.append(url)
        return 429, b""

    fetcher = ip.Fetcher(pc.HoldoutGuard(), transport=refusing, sleep=clock.sleep, clock=clock)
    with pytest.raises(SystemExit) as stop:
        fetcher.snapshot("IJR", "2010-01-29")
    assert "refused" in str(stop.value) and "No verdict" in str(stop.value)
    assert len(asked) == ip.MAX_REFUSALS == 3
    assert clock.slept[:2] == [ip.REFUSAL_WAIT, 2 * ip.REFUSAL_WAIT]           # backs off, then gives up


def test_fetcher_retries_a_failed_request_a_bounded_number_of_times(world):
    clock = ip._FakeClock()
    world.status_queue[:] = [500, 0]
    fetcher = ip.Fetcher(pc.HoldoutGuard(), transport=world.transport, sleep=clock.sleep, clock=clock)
    assert fetcher.snapshot("IJH", "2010-01-29")[0] == "ok" and fetcher.requests == 3

    asked = []

    def dead(url):
        asked.append(url)
        return 0, b""

    fetcher = ip.Fetcher(pc.HoldoutGuard(), transport=dead, sleep=clock.sleep, clock=clock)
    assert fetcher.snapshot("IJH", "2010-01-29")[0] == "failed" and len(asked) == ip.MAX_TRIES
    with pytest.raises(SystemExit) as stop:
        for day in ip.month_end_days("2010-02-01", "2011-12-31"):
            fetcher.snapshot("IJH", day)
    assert "in a row failed" in str(stop.value)
    assert len(asked) == ip.MAX_TRIES * ip.MAX_FAILURES_IN_A_ROW


def test_a_holdout_day_is_refused_before_any_url_is_built():
    asked = []
    fetcher = ip.Fetcher(pc.HoldoutGuard(), transport=lambda url: asked.append(url) or (200, b"{}"))
    with pytest.raises(pc.HoldoutViolation):
        fetcher.snapshot("IJR", "2023-01-31")
    assert asked == [] and fetcher.urls == []
    later = ip.SyntheticWorld(seed=4, n_small=30, n_mid=25, n_large=22, end="2023-06-30")
    with pytest.raises(pc.HoldoutViolation):
        later.collect(pc.HoldoutGuard(), "2023-06-30", ETFS)
    assert later.requests == [] and later.yahoo_calls == []
    # asked to the end of the development period, a world that goes on is cut there
    cut = later.collect(pc.HoldoutGuard(), pc.DEV_END, ETFS)
    assert max(later.requested_days()) == pd.Timestamp("2022-12-30")
    assert cut.holdings["date"].max() == pd.Timestamp("2022-12-30") and cut.yahoo["date"].max() <= pc.DEV_END
    assert all(pd.Timestamp(end) <= pc.DEV_END + pd.Timedelta(days=1) for _, end in later.yahoo_calls)
    assert cut.tiingo["end"].max() <= pc.DEV_END


def test_an_empty_month_end_steps_back_one_business_day(world, bundle, panel):
    asked = world.requested_days()
    assert pd.Timestamp("2009-10-30") in asked and pd.Timestamp("2009-10-29") in asked
    october = bundle.log[bundle.log["month"] == "2009-10"].set_index("fund")
    assert list(october["status"]) == ["ok", "ok", "ok"]
    assert october.loc["IJR", "steps"] == 1 and october.loc["IJH", "steps"] == 0      # IJR found the day
    assert (october["asof"] == pd.Timestamp("2009-10-29")).all()
    assert pd.Timestamp("2009-10-29") in panel.dates and pd.Timestamp("2009-10-30") not in panel.dates
    assert ip.snapshot_coverage(bundle.log) == (228, 228)                 # 76 month-ends x 3 funds
    assert bundle.meta["holdings_requests"] == 229                        # one extra request for the closed day


def test_a_month_without_any_table_is_counted_as_missing():
    gone = ip.SyntheticWorld(seed=4, n_small=30, n_mid=25, n_large=22, end="2008-12-31", closed=())
    served = gone.document
    gone.document = lambda fund, day: served(fund, "1999-01-01" if pd.Timestamp(day).strftime("%Y-%m") == "2008-03"
                                              else day)
    bundle = gone.collect(pc.HoldoutGuard(), "2008-12-31", ETFS)
    march = bundle.log[bundle.log["month"] == "2008-03"]
    assert list(march["status"]) == ["empty", "empty", "empty"]
    assert int(march["steps"].max()) == ip.MAX_STEP_BACK                  # bounded
    got, expected = ip.snapshot_coverage(bundle.log)
    assert (got, expected) == (84 - 3, 84)                                # 28 month-ends x 3 funds
    assert "2008-03" not in set(bundle.holdings["month"])


def test_an_endpoint_that_stops_serving_the_history_ends_the_run_early():
    """Answers dated another day (the latest file) for every month: the run
    stops after MAX_TABLELESS_MONTHS month-ends instead of asking for all."""
    gone = ip.SyntheticWorld(seed=4, n_small=30, n_mid=25, n_large=22, end="2008-12-31", closed=())
    served = gone.document
    gone.document = lambda fund, day: served(fund, gone.dates[-1] if pd.Timestamp(day) >= pd.Timestamp("2007-06-01")
                                              else day)
    with pytest.raises(SystemExit) as stop:
        gone.collect(pc.HoldoutGuard(), "2008-12-31", ETFS)
    text = str(stop.value)
    assert f"{ip.MAX_TABLELESS_MONTHS} month-ends in a row" in text and "No verdict" in text
    assert "2007-08" in text and "were dated another day" in text
    asked = {d.strftime("%Y-%m") for d in gone.requested_days()}
    assert max(asked) == "2007-08"                                        # June, July, August, then stop
    assert len(gone.requested_days()) <= 9 * 3 + 3 * 12                   # nine good months, three bad ones
    assert gone.yahoo_calls == []


# ----------------------------------------------------------------------
# Amendment 1: the registered gap 2017-01 .. 2017-06
# ----------------------------------------------------------------------

GAP_END = "2018-12-31"                  # 148 month-ends from 2006-09-29, six of them in the gap


def span(first, last):
    return [p.strftime("%Y-%m") for p in pd.period_range(first, last, freq="M")]


def gap_world_of(**changes):
    kwargs = dict(seed=4, n_small=40, n_mid=30, n_large=22, end=GAP_END, exit_rate=0.01,
                  planted_splits=(("2017-03", 2.0),))
    kwargs.update(changes)
    return ip.SyntheticWorld(**kwargs)


@pytest.fixture(scope="module")
def gap_case():
    """A world through the gap: it serves no table there (as the funds do),
    a member splits 2-for-1 inside it and members leave during it."""
    world = gap_world_of()
    bundle = world.collect(pc.HoldoutGuard(), GAP_END, ETFS)
    days = list(world.requested_days())
    return SimpleNamespace(world=world, bundle=bundle, panel=ip.assemble(bundle, ETFS), days=days)


def test_the_gap_helpers_read_calendar_months_not_rows():
    assert ip.REGISTERED_GAP == ("2017-01", "2017-06") and ip.gap_months() == span("2017-01", "2017-06")
    assert ip.gap_months(()) == [] and ip.gap_months(("2010-02", "2010-03")) == ["2010-02", "2010-03"]
    dates = pd.DatetimeIndex(ip.month_end_days("2016-10-01", "2017-09-30"))
    assert ip.in_gap(dates).tolist() == [False] * 3 + [True] * 6 + [False] * 3
    assert ip.adjacent_steps(dates).tolist() == [True, True] + [False] * 7 + [True, True]
    skipped = dates[~ip.in_gap(dates)]                     # rows that jump from 2016-12 to 2017-07
    assert ip.adjacent_steps(skipped).tolist() == [True, True, False, True, True]
    assert ip.step_rows(skipped).tolist() == [False, True, True, False, True, True]
    full = pd.DatetimeIndex(ip.month_end_days("2016-01-01", "2018-12-31"))
    months = list(full.strftime("%Y-%m"))
    assert [m for m, ok in zip(months, ip.gap_free(full, 12)) if not ok] == span("2017-01", "2018-06")
    assert [m for m, ok in zip(months, ip.gap_free(full, 0, 1)) if not ok] == span("2016-12", "2017-06")
    assert [m for m, ok in zip(months, ip.gap_free(full, 12, -1)) if not ok] == span("2017-02", "2018-06")
    assert ip.gap_free(full, 12, gap=()).all() and ip.adjacent_steps(full, gap=()).all()
    assert ip.nominal_month_end("2017-04") == pd.Timestamp("2017-04-28")


def test_the_registered_gap_is_never_requested_and_is_a_row_without_data(gap_case):
    world, bundle, panel = gap_case.world, gap_case.bundle, gap_case.panel
    assert gap_case.days and not [d for d in gap_case.days if d.strftime("%Y-%m") in ip.gap_months()]
    logged = bundle.log[bundle.log["status"] == "gap"]
    assert sorted(set(logged["month"])) == ip.gap_months() and len(logged) == 6 * 3
    assert logged["asof"].isna().all() and (logged["rows"] == 0).all()
    assert ip.snapshot_coverage(bundle.log) == (142 * 3, 142 * 3)          # the gap is in neither count
    blank = ip.in_gap(panel.dates)
    assert list(panel.dates[blank]) == [pd.Timestamp(d) for d in ("2017-01-31", "2017-02-28", "2017-03-31",
                                                                    "2017-04-28", "2017-05-31", "2017-06-30")]
    assert len(panel.dates) == world.T == 148 and panel.stats["missing_months"] == []
    assert panel.stats["gap_months"] == ip.gap_months() and panel.stats["gap_lines_ignored"] == 0
    assert not np.isfinite(panel.price.to_numpy()[blank]).any() and not panel.pool.to_numpy()[blank].any()
    for fund in ip.FUNDS:
        assert not panel.member[fund].to_numpy()[blank].any()
        assert not np.isfinite(panel.units[fund].to_numpy()[blank]).any()
    # the world serves nothing there, like the funds; one that would serve the gap is not asked either
    points = lambda doc: doc["componentsByNameMap"]["holdings"]["containersByNameMap"]["all"]["dataPointsByNameMap"]  # noqa: E731
    assert points(world.document("IJR", "2017-03-31"))["ticker"]["value"] is None
    serving = gap_world_of(gap=())
    assert isinstance(points(serving.document("IJR", "2017-03-31"))["ticker"]["value"], list)
    same = serving.collect(pc.HoldoutGuard(), GAP_END, ETFS)
    assert serving.requested_days() == gap_case.days and same.fingerprint == bundle.fingerprint
    # lines dated in the gap (never requested) would be ignored by the panel, not used
    extra = bundle.holdings.tail(30).assign(date=pd.Timestamp("2017-03-31"), month="2017-03")
    odd = ip.build_panel(pd.concat([bundle.holdings, extra], ignore_index=True))
    assert odd.stats["gap_lines_ignored"] == 30 and not np.isfinite(odd.price.to_numpy()[ip.in_gap(odd.dates)]).any()
    pd.testing.assert_frame_equal(odd.ret, ip.build_panel(bundle.holdings).ret)


def naive_steps(dates, gap=None):
    """Every pair of neighbouring rows a step: what reading rows as months
    would do if the gap's rows were missing."""
    return np.ones(max(len(dates) - 1, 0), dtype=bool)


def test_no_return_split_exit_or_fall_spans_the_gap(gap_case, monkeypatch):
    world, bundle, panel = gap_case.world, gap_case.bundle, gap_case.panel
    months = list(panel.dates.strftime("%Y-%m"))
    last, first = months.index("2016-12"), months.index("2017-07")
    ret = panel.ret.to_numpy()
    assert not np.isfinite(ret[last + 1:first + 1]).any()          # into every gap row and into 2017-07
    assert np.isfinite(ret[first + 1]).sum() > 50 and np.isfinite(ret[last]).sum() > 50
    # the 2-for-1 split inside the gap is never looked for; both sides are the company's true returns
    company, month, ratio = world.planted_splits[0]
    assert months[month] == "2017-03" and ratio == 2.0
    sid = sid_of(panel, world, company)
    assert not (panel.splits["sid"] == sid).any() and (panel.factor[sid].to_numpy() == 1.0).all()
    r = panel.ret[sid].to_numpy()
    ok = np.isfinite(r)
    np.testing.assert_allclose(r[ok], world.true_ret[ok, company], atol=3e-3)
    assert ok[3:last + 1].all() and ok[first + 1:].all()
    # no exit for want of a file in the gap, none for a name gone by 2017-07
    exits = panel.exits
    assert not (exits["date"] == panel.dates[last]).any() and not (exits["next_date"] == panel.dates[first]).any()
    left_in_gap = {world.name[c] for c, k, _ in world.exits if last <= k < first and world.fund[last, c] in (1, 2)}
    assert left_in_gap and not left_in_gap & set(exits["name"])
    # the 12-month fall is read only over twelve months clear of the gap
    near = exits[(exits["date"] >= pd.Timestamp("2017-07-01")) & (exits["date"] < pd.Timestamp("2018-07-01"))]
    assert len(near) and near["drop12"].isna().all()
    assert exits.loc[exits["date"] < pd.Timestamp("2016-12-01"), "drop12"].notna().any()      # read elsewhere
    # control: with the steps read from neighbouring rows and no registered gap, all of it would reach across
    monkeypatch.setattr(ip, "REGISTERED_GAP", ())
    monkeypatch.setattr(ip, "adjacent_steps", naive_steps)
    naive = ip.assemble(bundle, ETFS)
    rows = list(naive.dates.strftime("%Y-%m"))
    k = rows.index("2017-07")
    assert rows[k - 1] == "2016-12" and np.isfinite(naive.ret.to_numpy()[k]).sum() > 50
    assert left_in_gap <= set(naive.exits.loc[naive.exits["next_date"] == naive.dates[k], "name"])


def dark_world(months):
    """A world whose funds also serve no table on the month-ends ``months``."""
    world = gap_world_of(n_small=30, n_mid=25, planted_splits=())
    served = world.document
    world.document = lambda fund, day: served(fund, "1999-01-29" if pd.Timestamp(day).strftime("%Y-%m") in months
                                              else day)
    return world


def test_the_tableless_stop_counts_requested_month_ends_only():
    """Three requested month-ends in a row without a table stop the run, the
    gap between them neither counting nor resetting the count."""
    world = dark_world({"2016-11", "2016-12", "2017-07"})
    with pytest.raises(SystemExit) as stop:
        world.collect(pc.HoldoutGuard(), GAP_END, ETFS)
    assert f"{ip.MAX_TABLELESS_MONTHS} month-ends in a row (last 2017-07" in str(stop.value)
    asked = {d.strftime("%Y-%m") for d in world.requested_days()}
    assert max(asked) == "2017-07" and not asked & set(ip.gap_months())
    # two of them: no stop; both are missing from the count and from the panel, the gap is not
    world = dark_world({"2016-12", "2017-07"})
    bundle = world.collect(pc.HoldoutGuard(), GAP_END, ETFS)
    assert ip.snapshot_coverage(bundle.log) == (142 * 3 - 6, 142 * 3)
    panel = ip.build_panel(bundle.holdings)
    assert panel.stats["missing_months"] == ["2016-12", "2017-07"] and panel.stats["gap_months"] == ip.gap_months()


def test_a_continued_download_logs_the_gap_and_asks_nothing(gap_case):
    """A holdout run extends a development bundle: its gap months stay 'gap'."""
    clock = ip._FakeClock()
    fetcher = ip.Fetcher(pc.HoldoutGuard(), transport=gap_case.world.transport, sleep=clock.sleep, clock=clock)
    holdings, log = ip.download_holdings(pc.HoldoutGuard(), GAP_END, fetcher, known=gap_case.bundle.holdings)
    assert fetcher.requests == 0 and len(holdings) == len(gap_case.bundle.holdings)
    in_gap = log["month"].isin(ip.gap_months())
    assert set(log.loc[in_gap, "status"]) == {"gap"} and set(log.loc[~in_gap, "status"]) == {"reused"}
    assert ip.snapshot_coverage(log) == (142 * 3, 142 * 3)


# ----------------------------------------------------------------------
# Linking
# ----------------------------------------------------------------------

def link_fixture(year=2016):
    """Three month-ends of one year: from 2015 on the files' labels are point in time."""
    jan, feb, mar = ip.month_end_days(f"{year}-01-01", f"{year}-03-31")
    rows = []
    for day in (jan, feb):
        rows += [
            holding(day, "IJR", "US1111111011", "AAA", "ALPHA WIDGETS INC", cusip="111111101"),
            holding(day, "IJR", "US3333331037", "BBB", "BETA FOODS CORP", cusip="333333103"),
            holding(day, "IJR", "US4444441045", "CCC", "GAMMA STEEL CO", cusip="444444104"),
            holding(day, "IJH", "US6666661060", "DDD", "DELTA FREIGHT INC", cusip="666666106"),
        ]
    rows.append(holding(jan, "IJH", "US7777771078", "EEE", "EPSILON ENERGY INC", cusip="777777107"))
    rows += [
        holding(mar, "IJR", "US2222221029", "AAA", "ALPHA WIDGETS HOLDINGS INC", cusip="222222102"),   # new ISIN
        holding(mar, "IJR", "US3333331037", "BBB", "BETA FOODS CORP", cusip="333333103"),
        holding(mar, "IJR", "US5555551052", "CCC", "OMEGA BIOTECH INC", cusip="555555105"),     # the ticker, reused
        holding(mar, "IJH", "US9999991094", "DDDX", "DELTA SKY LOGISTICS", cusip="666666106"),  # same CUSIP
        holding(mar, "IJH", "US8888881086", "EEE", "EPSILON ENERGY INC", cusip="888888108"),    # after a gap
    ]
    return pd.DataFrame(rows)


def test_an_isin_change_is_continued_by_ticker_and_name():
    linked, links, stats = ip.link_securities(link_fixture())
    sid = {(str(d.date()), k): s for d, k, s in zip(linked["date"], linked["key"], linked["sid"])}
    assert sid[("2016-03-31", "US2222221029")] == sid[("2016-01-29", "US1111111011")]      # ticker and name
    assert sid[("2016-03-31", "US9999991094")] == sid[("2016-01-29", "US6666661060")]      # CUSIP
    assert sid[("2016-03-31", "US5555551052")] != sid[("2016-01-29", "US4444441045")]      # another company
    assert sid[("2016-03-31", "US8888881086")] != sid[("2016-01-29", "US7777771078")]      # not there in February
    assert stats == {"securities": 7, "by_identifier": 1, "by_issuer": 0, "by_units": 0, "by_ticker_name": 1,
                     "ambiguous": 0, "ticker_only_refused": 1, "labels_not_used": 0}
    assert sorted(links["how"]) == ["identifier", "ticker+name"]
    assert links.set_index("how").loc["ticker+name", "new_key"] == "US2222221029"


def early_fixture(relabel=None):
    """Three month-ends of 2010, when the files carry later labels: 25 steady
    IJR lines (the fund grows 10% in March) and four ISIN changes."""
    feb, mar = pd.Timestamp("2010-02-26"), pd.Timestamp("2010-03-31")
    rng = np.random.default_rng(7)
    rows = []
    for n in range(25):
        units, price = float(rng.integers(50_000, 5_000_000)), float(rng.uniform(5.0, 90.0))
        for day, grow, move in ((feb, 1.0, 1.0), (mar, 1.1, 1.0 + rng.normal(0.0, 0.05))):
            rows.append(holding(day, "IJR", f"US{100000 + n:06d}1010", f"S{n:03d}", f"STEADY {n} CORP",
                                price=price * move, units=round(units * grow), cusip=f"{100000 + n:06d}101"))
    events = [
        # renamed: a new issuer code and, in the old files, the later name; units and price carry over
        ("US7000001011", "TTEC", "TELETECH HOLDINGS INC", "700000101", 40.0, 300_000.0,
         "US7100001012", "TTEC", "TTEC HOLDINGS INC", "710000101", 41.2, 330_000.0),
        # a reverse split with a new issue number: units / 4, price x 4, the issuer code stays
        ("US7200001013", "RRR", "RHO RESOURCES INC", "720000101", 3.0, 2_000_000.0,
         "US7200002014", "RRR", "RHO RESOURCES INC", "720000201", 12.3, 550_000.0),
        # same later labels, but units 60% apart: two companies (an exit and an addition), never linked
        ("US7300001015", "BBB", "BETA FOODS CORP", "730000101", 22.0, 100_000.0,
         "US7400001016", "BBB", "BETA FOODS CORP", "740000101", 22.5, 176_000.0),
        # a company that failed years later: its new ISIN carries the Q ticker in the old files
        ("US7500001017", "XYZ", "XI YARDS INC", "750000101", 9.0, 800_000.0,
         "US7600001018", "XYZQ", "XI YARDS INC", "760000101", 8.4, 880_000.0),
    ]
    for old_isin, old_t, old_n, old_c, old_p, old_u, new_isin, new_t, new_n, new_c, new_p, new_u in events:
        rows.append(holding(feb, "IJR", old_isin, old_t, old_n, price=old_p, units=old_u, cusip=old_c))
        rows.append(holding(mar, "IJR", new_isin, new_t, new_n, price=new_p, units=new_u, cusip=new_c))
    frame = pd.DataFrame(rows)
    if relabel is not None:
        frame = frame.assign(ticker=relabel(frame["ticker"]), name=relabel(frame["name"]))
    return frame


def test_before_2015_an_isin_change_is_continued_without_the_later_labels():
    linked, links, stats = ip.link_securities(early_fixture())
    sid = {k: s for k, s in zip(linked["key"], linked["sid"])}
    assert sid["US7100001012"] == sid["US7000001011"]          # renamed: by units and price, names differ
    assert sid["US7200002014"] == sid["US7200001013"]          # reverse split: by the CUSIP's issuer code
    assert sid["US7400001016"] != sid["US7300001015"]          # same labels, other units: not linked
    assert sid["US7600001018"] == sid["US7500001017"]          # a Q ticker in the old file does not break it
    assert (stats["by_units"], stats["by_issuer"], stats["by_ticker_name"]) == (2, 1, 0)
    assert stats["labels_not_used"] == 1
    used = links[links["how"] != "labels only, not used"]
    assert sorted(used["how"]) == ["issuer", "units", "units"]
    audit = links[links["how"] == "labels only, not used"]
    assert list(audit["new_key"]) == ["US7400001016"]          # recorded for the detail file, not linked
    # the labels of those files decide nothing: scrambled, the security numbers are the same
    scrambled, _, _ = ip.link_securities(early_fixture(relabel=lambda s: s.sample(frac=1.0, random_state=3).values))
    assert list(scrambled["sid"]) == list(linked["sid"])
    # from 2015 on the same two lines with the same labels are linked by ticker and name
    late = early_fixture().assign(date=lambda f: f["date"] + pd.DateOffset(years=6))
    _, late_links, late_stats = ip.link_securities(late)
    assert late_stats["by_ticker_name"] >= 1 and late_stats["labels_not_used"] == 0


def test_before_2015_a_pair_that_is_not_unique_is_not_linked():
    frame = early_fixture()
    twin = frame[frame["key"] == "US7000001011"].assign(key="US7700001019", isin="US7700001019",
                                                        cusip="770000101", ticker="OTHER", name="OTHER CO")
    linked, _, stats = ip.link_securities(pd.concat([frame, twin], ignore_index=True))
    sid = {k: s for k, s in zip(linked["key"], linked["sid"])}
    assert sid["US7100001012"] not in (sid["US7000001011"], sid["US7700001019"])
    assert stats["by_units"] == 1 and stats["ambiguous"] >= 1


def test_security_numbers_do_not_change_when_months_are_added():
    for full in (link_fixture(), early_fixture()):
        early = full[full["date"] <= full["date"].sort_values().unique()[1]]
        a, _, _ = ip.link_securities(early)
        b, _, _ = ip.link_securities(full)
        key = lambda frame: {(d, f, k): s for d, f, k, s in zip(frame["date"], frame["fund"], frame["key"], frame["sid"])}  # noqa: E731
        assert all(key(b)[row] == number for row, number in key(a).items())


def test_names_match_is_about_the_company_not_the_suffix():
    assert ip.names_match("ALPHA WIDGETS INC", "Alpha Widgets Corp.")
    assert ip.names_match("ALPHA WIDGETS INC", "ALPHA HOLDINGS")              # same first word
    assert ip.names_match("SPARTAN STORES INC", "SPARTANNASH CO")             # one begins with the other
    assert not ip.names_match("GAMMA STEEL CO", "OMEGA BIOTECH INC")
    assert not ip.names_match("", "OMEGA BIOTECH INC")


def test_the_worlds_isin_changes_stay_one_security(world, panel):
    assert len(world.isin_changes) == 4
    used = panel.links[panel.links["how"] != "labels only, not used"]
    assert len(used) == 4 and panel.stats["ambiguous"] == 0
    # the world ends in 2012: no label is used; the change that comes with a reverse split keeps the issuer code
    assert sorted(used["how"]) == ["issuer", "units", "units", "units"]
    for company, month in world.isin_changes:
        sid = sid_of(panel, world, company)
        assert panel.price[sid].notna().all()                   # no hole at the change
        keys = panel.holdings.loc[panel.holdings["sid"] == sid, "key"].unique()
        assert len(keys) == 2
        true = world.true_ret[month, company]
        assert panel.ret.loc[pd.Timestamp(world.dates[month]), sid] == pytest.approx(true, abs=2e-3)


# ----------------------------------------------------------------------
# Splits
# ----------------------------------------------------------------------

def test_a_split_is_found_when_the_whole_fund_changes_its_units():
    dates = pd.DatetimeIndex(["2010-01-29", "2010-02-26", "2010-03-31"])
    rng = np.random.default_rng(1)
    n = 30
    price = np.tile(rng.uniform(20.0, 60.0, n), (3, 1))
    price[1] *= 1.0 + rng.normal(0.0, 0.03, n)
    price[2] = price[1] * (1.0 + rng.normal(0.0, 0.03, n))
    units = np.tile(rng.uniform(1e4, 1e5, n), (3, 1))
    units[1] *= 1.30                         # creations: every line up 30%
    units[2] = units[1] * 0.50               # redemptions: every line halved
    units[2, 3] *= 2.0                       # two for one, hidden by the redemptions (raw ratio 1.0)
    price[2, 3] /= 2.0
    units[1:, 5] *= 0.25                     # one for four
    price[1:, 5] *= 4.0
    units[1:, 9] *= 1.5                      # three for two
    price[1:, 9] /= 1.5
    units[2, 7] *= 1.5                       # the index raised a weight: more units, no price move
    frame = lambda values: pd.DataFrame(values, index=dates, columns=range(n))     # noqa: E731
    factor, events = ip.detect_splits(frame(price), {"IJR": frame(units)})
    expected = np.ones((3, n))
    expected[2, 3], expected[1, 5], expected[1, 9] = 2.0, 0.25, 1.5
    np.testing.assert_allclose(factor.to_numpy(), expected)
    assert sorted(zip(events["sid"], events["factor"])) == [(3, 2.0), (5, 0.25), (9, 1.5)]
    adjusted = (frame(price) * factor.cumprod(axis=0)).pct_change().iloc[1:]
    assert float(adjusted.abs().max().max()) < 0.15          # no split left in the returns


def test_split_factor_rules():
    assert ip.split_factor(2.0, 0.51) == 2.0
    assert ip.split_factor(1.97, 0.5) == 2.0                 # snapped to the usual ratio
    assert ip.split_factor(0.1, 9.5) == pytest.approx(0.1)
    assert ip.split_factor(1.1, 0.9) == 1.0                  # below the 20% jump: left to Yahoo
    assert ip.split_factor(2.0, 1.02) == 1.0                 # units doubled, the price did not move
    assert ip.split_factor(2.0, 0.90) == 1.0                 # ... or moved too little for a split
    assert ip.split_factor(2.25, 1 / 2.25) == 1.0            # an unusual ratio is never taken from the units
    assert ip.split_factor(float("nan"), 0.5) == 1.0
    assert ip.split_decision(2.25, 0.5)[1] == "near no usual ratio"


@pytest.mark.parametrize("ratio, true_return", [
    (1.5, 0.30), (1.5, 0.35), (2.0, 0.50), (2.0, 0.60), (3.0, 0.80), (1.25, 0.15), (4 / 3, 0.20),
    (1.5, -0.40), (2.0, -0.45), (0.5, -0.35), (0.1, -0.50), (0.25, 0.30), (2.0, 0.0), (1.25, 0.0),
])
def test_a_split_in_a_month_with_a_large_move_is_still_found(ratio, true_return):
    """The old rule wanted the split-free move to be smaller than the raw one,
    which drops a 3-for-2 split in a month up more than 22.5%."""
    raw = (1.0 + true_return) / ratio
    assert ip.split_factor(ratio * 1.002, raw) == pytest.approx(ratio)


@pytest.mark.parametrize("units_ratio, price_ratio, why", [
    (1.27, 0.85, "a 27% share issue with a 15% fall is not near 5:4 within 1%"),
    (1.36, 0.78, "a 36% stock merger is not near 4:3 within 1%"),
    (0.80, 1.20, "a 20% buy-back: 4:5 is no usual ratio"),
    (0.70, 1.30, "a 30% buy-back is not near 2:3 within 1%"),
    (2.0, 1.02, "units doubled in a merger of equals, price flat"),
    (1.5, 0.97, "50% more units, the price barely fell"),
    (2.0, 0.15, "2:1 would mean a 70% fall"),
    (0.5, 1.05, "a reverse split needs the price to rise"),
])
def test_unit_changes_that_are_not_splits_are_left_alone(units_ratio, price_ratio, why):
    assert ip.split_factor(units_ratio, price_ratio) == 1.0, why


def test_a_split_on_the_month_a_security_changes_fund_is_found():
    """No fund holds the security on both month-ends, so there is no units
    ratio: a promotion takes a forward split, a demotion a reverse one, when
    the price ratio says so within 5%; a move without a split is left alone."""
    dates = pd.DatetimeIndex(["2010-01-29", "2010-02-26", "2010-03-31"])
    rng = np.random.default_rng(2)
    n = 30
    price = np.tile(rng.uniform(20.0, 60.0, n), (3, 1)) * np.array([[1.0], [1.01], [1.02]])
    ijr = np.tile(rng.uniform(1e4, 1e5, n), (3, 1))
    ijh = np.full((3, n), np.nan)
    ivv = np.full((3, n), np.nan)
    # 0: promoted to IJH in February with a 2-for-1 split and a 4% gain
    ijh[1:, 0], ijr[1:, 0] = 5_000.0, np.nan
    price[1:, 0] = price[0, 0] * 1.04 / 2.0
    # 1: promoted to IJH in March, no split, a 20% fall (no forward ratio brings it within 5% of zero)
    ijh[2, 1], ijr[2, 1] = 6_000.0, np.nan
    price[2, 1] = price[1, 1] * 0.80
    # 2: demoted from IVV-like size: in IJH in January, IJR in February with a 1-for-5 reverse split
    ijh[0, 2], ijr[0, 2] = 7_000.0, np.nan
    price[1:, 2] = price[0, 2] * 0.97 * 5.0
    # 3: promoted, and the price doubled: a reverse ratio is not looked for on a promotion
    ijh[2, 3], ijr[2, 3] = 8_000.0, np.nan
    price[2, 3] = price[1, 3] * 2.0
    frame = lambda values: pd.DataFrame(values, index=dates, columns=range(n))     # noqa: E731
    factor, events = ip.detect_splits(frame(price), {"IJR": frame(ijr), "IJH": frame(ijh), "IVV": frame(ivv)})
    expected = np.ones((3, n))
    expected[1, 0], expected[1, 2] = 2.0, 0.2
    np.testing.assert_allclose(factor.to_numpy(), expected)
    assert list(events["source"]) == ["cross-fund", "cross-fund"] and list(events["fund"]) == ["IJR>IJH", "IJH>IJR"]


def test_rejected_candidates_are_kept_for_the_detail_file():
    dates = pd.DatetimeIndex(["2010-01-29", "2010-02-26"])
    n = 25
    price = np.full((2, n), 30.0)
    units = np.full((2, n), 1e5)
    units[1, 4] *= 1.27                                       # an issue, not a split
    price[1, 4] *= 0.85
    frame = lambda values: pd.DataFrame(values, index=dates, columns=range(n))     # noqa: E731
    rejected = []
    factor, events = ip.detect_splits(frame(price), {"IJR": frame(units)}, rejected)
    assert len(events) == 0 and (factor.to_numpy() == 1.0).all()
    assert len(rejected) == 1 and rejected[0]["sid"] == 4 and rejected[0]["reason"] == "near no usual ratio"


def test_every_split_of_the_world_is_found_and_nothing_else(world, panel):
    assert len(world.splits) == 9                            # eight, and one with an ISIN change
    found = {(int(s), d): f for s, d, f in zip(panel.splits["sid"], panel.splits["date"], panel.splits["factor"])}
    planted = {(sid_of(panel, world, company), pd.Timestamp(world.dates[month])): ratio
               for company, month, ratio in world.splits}
    assert found == pytest.approx(planted)
    # split-free returns equal the world's true returns although every fund's units move each month
    for company, month, _ in world.splits:
        sid = sid_of(panel, world, company)
        np.testing.assert_allclose(panel.ret[sid].to_numpy()[1:], world.true_ret[1:, company], atol=3e-3)


# ----------------------------------------------------------------------
# Yahoo verification, exits, scenarios
# ----------------------------------------------------------------------

def steady(world, panel, count):
    """Pool companies that stay in one fund all along, with no planted event
    and an accepted Yahoo symbol."""
    events = {c for c, _, _ in world.splits} | {c for c, _ in world.isin_changes} | {world.no_isin, world.unlabelled}
    found = []
    for company in range(world.M):
        f = world.fund[:, company]
        if company in events or f[0] not in (1, 2) or not (f == f[0]).all():
            continue
        if panel.yahoo_symbol[sid_of(panel, world, company)] != "":
            found.append(company)
        if len(found) == count:
            return found
    raise AssertionError("not enough steady companies")


def test_a_verified_yahoo_series_settles_the_split_factors(world, bundle, panel):
    """A split the units do not show, a share increase the units read as a
    split, and a 5% stock dividend: the verified Yahoo series sets all three,
    and the Yahoo gate does not count the steps it set."""
    a, b, c = steady(world, panel, 3)
    h = bundle.holdings.copy()
    dates = world.dates
    k_a, k_c = 30, 40
    k_b = next(k for k in range(20, world.T) if world.true_ret[k, b] < -0.12)
    rows = (h["name"] == world.name[a]) & (h["date"] >= dates[k_a])        # 3-for-2, units carry on unchanged
    h.loc[rows, "price"] = h.loc[rows, "price"] / 1.5
    rows = (h["name"] == world.name[b]) & (h["date"] >= dates[k_b])        # 50% more units in a falling month
    h.loc[rows, "units"] = h.loc[rows, "units"] * 1.5
    rows = (h["name"] == world.name[c]) & (h["date"] >= dates[k_c])        # a 5% stock dividend
    h.loc[rows, "price"] = h.loc[rows, "price"] / 1.05
    h.loc[rows, "units"] = h.loc[rows, "units"] * 1.05
    before = ip.build_panel(h)
    sa, sb, sc = (sid_of(before, world, x) for x in (a, b, c))
    assert before.factor.loc[dates[k_a], sa] == 1.0 and before.factor.loc[dates[k_b], sb] == 1.5
    assert before.factor.loc[dates[k_c], sc] == 1.0
    after = ip.attach_market(ip.build_panel(h), bundle.yahoo, bundle.tiingo, ETFS)
    assert all(after.yahoo_symbol[sid] != "" for sid in (sa, sb, sc))     # split-like months do not reject
    assert after.factor.loc[dates[k_a], sa] == 1.5
    assert after.factor.loc[dates[k_b], sb] == 1.0
    assert after.factor.loc[dates[k_c], sc] == pytest.approx(1.05)
    for company, sid in ((a, sa), (b, sb), (c, sc)):
        np.testing.assert_allclose(after.ret[sid].to_numpy()[1:], world.true_ret[1:, company], atol=3e-3)
        np.testing.assert_allclose(after.scenario["base"][sid].to_numpy()[1:], world.true_ret[1:, company],
                                   atol=3e-3)
    stats = after.stats
    assert (stats["yahoo_split_added"], stats["yahoo_split_removed"], stats["yahoo_split_changed"]) == (2, 1, 0)
    assert stats["yahoo_split_confirmed"] == len(world.splits)
    assert after.yahoo_stats["set_by_yahoo"] == 3
    assert after.yahoo_stats["months_compared"] == panel.yahoo_stats["months_compared"] - 3
    source = {(d, int(s)): x for d, s, x in zip(after.splits["date"], after.splits["sid"], after.splits["source"])}
    assert source[(dates[k_a], sa)] == "yahoo" and source[(dates[k_c], sc)] == "yahoo"
    assert (dates[k_b], sb) not in source
    removed = after.split_candidates[after.split_candidates["sid"] == sb]
    assert list(removed["reason"]) == ["factor 1.5 replaced by 1 from Yahoo"]


NO_DATA = ' (1d 2009-12-25 -> 2011-01-01) (Yahoo error = "No data found, symbol may be delisted")'
RATE_LIMIT = "YFRateLimitError('Too Many Requests. Rate limited. Try after a while.')"


class FakeYahoo:
    """A stand-in for yfinance.download over batches of ``chunk`` symbols
    S0000, S0001, ...: symbol k of batch b has bars when k < shares[b] x
    chunk; the others are absent, and the fake logs Yahoo's "no data" for
    them as yfinance does.  ``plan`` gives a batch other answers for its
    first asks (an ask is one call, with the whole batch or the part of it
    still without bars).  An answer is the share x of the batch that gets
    bars (the other listed symbols are refused with a rate limit), or a set
    of the indices that get bars, or ("silent", x): refused like x but
    logged as absent (throttling yfinance does not state, which only the
    comparison between batches can catch), or ("unclear", x): refused
    without any reason logged.  Each call moves ``clock`` by ``cost``
    seconds."""

    def __init__(self, shares, chunk=100, plan=None, clock=None, cost=0.0):
        self.chunk, self.shares, self.plan = chunk, tuple(shares), dict(plan or {})
        self.symbols = [f"S{n:04d}" for n in range(chunk * len(shares))]
        self.index = pd.DatetimeIndex(ip.month_end_days("2010-01-01", "2010-12-31"))
        self.clock, self.cost = clock, cost
        self.asks: dict[int, int] = {}
        self.calls: list[tuple[str, ...]] = []

    def __call__(self, tickers, start=None, end=None, **_ignored):
        tickers = [tickers] if isinstance(tickers, str) else list(tickers)
        self.calls.append(tuple(tickers))
        if self.clock is not None:
            self.clock.now += self.cost
        b = int(tickers[0][1:]) // self.chunk
        self.asks[b] = self.asks.get(b, 0) + 1
        k = self.asks[b] - 1
        plan = self.plan.get(b, ())
        answer = plan[k] if k < len(plan) else self.shares[b]
        style = "limited"
        if isinstance(answer, tuple):
            style, answer = answer
        listed = round(self.shares[b] * self.chunk)
        if isinstance(answer, (set, frozenset)):
            served = set(answer)
        else:
            served = set(range(round(answer * self.chunk)))
        got, refused, absent = [], [], []
        for t in tickers:
            i = int(t[1:]) - b * self.chunk
            (got if i < listed and i in served else refused if i < listed else absent).append(t)
        log = logging.getLogger("yfinance")
        if refused and style == "silent":
            absent, refused = absent + refused, []
        if refused or absent:
            log.error("\n%.f Failed download%s:", len(refused) + len(absent), "s")
        if absent:
            log.error(f"{absent}: possibly delisted; no price data found{NO_DATA}")
        if refused and style == "limited":
            log.error(f"{refused}: {RATE_LIMIT}")
        if not got:
            return pd.DataFrame()
        close = pd.DataFrame({t: np.linspace(10.0, 20.0, len(self.index)) for t in got}, index=self.index)
        return pd.concat({"Close": close, "Adj Close": close}, axis=1)

    def batch_calls(self, b):
        return [call for call in self.calls if int(call[0][1:]) // self.chunk == b]

    def run(self, monkeypatch, pause=ip.YAHOO_PAUSE, clock=None, said=None, retried=None, **kwargs):
        monkeypatch.setattr(ip, "YAHOO_CHUNK", self.chunk)
        clock = clock or self.clock or ip._FakeClock()
        return ip.load_yahoo(pc.HoldoutGuard(), self.symbols, self.index, "2010-12-31", download=self,
                             pause=pause, say=(said if said is not None else []).append, sleep=clock.sleep,
                             clock=clock, retried=retried, **kwargs)


def waits(clock, pause=ip.YAHOO_PAUSE):
    """The waits that were not the ordinary pause."""
    return [w for w in clock.slept if w != pause]


def test_yfinance_reasons_are_read_from_its_log():
    messages = ["\n7 Failed downloads:",
                f"['AAA', 'BBB']: {RATE_LIMIT}",
                "['CCC', 'DDD']: possibly delisted; no timezone found",
                f"['EEE']: possibly delisted; no price data found{NO_DATA}",
                "['FFF']: possibly delisted; no price data found  (1d 2009-12-25 -> 2011-01-01)",   # no Yahoo error
                "['GGG']: YFDataException('*** YAHOO! FINANCE IS CURRENTLY DOWN! ***')",
                "Failed to get ticker 'CCC' reason: Operation timed out after 10001 milliseconds",
                "Could not get exchangeTimezoneName for ticker 'HHH' reason: 'chart'",
                "['HHH']: possibly delisted; no timezone found",
                "$III: possibly delisted; no timezone found"]                   # history's own line: not a summary
    assert ip.yahoo_failures(messages) == {"AAA": "limited", "BBB": "limited", "CCC": "unclear", "DDD": "absent",
                                           "EEE": "absent", "FFF": "unclear", "GGG": "unclear", "HHH": "unclear"}


def test_the_download_wrapper_reads_the_log_without_printing_it(capsys):
    logger = logging.getLogger("yfinance")
    before = (logger.level, logger.propagate, list(logger.handlers))

    def download(tickers, **_ignored):
        logger.error("\n2 Failed downloads:")
        logger.error(f"['B']: {RATE_LIMIT}")
        logger.error(f"['C']: possibly delisted; no price data found{NO_DATA}")
        return "answer"

    fetch = ip.YahooDownload(download)
    assert fetch(["A", "B", "C"], start="2010-01-01") == "answer"
    assert fetch.reasons == {"B": "limited", "C": "absent"}
    assert (logger.level, logger.propagate, list(logger.handlers)) == before
    assert capsys.readouterr().err == ""

    def broken(tickers, **_ignored):
        logger.error(f"['A']: {RATE_LIMIT}")
        raise ConnectionError("dropped")

    fetch = ip.YahooDownload(broken)
    with pytest.raises(ConnectionError):
        fetch(["A"])
    assert fetch.reasons == {"A": "limited"} and (logger.level, logger.propagate, list(logger.handlers)) == before


def test_yfinance_is_given_the_timezone_instead_of_asking_for_the_latest_bar(monkeypatch):
    from yfinance import cache as yf_cache

    class Store:
        def __init__(self):
            self.kept = {"OLD": "America/Chicago"}

        def lookup(self, key):
            return self.kept.get(key)

        def store(self, key, value):
            self.kept[key] = value

    store = Store()
    monkeypatch.setattr(yf_cache, "get_tz_cache", lambda: store)
    assert ip.seed_yahoo_timezones(["IJR", "BRK-B", "OLD"]) == 2
    assert store.kept == {"OLD": "America/Chicago", "IJR": ip.YAHOO_TZ, "BRK-B": ip.YAHOO_TZ}   # nothing replaced

    def unusable():
        raise OSError("read-only cache folder")

    monkeypatch.setattr(yf_cache, "get_tz_cache", unusable)
    assert ip.seed_yahoo_timezones(["IJR"]) == 0


def test_batches_are_of_equal_size_and_the_etfs_come_first():
    sizes = [len(b) for b in ip.yahoo_batches([f"S{n:04d}" for n in range(2798)])]
    assert len(sizes) == 14 and max(sizes) == ip.YAHOO_CHUNK and min(sizes) == ip.YAHOO_CHUNK - 1
    assert [len(b) for b in ip.yahoo_batches(list("x" * 205))] == [103, 102]    # no batch of 5 escapes the floor
    assert ip.yahoo_batches([]) == []
    index = pd.DatetimeIndex(ip.month_end_days("2010-01-01", "2010-12-31"))
    calls = []

    def download(tickers, **_ignored):
        calls.append(list(tickers))
        close = pd.DataFrame({t: np.linspace(10.0, 20.0, len(index)) for t in tickers}, index=index)
        return pd.concat({"Close": close, "Adj Close": close}, axis=1)

    clock = ip._FakeClock()
    symbols = [f"S{n:04d}" for n in range(300)] + ["IJR", "SPY"]
    table, absent, batches = ip.load_yahoo(pc.HoldoutGuard(), symbols, index, "2010-12-31", download=download,
                                           pause=0.0, sleep=clock.sleep, clock=clock, first=("SPY", "IJR"))
    assert calls[0][:3] == ["SPY", "IJR", "S0000"] and batches == [(151, 151), (151, 151)] and absent == 0
    assert sorted(set(table["symbol"])) == sorted(symbols)


@pytest.mark.parametrize("shares, stop", [
    ((0.6, 0.55, 0.5), None),
    ((0.6, 0.55, 0.1), "against 60% in the best batch"),
    ((0.6, 0.0, 0.6), "no bar for any"),
    ((0.6, 0.55, 0.0), "no bar for any"),
])
def test_a_batch_that_stays_throttled_ends_the_run(monkeypatch, shares, stop):
    clock = ip._FakeClock()
    yahoo = FakeYahoo(shares, clock=clock)
    if stop is None:
        table, absent, batches = yahoo.run(monkeypatch)
        assert batches == [(100, 60), (100, 55), (100, 50)] and absent == 135
        # one ask per batch: the names Yahoo says it has no data for are not asked again
        assert len(yahoo.calls) == 3 and clock.slept == [ip.YAHOO_PAUSE] * 2
        assert table["symbol"].nunique() == 165
    else:
        with pytest.raises(SystemExit) as halt:
            yahoo.run(monkeypatch)
        assert stop in str(halt.value) and "probably throttled. No verdict" in str(halt.value)
        assert waits(clock) == list(ip.YAHOO_BACKOFF)             # asked again after each wait, then given up
        number = next(b for b, share in enumerate(shares) if share < 0.3)
        # each retry asked only the symbols still without bars
        assert all(len(call) == round(100 * (1 - shares[number])) for call in yahoo.batch_calls(number)[1:])


def test_a_rate_limit_marks_a_batch_throttled_even_above_the_floor(monkeypatch):
    # batch 2 answers 31% against 58% (above the floor of 29%), the other 27 listed names refused with a rate
    # limit: under the comparison alone they would be read as dead names without a word
    clock = ip._FakeClock()
    yahoo = FakeYahoo((0.58,) * 4, plan={1: (0.31,)}, clock=clock)
    said, retried, stats = [], [], {}
    table, absent, batches = yahoo.run(monkeypatch, said=said, retried=retried, stats=stats)
    assert batches == [(100, 58)] * 4 and absent == 168 and table["symbol"].nunique() == 232
    assert waits(clock) == [ip.YAHOO_BACKOFF[0]] and len(retried) == 1
    assert "27 symbols refused with a rate limit" in retried[0] and "retry 1 of 3" in retried[0]
    assert [len(call) for call in yahoo.batch_calls(1)] == [100, 69]       # the retry: the 69 without bars only
    assert any("27 refused with a rate limit" in line for line in said) and stats["unclear"] == 0
    # nothing was asked of the next batch before the throttled one was answered
    assert yahoo.calls.index(yahoo.batch_calls(1)[-1]) < yahoo.calls.index(yahoo.batch_calls(2)[0])


def test_answers_are_merged_symbol_by_symbol(monkeypatch):
    # two partial answers that overlap in nothing: the union is kept, not the larger of the two
    even, odd = set(range(0, 60, 2)), set(range(1, 60, 2))
    clock = ip._FakeClock()
    yahoo = FakeYahoo((0.6, 0.6, 0.6), plan={1: (even, odd)}, clock=clock)
    table, absent, batches = yahoo.run(monkeypatch)
    assert batches == [(100, 60)] * 3 and table["symbol"].nunique() == 180
    assert not table.duplicated(["symbol", "date"]).any()
    assert [len(call) for call in yahoo.batch_calls(1)] == [100, 70] and waits(clock) == [ip.YAHOO_BACKOFF[0]]


@pytest.mark.parametrize("plan, backoff", [
    ({1: (0.0,)}, [120.0]),                                      # throttled once, then answered
    ({2: (0.2, 0.1)}, [120.0, 300.0]),                           # a worse second answer loses nothing
])
def test_a_throttled_batch_is_asked_again_after_a_growing_wait(monkeypatch, plan, backoff):
    clock = ip._FakeClock()
    yahoo = FakeYahoo((0.6, 0.55, 0.5), plan=plan, clock=clock)
    said, retried = [], []
    table, absent, batches = yahoo.run(monkeypatch, said=said, retried=retried)
    number = next(iter(plan))
    assert batches == [(100, 60), (100, 55), (100, 50)]
    assert table["symbol"].nunique() == 165 and absent == 135
    assert waits(clock) == backoff == list(ip.YAHOO_BACKOFF[:len(backoff)])
    assert yahoo.asks[number] == len(backoff) + 1
    assert len(retried) == len(backoff) and all(f"batch {number + 1} looks throttled" in r for r in retried)
    assert any(f"retry {len(backoff)} of {len(ip.YAHOO_BACKOFF)}" in line for line in said)


def test_symbols_without_a_stated_reason_are_asked_once_more(monkeypatch):
    clock = ip._FakeClock()
    yahoo = FakeYahoo((0.6, 0.6, 0.6), plan={0: (("unclear", 0.5),)}, clock=clock)
    said, retried, stats = [], [], {}
    table, absent, batches = yahoo.run(monkeypatch, said=said, retried=retried, stats=stats)
    assert batches == [(100, 60)] * 3 and stats["unclear"] == 0
    assert yahoo.batch_calls(0)[1] == tuple(f"S{n:04d}" for n in range(50, 60))   # the 10 only, not the 40 absent
    assert clock.slept == [ip.YAHOO_PAUSE] * 3 and len(retried) == 1 and "without a stated reason" in retried[0]
    # still without a reason after that: counted, not asked a third time
    yahoo = FakeYahoo((0.6, 0.6, 0.6), plan={0: (("unclear", 0.5), ("unclear", 0.5))})
    stats = {}
    table, absent, batches = yahoo.run(monkeypatch, stats=stats)
    assert batches[0] == (100, 50) and stats["unclear"] == 10 and yahoo.asks[0] == 2


def test_a_narrowly_passing_batch_is_asked_once_more_at_the_end(monkeypatch):
    # batch 2 answers 35% against 60% and yfinance states no rate limit: above the floor (30%), below the
    # recheck line (48%); its symbols without bars are asked once more after the first backoff wait
    clock = ip._FakeClock()
    yahoo = FakeYahoo((0.6, 0.6, 0.6, 0.6), plan={1: (("silent", 0.35),)}, clock=clock)
    said, retried = [], []
    table, absent, batches = yahoo.run(monkeypatch, said=said, retried=retried)
    assert batches == [(100, 60)] * 4 and yahoo.asks == {0: 1, 1: 2, 2: 1, 3: 1}
    assert yahoo.calls[-1] == tuple(f"S{n:04d}" for n in range(135, 200))     # after the last batch, the 65 only
    assert waits(clock) == [ip.YAHOO_BACKOFF[0]] and len(retried) == 1 and "asked once more after 120s" in retried[0]
    # an answer that stays low but above the floor is Yahoo's: kept
    yahoo = FakeYahoo((0.6, 0.6, 0.6, 0.6), plan={1: (("silent", 0.35), ("silent", 0.35))})
    table, absent, batches = yahoo.run(monkeypatch)
    assert batches[1] == (100, 35) and yahoo.asks[1] == 2
    # the usual spread between batches is not rechecked
    yahoo = FakeYahoo((0.6, 0.5, 0.55))
    yahoo.run(monkeypatch)
    assert yahoo.asks == {0: 1, 1: 1, 2: 1}


def test_a_recheck_that_finds_the_batch_throttled_backs_off_and_ends_the_run(monkeypatch):
    # the first batch cannot be compared when it arrives; at the end it is below the floor of the best
    clock = ip._FakeClock()
    yahoo = FakeYahoo((0.6, 0.6, 0.6), plan={0: (("silent", 0.1),) * 5}, clock=clock)
    with pytest.raises(SystemExit) as halt:
        yahoo.run(monkeypatch)
    assert "bars for 10/100 symbols against 60%" in str(halt.value) and "No verdict" in str(halt.value)
    assert waits(clock) == [ip.YAHOO_BACKOFF[0]] + list(ip.YAHOO_BACKOFF) and yahoo.asks[0] == 2 + len(ip.YAHOO_BACKOFF)


def test_the_time_spent_on_yahoo_is_bounded(monkeypatch):
    # a census of about 2,800 symbols, one ask a batch taking 90 s: about 31 minutes, well inside the limit and
    # with room for the whole backoff three times over
    clock = ip._FakeClock()
    yahoo = FakeYahoo((0.5,) * 14, chunk=200, clock=clock, cost=90.0)
    yahoo.run(monkeypatch)
    spent = clock.now
    assert len(yahoo.calls) == 14 and spent == 13 * ip.YAHOO_PAUSE + 14 * 90.0
    assert spent + 3 * sum(ip.YAHOO_BACKOFF) < ip.YAHOO_TIME_LIMIT
    # holdings 20 min + Yahoo at most until the deadline + one more ask, the census and the upload: 180 minutes
    assert ip.YAHOO_DEADLINE + 10 * 60 + 15 * 60 <= 180 * 60 and ip.YAHOO_TIME_LIMIT < ip.YAHOO_DEADLINE
    # a source that throttles every batch after the first: the run ends before the limit is passed
    monkeypatch.setattr(ip, "YAHOO_TIME_LIMIT", 900.0)
    clock = ip._FakeClock()
    yahoo = FakeYahoo((0.5,) * 5, chunk=200, plan={b: (0.0,) * 9 for b in range(1, 5)}, clock=clock, cost=20.0)
    with pytest.raises(SystemExit) as halt:
        yahoo.run(monkeypatch)
    assert "would pass the limit of 15 minutes of Yahoo" in str(halt.value) and "No verdict" in str(halt.value)
    assert sum(clock.slept) + 20.0 * len(yahoo.calls) == clock.now <= 900.0
    assert waits(clock) == [120.0, 300.0]                          # the 600 s wait was not taken


def test_yahoo_ends_by_the_deadline_counted_from_the_scripts_start(monkeypatch):
    # the holdings took 140 minutes: Yahoo has 10 minutes left of the 150, not its own 90
    clock = ip._FakeClock()
    clock.now = 140 * 60.0
    yahoo = FakeYahoo((0.5,) * 14, chunk=200, clock=clock, cost=60.0)
    with pytest.raises(SystemExit) as halt:
        yahoo.run(monkeypatch, started=0.0)
    assert "150 minutes since the script started" in str(halt.value) and "No verdict" in str(halt.value)
    assert clock.now <= ip.YAHOO_DEADLINE and 5 <= len(yahoo.calls) < 14
    # a deadline already passed: no Yahoo request at all
    clock = ip._FakeClock()
    clock.now = ip.YAHOO_DEADLINE + 1.0
    yahoo = FakeYahoo((0.5,) * 2, clock=clock)
    with pytest.raises(SystemExit):
        yahoo.run(monkeypatch, started=0.0)
    assert yahoo.calls == []


def test_yahoo_series_are_accepted_only_when_they_agree_with_the_file(world, bundle, panel):
    stats = panel.yahoo_stats
    assert stats["accepted"] > 100 and stats["months_within"] >= 0.99 * stats["months_compared"] > 0
    # the ticker of a merged company now trades as another company: never accepted
    reused = sid_of(panel, world, world.reused)
    assert world.ticker[world.reused] in set(bundle.yahoo["symbol"])
    assert panel.yahoo_symbol[reused] == ""
    # a series that stops agreeing is dropped, and its months leave the comparison
    symbol = panel.yahoo_symbol[panel.yahoo_symbol != ""].iloc[0]
    sid = int(panel.yahoo_symbol.index[panel.yahoo_symbol == symbol][0])
    wrong = bundle.yahoo.copy()
    rows = wrong["symbol"] == symbol
    wrong.loc[rows, "close"] = wrong.loc[rows, "close"] * np.random.default_rng(0).uniform(0.7, 1.4, int(rows.sum()))
    again = ip.attach_market(ip.build_panel(bundle.holdings), wrong, bundle.tiingo, ETFS)
    assert again.yahoo_symbol[sid] == "" and again.yahoo_stats["rejected"] == stats["rejected"] + 1
    assert again.yret[sid].isna().all()


def test_exits_are_classified_and_measured(world, panel):
    exits = panel.exits
    by_name = exits.set_index("name")
    kinds = {world.name[company]: (kind, last) for company, last, kind in world.exits}
    assert set(by_name.index) == set(kinds) and by_name.index.is_unique
    seen = {kind: [] for kind in ("merger", "failure", "dropped", "lost")}
    for name, (kind, _) in kinds.items():
        seen[kind].append(by_name.loc[name, "cls"])
    assert set(seen["failure"]) == {"failure"}
    assert seen["merger"].count("merger") >= 0.9 * len(seen["merger"])          # the rest fell 60% first
    assert set(seen["merger"]) <= {"merger", "failure"}
    assert seen["dropped"].count("measured") >= 0.8 * len(seen["dropped"])      # the rest: too few months on Yahoo
    assert "measured" not in seen["lost"] and "merger" not in seen["lost"]
    measured = exits[exits["cls"] == "measured"]
    company = {world.name[c]: (c, last) for c, last, _ in world.exits}
    for name, value in zip(measured["name"], measured["value"]):
        c, last = company[name]
        assert value == pytest.approx(world.true_ret[last + 1, c], abs=2e-3)
    assert (exits["source"] == "yahoo").sum() == len(measured) and measured["value"].notna().all()
    # a failure before 2014 is known by the later labels its old files carry
    early = [name for name, (kind, last) in kinds.items() if kind == "failure" and world.dates[last].year < 2014]
    assert early and all(by_name.loc[name, "q_suffix"] and by_name.loc[name, "otc"] for name in early)


def test_exit_scenarios_keep_their_order(panel):
    assert ip.SCENARIOS == ("base", "optimistic", "adverse_held", "adverse_bench")
    assert ip.EXIT_RETURNS == {"merger": (0.00, 0.05, -0.05, 0.05), "failure": (-0.30, 0.00, -1.00, 0.00),
                               "unknown": (-0.10, 0.05, -1.00, 0.05)}
    for cls, (base, optimistic, adverse_held, adverse_bench) in ip.EXIT_RETURNS.items():
        assert adverse_held < base < optimistic and adverse_bench >= optimistic > adverse_held, cls
    scenario = {name: frame.to_numpy() for name, frame in panel.scenario.items()}
    exits = panel.exits
    assert set(exits["cls"]) == {"measured", "merger", "failure", "unknown"}
    row = {d: k for k, d in enumerate(panel.dates)}
    col = {int(s): j for j, s in enumerate(panel.sids)}
    for next_date, sid, cls, value in zip(exits["next_date"], exits["sid"], exits["cls"], exits["value"]):
        k, j = row[next_date], col[int(sid)]
        got = tuple(scenario[name][k, j] for name in ip.SCENARIOS)
        if cls == "measured":
            assert got == (value,) * 4                       # a measured exit is the same in every scenario
        else:
            assert got == ip.EXIT_RETURNS[cls]
            assert got[2] <= got[0] <= got[1] and got[3] >= got[0]
    # everywhere else every scenario is the file return
    file_ret = panel.ret.to_numpy()
    has = np.isfinite(file_ret)
    for name in ip.SCENARIOS:
        np.testing.assert_array_equal(scenario[name][has], file_ret[has])
    filled = np.isfinite(scenario["base"]) & ~has
    assert int(filled.sum()) == len(exits)


def test_the_funds_can_be_rebuilt_from_their_holdings(world, panel):
    for fund in ("IJR", "IJH"):
        weights = panel.weights(fund).to_numpy()
        np.testing.assert_allclose(np.nansum(weights, axis=1), 1.0)
        rebuilt = np.nansum(weights[:-1] * np.nan_to_num(panel.scenario["base"].to_numpy()[1:]), axis=1)
        fund_ret = world.etf[fund][1:] / world.etf[fund][:-1] - 1.0
        assert np.abs(rebuilt - fund_ret).max() < 0.004         # exits take class values, hence the small gap
        assert abs(12 * (rebuilt - fund_ret).mean()) < 0.0075


# ----------------------------------------------------------------------
# Fingerprint, saving, loading
# ----------------------------------------------------------------------

def test_the_fingerprint_changes_when_one_price_changes(bundle):
    base = ip.panel_fingerprint(bundle.holdings)
    assert base == bundle.fingerprint and len(base) == 16 and int(base, 16) >= 0 and base == base.lower()
    one_price = bundle.holdings.copy()
    one_price.loc[one_price.index[1234], "price"] += 0.01
    assert ip.panel_fingerprint(one_price) != base
    one_unit = bundle.holdings.copy()
    one_unit.loc[one_unit.index[77], "units"] += 1.0
    assert ip.panel_fingerprint(one_unit) != base
    fewer = bundle.holdings.drop(index=bundle.holdings.index[5])
    assert ip.panel_fingerprint(fewer) != base
    # row order and labels do not matter (old files carry later tickers, which change between downloads)
    shuffled = bundle.holdings.sample(frac=1.0, random_state=1)
    assert ip.panel_fingerprint(shuffled) == base
    relabelled = bundle.holdings.assign(ticker="X", name="Y", exchange="Z")
    assert ip.panel_fingerprint(relabelled) == base
    # holdout months are not part of it: appending them leaves the development fingerprint alone
    later = bundle.holdings.tail(50).assign(date=pd.Timestamp("2023-01-31"), month="2023-01")
    assert ip.panel_fingerprint(pd.concat([bundle.holdings, later], ignore_index=True)) == base


def test_a_saved_panel_is_reloaded_instead_of_downloaded(world, bundle, panel, tmp_path):
    odd = bundle.tiingo.iloc[:1].assign(ticker="NA")            # a ticker pandas would read as missing
    saved = ip.Bundle(bundle.holdings, bundle.log, bundle.yahoo, pd.concat([bundle.tiingo, odd], ignore_index=True),
                      dict(bundle.meta))
    meta = ip.save_bundle(saved, tmp_path / "panel")
    assert meta["fingerprint"] == bundle.fingerprint and meta["format"] == ip.PANEL_FORMAT
    assert sorted(p.name for p in (tmp_path / "panel").iterdir()) == [
        "fetch_log.csv.gz", "holdings.csv.gz", "meta.json", "tiingo.csv.gz", "yahoo.csv.gz"]
    assert ip.has_bundle(tmp_path / "panel") and not ip.has_bundle(tmp_path / "nothing")

    asked = len(world.requests)
    said = []
    loaded = world.collect(pc.HoldoutGuard(), WORLD_END, ETFS, in_dir=tmp_path / "panel", say=said.append)
    assert len(world.requests) == asked                          # nothing downloaded
    assert any("nothing downloaded" in text for text in said)
    assert loaded.fingerprint == bundle.fingerprint and "NA" in set(loaded.tiingo["ticker"])
    assert ip.aux_digest(loaded.yahoo, loaded.tiingo) == meta["aux_digest"]
    again = ip.assemble(loaded, ETFS)
    pd.testing.assert_frame_equal(again.ret, panel.ret)
    pd.testing.assert_frame_equal(again.exits, panel.exits)
    assert again.yahoo_stats == panel.yahoo_stats and again.stats == panel.stats
    assert ip.snapshot_coverage(loaded.log) == ip.snapshot_coverage(bundle.log)


def test_a_saved_panel_that_was_altered_is_refused(bundle, tmp_path):
    ip.save_bundle(bundle, tmp_path / "panel")
    path = tmp_path / "panel" / "holdings.csv.gz"
    text = gzip.decompress(path.read_bytes()).decode("utf-8").splitlines()
    cells = text[500].split(",")
    cells[-2] = str(float(cells[-2]) + 0.01)                     # one price
    text[500] = ",".join(cells)
    path.write_bytes(gzip.compress(("\n".join(text) + "\n").encode("utf-8")))
    with pytest.raises(SystemExit) as stop:
        ip.load_bundle(tmp_path / "panel", pc.HoldoutGuard())
    assert "altered" in str(stop.value) and "No verdict" in str(stop.value)
    (tmp_path / "panel" / "meta.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit) as stop:
        ip.load_bundle(tmp_path / "panel", pc.HoldoutGuard())
    assert "unusable" in str(stop.value)


@pytest.mark.parametrize("part, digest", [("yahoo", "aux_digest"), ("tiingo", "aux_digest"),
                                           ("fetch_log", "log_digest"), ("holdings", "label_digest")])
def test_a_saved_panel_whose_other_tables_were_altered_is_refused(bundle, tmp_path, part, digest):
    """The registered fingerprint covers prices and units; the Yahoo and
    Tiingo tables, the fetch log and the labels have digests of their own."""
    ip.save_bundle(bundle, tmp_path / "panel")
    path = tmp_path / "panel" / f"{part}.csv.gz"
    text = gzip.decompress(path.read_bytes()).decode("utf-8").splitlines()
    if part == "holdings":
        text[300] = text[300].replace(text[300].split(",")[8], "RENAMED CO", 1)      # a name, not a price
    elif part == "fetch_log":
        text[20] = text[20].replace(",ok,", ",failed,")
    else:
        text = text[:-3]                                           # rows lost
    path.write_bytes(gzip.compress(("\n".join(text) + "\n").encode("utf-8")))
    with pytest.raises(SystemExit) as stop:
        ip.load_bundle(tmp_path / "panel", pc.HoldoutGuard())
    assert digest in str(stop.value) and "No verdict" in str(stop.value)


def test_a_saved_panel_with_holdout_months_is_cut_while_the_guard_is_locked(bundle, tmp_path):
    later = bundle.holdings.tail(40).assign(date=pd.Timestamp("2023-01-31"), month="2023-01")
    bars = bundle.yahoo.tail(10).assign(date=pd.Timestamp("2023-01-31"))
    log = bundle.log.tail(3).assign(day=pd.Timestamp("2023-01-31"), asof=pd.Timestamp("2023-01-31"), month="2023-01")
    names = bundle.tiingo.tail(2).assign(start=pd.Timestamp("2023-02-01"))
    ends = bundle.tiingo.head(2).assign(end=pd.Timestamp("2024-05-01"))
    extended = ip.Bundle(pd.concat([bundle.holdings, later], ignore_index=True),
                         pd.concat([bundle.log, log], ignore_index=True),
                         pd.concat([bundle.yahoo, bars], ignore_index=True),
                         pd.concat([bundle.tiingo.iloc[2:-2], names, ends], ignore_index=True), {})
    ip.save_bundle(extended, tmp_path / "panel")
    loaded = ip.load_bundle(tmp_path / "panel", pc.HoldoutGuard())
    assert loaded.holdings["date"].max() <= pc.DEV_END and len(loaded.holdings) == len(bundle.holdings)
    assert loaded.yahoo["date"].max() <= pc.DEV_END and loaded.log["day"].max() <= pc.DEV_END
    assert len(loaded.tiingo) == len(bundle.tiingo) - 2          # tickers that start later are dropped
    assert loaded.tiingo["end"].dropna().max() <= pc.DEV_END     # later last days become unknown
    assert loaded.fingerprint == bundle.fingerprint


def twin_world():
    """The module's world, built again: same holdings, its own request log."""
    return ip.SyntheticWorld(seed=3, n_small=60, n_mid=40, n_large=25, end=WORLD_END, closed=("2009-10-30",),
                             swaps_from="2011-01-01")


def test_the_holdings_are_saved_before_yahoo_and_a_later_run_asks_only_yahoo(bundle, panel, tmp_path):
    first = twin_world()
    out = tmp_path / "out" / "panel"
    seen = []

    def throttled(tickers, start=None, end=None, **_ignored):
        # what is on disk when Yahoo is asked for the first time
        seen.append((ip.bundle_kind(out), (out / "yahoo.csv.gz").exists(), len(first.requests)))
        return pd.DataFrame()

    first.download = throttled
    said = []
    with pytest.raises(SystemExit) as halt:
        first.collect(pc.HoldoutGuard(), WORLD_END, ETFS, say=said.append, out_dir=out)
    assert "no bar for any" in str(halt.value) and "No verdict" in str(halt.value)
    assert "the holdings are saved under" in str(halt.value) and "panel_run" in str(halt.value)
    assert seen[0] == ("partial", False, len(first.requests))     # written before the first Yahoo request
    assert any("saved under" in line and "before any Yahoo request" in line for line in said)
    # a partial panel is never taken for a complete one
    assert ip.has_partial(out) and not ip.has_bundle(out)
    assert sorted(f.name for f in out.iterdir()) == ["fetch_log.csv.gz", "holdings.csv.gz", "meta.json",
                                                      "tiingo.csv.gz"]
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["partial"] is True and "aux_digest" not in meta and meta["fingerprint"] == bundle.fingerprint
    with pytest.raises(SystemExit) as stop:
        ip.load_bundle(out, pc.HoldoutGuard())
    assert "holds the holdings only" in str(stop.value) and "No verdict" in str(stop.value)

    # the next run (the artifact under research/in) asks neither the holdings endpoint nor Tiingo
    second = twin_world()
    again = tmp_path / "again" / "panel"
    said = []
    done = second.collect(pc.HoldoutGuard(), WORLD_END, ETFS, in_dir=out, say=said.append, out_dir=again)
    assert second.requests == [] and len(second.yahoo_calls) > 0
    assert any("only Yahoo is asked" in line for line in said)
    assert done.meta["source"].startswith("saved holdings of run") and done.fingerprint == bundle.fingerprint
    assert ip.aux_digest(done.yahoo, done.tiingo) == ip.aux_digest(bundle.yahoo, bundle.tiingo)
    whole = ip.assemble(done, ETFS)
    pd.testing.assert_frame_equal(whole.ret, panel.ret)
    pd.testing.assert_frame_equal(whole.exits, panel.exits)
    assert whole.yahoo_stats == panel.yahoo_stats
    assert ip.snapshot_coverage(done.log) == ip.snapshot_coverage(bundle.log)
    # it saved the holdings again before Yahoo, and the complete panel then replaces them
    assert ip.has_partial(again)
    meta = ip.save_bundle(done, again)
    assert meta["partial"] is False and ip.has_bundle(again) and not ip.has_partial(again)
    loaded = ip.load_bundle(again, pc.HoldoutGuard())
    assert loaded.fingerprint == bundle.fingerprint and len(loaded.yahoo) == len(bundle.yahoo)


def test_a_failure_to_save_the_holdings_does_not_stop_the_run(bundle, tmp_path, monkeypatch):
    def broken(*_args, **_kwargs):
        raise ValueError("a bug in the partial save")

    monkeypatch.setattr(ip, "save_partial", broken)
    world = twin_world()
    said = []
    done = world.collect(pc.HoldoutGuard(), WORLD_END, ETFS, say=said.append, out_dir=tmp_path / "panel")
    assert any("could not be saved" in line and "a bug in the partial save" in line for line in said)
    assert done.fingerprint == bundle.fingerprint and len(world.yahoo_calls) > 0
    assert ip.aux_digest(done.yahoo, done.tiingo) == ip.aux_digest(bundle.yahoo, bundle.tiingo)


@pytest.mark.parametrize("part, digest", [("holdings-price", "fingerprint"), ("holdings-name", "label_digest"),
                                           ("fetch_log", "log_digest"), ("tiingo", "tiingo_digest"),
                                           ("meta", "not marked partial")])
def test_a_tampered_partial_panel_is_refused(bundle, tmp_path, part, digest):
    folder = tmp_path / "panel"
    ip.save_partial(bundle.holdings, bundle.log, bundle.tiingo, folder)
    assert ip.load_partial(folder, pc.HoldoutGuard()).fingerprint == bundle.fingerprint
    if part == "meta":
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        meta["partial"] = False
        (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    else:
        path = folder / f"{part.split('-')[0]}.csv.gz"
        text = gzip.decompress(path.read_bytes()).decode("utf-8").splitlines()
        if part == "holdings-price":
            cells = text[500].split(",")
            cells[-2] = str(float(cells[-2]) + 0.01)
            text[500] = ",".join(cells)
        elif part == "holdings-name":
            text[300] = text[300].replace(text[300].split(",")[8], "RENAMED CO", 1)
        elif part == "fetch_log":
            text[20] = text[20].replace(",ok,", ",failed,")
        else:
            text = text[:-3]
        path.write_bytes(gzip.compress(("\n".join(text) + "\n").encode("utf-8")))
    with pytest.raises(SystemExit) as stop:
        ip.load_partial(folder, pc.HoldoutGuard())
    assert digest in str(stop.value) and "No verdict" in str(stop.value)
    # a run that finds it stops before any request
    world = twin_world()
    with pytest.raises(SystemExit):
        world.collect(pc.HoldoutGuard(), WORLD_END, ETFS, in_dir=folder)
    assert world.requests == [] and world.yahoo_calls == []


def test_no_local_path_or_other_header_in_the_module():
    source = open(ip.__file__, encoding="utf-8").read()
    assert source.count('headers={"User-Agent": USER_AGENT}') == 1 and "Cookie" not in source
    assert "/Users/" not in source and "/home/" not in source
