"""research/smallcap_mom_study.py: study 2 of the 2026-12-08 pre-registration.

Offline.  Every panel is a ``SyntheticWorld`` (made-up funds served in the
layout of the real holdings JSON) or a hand-built array; nothing is
downloaded and none of the numbers is a result.
"""
import io
import re
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from research import ishares_panel as ip
from research import prereg_common as pc
from research import smallcap_mom_study as sm

REPO = Path(__file__).resolve().parents[1]
SETTINGS = sm.Settings(n_top=40, n_exit=80, n_top_600=25, n_exit_600=50, n_placebo=60, n_boot=200)
SIZES = {"n_small": 150, "n_mid": 100, "n_large": 30}
SMALL = {"n_small": 60, "n_mid": 40, "n_large": 25}
PREMIUM = 0.012                 # planted: next month's return rises with the rank of the 12-1 return
DEV_WORDS = (sm.PASS, sm.FAIL, sm.FAIL_FAST, sm.INVALID)


def _never(*args, **kwargs):
    raise AssertionError("this stage must not compute a signal or a return sorted by one")


def census_of(world, root):
    """The census of ``world`` with every signal function booby-trapped."""
    state = sm.write_state(root / "state.json")
    stream = io.StringIO()
    out = pc.Output(stream=stream)
    with pytest.MonkeyPatch.context() as patch:
        for name in ("signal", "select", "build_cell", "run_book", "rank_ic", "placebo", "analyse", "decide"):
            patch.setattr(sm, name, _never)
        word, note = sm.census(out, source=world, in_dir=None, out_dir=root / "panel", state_path=state,
                               detail_dir=root / "detail")
    found = re.search(r"PANEL FINGERPRINT: ([0-9a-f]{16})", stream.getvalue())
    return SimpleNamespace(word=word, note=note, text=stream.getvalue(), used=out.used, root=root, state=state,
                           world=world, fingerprint=found.group(1) if found else "")


def dev_of(census, settings=SETTINGS, panel_dir=None):
    """The development run on the census's saved panel, its fingerprint recorded."""
    sm.write_state(census.state, fingerprint=census.fingerprint)
    guard = pc.HoldoutGuard()
    stream = io.StringIO()
    out = pc.Output(stream=stream)
    pc.protocol_header(out, sm.TITLE, "dev", sm.RULES, sm.CONSTANTS, guard, study=sm.STUDY,
                       state=pc.load_state(census.state))
    outcome = sm.develop(guard, out, settings, source=census.world, in_dir=panel_dir or census.root / "panel",
                         out_dir=None, state_path=census.state, detail_dir=census.root / "detail")
    return SimpleNamespace(outcome=outcome, res=outcome.payload.get("res"), text=stream.getvalue(), used=out.used,
                           guard=guard)


def body(text):
    """What a run prints after the protocol header."""
    return text[text.index("== Panel"):]


def verdicts(text):
    return [line for line in text.splitlines() if line.startswith(pc.VERDICT_PREFIX)]


@pytest.fixture(scope="module")
def planted_census(tmp_path_factory):
    return census_of(ip.SyntheticWorld(seed=5, premium=PREMIUM, **SIZES), tmp_path_factory.mktemp("planted"))


@pytest.fixture(scope="module")
def planted(planted_census):
    return dev_of(planted_census)


@pytest.fixture(scope="module")
def null(tmp_path_factory):
    census = census_of(ip.SyntheticWorld(seed=6, premium=0.0, **SIZES), tmp_path_factory.mktemp("null"))
    return dev_of(census)


@pytest.fixture(scope="module")
def planted_panel(planted_census):
    bundle = ip.load_bundle(planted_census.root / "panel", pc.HoldoutGuard())
    panel = ip.assemble(bundle, sm.DEV_ETFS)
    return SimpleNamespace(bundle=bundle, panel=panel, data=sm.study_data(panel))


def tiny(adj, raw=None, in_ijr=None, in_ijh=None, w_ijr=None, rets=None, dy=None, on_yahoo=None, dates=None):
    """A hand-built StudyData: month-ends x securities."""
    adj = np.asarray(adj, dtype=float)
    T, N = adj.shape
    if dates is None:
        dates = ip.month_end_days("2011-01-01", "2016-12-31")[:T]
    dates = pd.DatetimeIndex(dates)
    ret = np.full((T, N), np.nan)
    ret[1:] = adj[1:] / adj[:-1] - 1.0
    in_ijr = np.ones((T, N), dtype=bool) if in_ijr is None else np.asarray(in_ijr, dtype=bool)
    in_ijh = np.zeros((T, N), dtype=bool) if in_ijh is None else np.asarray(in_ijh, dtype=bool)
    return sm.StudyData(
        dates=dates, sids=np.arange(N), raw=adj.copy() if raw is None else np.asarray(raw, dtype=float), adj=adj,
        in_ijr=in_ijr, in_ijh=in_ijh, w_ijr=np.ones((T, N)) if w_ijr is None else np.asarray(w_ijr, dtype=float),
        w_ijh=np.ones((T, N)), rets=rets or {name: ret for name in ip.SCENARIOS},
        dy=np.full((T, N), np.nan) if dy is None else np.asarray(dy, dtype=float),
        on_yahoo=np.ones(N, dtype=bool) if on_yahoo is None else np.asarray(on_yahoo, dtype=bool),
        etf_close=pd.DataFrame(index=dates), etf_adj=pd.DataFrame(index=dates))


# ----------------------------------------------------------------------
# Census
# ----------------------------------------------------------------------

def test_census_prints_the_fingerprint_and_no_return_sorted_by_signal(planted_census):
    census = planted_census                      # ran with signal, select, run_book, ... replaced by a trap
    assert census.word == sm.CENSUS_PASS and census.fingerprint in census.note
    lines = census.text.strip().splitlines()
    assert lines[0].startswith("== Pre-registered protocol") and lines[0].endswith("stage census")
    assert "computes no signal and prints no return sorted by one" in census.text
    meta = (census.root / "panel" / "meta.json").read_text(encoding="utf-8")
    assert f'"fingerprint": "{census.fingerprint}"' in meta
    printed = body(census.text)
    for word in ("excess", "gross", "net of", "rank IC", "placebo", "book", "top 40", "t-stat", "decile", "quintile"):
        assert word not in printed, word
    for gate in ("snapshots", "linkage", "replication", "yahoo", "unknown exits"):
        assert f"  [ok] {gate}: " in printed
    assert "== By year" in printed and "== Exits" in printed
    assert census.used < pc.BODY_LIMIT and "output budget reached" not in census.text
    assert sorted(p.name for p in (census.root / "detail").iterdir()) == [
        "smallcap_census_exits.csv", "smallcap_census_links.csv", "smallcap_census_splits.csv"]


def test_each_census_gate_can_fail(planted_panel):
    panel, data, log = planted_panel.panel, planted_panel.data, planted_panel.bundle.log
    names = ["snapshots", "linkage", "replication", "yahoo", "unknown exits"]

    def failed(panel=panel, data=data, log=log):
        gates = sm.census_gates(panel, data, log)
        assert [g["name"] for g in gates] == names
        return [g["name"] for g in gates if not g["ok"]]

    assert failed() == []
    lost = log.copy()
    lost.loc[lost.index[:11], "status"] = "failed"                 # 577/588 = 98.1%
    assert failed(log=lost) == []
    lost.loc[lost.index[:13], "status"] = "failed"                 # 575/588 = 97.8%
    assert failed(log=lost) == ["snapshots"]

    rng = np.random.default_rng(0)
    holes = data.raw.copy()
    holes[rng.random(holes.shape) < 0.05] = np.nan                 # one price in twenty missing
    assert "linkage" in failed(data=replace(data, raw=holes))

    drift = data.etf_close.copy()
    drift["IJR"] = drift["IJR"] * np.exp(0.001 * np.arange(len(drift)))        # 1.2 points a year
    assert failed(data=replace(data, etf_close=drift)) == ["replication"]
    with pytest.raises(SystemExit) as stop:
        failed(data=replace(data, etf_close=data.etf_close.drop(columns="IJH")))
    assert "No verdict" in str(stop.value)

    stats = dict(panel.yahoo_stats, months_within=int(0.96 * panel.yahoo_stats["months_compared"]))
    assert failed(panel=replace(panel, yahoo_stats=stats)) == ["yahoo"]
    assert failed(panel=replace(panel, yahoo_stats=dict(stats, months_compared=0, months_within=0))) == ["yahoo"]

    exits = panel.exits.copy()
    exits.loc[exits["cls"] == "merger", "cls"] = "unknown"
    assert failed(panel=replace(panel, exits=exits)) == ["unknown exits"]


def test_a_failed_gate_is_untestable_in_the_census_and_in_the_development_run(tmp_path, monkeypatch):
    world = ip.SyntheticWorld(seed=8, premium=PREMIUM, exit_odds=(0.15, 0.05, 0.10, 0.70), **SMALL)
    census = census_of(world, tmp_path)
    assert census.word == sm.UNTESTABLE and census.note == "failed: unknown exits"
    assert "  [FAILED] unknown exits: " in census.text and census.fingerprint
    # the same panel in a development run: no signal, no return, UNTESTABLE
    for name in ("analyse", "build_cell", "signal", "decide"):
        monkeypatch.setattr(sm, name, _never)
    dev = dev_of(census)
    assert dev.outcome.verdict == sm.UNTESTABLE and dev.res is None
    assert "Main cell" not in dev.text and "no return is computed" in dev.text


def keep_rows(data, rows):
    """StudyData with only the month-ends ``rows`` (a hole or a later start)."""
    rows = np.asarray(rows)
    return replace(data, dates=data.dates[rows], raw=data.raw[rows], adj=data.adj[rows], in_ijr=data.in_ijr[rows],
                   in_ijh=data.in_ijh[rows], w_ijr=data.w_ijr[rows], w_ijh=data.w_ijh[rows],
                   rets={k: v[rows] for k, v in data.rets.items()}, dy=data.dy[rows],
                   etf_close=data.etf_close.iloc[rows], etf_adj=data.etf_adj.iloc[rows])


def test_a_month_missing_from_the_panel_ends_the_census_without_a_verdict(tmp_path):
    """IJR gives no table for one month-end: the month drops out of the panel
    and every lagged price after it would be off by a month."""
    world = ip.SyntheticWorld(seed=9, premium=PREMIUM, **SMALL)
    served = world.document
    world.document = lambda fund, day: served(fund, "1999-01-29" if fund == "IJR" and pd.Timestamp(day).strftime(
        "%Y-%m") == "2014-06" else day)
    with pytest.raises(SystemExit) as stop:
        census_of(world, tmp_path)
    assert "lacks the month-ends of 2014-06" in str(stop.value) and "No verdict" in str(stop.value)


def test_a_hole_in_the_rows_ends_the_development_computation(planted_panel):
    data = planted_panel.data
    hole = int(np.nonzero(data.dates == pd.Timestamp("2014-06-30"))[0][0])
    gappy = keep_rows(data, [k for k in range(len(data.dates)) if k != hole])
    with pytest.raises(SystemExit) as stop:
        sm.analyse(gappy, SETTINGS, full=False)
    assert "lacks the month-ends of 2014-06" in str(stop.value)
    # a hole at the very end of the window is caught as well (the window is counted in calendar months)
    with pytest.raises(SystemExit) as stop:
        sm.analyse(keep_rows(data, range(len(data.dates) - 1)), SETTINGS, full=False)
    assert "2022-12" in str(stop.value)


def test_a_panel_that_starts_later_moves_the_development_start():
    """The pre-registration: if IJH's files began later, the start moves to
    the month after the 13th common month-end, sub-periods still thirds."""
    full = pd.DatetimeIndex(ip.month_end_days(ip.PANEL_START, pc.DEV_END))
    assert sm.dev_start(full) == sm.DEV_START and int(sm.dev_window(full).sum()) == 183
    late = full[full >= pd.Timestamp("2007-12-01")]
    assert sm.dev_start(late) == pd.Timestamp("2009-01-01") and int(sm.dev_window(late).sum()) == 168
    assert sm.require_calendar(late, sm.dev_start(late), pc.DEV_END) == 168


def test_the_development_window_follows_a_later_panel_start(planted_panel):
    data = planted_panel.data
    late = keep_rows(data, np.nonzero(data.dates >= pd.Timestamp("2007-12-01"))[0])
    res = sm.analyse(late, SETTINGS, full=False)
    inside = late.dates[res["window"]]
    assert res["months"] == 168 and inside[0] == pd.Timestamp("2009-01-30") and inside[-1] == pd.Timestamp("2022-12-30")
    assert res["rows"]["paper"]["gross"]["n"] == 168


# ----------------------------------------------------------------------
# The rule, piece by piece
# ----------------------------------------------------------------------

def test_signals_use_prices_up_to_t_minus_1_and_the_lag_moves_them_one_month():
    rng = np.random.default_rng(0)
    adj = 20.0 * np.exp(np.cumsum(rng.normal(0.0, 0.05, (20, 4)), axis=0))
    data = tiny(adj)
    main = sm.signal(data)
    assert np.isnan(main[:12]).all() and np.isfinite(main[12:]).all()
    for t in (12, 15, 19):
        np.testing.assert_allclose(main[t], adj[t - 1] / adj[t - 12] - 1.0)
        np.testing.assert_allclose(sm.signal(data, "6-1")[t], adj[t - 1] / adj[t - 6] - 1.0)
        np.testing.assert_allclose(sm.signal(data, "12-7")[t], adj[t - 7] / adj[t - 12] - 1.0)
    assert np.isnan(sm.signal(data, "6-1")[:6]).all() and np.isfinite(sm.signal(data, "6-1")[6:]).all()
    # one more month of lag: P[t-2] / P[t-13] - 1, which is last month's signal
    lagged = sm.signal(data, lag=1)
    np.testing.assert_allclose(lagged[19], adj[17] / adj[6] - 1.0)
    np.testing.assert_array_equal(lagged[1:], main[:-1])
    assert np.isnan(lagged[:13]).all()
    # the price of the trade date and everything after it is not in the signal
    later = adj.copy()
    later[15:] *= rng.uniform(0.5, 2.0, (5, 4))
    np.testing.assert_array_equal(sm.signal(tiny(later))[:16], main[:16])
    assert not np.allclose(sm.signal(tiny(later))[16:], main[16:])
    assert sm.LAGGED.lag == 1 and sm.LAGGED.kind == "12-1" and sm.CELLS[0].lag == 0


def test_eligibility_needs_membership_thirteen_prices_and_five_dollars_a_month_ago():
    T, N = 15, 6
    adj = np.full((T, N), 20.0)
    raw = adj.copy()
    adj[2, 1] = raw[2, 1] = np.nan          # a hole in the history
    raw[12, 2] = 4.99                       # below 5 dollars at t-1 for t = 13 (the split-free price is not)
    raw[14, 5] = 3.0                        # below 5 dollars on the trade date itself: not the rule
    in_ijr = np.ones((T, N), dtype=bool)
    in_ijh = np.zeros((T, N), dtype=bool)
    in_ijr[13, 3] = False                   # in neither pool fund at t = 13 (say, promoted to the S&P 500)
    in_ijr[:, 4], in_ijh[:, 4] = False, True
    data = tiny(adj, raw=raw, in_ijr=in_ijr, in_ijh=in_ijh, on_yahoo=[False, True, True, True, True, True])
    eligible = sm.eligibility(data)
    assert not eligible[:12].any()                                   # t-12 .. t needs thirteen month-ends
    assert eligible[12].tolist() == [True, False, True, True, True, True]
    assert eligible[13].tolist() == [True, False, False, False, True, True]
    assert eligible[14].tolist() == [True, False, True, True, True, True]
    assert sm.eligibility(data, pool="ijr")[14].tolist() == [True, False, True, True, False, True]
    assert sm.eligibility(data, yahoo_only=True)[14].tolist() == [False, False, True, True, True, True]
    assert sm.HISTORY == 13 and sm.MIN_PRICE == 5.0


def test_a_held_name_is_sold_only_beyond_the_exit_rank():
    eligible = np.ones((3, 6), dtype=bool)
    sig = np.array([[6.0, 5.0, 4.0, 3.0, 2.0, 1.0],
                    [3.0, 6.0, 5.0, 4.0, 2.0, 1.0],      # name 0 falls to rank 4 of 6: kept (exit rank 4)
                    [1.0, 6.0, 5.0, 4.0, 3.0, 2.0]])     # name 0 falls to rank 6: sold, the best not held enters
    held = sm.select(sig, eligible, n_top=2, n_exit=4)
    assert [np.nonzero(row)[0].tolist() for row in held] == [[0, 1], [0, 1], [1, 2]]
    # without the buffer name 0 would have gone a month earlier
    assert np.nonzero(sm.select(sig, eligible, n_top=2, n_exit=2)[1])[0].tolist() == [1, 2]
    # a held name that is no longer eligible is sold whatever its rank
    gone = eligible.copy()
    gone[2, 1] = False
    assert np.nonzero(sm.select(sig, gone, n_top=2, n_exit=4)[2])[0].tolist() == [2, 3]
    # from the bottom, missing signals, fewer names than slots
    assert np.nonzero(sm.select(sig, eligible, 2, 4, ascending=True)[0])[0].tolist() == [4, 5]
    holes = sig.copy()
    holes[0, 0] = np.nan
    assert np.nonzero(sm.select(holes, eligible, 2, 4)[0])[0].tolist() == [1, 2]
    few = np.zeros((3, 6), dtype=bool)
    few[:, 3] = True
    assert sm.select(sig, few, 2, 4).sum(axis=1).tolist() == [1, 1, 1]
    assert (sm.N_TOP, sm.N_EXIT, sm.N_TOP_600, sm.N_EXIT_600) == (100, 200, 60, 120)


def test_cost_rates_by_fund_half_and_era():
    dates = [pd.Timestamp("2009-11-30"), pd.Timestamp("2009-12-31"), pd.Timestamp("2010-01-29")]
    in_ijr = np.array([[1, 1, 1, 1, 0]] * 3, dtype=bool)
    in_ijr[2, 3] = False                                  # name 3 leaves the pool funds in 2010
    in_ijh = np.array([[0, 0, 0, 0, 1]] * 3, dtype=bool)
    in_ijh[1, 2] = True                                   # name 2 is in both funds in December
    weights = np.array([[4.0, 3.0, 2.0, 1.0, np.nan]] * 3)
    data = tiny(np.full((3, 5), 20.0), in_ijr=in_ijr, in_ijh=in_ijh, w_ijr=weights, dates=dates)
    rates = sm.cost_rates(data) * 1e4
    np.testing.assert_allclose(rates[0], [40.0, 40.0, 70.0, 70.0, 20.0])       # before 2010: doubled
    np.testing.assert_allclose(rates[1], [40.0, 40.0, 70.0, 70.0, 20.0])       # in both funds: the IJR rate
    np.testing.assert_allclose(rates[2], [20.0, 20.0, 35.0, 35.0, 10.0])       # name 3 keeps its last bucket
    assert (sm.COST_IJH, sm.COST_IJR_UPPER, sm.COST_IJR_LOWER, sm.STRESS_MULT) == (0.0010, 0.0020, 0.0035, 2.0)


def test_book_arithmetic_costs_and_the_adverse_scenario():
    base = np.array([[np.nan] * 4, [0.10, -0.10, 0.02, 0.04], [0.00, 0.50, 0.20, -0.20]])
    adverse_held, adverse_bench = base.copy(), base.copy()
    adverse_held[1, [1, 3]] = -1.00                       # names 1 and 3 leave in month 1 with no price
    adverse_bench[1, [1, 3]] = 0.05
    rets = {"base": base, "optimistic": base, "adverse_held": adverse_held, "adverse_bench": adverse_bench}
    dy = np.array([[np.nan] * 4, [0.01, np.nan, 0.00, 0.03], [0.0] * 4])
    data = tiny(np.full((3, 4), 20.0), rets=rets, dy=dy)
    eligible = np.ones((3, 4), dtype=bool)
    held = np.array([[1, 1, 0, 0], [1, 0, 1, 0], [0, 0, 0, 0]], dtype=bool)
    rates = np.full((3, 4), 0.001)
    book = sm.run_book(data, held, eligible, 0.5, "base", rates)
    assert np.isnan(book.gross[0]) and book.missing == 0
    assert book.gross[1] == pytest.approx(0.0) and book.pool[1] == pytest.approx(0.015)
    assert book.cost[1] == pytest.approx(0.001) and book.turnover[1] == pytest.approx(0.5)     # building the book
    # month 1 left the weights at 0.55 / 0.45; back to 0.5 / 0 / 0.5 trades 0.05 + 0.45 + 0.5
    assert book.cost[2] == pytest.approx(0.001) and book.turnover[2] == pytest.approx(0.5)
    assert book.gross[2] == pytest.approx(0.10) and book.pool[2] == pytest.approx(0.125)
    assert book.n_held.tolist() == [0, 2, 2]
    # dividends: the unknown one takes the mean of the known ones of the pool
    mean = (0.01 + 0.00 + 0.03) / 3
    assert book.dy_pool[1] == pytest.approx(mean) and book.dy_book[1] == pytest.approx(0.5 * (0.01 + mean))
    assert book.dy_known[1] == pytest.approx(0.75)
    # adverse: a held name that vanished loses everything, one only in the benchmark gains 5%
    adverse = sm.run_book(data, held, eligible, 0.5, "adverse", rates)
    assert adverse.gross[1] == pytest.approx(0.5 * (0.10 - 1.00))
    assert adverse.pool[1] == pytest.approx((0.10 - 1.00 + 0.02 + 0.05) / 4)
    assert adverse.gross[1] - adverse.pool[1] < book.gross[1] - book.pool[1]
    # the two bases and the cost levels of a cell
    cell = sm.Cell(sm.CELLS[0], base, eligible, held, {"base": book, "optimistic": book, "adverse": adverse})
    paper = book.gross - book.pool
    np.testing.assert_allclose(cell.excess("paper", gross=True)[1:], paper[1:])
    np.testing.assert_allclose(cell.excess("paper")[1:], paper[1:] - 0.001)
    np.testing.assert_allclose(cell.excess("paper", mult=sm.STRESS_MULT)[1:], paper[1:] - 0.002)
    np.testing.assert_allclose(cell.excess("econ")[1:], (paper + book.dy_book - book.dy_pool)[1:] - 0.001)
    short = sm.Cell(sm.CELLS[3], base, eligible, held, cell.books)
    np.testing.assert_allclose(short.excess("paper")[1:], -paper[1:] - 0.001)       # pool minus book, less its cost
    # a held name without a return is counted, never silently dropped
    broken = base.copy()
    broken[2, 2] = np.nan
    assert sm.run_book(tiny(np.full((3, 4), 20.0), rets={k: broken for k in rets}), held, eligible, 0.5, "base",
                       rates).missing == 1


def test_statistics_helpers():
    x = np.r_[np.full(30, 0.01), np.full(30, 0.02), np.full(30, 0.03)] + np.tile([0.001, -0.001], 45)
    window = np.ones(90, dtype=bool)
    s = sm.summary(x, window, n_boot=200)
    assert s["n"] == 90 and s["ann"] == pytest.approx(0.24) and s["lo"] < s["ann"] < s["hi"]
    assert s["subs"] == pytest.approx((0.12, 0.24, 0.36))
    assert s["t"] == pytest.approx(pc.nw_t(x, lags=sm.NW_LAGS))
    assert np.isnan(sm.summary(x, np.arange(90) < 5)["ann"])                 # fewer than 12 months: no number
    assert sm.annual([0.01, np.nan, 0.03]) == pytest.approx(0.24)
    assert sm.p_value(1.96) == pytest.approx(0.05, abs=1e-3) and sm.p_value(1.96, 5) == pytest.approx(0.25, abs=5e-3)
    assert sm.p_value(0.1, 5) == 1.0 and np.isnan(sm.p_value(float("nan")))
    assert sm.dev_window(pd.DatetimeIndex(ip.month_end_days(ip.PANEL_START, pc.DEV_END))).sum() == 183


# ----------------------------------------------------------------------
# Development run
# ----------------------------------------------------------------------

def test_a_planted_momentum_effect_is_recovered(planted, planted_census):
    res = planted.res
    assert planted.outcome.verdict == sm.PASS and planted.outcome.fingerprint == planted_census.fingerprint
    assert res["months"] == 183
    for basis in sm.BASES:
        rows = res["rows"][basis]
        assert 0.06 < rows["gross"]["ann"] < 0.18            # planted: about 11 points a year for this book
        assert rows["net"]["ann"] < rows["gross"]["ann"] and rows["net_2x"]["ann"] < rows["net"]["ann"]
        assert rows["net"]["t"] > pc.T_MIN and all(s > 0 for s in rows["net"]["subs"])
        assert rows["adverse"]["ann"] <= rows["net"]["ann"] <= rows["gross"]["ann"]
        assert rows["net"]["lo"] < rows["net"]["ann"] < rows["net"]["hi"]
    assert res["ic"]["t"] > sm.PASS_IC_T and res["ic"]["mean"] > 0.03 and res["ic"]["months"] == 183
    table = {(row["cell"], row["basis"]): row for row in res["table"]}
    assert set(table) == {(spec.name, basis) for spec in sm.CELLS for basis in sm.BASES} and len(sm.CELLS) == 5
    assert table[("bottom", "paper")]["gross"] > 0.05        # the losers lose: pool minus them is positive
    assert table[("sp600", "paper")]["gross"] > 0.05 and table[("mom_6_1", "paper")]["gross"] > 0.03
    assert 0.02 < table[("main", "paper")]["turnover"] < 0.6 and 0.9 < table[("main", "paper")]["beta"] < 1.1
    buckets = res["buckets"]
    assert list(buckets) == ["IJH", "IJR upper half", "IJR lower half"] and sum(buckets.values()) == pytest.approx(1.0)
    assert all(0.1 < share < 0.6 for share in buckets.values())
    text = body(planted.text)
    assert "(matches the census record)" in text and "== Main cell against B1, 183 months 2007-10 .. 2022-12" in text
    assert all(f"  [x] {label}" in text for label in ("net excess over B1", "monthly rank IC", "lagged signal keeps"))
    assert "Yahoo-only view" in text and "placebo, 60 shuffles" in text and "SPMO x1.3" in text
    assert "B3" not in text and "XSMO" not in text           # B3 only after a holdout confirmation
    assert planted.used < pc.BODY_LIMIT and "output budget reached" not in planted.text
    assert planted.guard.locked
    assert "as dev_pass_run in research/prereg_1208_state.json" in planted.outcome.payload["note"]
    assert "development window 2007-10 .. 2022-12: 183 months" in text
    monthly = pd.read_csv(planted_census.root / "detail" / "smallcap_dev_monthly.csv")
    assert len(monthly) == 183 and monthly["date"].max() <= "2022-12-31"


def test_a_panel_without_the_effect_does_not_pass(null):
    res = null.res
    assert null.outcome.verdict in (sm.FAIL, sm.FAIL_FAST)
    assert abs(res["rows"]["paper"]["gross"]["ann"]) < 0.03 and res["rows"]["paper"]["net"]["t"] < pc.T_MIN
    assert abs(res["placebo"]["mean"]) <= sm.PLACEBO_BIAS
    assert "  [ ] net excess over B1" in null.text


def test_lagging_the_signal_keeps_most_of_a_persistent_effect(planted, null, planted_panel):
    for basis in sm.BASES:
        lag = planted.res["lag"][basis]
        assert lag["months"] == 182                          # the lagged book starts one month later
        assert 0.5 < lag["kept"] < 1.1 and lag["lagged"] == pytest.approx(lag["kept"] * lag["main"])
    assert "signal lagged one more month" in planted.text
    # the lagged cell holds what last month's signal ranks
    data = planted_panel.data
    lagged = sm.build_cell(data, sm.LAGGED, SETTINGS, sm.cost_rates(data))
    main = planted.res["main"]
    np.testing.assert_array_equal(lagged.sig[1:], main.sig[:-1])
    assert not np.array_equal(lagged.held, main.held)
    # with no effect there is nothing to keep, and a non-positive main excess never counts as kept
    kept = null.res["lag"]["paper"]
    assert kept["main"] > 0 or np.isnan(kept["kept"])


def test_holdings_at_t_do_not_depend_on_anything_after_t(planted, planted_panel, monkeypatch):
    data, main = planted_panel.data, planted.res["main"]
    assert sm.lookahead_check(data, sm.CELLS[0], SETTINGS, main.held) == []
    row = 120
    cut = data.truncated(row)
    assert len(cut.dates) == row + 1 and cut.adj.shape[0] == row + 1
    again = sm.select(sm.signal(cut), sm.eligibility(cut), SETTINGS.n_top, SETTINGS.n_exit)
    np.testing.assert_array_equal(again, main.held[:row + 1])
    # scramble everything after t, and the price of t itself
    rng = np.random.default_rng(1)
    adj, raw, in_ijr = data.adj.copy(), data.raw.copy(), data.in_ijr.copy()
    adj[row:] *= rng.uniform(0.5, 2.0, adj[row:].shape)
    raw[row + 1:] *= rng.uniform(0.5, 2.0, raw[row + 1:].shape)
    in_ijr[row + 1:] = rng.random(in_ijr[row + 1:].shape) < 0.5
    other = replace(data, adj=adj, raw=raw, in_ijr=in_ijr)
    changed = sm.select(sm.signal(other), sm.eligibility(other), SETTINGS.n_top, SETTINGS.n_exit)
    np.testing.assert_array_equal(changed[:row + 1], main.held[:row + 1])
    assert not np.array_equal(changed[row + 2], main.held[row + 2])
    # a signal that looks one month ahead is caught before any number is printed

    def leaking(data, kind="12-1", lag=0):
        out = np.full(data.adj.shape, np.nan)
        out[12:-1] = data.adj[13:] / data.adj[:-13] - 1.0
        return out

    monkeypatch.setattr(sm, "signal", leaking)
    with pytest.raises(SystemExit) as stop:
        sm.analyse(data, SETTINGS)
    assert "Look-ahead self-check failed" in str(stop.value) and "No verdict" in str(stop.value)


def test_the_placebo_is_centred_and_the_planted_cell_stands_above_it(planted, planted_panel):
    shuffled = planted.res["placebo"]
    assert shuffled["n"] == 60 and abs(shuffled["mean"]) <= sm.PLACEBO_BIAS
    assert shuffled["actual"] > shuffled["max"] >= shuffled["pct"] and shuffled["above"] == 1.0
    assert shuffled["actual"] == pytest.approx(planted.res["rows"]["paper"]["gross"]["ann"])
    # seeded, and each shuffle keeps the month's values among the month's eligible names
    data, main = planted_panel.data, planted.res["main"]
    window = sm.dev_window(data.dates)
    a = sm.placebo(data, main, SETTINGS, window, 3)
    np.testing.assert_array_equal(a, sm.placebo(data, main, SETTINGS, window, 3))
    assert not np.array_equal(a, sm.placebo(data, main, SETTINGS, window, 3, seed=1))
    assert (sm.N_PLACEBO, sm.PLACEBO_PCT, sm.PLACEBO_BIAS) == (500, 99.0, 0.005)
    # every shuffle hands the month's own values to the month's own eligible names, and moves them
    seen = []
    real_select = sm.select

    def watch(sig, eligible, *args, **kwargs):
        seen.append(sig.copy())
        return real_select(sig, eligible, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sm, "select", watch)
        sm.placebo(data, main, SETTINGS, window, 2)
    assert len(seen) == 2
    moved = 0
    for shuffled in seen:
        for t in range(len(data.dates)):
            idx = np.nonzero(main.eligible[t] & np.isfinite(main.sig[t]))[0]
            assert np.isnan(np.delete(shuffled[t], idx)).all()
            np.testing.assert_array_equal(np.sort(shuffled[t, idx]), np.sort(main.sig[t, idx]))
            moved += int(len(idx) > 1 and not np.array_equal(shuffled[t, idx], main.sig[t, idx]))
    assert moved > 300


def test_the_economic_basis_adds_the_dividend_yield_difference(planted):
    main, bottom = planted.res["main"], planted.res["cells"]["bottom"]
    book = main.books["base"]
    gap = book.dy_book - book.dy_pool
    ok = np.isfinite(gap)
    np.testing.assert_allclose((main.excess("econ") - main.excess("paper"))[ok], gap[ok])
    np.testing.assert_allclose((main.net_return("econ") - main.net_return("paper"))[ok], book.dy_book[ok])
    short = bottom.books["base"]
    np.testing.assert_allclose((bottom.excess("econ") - bottom.excess("paper"))[ok],
                               -(short.dy_book - short.dy_pool)[ok])
    dividends = planted.res["dividends"]
    assert 0.005 < dividends["pool"] < 0.04 and 0.5 < dividends["known"] <= 1.0
    assert np.nanmax(book.dy_pool) <= sm.DY_CAP and np.nanmin(book.dy_pool) >= 0.0


def fake_res(net=0.05, gross=0.06, t=3.0, ic_t=3.0, subs=(0.04, 0.05, 0.06), adverse=0.04, doubled=0.04, vs_b2=0.03,
             kept=0.8, actual=0.06, pct=0.02, mean=0.0):
    def row(ann):
        return {"ann": ann, "t": t, "lo": 0.0, "hi": 0.0, "subs": subs, "n": 183}
    rows = {basis: {"gross": row(gross), "net": row(net), "net_2x": row(doubled), "optimistic": row(net),
                    "adverse": row(adverse), "vs_b2": row(vs_b2)} for basis in sm.BASES}
    return {"rows": rows, "ic": {"t": ic_t, "mean": 0.03, "months": 183},
            "lag": {basis: {"kept": kept, "main": net, "lagged": net * kept, "months": 182} for basis in sm.BASES},
            "placebo": {"mean": mean, "pct": pct, "max": pct, "actual": actual, "n": 500, "above": 1.0}}


@pytest.mark.parametrize("change, verdict", [
    ({}, "PASS"),
    ({"net": 0.03, "t": 2.4, "ic_t": 2.0, "adverse": 0.015, "doubled": 0.015, "vs_b2": 0.015, "kept": 0.5,
      "gross": 0.03}, "PASS"),                                   # exactly on every line
    ({"net": 0.0299}, "FAIL"), ({"t": 2.39}, "FAIL"), ({"ic_t": 1.99}, "FAIL"),
    ({"subs": (0.04, 0.0, 0.06)}, "FAIL"), ({"subs": (0.04, -0.01, 0.06)}, "FAIL"),
    ({"adverse": 0.0149}, "FAIL"), ({"doubled": 0.0149}, "FAIL"), ({"vs_b2": 0.0149}, "FAIL"),
    ({"kept": 0.49}, "FAIL"), ({"kept": float("nan")}, "FAIL"), ({"actual": 0.02}, "FAIL"),
    ({"net": float("nan")}, "FAIL"), ({"t": float("nan")}, "FAIL"),
    ({"gross": 0.0299}, "FAIL-FAST"), ({"gross": 0.0299, "net": 0.01}, "FAIL-FAST"),
    ({"gross": float("nan")}, "FAIL-FAST"),
    ({"mean": 0.0051}, "INVALID"), ({"mean": -0.0051}, "INVALID"), ({"mean": float("nan")}, "INVALID"),
    ({"mean": 0.0051, "gross": 0.01}, "INVALID"),                # a biased pipeline outranks everything
])
def test_the_pass_line(change, verdict):
    word, checks = sm.decide(fake_res(**change))
    assert word == verdict and len(checks) == 9
    if verdict == "PASS":
        assert all(ok for _, _, ok in checks)


def test_every_condition_is_taken_on_the_worse_basis():
    for key, value in (("net", 0.02), ("adverse", 0.01), ("net_2x", 0.01), ("vs_b2", 0.01)):
        res = fake_res()
        res["rows"]["econ"][key]["ann"] = value
        assert sm.decide(res)[0] == "FAIL", key
    res = fake_res()
    res["rows"]["paper"]["net"]["t"] = 2.0
    assert sm.decide(res)[0] == "FAIL"
    res = fake_res()
    res["rows"]["econ"]["gross"]["ann"] = 0.02
    assert sm.decide(res)[0] == "FAIL-FAST"
    res = fake_res()
    res["lag"]["econ"]["kept"] = 0.4
    assert sm.decide(res)[0] == "FAIL"
    res = fake_res()
    res["rows"]["econ"]["net"]["subs"] = (0.04, -0.001, 0.06)
    assert sm.decide(res)[0] == "FAIL"


def test_a_development_run_needs_the_panel_the_census_recorded(planted_census, tmp_path, monkeypatch):
    census = planted_census
    for name in ("analyse", "signal", "build_cell"):
        monkeypatch.setattr(sm, name, _never)
    out = pc.Output(stream=io.StringIO())
    run = lambda state, panel_dir: sm.develop(pc.HoldoutGuard(), out, SETTINGS, source=census.world,      # noqa: E731
                                              in_dir=panel_dir, out_dir=None, state_path=state, detail_dir=None)
    # no fingerprint recorded yet
    with pytest.raises(SystemExit) as stop:
        run(sm.write_state(tmp_path / "empty.json"), census.root / "panel")
    assert "records no census panel fingerprint" in str(stop.value)
    # one price of the panel changed since the census
    bundle = ip.load_bundle(census.root / "panel", pc.HoldoutGuard())
    holdings = bundle.holdings.copy()
    holdings.loc[holdings.index[4321], "price"] += 0.01
    ip.save_bundle(ip.Bundle(holdings, bundle.log, bundle.yahoo, bundle.tiingo, {}), tmp_path / "panel")
    state = sm.write_state(tmp_path / "state.json", fingerprint=census.fingerprint)
    with pytest.raises(SystemExit) as stop:
        run(state, tmp_path / "panel")
    assert "differs from the census record" in str(stop.value) and census.fingerprint in str(stop.value)
    assert "PANEL FINGERPRINT" in out.stream.getvalue() and "Main cell" not in out.stream.getvalue()


# ----------------------------------------------------------------------
# Holdout
# ----------------------------------------------------------------------

def later_world(premium, seed=5):
    """A world that goes on to the end of the holdout period."""
    return ip.SyntheticWorld(seed=seed, premium=premium, end="2026-11-30", **SIZES)


def holdout_setup(world, tmp_path, monkeypatch, run_id="222", **state_fields):
    """Working directory, state file and run id of an Actions holdout run."""
    fingerprint = world.collect(pc.HoldoutGuard(), pc.DEV_END, sm.DEV_ETFS).fingerprint
    fields = {"fingerprint": fingerprint, "dev_pass_run": "111"}
    fields.update(state_fields)
    state = sm.write_state(tmp_path / "state.json", **fields)
    monkeypatch.setattr(pc, "STATE_PATH", state)
    monkeypatch.chdir(tmp_path)
    if run_id:
        monkeypatch.setenv("GITHUB_RUN_ID", run_id)
    else:
        monkeypatch.delenv("GITHUB_RUN_ID", raising=False)
    del world.requests[:], world.yahoo_calls[:], world.yahoo_asked[:]
    return state


def nothing_after_dev_end(world):
    days = world.requested_days()
    asked = {symbol for batch in world.yahoo_asked for symbol in batch}
    return (all(day <= pc.DEV_END for day in days)
            and all(pd.Timestamp(end) <= pc.DEV_END + pd.Timedelta(days=1) for _, end in world.yahoo_calls)
            and not asked & {"XSMO", "XMMO"})


def test_the_census_has_no_holdout(monkeypatch):
    world = ip.SyntheticWorld(seed=8, **SMALL)
    with pytest.raises(SystemExit) as stop:
        sm.main(["--stage", "census", "--holdout"], source=world)
    assert str(stop.value).startswith("HOLDOUT REFUSED") and world.requests == []
    with pytest.raises(SystemExit):
        sm.main([])                              # a stage is required


@pytest.mark.parametrize("run_id, fields, reason", [
    ("", {}, "not an Actions run"),
    ("222", {"dev_pass_run": ""}, "records no development PASS run"),
    ("222", {"holdout_run": "200"}, "already opened"),
    ("111", {}, "is this run"),
])
def test_the_holdout_is_refused_by_the_state_file_before_any_request(tmp_path, monkeypatch, capsys, run_id, fields,
                                                                     reason):
    world = ip.SyntheticWorld(seed=8, end="2023-06-30", **SMALL)
    holdout_setup(world, tmp_path, monkeypatch, run_id=run_id, **fields)
    with pytest.raises(pc.HoldoutRefused) as stop:
        sm.main(["--stage", "dev", "--holdout"], source=world, settings=SETTINGS)
    assert str(stop.value).startswith("HOLDOUT REFUSED: study2") and reason in str(stop.value)
    assert world.requests == [] and world.yahoo_calls == []
    printed = capsys.readouterr().out
    assert printed.startswith("== Pre-registered protocol") and verdicts(printed) == []


def test_the_holdout_stays_shut_when_the_recomputed_development_result_is_not_a_pass(tmp_path, monkeypatch, capsys):
    world = later_world(premium=0.0, seed=6)             # no effect: the development run fails
    holdout_setup(world, tmp_path, monkeypatch)
    monkeypatch.setattr(sm, "run_holdout", _never)
    with pytest.raises(pc.HoldoutRefused) as stop:
        sm.main(["--stage", "dev", "--holdout"], source=world, settings=SETTINGS)
    assert "HOLDOUT REFUSED" in str(stop.value) and "not PASS" in str(stop.value)
    assert f"nothing after {pc.DEV_END.date()} was requested" in str(stop.value)
    assert len(world.requests) > 500 and nothing_after_dev_end(world)
    assert max(world.requested_days()) == pd.Timestamp("2022-12-30")
    printed = capsys.readouterr().out
    assert "HOLDOUT OPENED" not in printed and verdicts(printed) == [] and "2023-" not in body(printed)


def test_the_holdout_stays_shut_when_the_panel_is_not_the_recorded_one(tmp_path, monkeypatch):
    world = later_world(premium=PREMIUM)
    holdout_setup(world, tmp_path, monkeypatch, fingerprint="0123456789abcdef")
    with pytest.raises(SystemExit) as stop:
        sm.main(["--stage", "dev", "--holdout"], source=world, settings=SETTINGS)
    assert "differs from the census record" in str(stop.value)
    assert nothing_after_dev_end(world)


def test_the_holdout_opens_once_after_a_recomputed_pass(tmp_path, monkeypatch, capsys):
    world = later_world(premium=PREMIUM)
    state = holdout_setup(world, tmp_path, monkeypatch)
    opened = {}
    real = sm.run_holdout

    def watched(guard, *args, **kwargs):
        opened.update(requests=len(world.requests), clean=nothing_after_dev_end(world), locked=guard.locked)
        return real(guard, *args, **kwargs)

    monkeypatch.setattr(sm, "run_holdout", watched)
    assert sm.main(["--stage", "dev", "--holdout"], source=world, settings=SETTINGS) == 0
    # until the development PASS was recomputed nothing later had been asked for
    assert opened["clean"] and not opened["locked"]
    after = world.requests[opened["requests"]:]
    days = [pd.Timestamp(m.group(1)) for m in (re.search(r"asOfDate=(\d{8})", url) for url in after) if m]
    assert len(days) == 47 * 3 and min(days) > pc.DEV_END and max(days) == pd.Timestamp("2026-11-30")
    assert len(world.requested_days()) == 243 * 3 + 1            # 729 snapshots and one closed month-end
    lines = capsys.readouterr().out.strip().splitlines()
    text = "\n".join(lines)
    assert lines[0].startswith("== Pre-registered protocol") and lines[0].endswith("stage dev --holdout")
    assert lines[-1].startswith(f"VERDICT: {sm.PASS_A} (holdout confirmed")
    assert sum(line.startswith("VERDICT:") for line in lines) == 1
    order = [text.index(mark) for mark in ("== Pass line", "== HOLDOUT OPENED", "== Data of the holdout months",
                                           "record run 222 as holdout_run for study2",
                                           "== Holdout: main cell, 47 months 2023-01 .. 2026-11", "confirmation:",
                                           "minus B3")]
    assert order == sorted(order)
    assert "B3" not in text[text.index("== Panel"):text.index("confirmation:")]
    assert len(text.encode("utf-8")) < pc.BODY_LIMIT
    assert (tmp_path / "research" / "out" / "smallcap_holdout_report.txt").is_file()
    # the run is recorded by hand afterwards; from then on the holdout cannot be opened again
    sm.write_state(state, fingerprint=pc.study_state(pc.load_state(state), "study2")["panel_fingerprint"],
                   dev_pass_run="111", holdout_run="222")
    monkeypatch.setenv("GITHUB_RUN_ID", "333")
    asked = len(world.requests)
    with pytest.raises(pc.HoldoutRefused) as stop:
        sm.main(["--stage", "dev", "--holdout"], source=world, settings=SETTINGS)
    assert "already opened in run 222" in str(stop.value) and len(world.requests) == asked


def test_a_holdout_that_is_not_confirmed_never_computes_b3(tmp_path, monkeypatch):
    world = later_world(premium=PREMIUM)
    state = holdout_setup(world, tmp_path, monkeypatch)
    bundle = world.collect(pc.HoldoutGuard(), pc.DEV_END, sm.DEV_ETFS)
    outcome = pc.DevOutcome(sm.PASS, bundle.fingerprint, {"bundle": bundle})
    out = pc.Output(stream=io.StringIO())
    # a locked guard: nothing happens
    asked = len(world.requests)
    with pytest.raises(pc.HoldoutViolation):
        sm.run_holdout(pc.HoldoutGuard(), out, outcome, SETTINGS, source=world, out_dir=None)
    assert len(world.requests) == asked
    guard = pc.HoldoutGuard()
    pc.open_holdout(guard, sm.STUDY, lambda g: outcome, state_path=state, run_id="222")
    blends = []
    real = sm.blend
    monkeypatch.setattr(sm, "blend", lambda data, mix, basis: blends.append(tuple(mix)) or real(data, mix, basis))
    monkeypatch.setattr(sm, "HOLDOUT_B1", 9.0)               # a bar no book clears
    word, note = sm.run_holdout(guard, out, outcome, SETTINGS, source=world, out_dir=None)
    assert word == sm.HOLDOUT_FAIL and "B3 was not computed" in note
    assert set(blends) == {("IJR", "IJH")} and "minus B3" not in out.stream.getvalue()
    assert "not confirmed" in out.stream.getvalue()
    # with the registered bar the same data are confirmed and only then compared with B3
    monkeypatch.setattr(sm, "HOLDOUT_B1", 0.015)
    out = pc.Output(stream=io.StringIO())
    word, note = sm.run_holdout(guard, out, outcome, SETTINGS, source=world, out_dir=None)
    assert word in (sm.PASS_A, sm.PASS_B) and ("XSMO", "XMMO") in blends
    assert (sm.HOLDOUT_B1, sm.PASS_A_MARGIN, sm.B2_MIX, sm.B3_MIX) == (
        0.015, 0.01, {"IJR": 0.6, "IJH": 0.4}, {"XSMO": 0.6, "XMMO": 0.4})


def test_missing_b3_prices_stop_the_holdout_before_any_return_is_printed(tmp_path, monkeypatch):
    world = later_world(premium=PREMIUM)
    state = holdout_setup(world, tmp_path, monkeypatch)
    bundle = world.collect(pc.HoldoutGuard(), pc.DEV_END, sm.DEV_ETFS)
    outcome = pc.DevOutcome(sm.PASS, bundle.fingerprint, {"bundle": bundle})
    guard = pc.HoldoutGuard()
    pc.open_holdout(guard, sm.STUDY, lambda g: outcome, state_path=state, run_id="222")
    del world.etf["XSMO"]                                    # Yahoo has nothing for it
    out = pc.Output(stream=io.StringIO())
    with pytest.raises(SystemExit) as stop:
        sm.run_holdout(guard, out, outcome, SETTINGS, source=world, out_dir=None)
    assert "XSMO has Yahoo prices on 0 of" in str(stop.value) and "no holdout return was printed" in str(stop.value)
    printed = out.stream.getvalue()
    assert "== Data of the holdout months" in printed
    assert "== Holdout: main cell" not in printed and "record run" not in printed and "confirmation" not in printed


# ----------------------------------------------------------------------
# The stages as the workflow runs them
# ----------------------------------------------------------------------

def test_census_then_development_through_main(tmp_path, monkeypatch, capsys):
    world = ip.SyntheticWorld(seed=9, premium=PREMIUM, **SMALL)
    state = sm.write_state(tmp_path / "state.json")
    monkeypatch.setattr(pc, "STATE_PATH", state)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GITHUB_RUN_ID", "4242")
    assert sm.main(["--stage", "census"], source=world) == 0
    text = capsys.readouterr().out
    lines = text.strip().splitlines()
    assert lines[0].startswith("== Pre-registered protocol") and lines[-1].startswith("VERDICT: CENSUS-PASS (")
    assert sum(line.startswith("VERDICT:") for line in lines) == 1 and len(text.encode("utf-8")) < pc.BODY_LIMIT
    for name in sm.CONSTANTS:
        assert f"    {name} = " in text, name
    fingerprint = re.search(r"PANEL FINGERPRINT: ([0-9a-f]{16})", text).group(1)
    out_dir = tmp_path / "research" / "out"
    assert (out_dir / "panel" / "meta.json").is_file() and (out_dir / "smallcap_census_report.txt").is_file()
    assert '"saved_by_run": "4242"' in (out_dir / "panel" / "meta.json").read_text(encoding="utf-8")

    # before the fingerprint is committed to the state file a development run stops
    with pytest.raises(SystemExit) as stop:
        sm.main(["--stage", "dev"], source=world, settings=SETTINGS)
    assert "records no census panel fingerprint" in str(stop.value)
    assert verdicts(capsys.readouterr().out) == []

    # panel_run given but nothing arrived under research/in: the inputs are downloaded again, and the run says so
    sm.write_state(state, fingerprint=fingerprint)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("PANEL_RUN", "4242")
        patch.setattr(sm, "analyse", _never)
        with pytest.raises(AssertionError):
            sm.main(["--stage", "dev"], source=world, settings=SETTINGS)
    text = capsys.readouterr().out
    assert "the saved panel of run 4242 was asked for but not found" in text
    assert f"PANEL FINGERPRINT: {fingerprint} (matches the census record)" in text

    # the workflow's panel_run input puts the census artifact under research/in
    shutil.copytree(out_dir / "panel", tmp_path / "research" / "in" / "panel")
    asked = len(world.requests)
    assert sm.main(["--stage", "dev"], source=world, settings=SETTINGS) == 0
    text = capsys.readouterr().out
    lines = text.strip().splitlines()
    assert lines[0].startswith("== Pre-registered protocol") and lines[0].endswith("stage dev")
    assert lines[-1].startswith("VERDICT: ") and lines[-1].split()[1] in DEV_WORDS
    assert sum(line.startswith("VERDICT:") for line in lines) == 1 and len(text.encode("utf-8")) < pc.BODY_LIMIT
    assert len(world.requests) == asked and "saved panel of run 4242" in text and "nothing downloaded" in text
    assert f"PANEL FINGERPRINT: {fingerprint} (matches the census record)" in text
    assert (out_dir / "smallcap_dev_report.txt").is_file() and (out_dir / "smallcap_dev_monthly.csv").is_file()


def test_protocol_header_names_the_registered_values():
    out = pc.Output(stream=io.StringIO())
    pc.protocol_header(out, sm.TITLE, "dev", sm.RULES, sm.CONSTANTS, pc.HoldoutGuard(), study=sm.STUDY,
                       state=pc.initial_state())
    text = out.stream.getvalue()
    for piece in ("P[t-1]/P[t-12] - 1", "top 100 at 1% each", "beyond rank 200", "IJH member 10 bp", "20 bp", "35 bp",
                  "doubled before 2010", "60% IJR + 40% IJH", "60% XSMO + 40% XMMO", "2007-10 .. 2022-12 (183 months)",
                  ">= 98%", ">= 97%", "0.75 points", "<= 25%", "merger 0% / +5% / -5%", "failure -30% / 0% / -100%",
                  "unknown -10% / +5% / -100%", "below 3.0 points", ">= 3.0 points with Newey-West t >= 2.4",
                  "rank IC t >= 2.0", "each >= 1.5 points", "keeps >= 50%", "99th percentile of 500 shuffles",
                  "+-0.5 points", "PASS-A", "PASS-B", "B3_START = 2019-07-01", "ECON_BASIS = ", "NW_LAGS = 4",
                  "User-Agent 'Mozilla/5.0' only, 1.5s apart"):
        assert piece in text, piece
    assert len(text.encode("utf-8")) < 12_000                    # leaves room for the report
    assert sm.DEV_START == pd.Timestamp("2007-10-01") and sm.GATE_REPLICATION == 0.0075
    assert (sm.GATE_SNAPSHOTS, sm.GATE_LINK, sm.GATE_YAHOO, sm.GATE_UNKNOWN) == (0.98, 0.97, 0.97, 0.25)
    assert (sm.FAIL_FAST_GROSS, sm.PASS_NET, sm.PASS_IC_T, sm.PASS_ROBUST, sm.PASS_LAG_KEEP) == (
        0.03, 0.03, 2.0, 0.015, 0.5)
    assert "XSMO" not in sm.DEV_ETFS and "XMMO" not in sm.DEV_ETFS


# ----------------------------------------------------------------------
# Hygiene: the scripts and the workflow input
# ----------------------------------------------------------------------

def test_scripts_carry_no_override_example_and_no_local_path():
    for name in ("smallcap_mom_study.py", "ishares_panel.py"):
        text = (REPO / "research" / name).read_text(encoding="utf-8")
        assert not re.search(r"--override\s+['\"]\{", text), name
        assert "/Users/" not in text and "/home/" not in text and "/tmp" not in text, name
        assert "EDGAR_USER_AGENT" not in text and "ALPACA" not in text.upper(), name


def test_the_research_workflow_fetches_a_saved_panel_on_request(tmp_path):
    workflow = yaml.safe_load((REPO / ".github" / "workflows" / "research.yml").read_text(encoding="utf-8"))
    inputs = workflow[True]["workflow_dispatch"]["inputs"]        # YAML reads the key "on" as True
    assert list(inputs) == ["script", "args", "panel_run"]
    assert inputs["panel_run"]["required"] is False and inputs["panel_run"]["default"] == ""
    assert workflow["permissions"] == {"contents": "read", "actions": "read"}
    steps = workflow["jobs"]["run"]["steps"]
    names = [step.get("name") for step in steps]
    fetch = steps[names.index("Fetch the artifact of an earlier run")]
    assert names.index("Fetch the artifact of an earlier run") < names.index("Run the research script")
    assert fetch["if"] == "${{ github.event.inputs.panel_run != '' }}"
    assert fetch["env"] == {"GH_TOKEN": "${{ github.token }}", "PANEL_RUN": "${{ github.event.inputs.panel_run }}"}
    script = fetch["run"]
    assert "${{" not in script                                    # the input reaches the shell only as a variable
    assert ('gh run download "$PANEL_RUN" --repo "$GITHUB_REPOSITORY" --name "research-$PANEL_RUN" --dir research/in'
            in script)
    assert str(ip.IN_DIR) == "research/in/panel" and str(ip.OUT_DIR) == "research/out/panel"
    # an artifact without a panel (a wrong run id) is flagged, and the script is told a panel was asked for
    assert '[ ! -f research/in/panel/meta.json ]' in script and "::warning::" in script
    run_step = steps[names.index("Run the research script")]
    assert run_step["env"]["PANEL_RUN"] == "${{ github.event.inputs.panel_run }}"
    upload = steps[names.index("Upload research outputs")]
    assert upload["with"]["name"] == "research-${{ github.run_id }}" and upload["with"]["path"] == "research/out/"
    for step in steps:
        if "uses" in step:
            assert re.search(r"@[0-9a-f]{40}$", step["uses"]), step["uses"]
    # the validation, run as the runner would: digits pass, anything else stops the job before gh is called
    check = script[:script.index("mkdir -p research/in")]
    assert '[[ "$PANEL_RUN" =~ ^[0-9]+$ ]]' in check and "exit 2" in check
    for value, code in (("20123456789", 0), ("12a", 2), ("1 2", 2), ("12;echo x", 2), ("$(id)", 2), ("-1", 2)):
        done = subprocess.run(["bash", "-c", check], env={"PANEL_RUN": value, "PATH": "/usr/bin:/bin"}, cwd=tmp_path,
                              capture_output=True, text=True)
        assert done.returncode == code, value
