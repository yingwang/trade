"""research/ls_sue_study.py, the gate stage of study 1 of the 2026-12-08
pre-registration, end to end on synthetic data (no network)."""

import io
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quant.data.earnings import announcement_panels
from research import ls_sue_study as ls
from research import prereg_common as pc

ROOT = Path(__file__).resolve().parents[1]
REAL_LOAD_INPUTS = ls.load_inputs
PLANTED = 2 * ls.SELFTEST_DRIFT_BP * 1e-4 * ls.SESSIONS_PER_YEAR      # 2 bp a day each way: 10.08 points a year


def _quiet():
    return pc.Output(stream=io.StringIO())


@pytest.fixture(scope="module")
def planted():
    return ls.synthetic_inputs()


@pytest.fixture(scope="module")
def planted_result(planted):
    return ls.run_gate(planted, _quiet())


@pytest.fixture(scope="module")
def flat():
    return ls.synthetic_inputs(drift_bp=0.0)


@pytest.fixture(scope="module")
def flat_result(flat):
    return ls.run_gate(flat, _quiet())


# ----------------------------------------------------------------------
# Signal
# ----------------------------------------------------------------------

def _events(dates, estimate, actual):
    n = len(dates)
    return pd.DataFrame({"estimate": estimate, "actual": actual, "surprise_pct": np.zeros(n),
                         "after_close": np.zeros(n, dtype=bool)}, index=pd.DatetimeIndex(dates))


def _brute_sue(estimate, actual):
    """Row by row: the error over the std (ddof 1) of the previous 8 errors,
    at least 6 of them present, clipped to +-10; rows without a reported EPS
    do not count as announcements."""
    rows = [(e, a) for e, a in zip(estimate, actual) if not math.isnan(a)]
    errors = [a - e for e, a in rows]
    out = []
    for i, err in enumerate(errors):
        before = [x for x in errors[max(0, i - 8):i] if not math.isnan(x)]
        if len(before) < 6 or math.isnan(err):
            out.append(math.nan)
            continue
        sd = float(np.std(before, ddof=1))
        out.append(math.nan if sd == 0 else max(-10.0, min(10.0, err / sd)))
    return out


def test_event_sue_is_the_registered_definition_and_the_library_agrees():
    rng = np.random.default_rng(11)
    dates = pd.date_range("2015-02-10", periods=16, freq="91D")
    estimate = np.round(rng.normal(1.0, 0.2, size=16), 2)
    actual = estimate + np.round(rng.normal(0.02, 0.05, size=16), 2)
    estimate[4] = np.nan                    # an announcement without an estimate
    actual[9] = np.nan                      # a scheduled row without a reported EPS
    actual[12] = estimate[12] + 3.0         # a blow-out: clipped at +10
    ev = _events(dates, estimate, actual)
    got = ls.event_sue(ev)
    expected = _brute_sue(list(estimate), list(actual))
    assert len(got) == 15 and dates[9] not in got.index
    np.testing.assert_allclose(got.to_numpy(), expected, rtol=1e-12, equal_nan=True)
    assert got.loc[dates[12]] == 10.0 and got.iloc[:6].isna().all() and np.isfinite(got.iloc[7])

    sessions = pd.bdate_range("2015-01-02", "2019-06-28")
    closes = pd.DataFrame(1.0, index=sessions, columns=["AAA"])
    sue, age = ls.signal_panels({"AAA": ev}, sessions, ["AAA"])
    lib = announcement_panels({"AAA": ev}, sessions, closes)["sue_consensus"]
    pd.testing.assert_frame_equal(sue, lib, check_exact=False, rtol=1e-12)
    check = ls.library_check({"AAA": ev}, closes, sue, age)
    assert check["agrees"] and check["max_diff"] == 0.0 and check["cells"] == int(sue.notna().sum().sum())


def test_library_check_reports_a_departure_from_the_registered_definition(monkeypatch):
    rng = np.random.default_rng(12)
    dates = pd.date_range("2015-02-10", periods=16, freq="91D")
    estimate = np.full(16, 1.0)
    ev = _events(dates, estimate, estimate + rng.normal(0, 0.05, size=16))
    sessions = pd.bdate_range("2015-01-02", "2019-06-28")
    closes = pd.DataFrame(1.0, index=sessions, columns=["AAA"])
    sue, age = ls.signal_panels({"AAA": ev}, sessions, ["AAA"])
    monkeypatch.setattr(ls, "SUE_WINDOW", 12)         # as if the library's window were not the registered one
    check = ls.library_check({"AAA": ev}, closes, sue, age)
    assert not check["agrees"] and check["max_diff"] > 1e-3


def test_signal_is_known_from_the_announcement_date_and_ages_from_its_own_announcement():
    dates = pd.date_range("2018-01-15", periods=10, freq="91D")
    estimate = np.full(10, 1.0)
    actual = estimate + np.array([0.01, -0.02, 0.03, 0.00, 0.02, -0.01, 0.04, 0.05, -0.03, 0.02])
    estimate[9] = np.nan                               # the latest announcement has no estimate, so no SUE
    ev = _events(dates, estimate, actual)
    sessions = pd.bdate_range("2018-01-02", "2020-12-31")
    sue, age = ls.signal_panels({"AAA": ev}, sessions, ["AAA"])
    sue, age = sue["AAA"], age["AAA"]
    values = ls.event_sue(ev)
    first = values.first_valid_index()                 # the seventh announcement: six errors before it
    assert first == dates[6]
    assert sue.loc[:first - pd.Timedelta(days=1)].isna().all()
    assert sue.loc[first] == values.loc[first] and age.loc[first] == 0      # effective at that close, not before
    # After the announcement without a SUE the previous value is still the
    # latest one, and its age keeps counting from its own announcement.
    day = sessions[sessions.searchsorted(dates[9] + pd.Timedelta(days=5))]
    assert sue.loc[day] == values.loc[dates[8]]
    assert age.loc[day] == (day - dates[8]).days > 91
    # ... so the 100-day rule drops the name although an announcement is recent.
    inputs = ls.GateInputs(pd.DataFrame(True, index=[pd.Timestamp("2000-01-03")], columns=["AAA"]),
                           pd.DataFrame(1.0, index=sessions, columns=["AAA"]),
                           pd.DataFrame(1.0, index=sessions, columns=["AAA"]),
                           pd.DataFrame(1.0, index=sessions, columns=["AAA"]), {"AAA": ev})
    eligible = ls.eligibility(inputs, sue.to_frame(), age.to_frame())["AAA"]
    assert bool(eligible.loc[dates[8] + pd.Timedelta(days=98):dates[8] + pd.Timedelta(days=100)].all())
    late = eligible.loc[dates[8] + pd.Timedelta(days=101):]
    assert len(late) > 100 and not late.any()
    assert not eligible.iloc[:ls.MIN_CLOSES - 1].any()                      # 252 closes first


# ----------------------------------------------------------------------
# One decision
# ----------------------------------------------------------------------

def test_select_legs_enters_at_20_percent_and_leaves_beyond_30():
    n = 20                                              # 4 enter, a held name stays within 6
    sue = np.arange(n, dtype=float)                     # ticker 19 is the best, ticker 0 the worst
    age = np.full(n, 10.0)
    everyone = np.ones(n, dtype=bool)
    none = np.zeros(n, dtype=bool)
    long, short, ranked = ls.select_legs(sue, age, everyone, none, none, min_ranked=10)
    assert ranked == 20
    assert set(np.flatnonzero(long)) == {19, 18, 17, 16} and set(np.flatnonzero(short)) == {0, 1, 2, 3}

    held_long = none.copy()
    held_long[[15, 14, 13, 3]] = True                   # ranks 5 and 6 stay; rank 7 and a bottom name leave
    held_short = none.copy()
    held_short[[4, 5, 6, 19]] = True
    long, short, _ = ls.select_legs(sue, age, everyone, held_long, held_short, min_ranked=10)
    assert set(np.flatnonzero(long)) == {19, 18, 17, 16, 15, 14}
    assert set(np.flatnonzero(short)) == {0, 1, 2, 3, 4, 5}
    assert not (long & short).any()

    # A held name that is no longer ranked leaves, whatever its SUE.
    eligible = everyone.copy()
    eligible[15] = False
    long, _, ranked = ls.select_legs(sue, age, eligible, held_long, held_short, min_ranked=10)
    assert ranked == 19 and not long[15] and long.sum() == 4        # floor(19 * 0.20) = 3 enter, 14 stays (rank 5 of 5)
    assert set(np.flatnonzero(long)) == {19, 18, 17, 14}

    # Too few names, or nobody eligible: both legs empty.
    long, short, ranked = ls.select_legs(sue, age, everyone, held_long, held_short)
    assert ranked == 20 and not long.any() and not short.any()       # the registered minimum is 100


def test_select_legs_breaks_ties_by_the_more_recent_announcement_in_both_legs():
    n = 20
    sue = np.zeros(n)
    sue[[2, 5, 7, 11, 13, 17]] = 10.0                   # six names at the upper clip, four slots
    sue[[0, 3, 8, 12, 15, 19]] = -10.0                  # six at the lower clip
    age = np.full(n, 50.0)
    age[[2, 5, 7, 11, 13, 17]] = [40, 3, 40, 1, 90, 2]
    age[[0, 3, 8, 12, 15, 19]] = [5, 80, 5, 60, 4, 70]
    none = np.zeros(n, dtype=bool)
    long, short, _ = ls.select_legs(sue, age, np.ones(n, dtype=bool), none, none, min_ranked=10)
    # Fresher first; the two at 40 days are split by ticker position, not by anything later.
    assert set(np.flatnonzero(long)) == {11, 17, 5, 2}
    assert set(np.flatnonzero(short)) == {15, 0, 8, 12}
    # Relabelling the tickers (reversing their order) keeps the choice wherever age decides.
    long_r, short_r, _ = ls.select_legs(sue[::-1].copy(), age[::-1].copy(), np.ones(n, dtype=bool), none, none,
                                        min_ranked=10)
    assert {11, 17, 5} <= set(n - 1 - np.flatnonzero(long_r)) and {15, 12} <= set(n - 1 - np.flatnonzero(short_r))


def test_build_book_carries_holdings_between_its_own_decisions_only():
    n, rows = 110, 12                                    # 22 enter, a held name stays within 33
    sue = np.tile(np.arange(n, dtype=float), (rows, 1))
    age = np.full((rows, n), 10.0)
    eligible = np.ones((rows, n), dtype=bool)
    rng = np.random.default_rng(0)
    for other in (0, 2, 3, 4, 5, 7, 8, 9, 10):           # the other books' decision days: must not matter
        sue[other] = rng.permutation(n)
    sue[6, 109] = 80.5                                   # from the top to rank 29: stays
    sue[6, 108] = 70.5                                   # to rank 39: leaves; 86 and 87 enter
    sue[11] = sue[6]
    eligible[11, 109] = False                            # no longer ranked: leaves; 109 names, 21 enter, 32 stay
    book = ls.build_book(1, sue, age, eligible, first=0)
    assert book.positions.tolist() == [1, 6, 11] and book.ranked.tolist() == [110, 110, 109]
    assert set(np.flatnonzero(book.long[0])) == set(range(88, 110))
    assert set(np.flatnonzero(book.long[1])) == set(range(86, 108)) | {109}
    assert set(np.flatnonzero(book.long[2])) == set(range(86, 108))         # 86 is rank 22 of 109: held, not entered
    for j in range(3):
        assert set(np.flatnonzero(book.short[j])) == set(range(0, 22))      # 21 is rank 22 from the bottom at the end
    # Sum of |weight changes| per rebalance: (88/506 + 44/506) / 2 = 3/23.
    assert ls.traded_notional(book.long) == pytest.approx(3 / 23, rel=1e-12)
    assert ls.traded_notional(book.short) == 0.0
    assert math.isnan(ls.traded_notional(book.long[:1]))
    # One name short of the registered minimum: the book is flat and holds nothing over.
    eligible[6, :11] = False
    thin = ls.build_book(1, sue, age, eligible, first=0)
    assert thin.ranked.tolist() == [110, 99, 109] and not thin.long[1].any() and not thin.short[1].any()
    assert set(np.flatnonzero(thin.long[2])) == set(range(87, 108))         # entered afresh: the top 21 only


def test_window_members_takes_the_snapshot_in_force_and_those_inside():
    snaps = pd.DataFrame(False, index=pd.to_datetime(["2005-01-03", "2007-06-01", "2010-03-01", "2023-02-01"]),
                         columns=["OLD", "AT_START", "JOINED", "LATER"])
    snaps.loc["2005-01-03", "OLD"] = True
    snaps.loc["2007-06-01", "AT_START"] = True
    snaps.loc["2010-03-01", ["AT_START", "JOINED"]] = True
    snaps.loc["2023-02-01", ["JOINED", "LATER"]] = True
    assert ls.window_members(snaps, "2008-01-01", "2022-12-31") == ["AT_START", "JOINED"]


# ----------------------------------------------------------------------
# The planted spread, and no spread
# ----------------------------------------------------------------------

def test_planted_spread_is_recovered_within_tolerance(planted_result):
    paper, econ = planted_result.summary["paper"], planted_result.summary["econ"]
    assert paper["spread"] == pytest.approx(PLANTED, abs=ls.SELFTEST_TOLERANCE)
    assert econ["spread"] == pytest.approx(PLANTED - ls.SELFTEST_DIVIDEND_GAP, abs=ls.SELFTEST_TOLERANCE)
    assert paper["spread"] - econ["spread"] == pytest.approx(ls.SELFTEST_DIVIDEND_GAP, abs=0.002)
    assert paper["retention"] == pytest.approx(1.0, abs=0.05)
    assert paper["ci"][0] < paper["spread"] < paper["ci"][1] and paper["ci"][0] > 0.08
    for label, _, _ in ls.SUBPERIODS:
        assert paper["subperiods"][label] == pytest.approx(PLANTED, abs=0.02)
    assert paper["t"] > 10 and planted_result.word == ls.GATE_PASS
    assert all(c["met"] for c in planted_result.checks) and len(planted_result.checks) == 6
    assert planted_result.signal_check["agrees"]
    books = paper["books"]
    assert list(books["book"]) == list(range(ls.N_BOOKS)) and (books["periods"] >= ls.MIN_PERIODS).all()
    assert paper["spread"] == pytest.approx(books["spread"].mean()) and paper["t"] == pytest.approx(books["t"].median())


def test_zero_spread_panel_does_not_pass(flat_result):
    paper, econ = flat_result.summary["paper"], flat_result.summary["econ"]
    assert abs(paper["spread"]) < 0.015                       # the same panel without the drift
    assert econ["spread"] == pytest.approx(paper["spread"] - ls.SELFTEST_DIVIDEND_GAP, abs=0.002)
    assert flat_result.word == ls.FAIL_FAST
    failed = {(c["basis"], c["what"]) for c in flat_result.checks if not c["met"]}
    assert {("paper", "spread"), ("econ", "spread"), ("econ", "t")} <= failed
    assert flat_result.note.startswith("gross spread paper")


def test_weights_are_equal_within_a_leg_and_dollar_neutral(planted, planted_result):
    w = planted_result.weights
    assert w.index[0] == planted.closes.index[planted.closes.index.searchsorted(pd.Timestamp(ls.DEV_START))]
    assert len(w) == (planted.closes.index >= pd.Timestamp(ls.DEV_START)).sum()
    longs, shorts = w.where(w > 0), w.where(w < 0)
    np.testing.assert_allclose(longs.sum(axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(shorts.sum(axis=1), -1.0, atol=1e-12)
    assert (longs.max(axis=1) - longs.min(axis=1)).abs().max() < 1e-15         # equal weights
    n_long = longs.notna().sum(axis=1)
    ranked = planted_result.periods.set_index("decision")["n_ranked"]
    assert (n_long.loc[ranked.index] <= np.floor(ranked * ls.EXIT_PCT / 100)).all()
    assert (n_long.loc[ranked.index] >= np.floor(ranked * ls.ENTER_PCT / 100)).all()


def test_eligibility_follows_membership_listing_and_the_252_close_rule(planted):
    d = ls.decide(planted)
    closes, eligible = planted.closes, d.eligible
    listed_late = [c for c in closes.columns if closes[c].iloc[:800].isna().all()]
    assert len(listed_late) == 6
    for name in listed_late:
        first_bar = closes[name].first_valid_index()
        first_ok = eligible[name].idxmax()
        assert eligible[name].any()
        assert closes.index.get_loc(first_ok) - closes.index.get_loc(first_bar) >= ls.MIN_CLOSES - 1
    stopped = [c for c in closes.columns if closes[c].iloc[-1:].isna().all()]
    assert len(stopped) == 1
    last_bar = closes[stopped[0]].last_valid_index()
    assert not eligible[stopped[0]].loc[last_bar + pd.Timedelta(days=1):].any()
    member = ls.membership_mask(planted.snapshots, closes.index, closes.columns)
    assert not (eligible & ~member).any().any()
    assert (~member).any().any() and (member.sum(axis=1) < planted.snapshots.sum(axis=1).max()).all()
    assert not (eligible & (d.age > ls.MAX_ANNOUNCEMENT_AGE)).any().any()
    # Every name in a leg was ranked at that decision's close.
    weights = ls.target_weights(planted, d)
    assert not ((weights != 0) & ~eligible.loc[weights.index]).any().any()


# ----------------------------------------------------------------------
# Timing: no look-ahead, T+1 open execution
# ----------------------------------------------------------------------

@pytest.mark.parametrize("day", ["2010-03-15", "2016-07-01", "2022-06-30"])
def test_truncating_the_data_after_a_date_leaves_all_earlier_weights_unchanged(planted, planted_result, day):
    cut = planted.truncated(day)
    assert cut.closes.index[-1] <= pd.Timestamp(day) < planted.closes.index[-1]
    assert max(ev.index.max() for ev in cut.events.values()) <= pd.Timestamp(day)
    weights = ls.target_weights(cut)
    full = planted_result.weights.loc[:pd.Timestamp(day)]
    assert len(weights) == len(full) > 400
    pd.testing.assert_frame_equal(weights, full, check_exact=True)

    # The completed periods of the truncated run are the same rows too.
    d = ls.decide(cut)
    prices, raw, _ = ls.execution_prices(cut)
    periods = pd.concat([ls.book_periods(b, cut.closes.index, prices, raw) for b in d.books], ignore_index=True)
    merged = periods.merge(planted_result.periods, on=["book", "decision"], suffixes=("", "_full"), validate="1:1")
    assert len(merged) == len(periods) > 400
    for column in ("paper_spread_t1", "paper_spread_t2", "econ_spread_t1", "econ_spread_t2", "n_long", "n_short"):
        np.testing.assert_allclose(merged[column], merged[column + "_full"], rtol=0, atol=1e-12)


def test_changing_the_future_does_not_change_earlier_weights(planted, planted_result):
    day = pd.Timestamp("2014-05-30")
    rng = np.random.default_rng(5)
    after = planted.closes.index > day
    noise = pd.DataFrame(np.exp(rng.normal(0, 0.3, size=planted.closes.shape)), index=planted.closes.index,
                         columns=planted.closes.columns)

    def scramble(frame):
        return frame.where(pd.Series(~after, index=frame.index), frame * noise, axis=0)

    events = {}
    for name, ev in planted.events.items():
        ev = ev.copy()
        later = ev.index > day
        ev.loc[later, "actual"] = 2.0 + rng.normal(0, 0.3, size=int(later.sum()))     # other surprises afterwards
        events[name] = ev
    snapshots = planted.snapshots.copy()
    snapshots.loc[pd.Timestamp("2016-09-01")] = ~snapshots.loc[pd.Timestamp("2016-09-01")]
    other = ls.GateInputs(snapshots, scramble(planted.opens), scramble(planted.closes), scramble(planted.adj_closes),
                          events)
    weights = ls.target_weights(other)
    pd.testing.assert_frame_equal(weights.loc[:day], planted_result.weights.loc[:day], check_exact=True)
    assert not weights.loc[pd.Timestamp("2017-01-03"):].equals(planted_result.weights.loc[pd.Timestamp("2017-01-03"):])


def test_look_ahead_self_check_catches_a_signal_that_reads_ahead(planted, monkeypatch):
    real = ls.signal_panels

    def leaky(events, sessions, columns):
        sue, age = real(events, sessions, columns)
        return sue.shift(-30), age                     # today's value is the one of 30 sessions later

    monkeypatch.setattr(ls, "signal_panels", leaky)
    decisions = ls.decide(planted)
    with pytest.raises(SystemExit, match="Look-ahead self-check failed"):
        ls.lookahead_check(planted, decisions)
    monkeypatch.setattr(ls, "signal_panels", real)
    assert len(ls.lookahead_check(planted, ls.decide(planted))) == ls.LOOKAHEAD_CHECKS


@pytest.mark.parametrize("book, j", [(0, 0), (3, 117), (4, 640)])
def test_periods_run_from_the_open_of_t_plus_1_to_the_next_decisions_open(planted, planted_result, book, j):
    sessions = planted.closes.index
    first = sessions.searchsorted(pd.Timestamp(ls.DEV_START))
    p = first + book + ls.REBALANCE_EVERY * j             # this book's j-th decision
    nxt = p + ls.REBALANCE_EVERY
    row = planted_result.periods.query("book == @book").iloc[j]
    assert row["decision"] == sessions[p] and row["entry"] == sessions[p + 1] and row["exit"] == sessions[nxt + 1]

    w = planted_result.weights.loc[sessions[p]]
    long, short = w.index[w > 0], w.index[w < 0]
    assert len(long) == row["n_long"] and len(short) == row["n_short"]
    opens = planted.opens
    econ_opens = planted.opens * planted.adj_closes / planted.closes
    for basis, px in (("paper", opens), ("econ", econ_opens)):
        for lag in (1, 2):
            ret = px.iloc[nxt + lag] / px.iloc[p + lag] - 1.0
            expected = ret[long].mean() - ret[short].mean()
            assert row[f"{basis}_spread_t{lag}"] == pytest.approx(expected, abs=1e-12), (basis, lag)
            assert row[f"{basis}_long_t{lag}"] == pytest.approx(ret[long].mean(), abs=1e-12)


def test_a_name_whose_bars_stop_is_carried_at_its_last_price_and_a_missing_open_uses_the_close():
    sessions = pd.bdate_range("2020-01-01", periods=8)
    closes = pd.DataFrame({"A": [10, 11, 12, 13, 14, 15, 16, 17.0], "B": [20, 21, 22, np.nan, np.nan, np.nan, np.nan, np.nan]},
                          index=sessions)
    opens = closes - 0.5
    opens.loc[sessions[1], "A"] = np.nan                 # a bar without an open
    opens.loc[sessions[4], "A"] = 0.0                    # a zero open is no price
    adj = closes * 0.5
    inputs = ls.GateInputs(pd.DataFrame(), opens, closes, adj, {})
    prices, raw, no_adj = ls.execution_prices(inputs)
    assert no_adj == 0
    assert prices["paper"][:, 0].tolist() == [9.5, 11.0, 11.5, 12.5, 14.0, 14.5, 15.5, 16.5]
    assert prices["paper"][:, 1].tolist() == [19.5, 20.5, 21.5, 21.5, 21.5, 21.5, 21.5, 21.5]
    assert np.isnan(raw[3:, 1]).all() and raw[1, 0] == 11.0
    np.testing.assert_allclose(prices["econ"], prices["paper"] * 0.5)
    # Without any dividend-adjusted close the economic basis falls back to the price return, and is counted.
    inputs = ls.GateInputs(pd.DataFrame(), opens, closes, adj.assign(B=np.nan), {})
    prices, _, no_adj = ls.execution_prices(inputs)
    assert no_adj == 1 and prices["econ"][:, 1].tolist() == prices["paper"][:, 1].tolist()


# ----------------------------------------------------------------------
# Statistics and the gate rule
# ----------------------------------------------------------------------

def _periods(spreads_by_book, late_scale=1.0):
    rows = []
    for book, spreads in enumerate(spreads_by_book):
        entry = pd.bdate_range("2008-01-03", periods=len(spreads), freq="5B") + pd.Timedelta(days=book)
        frame = pd.DataFrame({"book": book, "entry": entry})
        for basis, shift in (("paper", 0.0), ("econ", -0.0004)):
            frame[f"{basis}_spread_t1"] = np.asarray(spreads) + shift
            frame[f"{basis}_spread_t2"] = (np.asarray(spreads) + shift) * late_scale
        rows.append(frame)
    return pd.concat(rows, ignore_index=True)


def test_summarize_averages_the_books_and_takes_the_median_t():
    rng = np.random.default_rng(21)
    means = [0.0010, 0.0014, 0.0018, 0.0022, 0.0060]
    spreads = [rng.normal(m, 0.004, size=760) for m in means]
    periods = _periods(spreads, late_scale=0.5)
    s = ls.summarize(periods)
    per_book = [x.mean() * ls.PERIODS_PER_YEAR for x in spreads]
    ts = [pc.nw_t(x, ls.NW_LAGS) for x in spreads]
    assert s["paper"]["spread"] == pytest.approx(np.mean(per_book), rel=1e-12)
    assert s["paper"]["t"] == pytest.approx(np.median(ts), rel=1e-12)
    assert abs(np.median(ts) - np.mean(ts)) > 0.5                     # the median, not the mean
    assert s["paper"]["delayed"] == pytest.approx(0.5 * np.mean(per_book), rel=1e-12)
    assert s["paper"]["retention"] == pytest.approx(0.5, rel=1e-12)
    assert s["econ"]["spread"] == pytest.approx(np.mean(per_book) - 0.0004 * ls.PERIODS_PER_YEAR, rel=1e-9)
    assert ls.PERIODS_PER_YEAR == 50.4 and ls.NW_LAGS == 4
    # Sub-periods are dated by the entry and partition the development period.
    entry = periods.loc[periods["book"] == 0, "entry"]
    first = np.asarray(spreads[0])[(entry <= pd.Timestamp("2012-12-31")).to_numpy()].mean() * ls.PERIODS_PER_YEAR
    assert s["paper"]["books"].loc[0, "2008-2012"] == pytest.approx(first, rel=1e-12)
    assert set(s["paper"]["subperiods"]) == {"2008-2012", "2013-2017", "2018-2022"}
    lo, hi = s["paper"]["ci"]
    assert lo < s["paper"]["spread"] < hi and 0 <= s["paper"]["dsr"] <= 1
    # A negative spread has no retention, and the gate reads that as not met.
    negative = ls.summarize(_periods([-x for x in spreads]))
    assert negative["paper"]["spread"] < 0 and math.isnan(negative["paper"]["retention"])
    assert ls.gate_decision(negative)[0] == ls.FAIL_FAST


def _summary(**changes):
    base = {basis: {"spread": 0.06, "t": 3.0, "retention": 0.8} for basis in ls.BASES}
    for key, value in changes.items():
        basis, what = key.split("_", 1)
        base[basis][what] = value
    return base


def test_gate_rule_needs_every_condition_on_both_bases():
    word, checks = ls.gate_decision(_summary())
    assert word == ls.GATE_PASS and len(checks) == 6 and all(c["met"] for c in checks)
    assert {c["needs"] for c in checks} == {0.05, 2.4, 0.60}
    at_the_line = _summary(paper_spread=0.05, econ_spread=0.05, paper_t=2.4, econ_t=2.4, paper_retention=0.6,
                           econ_retention=0.6)
    assert ls.gate_decision(at_the_line)[0] == ls.GATE_PASS
    for change in ({"paper_spread": 0.0499}, {"econ_spread": 0.0499}, {"paper_t": 2.39}, {"econ_t": 2.39},
                   {"paper_retention": 0.59}, {"econ_retention": 0.59}, {"econ_retention": float("nan")},
                   {"paper_t": float("nan")}):
        word, checks = ls.gate_decision(_summary(**change))
        assert word == ls.FAIL_FAST, change
        assert sum(not c["met"] for c in checks) == 1, change
    assert ls.GATE_MIN_SPREAD == 0.05 and ls.GATE_MIN_RETENTION == 0.60 and pc.T_MIN == 2.4
    assert (ls.ENTER_PCT, ls.EXIT_PCT, ls.REBALANCE_EVERY, ls.N_BOOKS, ls.EXEC_LAG, ls.DELAY_LAG) == (20, 30, 5, 5, 1, 2)
    assert (ls.SUE_WINDOW, ls.SUE_MIN_PERIODS, ls.SUE_CLIP, ls.MAX_ANNOUNCEMENT_AGE, ls.MIN_CLOSES) == (8, 6, 10.0, 100, 252)
    assert ls.DEV_START == "2008-01-01" and [s[0] for s in ls.SUBPERIODS] == ["2008-2012", "2013-2017", "2018-2022"]


# ----------------------------------------------------------------------
# Unusable data: no verdict
# ----------------------------------------------------------------------

def _run_expecting_no_verdict(inputs, match):
    stream = io.StringIO()
    with pytest.raises(SystemExit, match=match):
        ls.run_gate(inputs, pc.Output(stream=stream))
    assert stream.getvalue() == ""                      # nothing was printed: no return, no verdict


def test_thin_earnings_coverage_gives_no_verdict(planted):
    names = sorted(planted.events)
    kept = {name: planted.events[name] for name in names[:170]}          # 85% of 200
    thin = ls.GateInputs(planted.snapshots, planted.opens, planted.closes, planted.adj_closes, kept)
    _run_expecting_no_verdict(thin, "Earnings coverage 85.0%")


def test_incomplete_bars_give_no_verdict(planted):
    _run_expecting_no_verdict(planted.truncated("2019-12-31"), "completed periods")


def test_low_price_coverage_gives_no_verdict(planted):
    ghosts = pd.DataFrame(True, index=planted.snapshots.index, columns=[f"G{i:03d}" for i in range(260)])
    snapshots = pd.concat([planted.snapshots, ghosts], axis=1)
    thin = ls.GateInputs(snapshots, planted.opens, planted.closes, planted.adj_closes, planted.events)
    _run_expecting_no_verdict(thin, "price download is incomplete")


def test_too_few_ranked_names_give_no_verdict(planted):
    few = list(planted.closes.columns[:90])              # below the 100 names a decision needs
    snapshots = planted.snapshots[few]
    thin = ls.GateInputs(snapshots, planted.opens[few], planted.closes[few], planted.adj_closes[few],
                         {k: planted.events[k] for k in few})
    _run_expecting_no_verdict(thin, "rank fewer than 100 names")


def test_the_gate_refuses_bars_from_the_holdout_period(planted):
    later = pd.bdate_range("2023-01-03", periods=3)

    def extend(frame):
        return pd.concat([frame, pd.DataFrame(1.0, index=later, columns=frame.columns)])

    leaked = ls.GateInputs(planted.snapshots, extend(planted.opens), extend(planted.closes),
                           extend(planted.adj_closes), planted.events)
    with pytest.raises(pc.HoldoutViolation):
        ls.run_gate(leaked, _quiet())


# ----------------------------------------------------------------------
# Loading through the guard, and the command line
# ----------------------------------------------------------------------

class _Sources:
    """Stand-ins for the three sources, built on a synthetic panel.  Like the
    real ones they know nothing of the development period: the membership
    table and the earnings calendar run into 2023, and the price source
    returns 2023 bars whatever end it is asked for."""

    def __init__(self, inputs):
        self.inputs = inputs
        self.downloads, self.earnings_requests = [], []
        self.later = pd.bdate_range("2023-01-03", "2023-03-31")

    def membership(self, path):
        table = self.inputs.snapshots.copy()
        table["NEW23"] = False
        table.loc[pd.Timestamp("2023-02-01")] = True
        return table.sort_index()

    def download(self, tickers, start=None, end=None, **kwargs):
        self.downloads.append({"tickers": list(tickers), "start": start, "end": end, **kwargs})
        index = self.inputs.closes.index.append(self.later)
        parts = {}
        for field, frame in (("Open", self.inputs.opens), ("Close", self.inputs.closes),
                             ("Adj Close", self.inputs.adj_closes)):
            block = frame.reindex(index=index, columns=list(tickers))
            block.loc[self.later] = 3.0 * frame.iloc[-1].reindex(list(tickers)).to_numpy()
            if ls.CALENDAR_TICKER in block.columns:
                block[ls.CALENDAR_TICKER] = 100.0
            parts[field] = block
        return pd.concat(parts, axis=1)

    def earnings(self, tickers, limit=None):
        self.earnings_requests.append((list(tickers), limit))
        extra = pd.DataFrame({"estimate": [2.0, 2.0], "actual": [9.0, np.nan], "surprise_pct": [350.0, np.nan],
                              "after_close": [True, False]}, index=pd.to_datetime(["2023-02-10", "2023-05-12"]))
        return {t: pd.concat([self.inputs.events[t], extra]) for t in tickers if t in self.inputs.events}

    def load(self, guard, out):
        return REAL_LOAD_INPUTS(guard, out, membership_loader=self.membership, download=self.download,
                                earnings_fetcher=self.earnings, pause=0)


def test_loading_requests_nothing_past_dev_end_and_cuts_what_the_sources_return(planted):
    sources = _Sources(planted)
    guard = pc.HoldoutGuard()
    loaded = sources.load(guard, _quiet())
    assert guard.locked and guard.checked and all(day <= pc.DEV_END for day in guard.checked)
    assert len(sources.downloads) == 2                                  # the batch, then the tickers it left empty
    for call in sources.downloads:
        assert call["start"] == ls.PRICE_START and call["end"] == "2023-01-01"     # exclusive: bars to 2022-12-31
        assert call["auto_adjust"] is False and "NEW23" not in call["tickers"]
    assert ls.CALENDAR_TICKER in sources.downloads[0]["tickers"]
    assert sorted(sources.downloads[1]["tickers"]) == [f"X{i:02d}" for i in range(15)] == loaded.no_data
    # Bars, calendar and membership end inside the development period.
    for frame in (loaded.opens, loaded.closes, loaded.adj_closes):
        assert frame.index.max() <= pc.DEV_END and ls.CALENDAR_TICKER not in frame.columns
    assert loaded.snapshots.index.max() <= pc.DEV_END and len(loaded.snapshots) == len(planted.snapshots)
    assert max(ev.index.max() for ev in loaded.events.values()) <= pc.DEV_END
    assert sum(len(ev) for ev in loaded.events.values()) == sum(len(ev) for ev in planted.events.values())
    assert sources.earnings_requests == [(list(planted.closes.columns), ls.EARNINGS_LIMIT)]   # only names with bars
    # What is left is the panel itself.
    pd.testing.assert_frame_equal(loaded.closes, planted.closes, check_freq=False)
    pd.testing.assert_frame_equal(loaded.opens, planted.opens, check_freq=False)
    pd.testing.assert_frame_equal(loaded.adj_closes, planted.adj_closes, check_freq=False)
    assert len(loaded.notes) == 4 and "(400 later rows cut at load)" in loaded.notes[2]
    assert loaded.notes[3] == "tickers dropped because their calendar has a row without a date: 0"
    assert loaded.undated == []


def test_a_calendar_with_an_undated_row_drops_the_ticker_instead_of_hiding_it_in_the_cut(planted):
    """yfinance drops the rows without a date and re-labels the dates, which
    puts every older EPS on the previous quarter's announcement date and
    leaves the oldest row undated.  The undated row is the only symptom."""
    sources = _Sources(planted)
    shifted = ["S003", "S017"]

    def earnings(tickers, limit=None):
        fetched = sources.earnings(tickers, limit=limit)
        for name in shifted:
            ev = fetched[name]
            dates = list(ev.index)
            # what yfinance returns after one row lost its date: every row from there on carries the date of
            # the row before it in time (a quarter early) and the oldest one none
            fetched[name] = ev.set_axis(pd.DatetimeIndex([pd.NaT] + dates[:-1]))
        return fetched

    loaded = ls.load_inputs(pc.HoldoutGuard(), _quiet(), membership_loader=sources.membership,
                            download=sources.download, earnings_fetcher=earnings, pause=0)
    assert loaded.undated == shifted and not set(shifted) & set(loaded.events)
    assert len(loaded.events) == len(planted.events) - 2
    # They are counted on their own line, not among the rows cut at the end of the period ...
    assert "(396 later rows cut at load)" in loaded.notes[2]
    assert loaded.notes[3].startswith("tickers dropped because their calendar has a row without a date: 2 "
                                      "(S003, S017); they count against the earnings coverage")
    # ... and against the earnings coverage: 198 of 200 still passes, the dropped names are never ranked.
    out = _quiet()
    result = ls.run_gate(loaded, out)
    assert not result.weights[shifted].any().any()
    assert "row without a date: 2 (S003, S017)" in out.stream.getvalue()
    assert "tickers with prices and a reported announcement: 198/200 (99.0%)" in out.stream.getvalue()


def test_loading_without_a_calendar_gives_no_verdict(planted):
    sources = _Sources(planted)

    def no_spy(tickers, **kwargs):
        frame = sources.download(tickers, **kwargs)
        frame.loc[:, pd.IndexSlice[:, ls.CALENDAR_TICKER]] = np.nan
        return frame

    with pytest.raises(SystemExit, match="no session calendar"):
        ls.load_inputs(pc.HoldoutGuard(), _quiet(), membership_loader=sources.membership, download=no_spy,
                       earnings_fetcher=sources.earnings, pause=0)


def _run_main(monkeypatch, tmp_path, capsys, inputs, argv):
    # The committed state file records real runs (the gate's, for one). Unless a test sets up its own state file,
    # run against a fresh one kept outside tmp_path, which holds only the script's outputs.
    if Path(pc.STATE_PATH).resolve() == Path(pc.__file__).resolve().with_name("prereg_1208_state.json"):
        fresh = tmp_path.parent / f"{tmp_path.name}-state.json"
        fresh.write_text(json.dumps(pc.initial_state()), encoding="utf-8")
        monkeypatch.setattr(pc, "STATE_PATH", fresh)
    sources = _Sources(inputs)
    monkeypatch.setattr(ls, "load_inputs", sources.load)
    monkeypatch.setattr(ls, "OUT_DIR", tmp_path)
    code = ls.main(argv)
    return code, capsys.readouterr().out, sources


def test_gate_run_prints_the_protocol_first_and_fail_fast_last_and_returns_0(monkeypatch, tmp_path, capsys, flat,
                                                                              flat_result):
    code, text, sources = _run_main(monkeypatch, tmp_path, capsys, flat, ["--stage", "gate"])
    lines = text.splitlines()
    assert code == 0
    assert lines[0].startswith("== Pre-registered protocol: study 1")
    assert lines[-1].startswith("VERDICT: FAIL-FAST (gross spread paper")
    assert sum(line.startswith("VERDICT:") for line in lines) == 1
    assert len(text.encode("utf-8")) < pc.BODY_LIMIT
    # The protocol (rules, open constants, state, provenance) comes before any data line.
    first_data = next(i for i, line in enumerate(lines) if line.startswith("requesting Yahoo"))
    header = "\n".join(lines[:first_data])
    for needle in ("GATE-PASS iff", "NW_LAGS = 4", "MIN_RANKED = 100", "study1: dev_pass_run -, holdout_run -",
                   "commit ", "T_MIN 2.4", "N_TRIALS 14", "development: locked",
                   "MIN_EARNINGS_COVERAGE = 95%", "at least 0.55 in 2008, 0.85 in 2022",
                   f"fingerprint of these values: {pc.constants_fingerprint(ls.CONSTANTS)}",
                   "records no earlier gate run"):
        assert needle in header, needle
    # What is measured is named as it is: the registered enter-20/leave-30 books, not pure quintiles.
    assert "gross spread of the registered sue_consensus books" in header and "quintiles and nothing" not in header
    assert "== Gate: gross spread of the registered books (enter 20%, leave beyond 30%)" in text
    assert "FAIL-FAST: the simulator (--stage net) is not written" in text
    assert all(call["end"] == "2023-01-01" for call in sources.downloads)
    # The same numbers as the direct run on the same panel.
    assert f"{100 * flat_result.summary['paper']['spread']:+.2f}" in lines[-1]
    written = sorted(p.name for p in tmp_path.iterdir())
    assert written == ["ls_sue_gate_books_econ.csv", "ls_sue_gate_books_paper.csv", "ls_sue_gate_coverage.csv",
                       "ls_sue_gate_largest_moves.csv", "ls_sue_gate_periods.csv", "ls_sue_gate_report.txt",
                       "ls_sue_gate_tickers_without_data.txt"]
    # The report holds the same text, verdict included, and nothing follows the verdict on either stream.
    report = (tmp_path / "ls_sue_gate_report.txt").read_text(encoding="utf-8").splitlines()
    assert report[-1] == lines[-1] and report[0] == lines[0] and len(report) >= len(lines)
    assert lines[-2].startswith(f"  to record before anything else is dispatched, in {pc.STATE_FILE} under study1: "
                                '"gate_run": "')
    assert f'"protocol_fingerprint": "{pc.constants_fingerprint(ls.CONSTANTS)}"' in lines[-2]
    assert (tmp_path / "ls_sue_gate_tickers_without_data.txt").read_text().split() == [f"X{i:02d}" for i in range(15)]
    periods = pd.read_csv(tmp_path / "ls_sue_gate_periods.csv")
    assert len(periods) == len(flat_result.periods) and periods["exit"].max() <= "2022-12-31"


def test_gate_run_on_the_planted_panel_ends_with_gate_pass(monkeypatch, tmp_path, capsys, planted):
    code, text, _ = _run_main(monkeypatch, tmp_path, capsys, planted, ["--stage", "gate"])
    lines = text.splitlines()
    assert code == 0 and lines[-1].startswith("VERDICT: GATE-PASS (") and "needs 5.0, 2.4, 0.60 on both" in lines[-1]
    assert "this is not a PASS of the study" in text
    assert len(text.encode("utf-8")) < pc.BODY_LIMIT
    assert not any(line.startswith("VERDICT: PASS") for line in lines)


def test_stage_net_and_holdout_are_refused_before_anything_is_loaded(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("no data may be loaded")

    monkeypatch.setattr(ls, "load_inputs", forbidden)
    monkeypatch.setattr(ls, "synthetic_inputs", forbidden)
    for argv in (["--stage", "net"], ["--stage", "net", "--holdout"]):
        with pytest.raises(SystemExit) as exc:
            ls.main(argv)
        message = str(exc.value)
        assert "--stage net is not written" in message and "only after --stage gate has printed GATE-PASS" in message
    with pytest.raises(SystemExit) as exc:
        ls.main(["--stage", "gate", "--holdout"])
    assert str(exc.value).startswith("HOLDOUT REFUSED") and "2022-12-31" in str(exc.value)
    with pytest.raises(SystemExit) as exc:
        ls.main([])                                       # a stage must be chosen
    assert exc.value.code == 2


def test_selftest_runs_the_whole_gate_offline_with_the_verdict_last(monkeypatch, tmp_path, capsys):
    def forbidden(*args, **kwargs):
        raise AssertionError("the selftest must not touch the network")

    monkeypatch.setattr(ls, "load_inputs", forbidden)
    monkeypatch.setattr(pc, "yahoo_daily", forbidden)
    monkeypatch.setattr(ls, "fetch_earnings", forbidden)
    monkeypatch.setattr(ls, "load_sp500_membership", forbidden)
    monkeypatch.setattr(ls, "OUT_DIR", tmp_path)
    assert ls.main(["--selftest"]) == 0
    text = capsys.readouterr().out
    lines = text.splitlines()
    assert lines[0].startswith("SELFTEST: synthetic data")
    assert lines[1].startswith("== Pre-registered protocol")
    assert lines[-1] == "VERDICT: SELFTEST-OK (synthetic data, not a research result)"
    assert len(text.encode("utf-8")) < pc.BODY_LIMIT
    assert sum(line.startswith("  ok  ") for line in lines) == 6
    assert not any(line.startswith("  FAIL") for line in lines)
    assert (tmp_path / "ls_sue_selftest_report.txt").exists()


def test_selftest_fails_loudly_when_the_planted_spread_is_not_recovered(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(ls, "OUT_DIR", tmp_path)
    monkeypatch.setattr(ls, "SELFTEST_TOLERANCE", 1e-6)    # sampling noise alone misses this
    with pytest.raises(SystemExit, match="SELFTEST FAILED"):
        ls.main(["--selftest"])
    assert "VERDICT:" not in capsys.readouterr().out


# ----------------------------------------------------------------------
# The net stage's open values, reruns of the gate, the report file
# ----------------------------------------------------------------------

def test_the_gate_header_fixes_every_open_value_of_the_net_stage_before_any_data(monkeypatch, tmp_path, capsys, flat):
    """The gate is the study's first printed return; the pre-registration
    lets no value be chosen after that, the net stage's included."""
    code, text, _ = _run_main(monkeypatch, tmp_path, capsys, flat, ["--stage", "gate"])
    lines = text.splitlines()
    header = lines[:next(i for i, line in enumerate(lines) if line.startswith("requesting Yahoo"))]
    assert code == 0 and len(ls.NET_CONSTANTS) >= 15 and all(name.startswith("NET_") for name in ls.NET_CONSTANTS)
    for name, value in ls.NET_CONSTANTS.items():
        assert ls.CONSTANTS[name] == value
        assert f"    {name} = {value}" in header, name            # a key line, whole, before anything is requested
    assert any("its open values are fixed below all the same (NET_*)" in line for line in header)
    # Every choice a reader of the gate's returns could otherwise still make is pinned.
    pinned = {
        "NET_SERIES": ("non-overlapping 5-session returns on equity", "x 50.4, arithmetic", "median Newey-West t (4 lags)",
                       "on both bases"),
        "NET_SIZING": ("starts at 100,000 and compounds", "80% of equity / names in the short leg", "dollar neutral"),
        "NET_WHOLE_SHARES": ("floor(target / price + 0.5)", "unadjusted T+1 open", "exceeds 1.5 x its target",
                             "not replaced", "not redistributed"),
        "NET_COST": ("15 bp (stress 30) of every dollar traded", "first entry included"),
        "NET_BORROW": ("0.30% a year (stress 1.0%)", "previous close", "calendar day / 360"),
        "NET_ALPHA": ("5-session net return on SPY's return", "intercept x 50.4", "4 lags"),
        "NET_DRAWDOWN": ("every session's close", "WORST of the 5 books"),
        "NET_SUBPERIODS": ("entry date", "> 0 on both bases"),
        "NET_SURVIVOR_A": ("not members at the last snapshot of y", "no Yahoo bars", "first snapshot in force",
                           "0.8 x a x 35%"),
        "NET_STRESS": ("30 bp, 1.0% and the survivor deduction applied together",),
        "NET_PLACEBO": ("200", "permuted among the names ranked that day", "GROSS return on equity",
                        "99th percentile (linear interpolation)"),
        "NET_STALE": ("4th reported announcement before the one in force", "below 50% of the main cell's"),
        "NET_DECILE": ("top and bottom 10% enter", "leaves beyond 15%"),
        "NET_SEASONAL": ("four announcements earlier", "previous 8 such differences (at least 6, lagged one)"),
        "NET_REVERSAL": ("-(Close[T] / Close[T-5] - 1)", "COST_MODEL_SUSPECT"),
        "NET_NON_MAIN": ("cannot produce a PASS", "x 4 cells"),
        "NET_HOLDOUT": ("on or after 2023-01-01", ">= 1.5 points", "alpha > 0"),
        "NET_VERDICT_WORDS": ("PASS or FAIL",),
    }
    assert set(pinned) <= set(ls.NET_CONSTANTS)
    for name, pieces in pinned.items():
        for piece in pieces:
            assert piece in ls.NET_CONSTANTS[name], (name, piece)
    # The numbers the pre-registration does state, as the net stage will read them.
    assert (ls.EQUITY, ls.LEG_GROSS, ls.COST_BPS, ls.STRESS_COST_BPS) == (100_000.0, 0.80, 15.0, 30.0)
    assert (ls.BORROW_FEE, ls.STRESS_BORROW_FEE, ls.SHORT_SKIP_MULTIPLE) == (0.0030, 0.010, 1.5)
    assert (ls.NET_MIN_RETURN, ls.NET_MIN_ALPHA, ls.NET_MAX_DRAWDOWN, ls.SURVIVOR_PREMIUM) == (0.03, 0.02, 0.15, 0.35)
    assert (ls.PLACEBO_SHUFFLES, ls.PLACEBO_PERCENTILE, ls.STALE_QUARTERS, ls.STALE_MAX_SHARE) == (200, 99, 4, 0.5)
    assert ls.HOLDOUT_MIN_NET == 0.015 and ls.NET_CELLS == 4
    assert any("net return >= 3.0 points of equity a year with t >= 2.4" in line and "alpha against SPY >= 2.0 points"
               in line and "maximum drawdown <= 15%" in line for line in header)
    # They are part of the fingerprint the header prints: a later change of any of them shows.
    changed = dict(ls.CONSTANTS, NET_DRAWDOWN=ls.CONSTANTS["NET_DRAWDOWN"].replace("WORST", "mean"))
    assert pc.constants_fingerprint(changed) != pc.constants_fingerprint(ls.CONSTANTS)
    assert f"  fingerprint of these values: {pc.constants_fingerprint(ls.CONSTANTS)} " in "\n".join(header)
    # The longer header still leaves the body within the budget, and no detail was dropped for it.
    assert len(text.encode("utf-8")) < pc.BODY_LIMIT - 10_000 and "[output budget reached" not in text


def test_a_gate_run_says_whether_the_gate_already_ran_and_what_to_record(monkeypatch, tmp_path, capsys, flat):
    top, end = ls.gate_record_lines({"dev_pass_run": "", "holdout_run": ""}, "")
    assert "records no earlier gate run" in top and '"gate_run": "<this run id>"' in end
    # A state file that already records a gate run: this run is a rerun and says so before any data.
    state = pc.initial_state()
    state["studies"]["study1"].update(gate_run="4000", protocol_fingerprint=pc.constants_fingerprint(ls.CONSTANTS))
    path = tmp_path / "state.json"
    path.write_text(json.dumps(pc.validate_state(state)), encoding="utf-8")
    monkeypatch.setattr(pc, "STATE_PATH", path)
    monkeypatch.setenv("GITHUB_RUN_ID", "4711")
    code, text, _ = _run_main(monkeypatch, tmp_path / "out", capsys, flat, ["--stage", "gate"])
    lines = text.splitlines()
    header = "\n".join(lines[:next(i for i, line in enumerate(lines) if line.startswith("requesting Yahoo"))])
    assert code == 0 and lines[-1].startswith("VERDICT: FAIL-FAST")
    assert "RERUN OF THE GATE: research/prereg_1208_state.json records that the gate printed its returns in run 4000" \
        in header
    assert "N_TRIALS goes from 14 to 15" in header and "records no earlier gate run" not in header
    assert "matches the protocol_fingerprint on record" in header and "gate_run 4000" in header
    assert f'"gate_run": "4711", "protocol_fingerprint": "{pc.constants_fingerprint(ls.CONSTANTS)}"' in lines[-2]
    # A fixed value that changed since the recorded run is called out in the header.
    state["studies"]["study1"]["protocol_fingerprint"] = "0123456789abcdef"
    path.write_text(json.dumps(state), encoding="utf-8")
    _, text, _ = _run_main(monkeypatch, tmp_path / "out", capsys, flat, ["--stage", "gate"])
    assert "DIFFERS from the protocol_fingerprint on record, 0123456789abcdef: a fixed value changed" in text


def test_the_verdict_stays_the_last_line_when_the_report_cannot_be_written(monkeypatch, tmp_path, capsys, flat):
    def refuse(path, lines):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(pc.Output, "_write", staticmethod(refuse))
    sources = _Sources(flat)
    monkeypatch.setattr(ls, "load_inputs", sources.load)
    monkeypatch.setattr(ls, "OUT_DIR", tmp_path)
    assert ls.main(["--stage", "gate"]) == 0
    printed = capsys.readouterr()
    lines = printed.out.splitlines()
    assert lines[-1].startswith("VERDICT: FAIL-FAST (gross spread paper")
    assert lines[-2].startswith("report file not written: OSError(28")
    assert sum(line.startswith("VERDICT:") for line in lines) == 1
    assert printed.err == ""                                # the workflow merges both streams into the summary
    assert not (tmp_path / "ls_sue_gate_report.txt").exists()


# ----------------------------------------------------------------------
# Data completeness and single bad prices
# ----------------------------------------------------------------------

def test_price_coverage_floor_follows_the_known_levels_year_by_year(planted):
    assert ls.MIN_PRICE_COVERAGE == {2008: 0.55, 2022: 0.85} and ls.MIN_EARNINGS_COVERAGE == 0.95
    assert ls.min_price_coverage(2008) == 0.55 and ls.min_price_coverage(2022) == 0.85
    assert ls.min_price_coverage(2015) == pytest.approx(0.70) and ls.min_price_coverage(2012) == pytest.approx(0.55 + 0.3 * 4 / 14)
    assert ls.min_price_coverage(2005) == 0.55 and ls.min_price_coverage(2030) == 0.85
    # 45 more members without bars, as if Yahoo had dropped a fifth of the live tickers in this run.  Every year
    # is still far above a flat 50%, and the early years above their floor: the late years give it away.
    ghosts = pd.DataFrame(True, index=planted.snapshots.index, columns=[f"G{i:03d}" for i in range(45)])
    thin = ls.GateInputs(pd.concat([planted.snapshots, ghosts], axis=1), planted.opens, planted.closes,
                         planted.adj_closes, planted.events)
    stream = io.StringIO()
    with pytest.raises(SystemExit, match=r"2022: 0\.79 < 0\.85\); the price download is incomplete") as exc:
        ls.run_gate(thin, pc.Output(stream=stream))
    assert stream.getvalue() == "" and "2008:" not in str(exc.value) and "2015:" not in str(exc.value)
    assert "no verdict" in str(exc.value)


def test_earnings_coverage_below_the_known_level_gives_no_verdict(planted):
    names = sorted(planted.events)
    kept = {name: planted.events[name] for name in names[:186]}          # 93%: the old 90% line would have let it by
    thin = ls.GateInputs(planted.snapshots, planted.opens, planted.closes, planted.adj_closes, kept)
    _run_expecting_no_verdict(thin, "Earnings coverage 93.0%")
    almost = {name: planted.events[name] for name in names[:191]}        # 95.5% is enough
    assert ls.run_gate(ls.GateInputs(planted.snapshots, planted.opens, planted.closes, planted.adj_closes, almost),
                       _quiet()).word in (ls.GATE_PASS, ls.FAIL_FAST)


def test_a_wrong_price_at_a_rebalance_open_is_named_and_the_spread_without_it_is_reported(planted, planted_result):
    """One open that is wrong by a factor of 100 moves the mean spread by
    points a year and leaves the median t alone.  The gate still uses the
    spread as it is; the output must name the ticker and the date and show
    the spread without that return."""
    row = planted_result.periods.query("book == 0").iloc[300]
    weights = planted_result.weights.loc[row["decision"]]
    name = weights.index[weights > 0][0]
    opens = planted.opens.copy()
    opens.loc[row["exit"], name] *= 100.0
    out = _quiet()
    result = ls.run_gate(ls.GateInputs(planted.snapshots, opens, planted.closes, planted.adj_closes, planted.events),
                         out)
    clean = planted_result.summary
    for basis in ls.BASES:
        s = result.summary[basis]
        assert s["spread"] - clean[basis]["spread"] > 0.02            # about three points a year from one price
        assert s["t"] == pytest.approx(clean[basis]["t"], abs=0.5)    # ... which the median t does not see
        assert s["big"] == {1: 1, 2: 1}                               # both lags cross that open, in different books
        assert s["trimmed"][1] == pytest.approx(clean[basis]["spread"], abs=0.001)
        assert s["trimmed"][2] == pytest.approx(clean[basis]["delayed"], abs=0.001)
        assert clean[basis]["big"] == {1: 0, 2: 0}
        assert clean[basis]["trimmed"][1] == pytest.approx(clean[basis]["spread"], abs=1e-12)
    # The four largest moves are that one price, on both bases and both lags, with ticker, leg and entry date.
    head = result.moves.head(4)
    assert set(head["ticker"]) == {name} and set(head["leg"]) == {"long"} and (head["return"] > 50).all()
    assert set(zip(head["basis"], head["lag"])) == {(b, lag) for b in ls.BASES for lag in (1, 2)}
    assert set(head["entry"]) == {row["entry"]} and set(head["book"]) == {0, 4}
    assert list(result.moves.columns) == ["basis", "lag", "book", "ticker", "leg", "entry", "exit", "return"]
    assert len(result.moves) == ls.N_BOOKS * 4 * ls.OUTLIER_SAVED
    text = out.stream.getvalue()
    assert re.search(rf"paper\s+1\s+0\s+{name}\s+long\s+{row['entry']:%Y-%m-%d}\s+\+\d{{4,}}\.\d%", text)
    # The same open starts the next period too: the fall back from it is listed right below, by name.
    assert re.search(rf"paper\s+1\s+0\s+{name}\s+long\s+\d{{4}}-\d\d-\d\d\s+-99\.\d%", text)
    assert "T+1: 1 such returns, spread without them" in text and "the gate uses every return as it is" in text
    # The decision reads the spread with the bad price in it, as registered.
    paper_spread = next(c for c in result.checks if c["basis"] == "paper" and c["what"] == "spread")
    assert paper_spread["value"] == result.summary["paper"]["spread"] and result.word == ls.GATE_PASS


# ----------------------------------------------------------------------
# Timing on a panel whose legs turn over at every decision
# ----------------------------------------------------------------------

@pytest.fixture(scope="module")
def turning(planted):
    """The planted prices with surprises that are continuous and independent
    from quarter to quarter: no SUE sits at the clip, so every announcement
    moves the ranking and the 20% / 30% rule works at each decision.  (On the
    planted panel the two legs are the same 40 names from 2008 on, and a
    signal that read a few days ahead would pick the same names.)"""
    rng = np.random.default_rng(3)
    events = {}
    for name, ev in planted.events.items():
        ev = ev.copy()
        ev["estimate"] = 2.0
        ev["actual"] = 2.0 + rng.normal(0.0, 0.05, size=len(ev))
        events[name] = ev
    return ls.GateInputs(planted.snapshots, planted.opens, planted.closes, planted.adj_closes, events)


@pytest.fixture(scope="module")
def turning_weights(turning):
    return ls.target_weights(turning)


TURNING_CUTS = ["2010-03-15", "2016-07-01", "2022-06-30"]


def test_the_turning_panel_changes_its_legs_and_uses_the_exit_buffer(turning):
    d = ls.decide(turning)
    assert float((d.sue.abs() >= ls.SUE_CLIP).sum().sum()) / float(d.sue.notna().sum().sum()) < 0.01
    for book in d.books:
        # The synthetic announcements fall on 76 of every 91 days, so a few 5-session windows bring none and
        # leave the legs as they were; 84% to 92% of the decisions change both legs.
        changed = (book.long[1:] != book.long[:-1]).any(axis=1)
        assert changed.mean() > 0.75 and (book.short[1:] != book.short[:-1]).any(axis=1).mean() > 0.75
        n_in = book.ranked * ls.ENTER_PCT // 100
        n_out = book.ranked * ls.EXIT_PCT // 100
        held = book.long.sum(axis=1)
        assert (held >= n_in).all() and (held <= n_out).all()
        assert (held > n_in).mean() > 0.9                      # names kept between the 20% and the 30% line
        assert ls.traded_notional(book.long) > 0.1 and ls.traded_notional(book.short) > 0.1


@pytest.mark.parametrize("day", TURNING_CUTS)
def test_truncating_the_turning_panel_leaves_all_earlier_weights_unchanged(turning, turning_weights, day):
    cut = turning.truncated(day)
    assert max(ev.index.max() for ev in cut.events.values()) <= pd.Timestamp(day)
    weights = ls.target_weights(cut)
    full = turning_weights.loc[:pd.Timestamp(day)]
    assert len(weights) == len(full) > 400
    pd.testing.assert_frame_equal(weights, full, check_exact=True)
    # The weights compared here are not constants: the last decisions before the cut differ from one another.
    assert not full.iloc[-1].equals(full.iloc[-1 - ls.REBALANCE_EVERY])


def test_changing_the_future_of_the_turning_panel_does_not_change_earlier_weights(turning, turning_weights):
    day = pd.Timestamp("2014-05-30")
    rng = np.random.default_rng(5)
    after = turning.closes.index > day
    noise = pd.DataFrame(np.exp(rng.normal(0, 0.3, size=turning.closes.shape)), index=turning.closes.index,
                         columns=turning.closes.columns)

    def scramble(frame):
        return frame.where(pd.Series(~after, index=frame.index), frame * noise, axis=0)

    events = {}
    for name, ev in turning.events.items():
        ev = ev.copy()
        later = ev.index > day
        ev.loc[later, "actual"] = 2.0 + rng.normal(0, 0.3, size=int(later.sum()))
        events[name] = ev
    other = ls.GateInputs(turning.snapshots, scramble(turning.opens), scramble(turning.closes),
                          scramble(turning.adj_closes), events)
    weights = ls.target_weights(other)
    pd.testing.assert_frame_equal(weights.loc[:day], turning_weights.loc[:day], check_exact=True)
    assert not weights.loc[day + pd.Timedelta(days=120):].equals(turning_weights.loc[day + pd.Timedelta(days=120):])


def test_the_turning_panel_catches_a_signal_that_knows_announcements_three_days_early(turning, planted, monkeypatch):
    """The leak the planted panel cannot see: the ranking at T reads the
    announcements of the next three calendar days.  Nothing is shifted as a
    whole, so no value turns into a gap at the end of the truncated data; the
    weights differ only because other names are picked."""
    real = ls.signal_panels

    def early(events, sessions, columns):
        moved = {name: ev.set_axis(ev.index - pd.Timedelta(days=3)) for name, ev in events.items()}
        return real(moved, sessions, columns)

    monkeypatch.setattr(ls, "signal_panels", early)
    full = ls.target_weights(turning)
    caught = []
    for day in TURNING_CUTS:
        cut = ls.target_weights(turning.truncated(day))
        caught.append(not cut.equals(full.loc[:pd.Timestamp(day)]))
        assert cut.iloc[:-ls.REBALANCE_EVERY].equals(full.loc[:pd.Timestamp(day)].iloc[:-ls.REBALANCE_EVERY])
    assert all(caught)
    # The run's own self-check sees it too on this panel ...
    with pytest.raises(SystemExit, match="Look-ahead self-check failed"):
        ls.lookahead_check(turning, ls.decide(turning))
    # ... while on the planted panel the same leak picks the same 40 names and passes unseen.
    planted_full = ls.target_weights(planted)
    day = pd.Timestamp(TURNING_CUTS[1])
    assert ls.target_weights(planted.truncated(day)).equals(planted_full.loc[:day])


# ----------------------------------------------------------------------
# Repository rules
# ----------------------------------------------------------------------

def test_new_scripts_carry_no_override_example_no_local_path_and_no_secret():
    for name in ("ls_sue_study.py", "prereg_common.py", "prereg_1208_state.json"):
        text = (ROOT / "research" / name).read_text(encoding="utf-8")
        assert not re.search(r"--override '(\{.*?\})'", text), name      # tests/test_strategy_config.py scans for it
        assert "/Users/" not in text and "/home/" not in text and "/tmp" not in text, name
        assert "EDGAR_USER_AGENT" not in text and not re.search(r"[\w.]+@[\w.]+\.\w+", text), name
