"""research/prereg_common.py: the holdout guard, the state file, the statistics
and the output budget of the 2026-12-08 pre-registration (offline, synthetic)."""

import datetime
import io
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from research import prereg_common as pc


# ----------------------------------------------------------------------
# HoldoutGuard
# ----------------------------------------------------------------------

def test_guard_is_locked_by_default_and_refuses_out_of_range_dates():
    guard = pc.HoldoutGuard()
    assert guard.locked and guard.limit == pc.DEV_END == pd.Timestamp("2022-12-31")
    assert guard.check("2022-12-31") == pd.Timestamp("2022-12-31")
    assert guard.check(pd.Timestamp("2015-06-30 16:00")) == pd.Timestamp("2015-06-30")
    for bad in (None, "2023-01-01", pd.Timestamp("2026-12-08"), datetime.date(2023, 1, 3),
                pd.Timestamp("2023-01-01 00:00", tz="America/New_York")):
        with pytest.raises(pc.HoldoutViolation):
            guard.check(bad)
    # Only the dates that were let through are on record.
    assert guard.checked == [pd.Timestamp("2022-12-31"), pd.Timestamp("2015-06-30")]


def test_guard_has_no_public_way_to_unlock():
    guard = pc.HoldoutGuard()
    with pytest.raises(pc.HoldoutViolation):
        guard._unlock(object())
    assert guard.locked
    assert not [name for name in dir(guard) if "unlock" in name.lower() and not name.startswith("_")]
    with pytest.raises(AttributeError):
        guard.locked = False
    with pytest.raises(AttributeError):
        guard.limit = None


def test_clip_cuts_what_the_source_could_not():
    guard = pc.HoldoutGuard()
    idx = pd.DatetimeIndex([pd.Timestamp("2022-12-29"), pd.Timestamp("2022-12-31 16:05"),
                            pd.Timestamp("2023-01-03"), pd.Timestamp("2024-05-01")])
    frame = pd.DataFrame({"a": [1, 2, 3, 4]}, index=idx)
    assert guard.clip(frame)["a"].tolist() == [1, 2]
    assert guard.clip(frame["a"]).tolist() == [1, 2]
    assert list(guard.clip(idx)) == list(idx[:2])
    aware = frame.copy()
    aware.index = aware.index.tz_localize("America/New_York")
    assert guard.clip(aware)["a"].tolist() == [1, 2]
    events = {"AAA": frame, "BBB": frame.iloc[2:]}
    cut = guard.clip(events)
    assert cut["AAA"]["a"].tolist() == [1, 2] and cut["BBB"].empty
    table = pd.DataFrame({"ticker": list("wxyz"), "start": ["2001-01-02", "2023-02-01", None, "2022-12-31"]})
    assert guard.clip(table, column="start")["ticker"].tolist() == ["w", "z"]
    with pytest.raises(TypeError):
        guard.clip(pd.DataFrame({"a": [1]}))
    with pytest.raises(TypeError):
        guard.clip([1, 2, 3])


def test_censor_blanks_end_dates_in_the_holdout():
    guard = pc.HoldoutGuard()
    ends = pd.Series(["2019-03-01", "2022-12-31", "2023-01-01", "2025-07-15", None])
    out = guard.censor(ends)
    assert out.iloc[:2].tolist() == [pd.Timestamp("2019-03-01"), pd.Timestamp("2022-12-31")]
    assert out.iloc[2:].isna().all()


# ----------------------------------------------------------------------
# The holdout path
# ----------------------------------------------------------------------

def _state_file(tmp_path, **changes):
    state = pc.initial_state()
    for study, fields in changes.items():
        state["studies"][study].update(fields)
    path = tmp_path / "state.json"
    path.write_text(json.dumps(state), encoding="utf-8")
    return path


class _Study:
    """A study of the registered shape: every dated request goes through
    ``guard.check`` before it is built; ``--holdout`` recomputes development
    first and only then asks for the later data."""

    def __init__(self, verdict, fingerprint=""):
        self.guard = pc.HoldoutGuard()
        self.verdict, self.fingerprint = verdict, fingerprint
        self.requests = []
        self.developed = 0

    def fetch(self, end):
        end = self.guard.check(end)
        self.requests.append(end)          # the request exists only from here on

    def develop(self, guard):
        assert guard is self.guard and guard.locked
        self.developed += 1
        self.fetch(pc.DEV_END)
        return pc.DevOutcome(self.verdict, self.fingerprint, payload={"net": 0.01})

    def run_holdout(self, study, path, run_id="222"):
        outcome = pc.open_holdout(self.guard, study, self.develop, state_path=path, run_id=run_id)
        self.fetch(None)                   # 2023 to the latest session
        return outcome


@pytest.mark.parametrize("verdict", ["FAIL", "FAIL-FAST", "UNTESTABLE", "GATE-PASS", "pass", ""])
def test_holdout_with_a_development_result_that_is_not_pass_builds_no_request_beyond_dev_end(tmp_path, verdict):
    study = _Study(verdict)
    path = _state_file(tmp_path, study1={"dev_pass_run": "111"})
    with pytest.raises(pc.HoldoutRefused) as exc:
        study.run_holdout("study1", path)
    assert isinstance(exc.value, SystemExit)
    assert str(exc.value).startswith("HOLDOUT REFUSED")
    assert study.developed == 1
    assert study.requests == [pc.DEV_END]
    assert all(end is not None and end <= pc.DEV_END for end in study.requests)
    # The guard is still locked: a later request could not be built either.
    assert study.guard.locked
    with pytest.raises(pc.HoldoutViolation):
        study.fetch(None)
    with pytest.raises(pc.HoldoutViolation):
        study.fetch("2026-11-30")
    assert study.requests == [pc.DEV_END]


def test_holdout_opens_after_a_recomputed_pass_with_a_committed_pass_and_no_earlier_holdout(tmp_path):
    study = _Study("PASS")
    path = _state_file(tmp_path, study1={"dev_pass_run": "111"})
    outcome = study.run_holdout("study1", path)
    assert outcome.verdict == "PASS" and outcome.payload == {"net": 0.01}
    assert not study.guard.locked and study.guard.limit is None
    assert study.requests == [pc.DEV_END, None]
    frame = pd.DataFrame({"a": [1, 2]}, index=pd.to_datetime(["2022-06-01", "2024-06-01"]))
    assert study.guard.clip(frame) is frame
    assert study.guard.check("2026-11-30") == pd.Timestamp("2026-11-30")


@pytest.mark.parametrize("fields, reason", [
    ({}, "no development PASS"),                                             # nothing committed yet
    ({"dev_pass_run": "111", "holdout_run": "150"}, "already opened"),       # the holdout opens once
    ({"dev_pass_run": "222"}, "is this run"),
])
def test_holdout_is_refused_by_the_state_file_before_anything_is_recomputed(tmp_path, fields, reason):
    study = _Study("PASS")
    path = _state_file(tmp_path, study1=fields)
    with pytest.raises(pc.HoldoutRefused, match=reason):
        study.run_holdout("study1", path)
    assert study.developed == 0 and study.requests == [] and study.guard.locked


def test_holdout_is_refused_outside_actions(tmp_path, monkeypatch):
    monkeypatch.delenv("GITHUB_RUN_ID", raising=False)
    study = _Study("PASS")
    path = _state_file(tmp_path, study1={"dev_pass_run": "111"})
    with pytest.raises(pc.HoldoutRefused, match="not an Actions run"):
        pc.open_holdout(study.guard, "study1", study.develop, state_path=path)
    assert study.developed == 0 and study.guard.locked
    monkeypatch.setenv("GITHUB_RUN_ID", "333")
    pc.open_holdout(study.guard, "study1", study.develop, state_path=path)
    assert not study.guard.locked


def test_holdout_of_a_panel_study_needs_the_recorded_fingerprint(tmp_path):
    recorded = {"dev_pass_run": "111", "panel_fingerprint": "abc123"}
    path = _state_file(tmp_path, study2=recorded)
    changed = _Study("PASS", fingerprint="abc124")
    with pytest.raises(pc.HoldoutRefused, match="fingerprint"):
        changed.run_holdout("study2", path)
    assert changed.guard.locked and changed.requests == [pc.DEV_END]
    same = _Study("PASS", fingerprint="abc123")
    same.run_holdout("study2", path)
    assert not same.guard.locked
    # Study 1 has no panel: a fingerprint is neither recorded nor compared.
    plain = _Study("PASS", fingerprint="whatever")
    plain.run_holdout("study1", _state_file(tmp_path, study1={"dev_pass_run": "111"}))
    assert not plain.guard.locked


RESEARCH_REF = "owner/repo/.github/workflows/research.yml@refs/heads/research/alpha-1208"


@pytest.mark.parametrize("attempt", ["2", "3", 2, "", "x"])
def test_holdout_is_refused_in_a_rerun_of_the_same_run(tmp_path, attempt):
    """A re-run of a holdout run (same run id, attempt 2) would print the
    holdout a second time while the state file still shows no holdout run."""
    study = _Study("PASS")
    path = _state_file(tmp_path, study1={"dev_pass_run": "111"})
    with pytest.raises(pc.HoldoutRefused, match="first attempt of a run only") as exc:
        pc.open_holdout(study.guard, "study1", study.develop, state_path=path, run_id="222", run_attempt=attempt)
    assert str(exc.value).startswith("HOLDOUT REFUSED") and "Do not dispatch again" in str(exc.value)
    assert study.developed == 0 and study.requests == [] and study.guard.locked
    # the first attempt of the same run is let in
    pc.open_holdout(study.guard, "study1", study.develop, state_path=path, run_id="222", run_attempt="1")
    assert not study.guard.locked


def test_run_attempt_is_read_from_the_environment_only_inside_the_research_workflow(tmp_path, monkeypatch):
    path = _state_file(tmp_path, study1={"dev_pass_run": "111"})
    monkeypatch.setenv("GITHUB_RUN_ID", "222")
    # the research workflow, second attempt: refused before anything is recomputed
    monkeypatch.setenv("GITHUB_WORKFLOW_REF", RESEARCH_REF)
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "2")
    assert pc.run_attempt_of() == 2
    study = _Study("PASS")
    with pytest.raises(pc.HoldoutRefused, match="attempt 2"):
        pc.open_holdout(study.guard, "study1", study.develop, state_path=path)
    assert study.developed == 0 and study.guard.locked
    # ... and an attempt that cannot be read is not taken for the first one
    monkeypatch.delenv("GITHUB_RUN_ATTEMPT")
    assert pc.run_attempt_of() == 0
    with pytest.raises(pc.HoldoutRefused, match=r"attempt \(unknown\)"):
        pc.open_holdout(study.guard, "study1", study.develop, state_path=path)
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    assert pc.run_attempt_of() == 1
    pc.open_holdout(study.guard, "study1", study.develop, state_path=path)
    assert not study.guard.locked
    # Another workflow (the unit tests, re-run after a flaky failure): its attempt says nothing about a study.
    monkeypatch.setenv("GITHUB_WORKFLOW_REF", "owner/repo/.github/workflows/tests.yml@refs/pull/7/merge")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "2")
    assert pc.run_attempt_of() == 1 and pc.run_attempt_of("2") == 2
    other = _Study("PASS")
    pc.open_holdout(other.guard, "study1", other.develop, state_path=path)
    assert not other.guard.locked
    # The workflow the check is tied to is the one in the repository.
    root = Path(__file__).resolve().parents[1]
    assert (root / pc.RESEARCH_WORKFLOW_FILE).is_file()


def test_holdout_compares_the_fingerprint_of_the_fixed_values_with_the_record(tmp_path):
    values = {"NW_LAGS": 4, "BOOT_BLOCK": 10}
    fingerprint = pc.constants_fingerprint(values)
    recorded = _state_file(tmp_path, study1={"dev_pass_run": "111", "protocol_fingerprint": fingerprint})
    changed = _Study("PASS")
    with pytest.raises(pc.HoldoutRefused, match="a value changed after a return was printed"):
        pc.open_holdout(changed.guard, "study1", changed.develop, state_path=recorded, run_id="222",
                        protocol=pc.constants_fingerprint({"NW_LAGS": 5, "BOOT_BLOCK": 10}))
    assert changed.developed == 0 and changed.guard.locked
    same = _Study("PASS")
    pc.open_holdout(same.guard, "study1", same.develop, state_path=recorded, run_id="222", protocol=fingerprint)
    assert not same.guard.locked
    # Nothing on record, or nothing handed in: there is nothing to compare.
    for path, protocol in ((_state_file(tmp_path, study1={"dev_pass_run": "111"}), fingerprint), (recorded, None)):
        study = _Study("PASS")
        pc.open_holdout(study.guard, "study1", study.develop, state_path=path, run_id="222", protocol=protocol)
        assert not study.guard.locked


def test_holdout_rejects_misuse(tmp_path):
    path = _state_file(tmp_path, study1={"dev_pass_run": "111"})
    guard = pc.HoldoutGuard()
    with pytest.raises(ValueError):
        pc.open_holdout(guard, "study9", lambda g: pc.DevOutcome("PASS"), state_path=path, run_id="5")
    with pytest.raises(TypeError):
        pc.open_holdout(guard, "study1", lambda g: "PASS", state_path=path, run_id="5")
    assert guard.locked
    pc.open_holdout(guard, "study1", lambda g: pc.DevOutcome("PASS"), state_path=path, run_id="5")
    with pytest.raises(pc.HoldoutViolation):      # a second opening in the same process
        pc.open_holdout(guard, "study1", lambda g: pc.DevOutcome("PASS"), state_path=path, run_id="5")


# ----------------------------------------------------------------------
# State file
# ----------------------------------------------------------------------

def test_committed_state_is_valid_whatever_stage_the_studies_have_reached():
    """The protocol itself changes this file (the census fingerprint, a
    development PASS run, the holdout run), so the committed file is not
    compared with the initial state: it must have the registered shape."""
    state = pc.load_state()
    assert pc.validate_state(state) is state
    assert set(state["studies"]) == set(pc.STUDIES)
    for name in pc.STUDIES:
        entry = pc.study_state(state, name)
        assert entry["holdout_run"] == "" or entry["holdout_run"] != entry["dev_pass_run"]
        assert ("panel_fingerprint" in entry) == (name in pc.FINGERPRINT_STUDIES)
    assert pc.T_MIN == 2.4 and pc.N_TRIALS == 14


def test_initial_state_has_nothing_recorded_and_is_valid():
    state = pc.initial_state()
    assert pc.validate_state(state) is state
    for name in pc.STUDIES:
        entry = pc.study_state(state, name)
        assert set(entry) == {"dev_pass_run", "holdout_run"} | ({"panel_fingerprint"} if name in pc.FINGERPRINT_STUDIES
                                                                 else set())
        assert not any(entry.values())


def test_state_may_record_the_gate_run_and_the_protocol_fingerprint():
    state = pc.initial_state()
    state["studies"]["study1"].update(gate_run="39", protocol_fingerprint="0123456789abcdef", dev_pass_run="40",
                                      holdout_run="41")
    state["studies"]["study2"].update(protocol_fingerprint="00ff")
    assert pc.validate_state(state) is state
    for mutate in (
        lambda s: s["studies"]["study2"].update(gate_run="39"),                  # only study 1 has a gate
        lambda s: s["studies"]["study1"].update(gate_run="gate-39"),
        lambda s: s["studies"]["study1"].update(gate_run=39),
        lambda s: s["studies"]["study1"].update(gate_run="40"),                  # the gate is not the development run
        lambda s: s["studies"]["study1"].update(gate_run="41"),                  # ... nor the holdout run
        lambda s: s["studies"]["study1"].update(protocol_fingerprint="XYZ"),
        lambda s: s["studies"]["study3"].update(protocol_fingerprint=None),
        lambda s: s["studies"]["study1"].update(note="x"),
    ):
        bad = json.loads(json.dumps(state))
        mutate(bad)
        with pytest.raises(ValueError):
            pc.validate_state(bad)


@pytest.mark.parametrize("mutate", [
    lambda s: s.update(schema=2),
    lambda s: s.update(prereg="docs/other.md"),
    lambda s: s.update(note="x"),
    lambda s: s["studies"].pop("study3"),
    lambda s: s["studies"]["study1"].update(dev_pass_run=123),
    lambda s: s["studies"]["study1"].update(dev_pass_run="run-123"),
    lambda s: s["studies"]["study1"].update(holdout_run="5"),                       # holdout without a PASS
    lambda s: s["studies"]["study1"].update(dev_pass_run="5", holdout_run="5"),
    lambda s: s["studies"]["study1"].update(panel_fingerprint=""),                  # not a panel study
    lambda s: s["studies"]["study2"].update(dev_pass_run="5"),                      # PASS without a census fingerprint
    lambda s: s["studies"]["study2"].update(panel_fingerprint="XYZ"),
    lambda s: s["studies"]["study3"].pop("panel_fingerprint"),
])
def test_state_validation_rejects_anything_but_the_registered_shape(mutate):
    state = pc.initial_state()
    mutate(state)
    with pytest.raises(ValueError):
        pc.validate_state(state)


def test_state_validation_accepts_the_recorded_stages_and_load_exits_on_a_bad_file(tmp_path):
    ok = pc.initial_state()
    ok["studies"]["study2"].update(panel_fingerprint="0a1b2c", dev_pass_run="41", holdout_run="57")
    ok["studies"]["study1"].update(dev_pass_run="40")
    assert pc.validate_state(ok) is ok
    with pytest.raises(SystemExit, match="unusable"):
        pc.load_state(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(SystemExit, match="unusable"):
        pc.load_state(bad)
    bad.write_text(json.dumps({"schema": 1}), encoding="utf-8")
    with pytest.raises(SystemExit, match="unusable"):
        pc.load_state(bad)


def test_development_run_of_a_panel_study_needs_the_census_fingerprint(tmp_path):
    empty = _state_file(tmp_path)
    with pytest.raises(SystemExit, match="no census panel fingerprint"):
        pc.require_census_fingerprint("study2", "abc123", state_path=empty)
    recorded = _state_file(tmp_path, study2={"panel_fingerprint": "abc123"}, study3={"panel_fingerprint": "abc123"})
    assert pc.require_census_fingerprint("study2", "abc123", state_path=recorded) is None
    assert pc.require_census_fingerprint("study3", "abc123", state_path=recorded) is None
    for other in ("abc124", ""):
        with pytest.raises(SystemExit, match="differs from the census record"):
            pc.require_census_fingerprint("study2", other, state_path=recorded)
    with pytest.raises(ValueError):
        pc.require_census_fingerprint("study1", "abc123", state_path=recorded)


# ----------------------------------------------------------------------
# Newey-West
# ----------------------------------------------------------------------

def _ar1(n, rho, seed, mean=0.0):
    rng = np.random.default_rng(seed)
    e = rng.normal(size=n)
    x = np.empty(n)
    x[0] = e[0]
    for t in range(1, n):
        x[t] = rho * x[t - 1] + e[t]
    return x + mean


def _brute_nw_t(x, lags):
    n = len(x)
    m = sum(x) / n

    def gamma(j):
        return sum((x[t] - m) * (x[t - j] - m) for t in range(j, n)) / n

    lrv = gamma(0) + 2 * sum((1 - j / (lags + 1)) * gamma(j) for j in range(1, lags + 1))
    return m / math.sqrt(lrv / n)


def test_nw_t_without_lags_is_the_plain_t_of_a_mean():
    x = np.random.default_rng(1).normal(0.3, 1.0, size=200)
    assert pc.nw_t(x, lags=0) == pytest.approx(x.mean() / (x.std(ddof=0) / math.sqrt(len(x))), rel=1e-12)


@pytest.mark.parametrize("lags", [1, 3, 4, 7])
def test_nw_t_agrees_with_the_brute_force_bartlett_sum(lags):
    x = _ar1(120, 0.6, seed=lags, mean=0.4)
    assert pc.nw_t(x, lags=lags) == pytest.approx(_brute_nw_t(list(x), lags), rel=1e-10)


def test_nw_t_edge_cases_and_the_automatic_lag_rule():
    x = _ar1(300, 0.5, seed=9, mean=0.2)
    assert pc.nw_auto_lags(100) == 4 and pc.nw_auto_lags(755) == 6 and pc.nw_auto_lags(183) == 4
    assert pc.nw_t(x) == pytest.approx(_brute_nw_t(list(x), pc.nw_auto_lags(300)), rel=1e-10)
    with_gaps = np.concatenate([x[:100], [np.nan, np.inf], x[100:]])
    assert pc.nw_t(with_gaps, lags=4) == pytest.approx(pc.nw_t(x, lags=4), rel=1e-12)
    assert math.isnan(pc.nw_t(x[:11], lags=2))
    assert math.isnan(pc.nw_t(np.full(50, 0.01), lags=2))
    # Positive autocorrelation lowers the t against the naive one.
    assert abs(pc.nw_t(x, lags=6)) < abs(pc.nw_t(x, lags=0))


# ----------------------------------------------------------------------
# Block bootstrap
# ----------------------------------------------------------------------

def test_bootstrap_matches_a_brute_force_resampler_draw_for_draw():
    x = np.random.default_rng(2).normal(size=23)
    n, block, n_boot, seed = len(x), 5, 40, 77
    k = math.ceil(n / block)
    starts = np.random.default_rng(seed).integers(0, n, size=(n_boot, k))
    expected = []
    for b in range(n_boot):
        sample = []
        for s in starts[b]:
            for j in range(block):
                sample.append(x[(int(s) + j) % n])
        expected.append(sum(sample[:n]) / n)
    got = pc.block_bootstrap_means(x, block, n_boot=n_boot, seed=seed)
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-12)


def test_bootstrap_closed_form_cases():
    assert pc.block_bootstrap_ci(np.full(60, 0.02), block=5) == pytest.approx((0.02, 0.02), abs=1e-15)
    # A block as long as the series only rotates it: every resample has the sample mean.
    x = np.random.default_rng(3).normal(0.1, 1.0, size=80)
    lo, hi = pc.block_bootstrap_ci(x, block=80, n_boot=200)
    assert lo == pytest.approx(x.mean(), abs=1e-12) and hi == pytest.approx(x.mean(), abs=1e-12)
    assert pc.block_bootstrap_ci(x, block=500, n_boot=200) == pytest.approx((x.mean(), x.mean()), abs=1e-12)
    assert all(math.isnan(v) for v in pc.block_bootstrap_ci([], block=5))


def test_bootstrap_interval_of_iid_data_is_the_normal_interval():
    x = np.random.default_rng(4).normal(0.05, 1.0, size=600)
    lo, hi = pc.block_bootstrap_ci(x, block=1, n_boot=4000, level=0.95)
    half = 1.96 * x.std(ddof=1) / math.sqrt(len(x))
    assert lo < x.mean() < hi
    assert (hi - lo) / 2 == pytest.approx(half, rel=0.08)
    assert (lo + hi) / 2 == pytest.approx(x.mean(), abs=0.15 * half)
    lo90, hi90 = pc.block_bootstrap_ci(x, block=1, n_boot=4000, level=0.90)
    assert lo < lo90 < hi90 < hi


def test_bootstrap_is_seeded_and_blocks_widen_the_interval_of_autocorrelated_data():
    x = _ar1(2000, 0.7, seed=5)
    a = pc.block_bootstrap_ci(x, block=40, n_boot=1000)
    assert a == pc.block_bootstrap_ci(x, block=40, n_boot=1000)
    assert a != pc.block_bootstrap_ci(x, block=40, n_boot=1000, seed=pc.SEED + 1)
    iid = pc.block_bootstrap_ci(x, block=1, n_boot=1000)
    ratio = (a[1] - a[0]) / (iid[1] - iid[0])
    # The standard error of an AR(1) mean is sqrt((1 + rho) / (1 - rho)) = 2.38 times the iid one.
    assert 1.8 < ratio < 2.7


# ----------------------------------------------------------------------
# Deflated Sharpe, alpha and beta, drawdown
# ----------------------------------------------------------------------

def test_deflated_sharpe_closed_forms():
    x = np.random.default_rng(6).normal(0.002, 0.02, size=750)
    T = len(x)
    sr = x.mean() / x.std(ddof=1)
    e = x - x.mean()
    skew = (e ** 3).mean() / (e ** 2).mean() ** 1.5
    kurt = (e ** 4).mean() / (e ** 2).mean() ** 2
    denom = math.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr ** 2)

    one, sr0_one = pc.deflated_sharpe(x, n_trials=1)
    assert sr0_one == 0.0
    assert one == pytest.approx(stats.norm.cdf(sr * math.sqrt(T - 1) / denom), rel=1e-9)

    g = 0.5772156649015329
    sr0 = math.sqrt(1 / (T - 1)) * ((1 - g) * stats.norm.ppf(1 - 1 / 14) + g * stats.norm.ppf(1 - 1 / (14 * math.e)))
    dsr, got_sr0 = pc.deflated_sharpe(x)                     # the registered n_trials = 14
    assert got_sr0 == pytest.approx(sr0, rel=1e-9)
    assert dsr == pytest.approx(stats.norm.cdf((sr - sr0) * math.sqrt(T - 1) / denom), rel=1e-9)
    assert dsr < one
    assert pc.deflated_sharpe(x, n_trials=15)[0] < dsr      # one more trial deflates further
    assert pc.deflated_sharpe(x, var_trials=4 / (T - 1))[1] == pytest.approx(2 * sr0, rel=1e-9)
    assert all(math.isnan(v) for v in pc.deflated_sharpe(np.full(100, 0.01)))
    assert all(math.isnan(v) for v in pc.deflated_sharpe([0.01, 0.02]))


def _brute_alpha_t(y, x, lags):
    n = len(y)
    X = np.column_stack([np.ones(n), x])
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ coef
    S = np.zeros((2, 2))
    for t in range(n):
        for s in range(n):
            lag = abs(t - s)
            if lag <= lags:
                S += (1 - lag / (lags + 1)) * resid[t] * resid[s] * np.outer(X[t], X[s])
    bread = np.linalg.inv(X.T @ X)
    cov = bread @ S @ bread
    return coef[0], coef[1], coef[0] / math.sqrt(cov[0, 0])


@pytest.mark.parametrize("lags", [0, 2, 5])
def test_alpha_beta_agrees_with_the_brute_force_sandwich(lags):
    rng = np.random.default_rng(7)
    x = _ar1(90, 0.3, seed=70) * 0.01
    y = 0.0005 + 0.8 * x + _ar1(90, 0.5, seed=71) * 0.004
    alpha, beta, t = pc.alpha_beta(y, x, lags=lags)
    b_alpha, b_beta, b_t = _brute_alpha_t(y, x, lags)
    assert alpha == pytest.approx(b_alpha, rel=1e-9)
    assert beta == pytest.approx(b_beta, rel=1e-9)
    assert t == pytest.approx(b_t, rel=1e-8)
    assert rng is not None


def test_alpha_beta_recovers_planted_values_and_handles_bad_input():
    rng = np.random.default_rng(8)
    x = rng.normal(0.0004, 0.01, size=3000)
    y = 0.0002 + 1.3 * x + rng.normal(0, 0.002, size=3000)
    alpha, beta, t = pc.alpha_beta(y, x)
    assert alpha == pytest.approx(0.0002, abs=1.5e-4) and beta == pytest.approx(1.3, abs=0.02) and t > 2
    y_gap = y.copy()
    y_gap[:5] = np.nan
    assert pc.alpha_beta(y_gap, x, lags=3) == pytest.approx(pc.alpha_beta(y[5:], x[5:], lags=3), rel=1e-12)
    assert all(math.isnan(v) for v in pc.alpha_beta(y, np.zeros(3000)))
    assert all(math.isnan(v) for v in pc.alpha_beta(y[:8], x[:8]))
    with pytest.raises(ValueError):
        pc.alpha_beta(y, x[:-1])


def test_max_drawdown_closed_form():
    assert pc.max_drawdown([0.10, -0.50, 0.20]) == pytest.approx(0.5)
    assert pc.max_drawdown([-0.10, 0.05]) == pytest.approx(0.10)      # the start is a peak
    assert pc.max_drawdown([0.01, 0.02, np.nan, 0.03]) == 0.0
    assert math.isnan(pc.max_drawdown([]))


# ----------------------------------------------------------------------
# Fingerprints
# ----------------------------------------------------------------------

def test_digest_is_stable_and_sensitive():
    a = np.array([[1.0, np.nan, -0.0], [2.5, 3.25, 1e9]])
    assert pc.digest(a) == pc.digest(a.copy()) and len(pc.digest(a)) == 12
    assert pc.digest(a) == pc.digest(pd.DataFrame(a))
    b = a.copy()
    b[1, 0] += 1e-5
    assert pc.digest(b) != pc.digest(a)
    c = a.copy()
    c[1, 0] += 1e-9                                  # below the 6-decimal rounding
    c[0, 2] = 0.0                                    # signed zero
    assert pc.digest(c) == pc.digest(a)
    weird_nan = a.copy()
    weird_nan[0, 1] = -np.nan
    assert pc.digest(weird_nan) == pc.digest(a)

    frame = pd.DataFrame({"isin": ["US1", "US2"], "px": [10.0, 20.123456789]},
                         index=pd.to_datetime(["2020-01-31", "2020-02-28"]))
    fp = pc.digest_frame(frame)
    assert fp == pc.digest_frame(frame.copy()) and len(fp) == 16
    assert pc.digest_frame(frame.rename(columns={"px": "price"})) != fp
    assert pc.digest_frame(frame.assign(isin=["US1", "US3"])) != fp
    assert pc.digest_frame(frame.assign(px=[10.0, 20.1234567])) == fp       # same at 6 decimals
    assert pc.digest_frame(frame.assign(px=[10.0, 20.1235])) != fp


def test_constants_fingerprint_follows_the_printed_values():
    values = {"NW_LAGS": "4 (Bartlett)", "BOOT_BLOCK": 10}
    fp = pc.constants_fingerprint(values)
    assert len(fp) == 16 and set(fp) <= set("0123456789abcdef")
    assert fp == pc.constants_fingerprint(dict(values))
    assert fp != pc.constants_fingerprint({"NW_LAGS": "5 (Bartlett)", "BOOT_BLOCK": 10})      # a value
    assert fp != pc.constants_fingerprint({"NW_LAG": "4 (Bartlett)", "BOOT_BLOCK": 10})       # a name
    assert fp != pc.constants_fingerprint({"NW_LAGS": "4 (Bartlett)"})                        # one dropped
    assert fp != pc.constants_fingerprint({"BOOT_BLOCK": 10, "NW_LAGS": "4 (Bartlett)"})      # the printed order
    assert pc.validate_state({"schema": 1, "prereg": pc.PREREG_DOC, "studies": {
        "study1": {"dev_pass_run": "", "holdout_run": "", "protocol_fingerprint": fp},
        "study2": {"dev_pass_run": "", "holdout_run": "", "panel_fingerprint": ""},
        "study3": {"dev_pass_run": "", "holdout_run": "", "panel_fingerprint": ""}}})


def test_sha256_file(tmp_path):
    path = tmp_path / "x.bin"
    path.write_bytes(b"abc")
    assert pc.sha256_file(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


# ----------------------------------------------------------------------
# Output budget and protocol header
# ----------------------------------------------------------------------

def test_output_keeps_the_body_under_budget_and_the_verdict_last(capsys, tmp_path):
    out = pc.Output()
    out("== protocol", key=True)
    for i in range(3000):                                  # about 190 KB of detail
        out(f"detail line {i:05d} " + "x" * 45)
    out("decision: (1) not met", key=True)
    out.verdict("FAIL-FAST", "gross spread below the gate")
    text = capsys.readouterr().out
    assert len(text.encode("utf-8")) <= pc.BODY_LIMIT == 40_000
    lines = text.splitlines()
    assert lines[0] == "== protocol"
    assert lines[-1] == "VERDICT: FAIL-FAST (gross spread below the gate)"
    assert sum(line.startswith(pc.VERDICT_PREFIX) for line in lines) == 1
    assert "decision: (1) not met" in lines
    assert sum(line.startswith("[output budget reached") for line in lines) == 1
    assert out.dropped > 2000 and out.closed
    with pytest.raises(RuntimeError):
        out("one more line")
    with pytest.raises(RuntimeError):
        out.verdict("PASS")
    # The saved report has everything, the dropped detail included.
    report = tmp_path / "out" / "report.txt"
    out.save(report)
    saved = report.read_text(encoding="utf-8").splitlines()
    assert len(saved) == 3003 and saved[-1].startswith("VERDICT: FAIL-FAST") and "detail line 02999" in saved[-3]
    assert capsys.readouterr().out == ""


def test_output_budget_holds_even_when_everything_is_a_key_line(capsys):
    out = pc.Output(limit=5000, reserve=1000)
    for i in range(400):
        out(f"key line {i:04d} " + "数" * 20, key=True)       # multi-byte text
    out.verdict("PASS", "x" * 2000)
    text = capsys.readouterr().out
    assert len(text.encode("utf-8")) <= 5000
    assert text.splitlines()[-1].startswith("VERDICT: PASS (")
    small = pc.Output()
    small("a")
    small.verdict("FAIL")
    assert capsys.readouterr().out == "a\nVERDICT: FAIL\n"
    with pytest.raises(ValueError):
        pc.Output(limit=1000, reserve=2000)


def test_protocol_header_goes_first_and_lists_the_fixed_constants(capsys, monkeypatch):
    monkeypatch.setenv("GITHUB_SHA", "0123456789abcdef0123")
    monkeypatch.setenv("GITHUB_RUN_ID", "4242")
    monkeypatch.setenv("EDGAR_USER_AGENT", "SECRET-AGENT-VALUE")
    out = pc.Output()
    guard = pc.HoldoutGuard()
    # The committed state file records real runs; this test is about the header, so it starts from a fresh state.
    pc.protocol_header(out, "study 1", "gate", ["rule one", "rule two"], {"NW_LAGS": 4, "BOOT_BLOCK": 10},
                       guard, study="study1", state=pc.validate_state(pc.initial_state()))
    out("body")
    out.verdict("FAIL-FAST")
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "== Pre-registered protocol: study 1, stage gate"
    text = "\n".join(lines)
    assert pc.PREREG_DOC in text and "T_MIN 2.4" in text and "N_TRIALS 14" in text
    assert "    NW_LAGS = 4" in lines and "    BOOT_BLOCK = 10" in lines
    assert "  rule one" in lines and "  rule two" in lines
    assert "development: locked" in text and "2022-12-31" in text
    assert "research/prereg_1208_state.json: study1: dev_pass_run -, holdout_run -" in text
    assert "commit 0123456789ab, run 4242" in text and f"pandas {pd.__version__}" in text
    assert lines.index("body") > max(i for i, line in enumerate(lines) if "commit" in line)
    assert lines[-1] == "VERDICT: FAIL-FAST"
    assert "SECRET-AGENT-VALUE" not in text and "/Users/" not in text and "/home/" not in text
    # The fingerprint of the fixed values follows them, before the state line.
    fingerprint = pc.constants_fingerprint({"NW_LAGS": 4, "BOOT_BLOCK": 10})
    at = lines.index(f"  fingerprint of these values: {fingerprint} (unchanged values give the same fingerprint in "
                     "every later run)")
    assert lines.index("    BOOT_BLOCK = 10") < at < next(i for i, line in enumerate(lines) if "dev_pass_run" in line)


def _header(constants, **study1):
    state = pc.initial_state()
    state["studies"]["study1"].update(study1)
    out = pc.Output(stream=io.StringIO())
    pc.protocol_header(out, "study 1", "gate", ["rule"], constants, pc.HoldoutGuard(), study="study1",
                       state=pc.validate_state(state))
    return out.stream.getvalue()


def test_protocol_header_compares_the_fixed_values_with_the_recorded_fingerprint():
    values = {"NW_LAGS": 4, "BOOT_BLOCK": 10}
    fingerprint = pc.constants_fingerprint(values)
    same = _header(values, protocol_fingerprint=fingerprint, gate_run="39")
    assert f"fingerprint of these values: {fingerprint} (matches the protocol_fingerprint on record)" in same
    assert f"study1: dev_pass_run -, holdout_run -, protocol_fingerprint {fingerprint}, gate_run 39" in same
    changed = _header({"NW_LAGS": 6, "BOOT_BLOCK": 10}, protocol_fingerprint=fingerprint)
    assert f"DIFFERS from the protocol_fingerprint on record, {fingerprint}: a fixed value changed" in changed
    assert "DIFFERS" not in same and "DIFFERS" not in _header(values)
    assert "fingerprint of these values" not in _header({})          # nothing fixed, nothing to fingerprint


def test_verdict_writes_the_report_before_it_prints_and_stays_the_last_line(capsys, tmp_path, monkeypatch):
    out = pc.Output()
    out("== protocol", key=True)
    out("detail")
    out.verdict("FAIL-FAST", "below the gate", report=tmp_path / "deep" / "report.txt")
    printed = capsys.readouterr()
    assert printed.out.splitlines() == ["== protocol", "detail", "VERDICT: FAIL-FAST (below the gate)"]
    assert printed.err == ""
    assert (tmp_path / "deep" / "report.txt").read_text(encoding="utf-8") == printed.out
    assert out.closed

    # A disk that cannot be written: one line says so BEFORE the verdict, nothing follows it, nothing on stderr.
    def refuse(self, *args, **kwargs):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(Path, "write_text", refuse)
    out = pc.Output()
    out("== protocol", key=True)
    out.verdict("GATE-PASS", "note", report=tmp_path / "report.txt")
    printed = capsys.readouterr()
    lines = printed.out.splitlines()
    assert lines[0] == "== protocol" and lines[1].startswith("report file not written: PermissionError")
    assert lines[-1] == "VERDICT: GATE-PASS (note)" and len(lines) == 3 and printed.err == ""
    assert out.lines[-1] == lines[-1] and out.closed
    # ... and within a budget that is all but used up the verdict still comes last and whole.
    tight = pc.Output(limit=2000, reserve=500)
    for i in range(60):
        tight(f"key line {i:03d} " + "x" * 30, key=True)
    tight.verdict("FAIL", "short note", report=tmp_path / "report.txt")
    text = capsys.readouterr().out
    assert len(text.encode("utf-8")) <= 2000 and text.splitlines()[-1] == "VERDICT: FAIL (short note)"


# ----------------------------------------------------------------------
# Guarded Yahoo download
# ----------------------------------------------------------------------

def _fake_yahoo(calls, dead=("DEAD",)):
    """Ignores ``end`` on purpose and returns bars into 2023, timezone-aware,
    the way a careless source would."""

    def download(tickers, start=None, end=None, **kwargs):
        calls.append({"tickers": list(tickers), "start": start, "end": end, **kwargs})
        idx = pd.date_range("2022-12-27", "2023-01-06", freq="B", tz="America/New_York")
        cols = pd.MultiIndex.from_product([["Adj Close", "Close", "High", "Low", "Open", "Volume"], list(tickers)])
        df = pd.DataFrame(np.nan, index=idx, columns=cols)
        for j, t in enumerate(tickers):
            if t in dead:
                continue
            base = 10.0 * (j + 1) + np.arange(len(idx))
            df[("Close", t)] = base
            df[("Open", t)] = base - 0.5
            df[("Adj Close", t)] = base * 0.9
        return df

    return download


def test_yahoo_daily_refuses_before_any_request_is_built():
    calls = []
    guard = pc.HoldoutGuard()
    for bad in (None, "2023-06-30", "2026-12-08"):
        with pytest.raises(pc.HoldoutViolation):
            pc.yahoo_daily(guard, ["AAA"], "2006-06-01", bad, download=_fake_yahoo(calls), pause=0)
    assert calls == []


def test_yahoo_daily_requests_to_dev_end_drops_later_rows_and_counts_failures():
    calls = []
    guard = pc.HoldoutGuard()
    frames, missing = pc.yahoo_daily(guard, ["AAA", "DEAD", "BBB", "AAA"], "2006-06-01", pc.DEV_END,
                                     download=_fake_yahoo(calls), pause=0)
    assert missing == ["DEAD"]
    assert [c["tickers"] for c in calls] == [["AAA", "DEAD", "BBB"], ["DEAD"]]      # one batch, one retry of the empty
    assert all(c["end"] == "2023-01-01" and c["start"] == "2006-06-01" for c in calls)   # exclusive end
    assert all(c["auto_adjust"] is False for c in calls)
    assert set(frames) == set(pc.YAHOO_FIELDS)
    for name, frame in frames.items():
        assert list(frame.columns) == ["AAA", "DEAD", "BBB"], name
        assert frame.index.tz is None and frame.index.max() == pd.Timestamp("2022-12-30"), name
        assert frame["DEAD"].isna().all()
    assert frames["Close"]["BBB"].iloc[0] == 30.0 and frames["Open"]["BBB"].iloc[0] == 29.5
    assert frames["Adj Close"]["AAA"].iloc[1] == pytest.approx(9.9)
    assert guard.checked == [pc.DEV_END]
    with pytest.raises(ValueError):
        pc.yahoo_daily(guard, ["AAA"], "2006-06-01", pc.DEV_END, fields=("Open",), download=_fake_yahoo(calls), pause=0)


@pytest.mark.parametrize("empty", [pd.DataFrame(), None,
                                   pd.DataFrame(columns=pd.MultiIndex.from_product([["Close", "Open"], ["DEAD"]]))])
def test_yahoo_daily_survives_an_empty_answer_for_the_retried_tickers(empty):
    """The second batch holds only tickers Yahoo has nothing for; it comes
    back without rows (and without a dated index), which must not disturb
    the first batch's frames."""
    calls = []
    full = _fake_yahoo(calls)

    def download(tickers, **kwargs):
        if list(tickers) == ["DEAD", "GONE"]:
            calls.append({"tickers": list(tickers)})
            return empty
        return full(tickers, **kwargs).drop(columns=["GONE"], level=1)      # a failed ticker may be absent

    frames, missing = pc.yahoo_daily(pc.HoldoutGuard(), ["AAA", "DEAD", "BBB", "GONE"], "2006-06-01", pc.DEV_END,
                                     download=lambda tickers, **kw: download(tickers, **kw), pause=0)
    assert missing == ["DEAD", "GONE"] and len(calls) == 2
    for name, frame in frames.items():
        assert isinstance(frame.index, pd.DatetimeIndex) and frame.index.max() == pd.Timestamp("2022-12-30"), name
        assert list(frame.columns) == ["AAA", "DEAD", "BBB", "GONE"] and frame["AAA"].notna().all(), name
        assert frame[["DEAD", "GONE"]].isna().all().all() and frame.dtypes.eq(float).all(), name


def test_yahoo_daily_handles_a_flat_single_ticker_frame_and_a_failing_source():
    def flat(tickers, start=None, end=None, **kwargs):
        idx = pd.date_range("2022-12-27", "2022-12-30", freq="B")
        return pd.DataFrame({"Open": 1.0, "Close": 2.0, "Adj Close": 1.5}, index=idx)

    frames, missing = pc.yahoo_daily(pc.HoldoutGuard(), ["SPY"], "2022-12-01", "2022-12-31", download=flat, pause=0)
    assert missing == [] and frames["Close"]["SPY"].tolist() == [2.0] * 4

    def broken(tickers, **kwargs):
        raise ConnectionError("no route")

    with pytest.raises(SystemExit, match="Yahoo download failed"):
        pc.yahoo_daily(pc.HoldoutGuard(), ["SPY"], "2022-12-01", "2022-12-31", download=broken, pause=0)
