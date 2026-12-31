"""Network-free V3 evidence-boundary tests. No private panel required."""

import json
import numpy as np
import pandas as pd
import pytest

from v3.controller import (
    GATES,
    KEEP,
    RETRY,
    TIME,
    BUDGET,
    NO_ESTIMATE,
    Estimate,
    decide,
    estimate,
    resample_streams,
)
from v3.diagnostic import matching_share
from v3.engineering import Workload, orders, run_order, evaluate
from v3.fiction import fixture
from v3.inputs import MODELS, check_files, digest
from v3 import prospective as rep


def tiny():
    return Workload(
        pd.DataFrame(dict(family=["choice", "math", "choice", "reading"], cluster=[1, 2, 1, 4])),
        np.array([[0.0, 1.0], [1.0, 0.0], [0.0, 0.0], [0.0, 1.0]]),
        np.array([[0.2, 1.5], [0.2, 0.2], [0.2, 0.2], [0.2, 0.2]]),
        np.array([[2.0, 3.0], [2.0, 4.0], [2.0, 1.0], [3.0, 1.0]]),
        np.array([True, False, True, True]),
        {},
        Estimate(1.0, 3.0, 0.8),
        1.0,
        4,
        3,
    )


def test_deadline_ties_paid_in_full_and_final_grade_only():
    w = tiny()
    idx = np.arange(4)
    path, reason, room = next(run_order(w, idx, 5, "controller"))
    np.testing.assert_array_equal(reason, [RETRY, KEEP, RETRY, TIME])
    np.testing.assert_allclose(room, [0.8, 0.1, 0.9, 1.5])
    m = evaluate(w, idx, path, reason, 5.0)
    assert m["on_time"] == 0.5 and m["eventual"] == 0.5
    assert m["usd_1k"] == pytest.approx(625)
    assert m["attempts"] == 6 and m["peak_excess_usd"] == pytest.approx(0.7)
    assert m["recovered"] == 1 and m["p95_s"] == 5
    w.t[0, 1] += 1e-7
    late = evaluate(w, idx, path, reason, 5.0)
    assert late["on_time"] == 0.25 and late["usd_1k"] == m["usd_1k"]
    assert decide(True, 2.00001, 0.8, 5.0, 3.0, 0.8, True, True) == TIME
    assert decide(True, 2.0, 0.799, 5.0, 3.0, 0.8, True, True) == BUDGET
    assert decide(False, 2.0, 10.0, 5.0, 3.0, 0.8, True, True) == KEEP


def test_empty_calibration_and_mandatory_debt():
    g = estimate(0.1, np.array([False]), np.array([1.0]), np.array([1.0]))
    assert decide(True, 0.0, 2.0, 5.0, g.seconds, g.usd, True, True) == NO_ESTIMATE
    w = tiny()
    w.gate = Estimate(0.1, 1.0, 0.1)
    idx = np.arange(4)
    path, reason, room = next(run_order(w, idx, 5, "controller"))
    np.testing.assert_allclose(room, [-0.1, -0.2, -0.3, -0.4])
    m = evaluate(w, idx, path, reason, 5.0)
    assert m["retried"] == 0 and m["attempts"] == 4
    assert m["final_excess_usd"] == pytest.approx(0.4)
    assert m["skipped_budget"] == 3


def test_hidden_information_and_prefix():
    w = tiny()
    idx = np.arange(4)

    def trace():
        return next(run_order(w, idx, 5, "controller"))

    original = trace()
    w.y[:] = 1 - w.y
    w.t[:, 1] = 100
    w.meta["family"] = "programming"
    w.bill[1, 1] = 99
    for a, b in zip(trace(), original):
        np.testing.assert_array_equal(a, b)
    w.bill[0, 1] = 100
    change = trace()
    assert change[1][0] == original[1][0] == RETRY
    assert change[1][2] == BUDGET and original[1][2] == RETRY
    w.t[3, 0] = 100
    w.bill[3] = 1e5
    w.blank[3] = False
    for a, b in zip(trace(), change):
        np.testing.assert_array_equal(a[:3], b[:3])


def test_multiplicity_replays_ledger_and_resets():
    w = tiny()
    idx = np.arange(4)
    all_orders = np.stack([idx, idx[::-1]])
    counts = np.array([[1, 1, 1], [2, 0, 1], [0, 2, 1]], np.int32)
    groups = np.array([0, 1, 0, 2])
    g = w.gate
    sim = resample_streams(
        all_orders,
        counts,
        groups,
        w.blank,
        w.t[:, 0],
        w.bill,
        g.cap,
        g.seconds,
        g.usd,
        np.array([5.0, np.inf]),
        w.y,
        w.t[:, 1],
    )
    for d, count in enumerate(counts):
        for k, gate in enumerate(GATES):
            for j, D in enumerate([5.0, np.inf]):
                changes = []
                for order in all_orders:
                    dup = np.repeat(order, count[groups[order]])
                    path, reason, _ = next(run_order(w, dup, D, gate))
                    stats = evaluate(w, dup, path, reason, D)
                    cheap = evaluate(w, dup, np.zeros(len(dup), int), np.zeros(len(dup), int), D)
                    changes.append([stats[f] - cheap[f] for f in ["on_time", "eventual", "usd_1k"]])
                    if d == 1 and k == 0 and j == 0 and order[0] == 0:
                        assert list(reason[:2]) == [RETRY, BUDGET]
                np.testing.assert_allclose(sim[d, k, j], np.mean(changes, axis=0), atol=1e-10)
    np.testing.assert_array_equal(
        next(run_order(w, idx, 5, "controller"))[0], next(run_order(w, idx, 5, "controller"))[0]
    )


def test_simulated_order_and_unsupported():
    w = tiny()
    a = dict(orders(w.meta))
    b = dict(orders(w.meta))
    for name in a:
        np.testing.assert_array_equal(a[name], b[name])
        for row in a[name]:
            np.testing.assert_array_equal(np.sort(row), np.arange(4))
    assert w.meta.family.iloc[a["forward"][0]].tolist() == ["choice", "choice", "math", "reading"]
    assert w.meta.family.iloc[a["reverse"][0]].tolist() == ["reading", "math", "choice", "choice"]
    v = matching_share(np.array([0.1, 0.2, -0.1, 1.0]), np.array([0.2, 0.0, 0.2, 0.9]))
    assert v[0] == 0.5 and np.isnan(v[1:]).all()


@pytest.fixture
def data(tmp_path):
    folder = tmp_path / "toy"
    fixture(folder)
    return pd.read_parquet(folder / "panel.parquet")


def test_blank_and_zero_kept(data):
    blank = rep.validate_outcomes(data)
    assert blank.sum() == 3
    assert data.output_tokens[blank].eq(0).all()
    data.loc[0, "response"] = "nonblank"
    data.loc[0, "output_tokens"] = 0
    assert not rep.validate_outcomes(data).iloc[0]


@pytest.mark.parametrize(
    "key,value",
    [
        ("response", None),
        ("response", 123),
        ("response", "\x00"),
        ("response", "\ufffd"),
        ("performance", 1.01),
        ("performance", float("nan")),
        ("response_time", -1.0),
        ("response_time", float("inf")),
        ("output_tokens", -1),
        ("input_tokens", True),
        ("input_tokens", 2.5),
    ],
)
def test_bad_outcomes(data, key, value):
    if key == "response" or (key == "input_tokens" and isinstance(value, (bool, float))):
        data[key] = data[key].astype(object)
    data.loc[0, key] = value
    with pytest.raises(ValueError):
        rep.validate_outcomes(data)


@pytest.mark.parametrize(
    "key,value",
    [
        ("model_name", "unknown"),
        ("model_name", MODELS[1]),
        ("query", "different prompt"),
        ("task_name", "different task"),
        ("family", "reading"),
        ("embedding_id", 333),
        ("source_split", "other"),
    ],
)
def test_reject_bad_join(data, key, value):
    data.loc[0, key] = value
    with pytest.raises(ValueError):
        rep.metadata(data)


def test_missing_pair_exact_and_connected_exclusion(data):
    with pytest.raises(ValueError):
        rep.metadata(data.iloc[1:])
    with pytest.raises(ValueError):
        rep.metadata(pd.concat([data, data]))
    data.loc[2:3, "query"] = data.iloc[0]["query"]
    with pytest.raises(ValueError, match="Repeated"):
        rep.metadata(data)
    # A touches B, B touches C. A and C alone fall below the cutoff.
    rng = np.random.default_rng(777)
    a = "".join(rng.choice(list("abcdefghijklmno"), size=300))
    b = "X" * 20 + a[20:]
    c = "X" * 20 + a[20:150] + "Z" * 20 + a[170:]
    assert rep.clusters([a, c], 0.90)[1] == 1
    data.loc[0:1, "query"] = a
    data.loc[2:3, "query"] = b
    data.loc[4:5, "query"] = c
    keep, log = rep.eligibility(rep.metadata(data), [a])
    assert log["excluded"] == 3 and log["exact"] == 1
    assert len(keep) == 9


def test_grades_do_not_enter_preparation(tmp_path, monkeypatch, data):
    src = tmp_path / "toy"
    monkeypatch.setattr(rep, "verify", lambda: None)
    monkeypatch.setattr(rep, "environment", lambda: {})
    monkeypatch.setattr(rep, "originals", lambda: ["Entirely unrelated item"])
    accessed = []
    original = pd.read_parquet

    def monitored(path, **kw):
        accessed.append(kw["columns"])
        return original(path, **kw)

    monkeypatch.setattr(pd, "read_parquet", monitored)
    first = tmp_path / "a"
    rep.prepare(first, src / "panel.parquet", src / "provenance.json")
    flip = tmp_path / "flip"
    fixture(flip, True)
    rep.prepare(tmp_path / "b", flip / "panel.parquet", flip / "provenance.json")
    assert accessed == [rep.META, rep.META]
    assert digest(first / "eligible.parquet") == digest(tmp_path / "b" / "eligible.parquet")
    data.performance = 0.0
    data.to_parquet(src / "panel.parquet", index=False)
    with pytest.raises(ValueError, match="Changed panel"):
        rep.validate_prepared(first)


def test_bad_provenance_missing_and_seals(tmp_path, data):
    src = tmp_path / "toy"
    path, record = src / "panel.parquet", src / "provenance.json"
    with pytest.raises(ValueError, match="pending"):
        rep.provenance(None, None)
    with pytest.raises(ValueError, match="pending"):
        rep.provenance(path, tmp_path / "absent")
    for k, v in [
        ("authorized", False),
        ("sha256", "abc"),
        ("compatible", False),
        ("access", {}),
        ("models", MODELS[::-1]),
        ("kind", rep.REAL),
    ]:
        bad = tmp_path / "bad.json"
        bad.write_text(json.dumps(json.loads(record.read_text()) | {k: v}))
        with pytest.raises(ValueError):
            rep.provenance(path, bad)
    with pytest.raises(ValueError, match="freeze digest"):
        rep.score(tmp_path, "wrong")
    with pytest.raises(ValueError):
        rep.workspace("../escape")
    with pytest.raises(ValueError, match="changed"):
        check_files({"panel.parquet": "wrong"}, src)


def test_seal_rejects_changed_choices_and_code(tmp_path, data, monkeypatch):
    folder = tmp_path / "sealed"
    src = tmp_path / "toy"
    monkeypatch.setattr(rep, "verify", lambda: None)
    monkeypatch.setattr(rep, "environment", lambda: {})
    monkeypatch.setattr(rep, "originals", lambda: ["Different source"])

    def stub(folder, kept):
        np.savez(folder / "first.npz", choice=np.ones(len(kept)))
        return {"tokenizer": "testing"}

    monkeypatch.setattr(rep, "reconstruct", stub)
    rep.prepare(folder, src / "panel.parquet", src / "provenance.json")
    seal = rep.freeze(folder)["seal"]
    with monkeypatch.context() as patch:
        patch.setattr(rep, "sources", lambda: {"code": "changed"})
        with pytest.raises(ValueError, match="code"):
            rep.score(folder, seal)
    with pytest.raises(ValueError, match="Already frozen"):
        rep.freeze(folder)
    (folder / "first.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        rep.score(folder, seal)
