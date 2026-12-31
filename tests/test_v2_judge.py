import json
import sys

import pytest

from data.schema import RoutingExample, write_jsonl
from evaluation import judge_validation as gate
from data.xroutebench import ROOT


def pair(i, h, j):
    return RoutingExample(
        str(i),
        "prompt",
        None,
        "subjective",
        "fixture",
        metadata={"human_label": {"score": h}, "judge": {"small": {"score": j, "ok": True}}},
    )


def ratings(n):
    return [pair(i, 1 + 4 * (i % 2), 1 + 4 * (i % 2)) for i in range(n)]


@pytest.fixture
def fast(monkeypatch):
    # The interval is descriptive. Gate tests exercise the actual unrounded statistic.
    monkeypatch.setattr(gate, "bootstrap_ci", lambda *args: (float("nan"), float("nan")))


@pytest.mark.parametrize("n,ok", [(0, False), (199, False), (200, True)])
def test_boundary_and_cli(tmp_path, monkeypatch, fast, n, ok):
    source, report = tmp_path / "labeled.jsonl", tmp_path / "results.json"
    write_jsonl(ratings(n), source)
    monkeypatch.setattr(
        sys, "argv", ["judge_validation", "--labeled", str(source), "--out", str(report)]
    )
    if ok:
        gate.main()
    else:
        with pytest.raises(SystemExit, match="FAIL"):
            gate.main()
    assert "NaN" not in report.read_text()
    r = json.loads(report.read_text())["judge_vs_human"]
    assert gate.validated(r) == r["meets_bar"] == ok
    assert r["interpretation"].startswith("PASS" if ok else "FAIL")


def test_distinct_valid_and_missing(tmp_path, fast):
    assert not gate.validated(gate.run(tmp_path / "missing", None)["judge_vs_human"])
    examples = ratings(199) + ratings(199)
    bad = [pair(300 + j, v, 4) for j, v in enumerate([0, 6, True, 1.2, "4", None, float("inf")])]
    bad += [pair(400, 2, 3.5), pair(401, 5, 2), pair(" ", 5, 5)]
    bad[-2].metadata["judge"]["small"]["ok"] = False
    r = gate.judge_vs_human(examples + bad)
    assert r["n"] == 199 and not r["meets_bar"]
    r = gate.judge_vs_human(ratings(200) + [pair(1, 1, 1)])
    assert r["n"] == 199 and r["conflicting_ids"] == 1 and not gate.validated(r)
    assert not gate.validated(dict(n=199, meets_bar=True, cohens_kappa_binary=1.0))
    assert not gate.passes(200, float("inf"))


@pytest.mark.parametrize("tp,passed", [(79, False), (80, True)])
def test_unrounded_threshold(fast, tp, passed):
    scores = [(5, 5)] * tp + [(1, 5)] * 20 + [(5, 1)] * 20 + [(1, 1)] * (160 - tp)
    r = gate.judge_vs_human([pair(i, *s) for i, s in enumerate(scores)])
    assert round(r["cohens_kappa_binary"], 4) == 0.6
    assert (r["cohens_kappa_binary"] == 0.6) == passed
    assert gate.validated(r) == r["meets_bar"] == passed
    assert r["interpretation"].startswith("PASS" if passed else "FAIL")


def test_undefined_is_json_null(fast):
    r = gate.judge_vs_human([pair(i, 4, 4) for i in range(200)])
    assert r["cohens_kappa_binary"] is None and not gate.validated(r)
    assert "undefined" in r["interpretation"]
    json.dumps(r, allow_nan=False)


def test_publication_refuses_legacy_and_invalid_verdict(tmp_path, monkeypatch, fast):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import make_summary

    monkeypatch.setattr(
        sys, "argv", ["make_summary", "--results", str(tmp_path), "--data", str(tmp_path)]
    )
    for verdict in [
        {},
        {"n": 200, "cohens_kappa_binary": 1.0, "meets_bar": True},
        gate.judge_vs_human(ratings(199)),
        gate.judge_vs_human([pair(i, 5, 5) for i in range(200)]),
    ]:
        (tmp_path / "judge_validation.json").write_text(json.dumps({"judge_vs_human": verdict}))
        with pytest.raises(SystemExit, match="blocked"):
            make_summary.main()
        assert not (tmp_path / "summary.md").exists()
        assert not (tmp_path / "resume_bullets.md").exists()
    assert "PASS" in make_summary.section_judge(
        {"judge_vs_human": gate.judge_vs_human(ratings(200))}
    )
