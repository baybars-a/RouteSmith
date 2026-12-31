"""Offline RouteSmith V2. Full cached replay, --repeat for two fits or --smoke for a toy panel."""

# ruff: noqa: E402
import argparse
import hashlib
import importlib.metadata
import os
import platform
from pathlib import Path
from tempfile import TemporaryDirectory

for variable in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "HF_HUB_OFFLINE"]:
    os.environ[variable] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from _bootstrap import ROOT
from audit_v2 import audit
import numpy as np
import pandas as pd

from data.xroutebench import RESULTS, config, dump
from evaluation.cost_model import cost
from v2.experiment import overhead, run_design
from v2.panel import OUT, PRIVATE, digest, load_panel, read
from v2.plots import draw
from v2.report import tabulate


def smoke():
    # No downloads, tokenizer, embedding model, private logs or persisted test output.
    rng = np.random.default_rng(18)
    n = 400
    c = config() | {"seeds": [17, 29], "bootstrap": 30}
    meta = pd.DataFrame(
        dict(
            qid=np.arange(n),
            cluster=np.arange(n),
            task_name=np.arange(n) % 4,
            family=np.tile(["A", "B"], n // 2),
            split=["train"] * 240 + ["validation"] * 80 + ["test"] * 80,
        )
    )
    x = {"67": rng.normal(size=(n, 67)), "4": rng.integers(0, 8, (n, 4))}
    blank = np.zeros((n, 2), bool)
    blank[::5, 0] = True
    y = (rng.random((n, 2)) < np.array([0.55, 0.7])).astype(float)
    y[blank] = 0
    bill = rng.uniform(0.5, 1.2, (n, 2)) * [1e-5, 3e-4]
    time = rng.uniform(1, 4, (n, 2))
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        designs, rules, _ = run_design(meta, x, y, bill, blank, c, folder, folder, smoke=True)
        ix = meta.split.eq("test")
        tabulate(designs, rules, meta[ix], y[ix], bill[ix], time[ix], blank[ix], c, folder)
        metrics = pd.read_csv(folder / "metrics.csv")
        assert len(metrics) == 2 * 3 * 7 * 12
        assert (metrics.query("allowance=='one_call'").calls_1k == 1000).all()
        assert (metrics.query("policy=='full_retry'").residual_blanks == 0).all()
    print("V2 synthetic fit, calibration, replay and bootstrap passed.")


def snapshot():
    files = [p for p in RESULTS.rglob("*") if p.is_file()]
    archive = ROOT / "RouteSmith-offline-review.zip"
    if archive.is_file():
        files.append(archive)
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(files)}


def fingerprints():
    files = list((ROOT / "v2").glob("*.py")) + list((ROOT / "tests").glob("test_v2*.py"))
    files += [
        ROOT / p
        for p in [
            "docs/V2_PROTOCOL.md",
            "configs/xroutebench.json",
            "configs/xroutebench_v2_replication.json",
            "requirements-replay.txt",
            "scripts/run_v2.py",
            "scripts/audit_v2.py",
            "scripts/_bootstrap.py",
            "data/xroutebench.py",
            "features/extract.py",
            "features/replay.py",
            "models/train.py",
            "models/replay.py",
            "evaluation/budget_evaluation.py",
            "evaluation/cost_model.py",
            "evaluation/xroute_experiment.py",
            "evaluation/statistical_analysis.py",
            "evaluation/judge_validation.py",
            "scripts/make_summary.py",
            "scripts/smoke_test.py",
            "scripts/run_full_pipeline.sh",
        ]
    ]
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(files)}


def replay(out, private, timing):
    c, data, blank, x, info = load_panel(out, private)
    bill = cost(data.tokens, np.array(list(c["models"].values())), c["units"])
    y = data.success
    designs, rules, models = run_design(data.meta, x, y, bill, blank, c, out, private)
    test = data.meta.split.eq("test")
    tabulate(
        designs,
        rules,
        data.meta[test],
        y[test],
        bill[test],
        data.seconds[test],
        blank[test],
        c,
        out,
    )
    draw(out)
    if timing:
        overhead(data.meta.prompt[test].tolist(), *models, c, out)
    info["audit"] = audit(out, private)
    info["config"] = c
    return info


def stable(out):
    return {p.name: digest(p) for p in sorted(out.glob("*.csv")) if p.name != "local_timing.csv"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--smoke", action="store_true")
    group.add_argument("--repeat", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        smoke()
        return
    replication = read(ROOT / "configs/xroutebench_v2_replication.json")
    protocol = (ROOT / replication["protocol"]).read_text(encoding="utf8")
    if hashlib.sha256(protocol.encode()).hexdigest() != replication["protocol_sha256_lf"]:
        raise ValueError("Protocol changed since freeze")
    before = snapshot()
    info = replay(OUT, PRIVATE, True)
    metrics = stable(OUT)
    if args.repeat:
        with TemporaryDirectory(dir=PRIVATE) as tmp:
            again = replay(Path(tmp) / "results", Path(tmp) / "private", False)
            if stable(Path(tmp) / "results") != metrics or info != again:
                raise AssertionError("Deterministic replay mismatch")
        print("Repeat run matched all deterministic aggregate CSVs and audit values.")
    if before != snapshot():
        raise AssertionError("V1 output changed")
    info.update(
        source_sha256=fingerprints(),
        preserved_v1_sha256=before,
        repeat_verified=args.repeat,
        deterministic_csv_sha256=metrics,
        python=platform.python_version(),
        platform=platform.platform(),
        threads_per_estimator=1,
        packages={
            p: importlib.metadata.version(p)
            for p in [
                "numpy",
                "pandas",
                "scipy",
                "scikit-learn",
                "pyarrow",
                "lightgbm",
                "matplotlib",
                "transformers",
            ]
        },
    )
    dump(OUT / "manifest.json", info)
    print("V1 files unchanged. Wrote", OUT)


if __name__ == "__main__":
    main()
