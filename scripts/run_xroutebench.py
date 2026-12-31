"""One-command offline evaluation. Synthetic runs never write to the real output."""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from _bootstrap import ROOT

for name in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[name] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import pandas as pd
import psutil

from analysis.replay_mixtures import fixed_comparison
from analysis.replay_results import save_standard, subset, table
from data.xroutebench import CACHE, CONFIG, RESULTS, Data, config, dump, prepare
from evaluation.xroute_experiment import Fold, evaluate
from features.extract import feature_names
from features.replay import matrices
from models.replay import PRIMARY, ablations


def fixture(c: dict):
    rng = np.random.default_rng(4)
    n = 120
    m = len(c["models"])
    split = np.repeat(["train", "validation", "test"], [70, 25, 25])
    x = rng.normal(size=(n, 67))
    meta = pd.DataFrame(
        dict(
            qid=np.arange(n),
            cluster=np.arange(n),
            task_name="toy",
            family="toy",
            metric="toy",
            split=split,
        )
    )
    y = (x[:, :m] > 0).astype(float)
    panel = Data(meta, y, rng.integers(10, 40, size=(n, m, 2)), np.ones_like(y))
    return panel, {
        "simple": x[:, :4],
        "text": x,
        "embedding": x[:, -10:],
        "combined": np.column_stack((x, x[:, -10:])),
    }


def manifest(c: dict) -> dict:
    git = (
        subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
        if (ROOT / ".git").exists()
        else None
    )
    packages = [
        "numpy",
        "pandas",
        "pyarrow",
        "scikit-learn",
        "lightgbm",
        "scipy",
        "matplotlib",
        "torch",
        "transformers",
        "sentence-transformers",
        "huggingface-hub",
        "psutil",
        "requests",
        "tokenizers",
    ]
    deps = {p: importlib.metadata.version(p) for p in packages}
    paths = [
        p
        for folder in ("models", "evaluation", "features", "data", "analysis", "scripts")
        for p in (ROOT / folder).glob("*.py")
    ]
    hashes = {
        p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(paths)
    }
    cpu = platform.processor()
    if sys.platform == "win32":
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        ) as k:
            cpu = winreg.QueryValueEx(k, "ProcessorNameString")[0]
    return dict(
        start_utc=datetime.now(timezone.utc).isoformat(),
        git_commit=git.stdout.strip() if git and not git.returncode else None,
        config=c,
        features=list(feature_names()),
        source_sha256=hashes,
        packages=deps,
        python=platform.python_version(),
        os=platform.platform(),
        cpu=cpu,
        threads=psutil.cpu_count(),
        memory_bytes=psutil.virtual_memory().total,
        device="cpu",
        training_fraction=0.90,
    )


def transfer(d: Data, x: dict, c: dict, standard: dict, cache: Path, out: Path, jobs: int) -> None:
    folds = [("task_name", t) for t in sorted(d.meta.task_name.unique())]
    folds.extend(
        ("family", f)
        for f in sorted(d.meta.family.unique())
        if d.meta[d.meta.family == f].task_name.nunique() > 1
    )

    def run_one(pair):
        field, value = pair
        fold = Fold.make(d.meta, field, value)
        result, _, _ = evaluate(d, x, c, fold, cache / f"{field}-{value}")
        reference = subset(standard, np.isin(Fold.make(d.meta).test, fold.test))
        frame = table(result, d.meta.iloc[fold.test], c, reference=reference)[0]
        frame = frame.assign(
            field=field, held_out=value, n_train=len(fold.train), n_validation=len(fold.validation)
        )
        print("Held out", field, value, len(fold.test), flush=True)
        return frame, result, fold.test

    with ThreadPoolExecutor(max_workers=jobs) as workers:
        completed = list(workers.map(run_one, folds))
    pd.concat([f for f, _, _ in completed]).to_csv(out / "generalization.csv", index=False)
    # Pool out-of-family decisions on every test prompt once. For reading, SQuAD
    # alone is the entire family. Keep the same bootstrap clusters across arms.
    summaries = []
    test = Fold.make(d.meta).test
    for field in ("task_name", "family"):
        selected = [
            (res, idx)
            for (key, task), (_, res, idx) in zip(folds, completed)
            if key == field or (field == "family" and key == "task_name" and task == "squad")
        ]
        order = np.concatenate([idx for _, idx in selected])
        np.testing.assert_array_equal(np.sort(order), test)
        combined = {}
        for k in set.intersection(*(set(res) for res, _ in selected)):
            data = {
                col: np.concatenate([r[k][col] for r, _ in selected], axis=1)[:, order.argsort()]
                for col in ("q", "bill", "latency")
            }
            data["mix"] = np.average(
                [r[k]["mix"] for r, _ in selected], axis=0, weights=[len(i) for _, i in selected]
            )
            data["cap"] = np.average(
                [r[k]["cap"] for r, _ in selected], weights=[len(i) for _, i in selected]
            )
            combined[k] = data
        pooled = table(dict(sorted(combined.items())), d.meta.iloc[test], c, reference=standard)[0]
        summaries.append(pooled.assign(field=field))
    pd.concat(summaries).to_csv(out / "transfer_summary.csv", index=False)


def run(c: dict, smoke: bool, jobs: int, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    if smoke:
        c = dict(c, bootstrap=40, shuffles=10, seeds=c["seeds"][:2])
        d, x = fixture(c)
        cache = out / "synthetic"
    else:
        info = manifest(c)
        d = prepare(c, out)
        info["partitions"] = json.loads((out / "dataset_summary.json").read_text())["partitions"]
        key = hashlib.sha256(
            json.dumps(
                [
                    c,
                    info["packages"],
                    info["partitions"],
                    {
                        p: s
                        for p, s in info["source_sha256"].items()
                        if p.startswith(("models/", "evaluation/", "features/", "data/"))
                    },
                ],
                # Model order identifies the cheapest and premium anchors.
                sort_keys=False,
            ).encode()
        ).hexdigest()[:20]
        info["cache_key"] = key
        info["parallel_folds"] = jobs
        cache = CACHE / key
        cache.mkdir(parents=True, exist_ok=True)
        d.meta.drop(columns="prompt").to_parquet(cache / "questions.parquet")
        dump(out / "experiment_manifest.json", info)
        print("Computing or loading prompt features", flush=True)
        x = matrices(d.meta.prompt.tolist(), CACHE, c["tokenizer_revision"], c["embedding_revision"])
    fold = Fold.make(d.meta)
    meta = d.meta.iloc[fold.test]
    print("Standard replay", flush=True)
    records, draws, importance = evaluate(d, x, c, fold, cache / "standard", standard=True)
    metrics = save_standard(out, records, meta, c, draws)
    fixed_comparison(records, meta, c, out)
    if smoke:
        assert len(metrics) >= 15 and (out / "statistical_results.json").exists()
        print("Synthetic checks passed. No historical results produced.")
        return
    print(metrics[["strategy", "quality", "usd_1k"]].to_string(index=False), flush=True)
    main = f"{c['primary']:.0%}"
    pd.DataFrame(
        dict(
            feature=feature_names(),
            validation_mse_increase=np.mean(importance, axis=0),
            seed_sd=np.std(importance, axis=0, ddof=1),
        )
    ).sort_values("validation_mse_increase", ascending=False).to_csv(
        out / "importance.csv", index=False
    )
    abl = evaluate(d, x, c, fold, cache / "ablations", ablate=True)[0]
    abl[main, PRIMARY] = records[main, PRIMARY]
    ref = {k: records[main, PRIMARY] for k in abl}
    frame = table(abl, meta, c, reference=ref)[0]
    sizes = {k: v.shape[1] for k, v in ablations(x["text"]).items()}
    frame["features"] = frame.strategy.map(sizes | {PRIMARY: 67})
    frame.to_csv(out / "ablation_results.csv", index=False)
    transfer(d, x, c, records, cache, out, jobs)
    sensitivity = []
    for multiplier in [0.5, 1.0, 2.0]:
        rows = (
            evaluate(d, x, c, fold, cache / "standard", price_multiplier=multiplier)[0]
            if multiplier != 1
            else {k: v for k, v in records.items() if k[0] == main}
        )
        sensitivity.append(table(rows, meta, c)[0].assign(premium_multiplier=multiplier))
    pd.concat(sensitivity).to_csv(out / "sensitivity.csv", index=False)
    from analysis.replay_errors import errors
    from analysis.replay_timing import measure

    errors(d, x, c, cache, out)
    measure(d, x, c, cache, out)
    subprocess.run([sys.executable, str(ROOT / "scripts/generate_figures.py")], check=True)
    info["finished_utc"] = datetime.now(timezone.utc).isoformat()
    dump(out / "experiment_manifest.json", info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    if args.smoke:
        with tempfile.TemporaryDirectory() as tmp:
            run(config(args.config), True, 1, Path(tmp))
    else:
        run(config(args.config), False, args.jobs, RESULTS)
