"""Measure single-item CPU paths using the first seed's actual fitted decisions."""

from __future__ import annotations

import io
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import psutil

from data.xroutebench import Data, dump
from evaluation.budget_evaluation import Rule
from evaluation.xroute_experiment import Fold, sample
from features.embed import DEFAULT_MODEL
from features.extract import FeatureExtractor, _tokenizer, extract_many
from features.replay import counts
from models.replay import VARIANTS, fit_heads


def clock() -> float:
    return time.perf_counter_ns() / 1e6


def peak_mib() -> float:
    info = psutil.Process().memory_info()
    if hasattr(info, "peak_wset"):
        return info.peak_wset / 2**20
    import resource
    import sys

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        2**20 if sys.platform == "darwin" else 1024
    )


def measure(d: Data, x: dict, c: dict, cache: Path, out: Path) -> None:
    seed = c["seeds"][0]
    fold = Fold.make(d.meta)
    tr = sample(fold.train, seed)
    indices = np.random.default_rng(seed).choice(fold.test, 128, replace=False)
    texts = [d.meta.prompt.iloc[i] for i in indices]
    folder = cache / "standard" / "1.0"
    rules = pd.read_csv(folder / "thresholds.csv")
    rules = rules[(rules.target == f"{c['primary']:.0%}") & (rules.seed == seed)].set_index("strategy")
    # Explicit object reconstruction, independent of feature-cache hits and process imports.
    _tokenizer.cache_clear()
    t = clock()
    fx = FeatureExtractor(tokenizer_revision=c["tokenizer_revision"])
    tok = _tokenizer(c["tokenizer_revision"])
    tokenizer_ms = clock() - t
    from sentence_transformers import SentenceTransformer

    t = clock()
    encoder = SentenceTransformer(
        DEFAULT_MODEL, revision=c["embedding_revision"], device="cpu", local_files_only=True
    )
    init_ms = clock() - t
    t = clock()
    fx.extract(texts[0])
    first_fx = clock() - t
    t = clock()
    encoder.encode([texts[0]], normalize_embeddings=True, show_progress_bar=False)
    first_emb = clock() - t
    data = []
    samples = []
    for name, rep in [("length", "length"), *VARIANTS.items()]:
        base = clock()
        if name != "length":
            model = fit_heads(
                x[rep],
                d.success,
                tr,
                fold.train,
                "gbt" if name.startswith("gbt") else "logreg",
                seed,
                c["router"],
            )
            stream = io.BytesIO()
            joblib.dump(model, stream)
            stream.seek(0)
            base = clock()
            model = joblib.load(stream)
        load_ms = clock() - base
        for paired in [False, True] if name not in {"lr_simple", "length"} else [False]:
            label = ("paired_" if paired else "") + name
            rule = Rule(**json.loads(rules.loc[label, "rule"]))
            series = []
            for prompt in [texts[0], *texts]:
                begin = clock()
                if rep == "simple":
                    vec = np.array([counts(prompt)])
                elif rep == "length":
                    vec = np.array([[len(tok.encode(prompt))]])
                elif rep == "text":
                    vec = extract_many([prompt], fx)[0]
                else:
                    vec = encoder.encode([prompt], normalize_embeddings=True, show_progress_bar=False)
                    if rep == "combined":
                        vec = np.column_stack((extract_many([prompt], fx)[0], vec))
                ready = clock()
                scores = vec if rep == "length" else model.predict(vec, paired=paired)
                rule.decide(scores)
                end = clock()
                series.append([ready - begin, end - ready, end - begin])
            samples.extend(
                dict(question=i, seed=seed, strategy=label, features_ms=f, predict_ms=p, total_ms=t)
                for i, (f, p, t) in zip(indices, series[1:])
            )
            data.append(
                dict(
                    strategy=label,
                    n=len(texts),
                    load_ms=load_ms,
                    first_ms=series[0][-1],
                    **{
                        f"{k}_{metric}_ms": v
                        for k, values in zip(["features", "predict", "total"], np.array(series[1:]).T)
                        for metric, v in zip(
                            ["p05", "p50", "p95", "p99"], np.percentile(values, [5, 50, 95, 99])
                        )
                    },
                )
            )
    memory_cache = {d.meta.prompt.iloc[i]: x["embedding"][i] for i in indices}
    lookup = []
    for text in texts:
        t = clock()
        memory_cache[text].copy()
        lookup.append(clock() - t)
    pd.DataFrame(samples).to_parquet(folder / "timings.parquet", index=False)
    pd.DataFrame(data).to_csv(out / "overhead.csv", index=False)
    dump(
        out / "timing.json",
        dict(
            n=len(texts),
            seed=seed,
            peak_process_mib=peak_mib(),
            tokenizer_init_ms=tokenizer_ms,
            encoder_init_ms=init_ms,
            first_extract_ms=first_fx,
            first_encode_ms=first_emb,
            memory_lookup_p50_ms=np.median(lookup),
            memory_lookup_p95_ms=np.percentile(lookup, 95),
        ),
    )
