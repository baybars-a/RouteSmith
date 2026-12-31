"""Pinned Parquet adapter. Only project the fields needed for offline replay."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.sparse import vstack
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/xroutebench"
CACHE = ROOT / "data/raw/xroutebench"
CONFIG = ROOT / "configs/xroutebench.json"
COUNTS = ["input_tokens", "output_tokens", "token_num"]
KEYS = ["task_name", "metric", "query", "model_name"]
COLUMNS = KEYS + COUNTS + ["performance", "response_time", "embedding_id"]
FAMILIES = {
    "em_mc": "choice",
    "code_eval": "programming",
    "GSM8K": "math",
    "MATH": "math",
    "f1_score": "reading",
}
BENCHMARK = re.compile(
    r"\b(?:mmlu(?:_pro)?|mbpp|gsm8k|hellaswag|aime(?:_2020_2024)?|squad|boolq|openbook_qa|arc_challenge|human_eval|commonsense_qa)\b",
    re.I,
)


def dump(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False, default=lambda x: x.tolist()) + "\n",
        encoding="utf8",
    )


def config(path: Path = CONFIG) -> dict:
    c = json.loads(path.read_text(encoding="utf8"))
    if (
        not re.fullmatch("[a-f0-9]{40}", c["revision"])
        or c["configuration"] != "llmrouter_generic"
        or c["units"] != "USD per million tokens"
        or not 3 <= len(c["models"]) <= 5
        or c["primary"] not in c["targets"]
        or not 0 < c["near"] <= 1
        or not c["seeds"]
        or len(set(c["seeds"])) != len(c["seeds"])
    ):
        raise ValueError("Invalid revision, pool, units, seed or target specification")
    return c


def fetch(c: dict, name: str) -> Path:
    dest = CACHE / c["revision"] / name
    expected = c["sha256"][name]
    if not dest.exists():
        import requests

        url = f"https://huggingface.co/datasets/ulab-ai/xRouteBench/resolve/{c['revision']}/{name}"
        response = requests.get(url, timeout=120)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != expected:
            raise ValueError(f"Download checksum mismatch for {name}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(response.content)
    if hashlib.sha256(dest.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Invalid cache at {dest}. Move the file aside and retry.")
    return dest


def user_text(query: str) -> str:
    if type(query) is not str:
        raise TypeError("Pass only prompt strings")
    return BENCHMARK.sub("", query.split("[User Query]", 1)[-1]).strip()


def clusters(prompts: list[str], threshold: float) -> np.ndarray:
    """All-pairs sparse cosine, no fitted vocabulary or vectors reused for routing."""
    norms = [" ".join(unicodedata.normalize("NFKC", p).casefold().split()) for p in prompts]
    vec = CountVectorizer(analyzer="char", ngram_range=(5, 5), binary=True, dtype=np.float64)
    x = normalize(vec.fit_transform(["^^" + p + "$$" for p in norms]))
    blocks = []
    for start in range(0, len(norms), 256):
        sim = x[start : start + 256] @ x.T
        sim.data[sim.data < threshold - 1e-10] = 0
        sim.eliminate_zeros()
        blocks.append(sim)
    return connected_components(vstack(blocks), directed=False)[1]


def assert_isolated(meta: pd.DataFrame) -> None:
    for field in ["qid", "cluster", "prompt"]:
        if meta.groupby(field).split.nunique().gt(1).any():
            raise ValueError(f"Cross-split contamination in {field}")
    if meta.qid.duplicated().any():
        raise ValueError("Repeated question in grouped table")


def partition(meta: pd.DataFrame, c: dict) -> pd.DataFrame:
    result = meta.copy()
    result["prompt"] = result["query"].map(user_text)
    if not result.prompt.str.len().all():
        raise ValueError("Empty user prompt")
    result["cluster"] = clusters(result.prompt.tolist(), c["near"])
    test = result.split.eq("test")
    overlap = result.cluster.isin(result.loc[test, "cluster"]) & ~test
    result.loc[overlap, "split"] = "excluded"
    dev = result[result.split == "train"]
    split = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=c["split_seed"])
    _, val = next(split.split(dev, groups=dev.cluster))
    result.loc[dev.index[val], "split"] = "validation"
    assert_isolated(result[result.split != "excluded"])
    return result


def summary(x: pd.Series) -> dict:
    return dict(zip(["min", "p50", "p95", "max"], x.quantile([0, 0.5, 0.95, 1]).tolist())) | {
        "mean": float(x.mean()),
        "zero": int((x == 0).sum()),
    }


def validate(d: pd.DataFrame, catalog: list[str]) -> dict:
    if not set(COLUMNS).issubset(d) or d[COLUMNS].isna().any().any():
        raise ValueError("Missing routing fields or values")
    if any(not d[k].map(lambda x: isinstance(x, str) and bool(x.strip())).all() for k in KEYS):
        raise ValueError("Invalid text or identifier")
    if set(d.model_name) - set(catalog) or set(d.metric) - set(FAMILIES):
        raise ValueError("Unknown model identifier or metric")
    if (
        any(not pd.api.types.is_integer_dtype(d[k]) for k in COUNTS + ["embedding_id"])
        or (d[COUNTS] < 0).any().any()
        or not (d.input_tokens + d.output_tokens == d.token_num).all()
    ):
        raise ValueError("Invalid token counts or group ID")
    if (
        not np.isfinite(d[["performance", "response_time"]]).all().all()
        or not d.performance.between(0, 1).all()
        or (d.response_time < 0).any()
    ):
        raise ValueError("Invalid score or historical time")
    if d.duplicated(["embedding_id", "model_name"]).any():
        raise ValueError("Duplicate model outcome within group")
    grouped = d.groupby("embedding_id")
    if grouped[["query", "metric", "task_name"]].nunique().gt(1).any().any():
        raise ValueError("Inconsistent question group")
    counts = d.model_name.value_counts().reindex(catalog, fill_value=0)
    return {
        "rows": len(d),
        "groups": grouped.ngroups,
        "unique_prompts": d["query"].nunique(),
        "duplicate_questions": grouped.ngroups - d["query"].nunique(),
        "duplicate_records": 0,
        "coverage": counts.to_dict(),
        "missing": (grouped.ngroups - counts).to_dict(),
        "tasks": d.drop_duplicates("embedding_id").task_name.value_counts().to_dict(),
        "distributions": {k: summary(d[k]) for k in COUNTS + ["response_time", "performance"]},
        "scores_by_metric": {
            k: summary(g.performance) | {"full": int(g.performance.eq(1).sum()), "n": len(g)}
            for k, g in d.groupby("metric")
        },
    }


@dataclass(frozen=True)
class Data:
    meta: pd.DataFrame
    scores: np.ndarray
    tokens: np.ndarray
    seconds: np.ndarray

    @property
    def success(self) -> np.ndarray:
        return (self.scores == 1).astype(float)


def prepare(c: dict, out: Path = RESULTS) -> Data:
    paths = {
        name: fetch(c, name)
        for name in ["llm_candidates/train.parquet"]
        + [f"{c['configuration']}/{s}.parquet" for s in ("train", "test")]
    }
    prices = pd.read_parquet(paths["llm_candidates/train.parquet"]).set_index(
        "model_name", verify_integrity=True
    )
    models = list(c["models"])
    rates = prices.loc[models, ["input_price_per_1m", "output_price_per_1m"]]
    if (
        not np.array_equal(rates.to_numpy(), list(c["models"].values()))
        or not prices.api_model_id.is_unique
    ):
        raise ValueError("Historical prices or identifiers disagree with the pool")
    report = {
        "revision": c["revision"],
        "configuration": c["configuration"],
        "sha256": c["sha256"],
        "download_utc": {
            k: datetime.fromtimestamp(v.stat().st_mtime, timezone.utc).isoformat()
            for k, v in paths.items()
        },
        "candidate_count": len(prices),
        "pool": prices.loc[models, "api_model_id"].to_dict(),
    }
    frames = []
    for split in ["train", "test"]:
        path = paths[f"{c['configuration']}/{split}.parquet"]
        d = pq.read_table(path, columns=COLUMNS).to_pandas()
        stats = report[split] = validate(d, prices.index.tolist())
        if any(stats["missing"][m] for m in models):
            raise ValueError(f"Incomplete selected pool on {split}: {stats['missing']}")
        d = d[d.model_name.isin(models)].copy()
        d["split"] = split
        d["source"] = split + "-" + d.embedding_id.astype(str)
        frames.append(d)
    all_rows = pd.concat(frames, ignore_index=True)
    meta = all_rows.drop_duplicates("source").sort_values(["split", "embedding_id"]).copy()
    meta["qid"] = meta["query"].map(lambda x: hashlib.sha256(x.encode()).hexdigest())
    report["exact_train_test_overlap"] = int(meta.groupby("qid").split.nunique().gt(1).sum())
    # Alphabetical "test" before "train", then lowest source index.
    meta = meta.drop_duplicates("qid").reset_index(drop=True)
    meta = partition(meta, c)
    report["near_training_removed"] = int(meta.split.eq("excluded").sum())
    report["exclusion_rule"] = (
        "Keep test first then lowest source ID per exact query. Remove training clusters touching test."
    )
    kept = meta[meta.split != "excluded"].reset_index(drop=True)
    report["questions"] = len(kept)
    report["partitions"] = {
        k: {
            "n": len(g),
            "clusters": g.cluster.nunique(),
            "tasks": g.task_name.value_counts().to_dict(),
            "fingerprint": hashlib.sha256("".join(g.qid).encode()).hexdigest(),
        }
        for k, g in kept.groupby("split")
    }
    panel = all_rows.set_index(["source", "model_name"]).reindex(
        pd.MultiIndex.from_product([kept.source, models])
    )

    def matrix(k: str) -> np.ndarray:
        return panel[k].to_numpy().reshape(len(kept), len(models))

    kept["family"] = kept.metric.map(FAMILIES)
    dump(out / "dataset_summary.json", report)
    return Data(
        kept[["qid", "prompt", "task_name", "metric", "family", "split", "cluster"]],
        matrix("performance"),
        np.stack([matrix("input_tokens"), matrix("output_tokens")], axis=2),
        matrix("response_time"),
    )
