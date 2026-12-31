"""Sentence embeddings — the control condition, not the treatment.

Every published router in research/prior_art.md routes on an embedding or a
fine-tuned transformer. RouteSmith builds one too, deliberately, so the
interpretable-feature result has something to be measured against.

Read the framing carefully, because it determines what the headline number
means:

* The embedding router is an **upper bound on what the query text can tell us**.
  It sees the full semantics; the interpretable features see 67 hand-designed
  projections of it.
* The result RouteSmith reports is the **gap**. If interpretable features
  recover most of the embedding router's APGR, that is a strong, deployable,
  auditable finding. If they recover much less, the finding is that routing
  signal lives in semantics that do not reduce to surface features -- which is
  also a real result, and is reported as one.
* The experiment is therefore not rigged. Both outcomes are publishable and the
  direction is not known in advance.

`all-MiniLM-L6-v2` matches what the spec asks for and is the model most
comparable to prior work. It is a real cost, not a free baseline: ~90MB and
tens of milliseconds per query on CPU, against ~1ms for the interpretable
features. That difference is itself part of the comparison, and is reported in
the router-latency table alongside accuracy.

Embeddings are cached to disk keyed by (model, query hash) -- recomputing 1000
embeddings on every training run would dominate the experiment loop.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CACHE_DIR = Path(__file__).resolve().parents[1] / "data" / "embeddings"

_MODEL_CACHE: dict[str, object] = {}


def _load(model_name: str, revision: str | None = None, device: str | None = None):
    key = f"{model_name}@{revision}:{device}"
    if key not in _MODEL_CACHE:
        from sentence_transformers import SentenceTransformer

        _MODEL_CACHE[key] = SentenceTransformer(model_name, revision=revision, device=device)
    return _MODEL_CACHE[key]


def _cache_path(model_name: str, queries: list[str], cache_dir: Path) -> Path:
    """Content-addressed: the file name encodes the model and the exact query
    set, so a changed dataset can never silently reuse stale vectors."""
    h = hashlib.sha1()
    h.update(model_name.encode("utf-8"))
    for q in queries:
        h.update(b"\x00")
        h.update(q.encode("utf-8"))
    slug = model_name.rsplit("/", 1)[-1]
    return cache_dir / f"{slug}-{h.hexdigest()[:16]}.npy"


def embed_queries(
    queries: list[str],
    model_name: str = DEFAULT_MODEL,
    cache_dir: Path | None = None,
    batch_size: int = 64,
    use_cache: bool = True,
    revision: str | None = None,
    device: str | None = None,
) -> np.ndarray:
    """(n_queries, dim) float32 embedding matrix."""
    cache_dir = Path(cache_dir or CACHE_DIR)
    key = f"{model_name}@{revision}-{device}" if revision or device else model_name
    path = _cache_path(key, queries, cache_dir)
    if use_cache and path.exists():
        return np.load(path)

    model = _load(model_name, revision, device)
    vecs = model.encode(
        queries,
        batch_size=batch_size,
        convert_to_numpy=True,
        show_progress_bar=len(queries) > 200,
        normalize_embeddings=True,
    ).astype(np.float32)

    if use_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(path, vecs)
    return vecs


def embedding_names(dim: int) -> list[str]:
    """Names for the embedding columns.

    Deliberately opaque (`emb_000`...): an embedding dimension has no
    interpretation, and giving these placeholder names makes that visible in
    every feature-importance table rather than inviting a post-hoc story about
    what dimension 43 "means".
    """
    return [f"emb_{i:03d}" for i in range(dim)]


def time_embedding_latency(
    queries: list[str], model_name: str = DEFAULT_MODEL, n: int = 50
) -> dict[str, float]:
    """Per-query latency for the embedding router, measured one query at a time.

    Batched throughput would flatter it: a deployed router embeds one incoming
    query, not a batch of 64. The comparison against interpretable-feature
    latency is only meaningful if both are measured the same way.
    """
    import time

    model = _load(model_name)
    model.encode(["warmup"], convert_to_numpy=True)  # exclude lazy init

    lat = []
    for q in queries[:n]:
        t = time.perf_counter()
        model.encode([q], convert_to_numpy=True, normalize_embeddings=True)
        lat.append((time.perf_counter() - t) * 1000)
    arr = np.asarray(lat)
    return {
        "n": len(arr),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "mean_ms": float(arr.mean()),
    }
