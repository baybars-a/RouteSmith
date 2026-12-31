"""Prompt-only representation boundary for replay. No panel, labels or IDs."""

from __future__ import annotations

import hashlib
import inspect
from pathlib import Path

import numpy as np

from features import embed, extract


def counts(prompt: str) -> list[int]:
    return [
        len(prompt),
        len(prompt.split()),
        prompt.count("?"),
        sum(not ch.isalnum() and not ch.isspace() for ch in prompt),
    ]


def matrices(prompts: list[str], cache: Path, tokenizer: str, encoder: str) -> dict[str, np.ndarray]:
    if not prompts or any(type(p) is not str or not p or "\0" in p for p in prompts):
        raise TypeError("Expected non-empty plain prompt strings only")
    cache.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(
        (inspect.getsource(extract) + tokenizer + "\0".join(prompts)).encode()
    ).hexdigest()
    path = cache / f"{digest}.npy"
    if not path.exists():
        x, _ = extract.extract_many(prompts, extract.FeatureExtractor(tokenizer_revision=tokenizer))
        np.save(path, x)
    x = np.load(path, allow_pickle=False)
    e = embed.embed_queries(prompts, revision=encoder, device="cpu", cache_dir=cache)
    if (
        x.shape != (len(prompts), len(extract.feature_names()))
        or not np.isfinite(x).all()
        or not np.isfinite(e).all()
    ):
        raise ValueError("Invalid feature matrix")
    return {
        "simple": np.array(list(map(counts, prompts))),
        "text": x,
        "embedding": e,
        "combined": np.column_stack([x, e]),
    }
