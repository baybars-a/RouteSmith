"""Reuse RouteSmith estimators without the live split, CV or train+val refit."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.base import clone

from features.extract import FEATURE_GROUPS, feature_names
from models.train import candidate_models

PRIMARY = "lr_text"
SIMPLE = "lr_simple"
VARIANTS = {
    "lr_simple": "simple",
    "lr_text": "text",
    "gbt_text": "text",
    "lr_embedding": "embedding",
    "gbt_embedding": "embedding",
    "gbt_combined": "combined",
}


@dataclass
class Heads:
    models: list[Any]

    def predict(self, x: np.ndarray, paired: bool = False) -> np.ndarray:
        def score(model):
            if hasattr(model, "booster_"):
                return model.booster_.predict(x, num_threads=1)
            return model.predict_proba(x)[:, 1]

        return np.column_stack([score(m) for m in self.models[: 1 if paired else None]])


def fit_heads(
    x: np.ndarray,
    y: np.ndarray,
    train: np.ndarray,
    permitted: np.ndarray,
    family: str,
    seed: int,
    params: dict,
) -> Heads:
    if not len(train) or not np.isin(train, permitted).all():
        raise ValueError("Only permitted fit indices may enter preprocessing")
    estimator = candidate_models()[family][0]
    if family == "logreg":
        estimator.set_params(clf__C=params["C"], clf__random_state=seed)
    else:
        estimator.set_params(
            **{k: v for k, v in params.items() if k != "C"},
            random_state=seed,
            deterministic=True,
            force_col_wise=True,
        )
    return Heads([clone(estimator).fit(x[train], target) for target in y[train].T])


def ablations(x: np.ndarray) -> dict[str, np.ndarray]:
    names = list(feature_names())
    subsets = {"tokens": x[:, [names.index("c_token_count")]]}
    for name, prefix in FEATURE_GROUPS.items():
        mask = np.array([s.startswith(prefix) for s in names])
        subsets[f"only_{name}"] = x[:, mask]
        subsets[f"drop_{name}"] = x[:, ~mask]
    return subsets
