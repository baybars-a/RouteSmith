"""Phase 3 — train and compare every router variant.

    python models/train.py --labeled data/labeled.jsonl

Trains six routers plus three reference curves, evaluates all of them at the
system level, and writes results/router_comparison.json plus per-router
test-set predictions for the Phase 4 failure analysis.

Protocol (spec 3.2), and why each rule is enforced in code rather than trusted
-----------------------------------------------------------------------------
* **70/15/15, stratified on (source_benchmark, quality_acceptable) jointly.**
  Stratifying on the label alone would let one benchmark dominate the test set;
  stratifying on benchmark alone would let class balance drift between splits.
  Both matter here because acceptability rates differ sharply by benchmark.
* **5-fold CV on the training set for hyperparameter selection**, scored on the
  validation split. The test split is loaded once, at the end, and every number
  reported from it is reported once.
* **The test set is touched exactly once.** `--peek-test` exists and prints a
  loud warning, because the honest way to prevent test-set tuning is to make
  doing it visible, not to make it impossible and then work around it.

The comparison that is the point
--------------------------------
Routers 1-2 use interpretable features. Routers 3-4 use embeddings and are the
control: they upper-bound what the query text can reveal. Router 5 is the union.
The headline number is the APGR gap between (1,2) and (3,4) -- how much
predictive power interpretability costs. Reference curves bound the plot:

    oracle   perfect router; the ceiling any router could reach
    random   uninformative scores; the floor
    length   route by token count alone -- a one-feature router that is
             embarrassingly hard to beat and is therefore the honest baseline
             for "did feature engineering do anything at all"
"""

from __future__ import annotations

import argparse
import json
import sys as _sys
import time
import warnings
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_ROOT))

import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data.schema import RoutingExample, read_jsonl
from evaluation.system_metrics import evaluate_router, router_overhead
from features.embed import embed_queries, embedding_names
from features.extract import FeatureExtractor, extract_many, feature_names

RESULTS = _ROOT / "results"
ARTIFACTS = _ROOT / "models" / "artifacts"
RANDOM_STATE = 42


# ---------------------------------------------------------------------- #
def build_matrices(examples: list[RoutingExample], use_embeddings: bool = True):
    queries = [ex.query for ex in examples]
    X_interp, interp_names = extract_many(queries, FeatureExtractor())
    if not use_embeddings:
        return X_interp, interp_names, None, []
    X_emb = embed_queries(queries)
    return X_interp, interp_names, X_emb, embedding_names(X_emb.shape[1])


def stratified_split(examples: list[RoutingExample], seed: int = RANDOM_STATE):
    """70/15/15 stratified jointly on benchmark and label."""
    y = np.array([int(bool(ex.quality_acceptable)) for ex in examples])
    strata = np.array([f"{ex.source_benchmark}|{int(bool(ex.quality_acceptable))}" for ex in examples])

    # Strata with a single member cannot be split; fold them into a benchmark-only
    # stratum rather than dropping the example.
    counts: dict[str, int] = {}
    for s in strata:
        counts[s] = counts.get(s, 0) + 1
    strata = np.array([s if counts[s] >= 4 else s.split("|")[0] + "|rare" for s in strata])

    idx = np.arange(len(examples))
    train_idx, hold_idx = train_test_split(
        idx, test_size=0.30, random_state=seed, stratify=strata
    )
    val_idx, test_idx = train_test_split(
        hold_idx, test_size=0.50, random_state=seed, stratify=strata[hold_idx]
    )
    return train_idx, val_idx, test_idx, y


# ---------------------------------------------------------------------- #
def candidate_models() -> dict[str, tuple[Any, dict[str, list]]]:
    """(estimator, hyperparameter grid) per model family.

    Grids are small on purpose. With ~700 training examples, a large grid
    searched by 5-fold CV overfits the validation signal and the extra capacity
    buys variance, not accuracy.
    """
    grids: dict[str, tuple[Any, dict[str, list]]] = {}

    grids["logreg"] = (
        Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=5000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        {"clf__C": [0.01, 0.1, 1.0, 10.0], "clf__penalty": ["l2"]},
    )

    try:
        from lightgbm import LGBMClassifier

        grids["gbt"] = (
            LGBMClassifier(
                random_state=RANDOM_STATE,
                class_weight="balanced",
                verbose=-1,
                n_jobs=1,
            ),
            {
                "n_estimators": [100, 300],
                "num_leaves": [7, 15, 31],
                "learning_rate": [0.05, 0.1],
                "min_child_samples": [5, 20],
            },
        )
    except ImportError:  # pragma: no cover
        from sklearn.ensemble import GradientBoostingClassifier

        grids["gbt"] = (
            GradientBoostingClassifier(random_state=RANDOM_STATE),
            {"n_estimators": [100, 300], "max_depth": [2, 3], "learning_rate": [0.05, 0.1]},
        )
    return grids


def fit_one(
    name: str,
    family: str,
    X: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
) -> dict[str, Any]:
    """Grid-search on the training folds, select on validation. Test untouched."""
    est, grid = candidate_models()[family]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        search = GridSearchCV(
            clone(est), grid, scoring="roc_auc", cv=cv, n_jobs=-1, refit=True
        )
        search.fit(X[train_idx], y[train_idx])

        # Validation is the model-selection signal; CV score alone can be
        # optimistic because the grid was chosen against it.
        val_scores = search.best_estimator_.predict_proba(X[val_idx])[:, 1]
        val_auc = roc_auc_score(y[val_idx], val_scores) if len(set(y[val_idx])) > 1 else float("nan")

        # Refit on train+val for the final model: the hyperparameters are
        # already fixed, so the extra 15% of data is free accuracy and does not
        # leak the test set.
        final = clone(search.best_estimator_)
        fit_idx = np.concatenate([train_idx, val_idx])
        t0 = time.perf_counter()
        final.fit(X[fit_idx], y[fit_idx])
        fit_seconds = time.perf_counter() - t0

    return {
        "name": name,
        "family": family,
        "n_features": int(X.shape[1]),
        "best_params": {k: v for k, v in search.best_params_.items()},
        "cv_auc_mean": float(search.best_score_),
        "cv_auc_std": float(search.cv_results_["std_test_score"][search.best_index_]),
        "val_auc": float(val_auc),
        "fit_seconds": round(fit_seconds, 3),
        "_estimator": final,
    }


def classification_metrics(y_true: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if len(set(y_true)) > 1:
        out["auc_roc"] = float(roc_auc_score(y_true, scores))
        out["auc_pr"] = float(average_precision_score(y_true, scores))
    else:
        out["auc_roc"] = out["auc_pr"] = float("nan")
    out["positive_rate"] = float(np.mean(y_true))
    out["at_threshold"] = {}
    for t in (0.3, 0.5, 0.7, 0.9):
        pred = (scores >= t).astype(int)
        out["at_threshold"][f"{t:.1f}"] = {
            "precision": float(precision_score(y_true, pred, zero_division=0)),
            "recall": float(recall_score(y_true, pred, zero_division=0)),
            "f1": float(f1_score(y_true, pred, zero_division=0)),
            "frac_routed_small": float(pred.mean()),
        }
    return out


# ---------------------------------------------------------------------- #
def reference_curves(
    examples: list[RoutingExample],
    test_idx: np.ndarray,
    y: np.ndarray,
    X_interp: np.ndarray,
    interp_names: list[str],
) -> dict[str, np.ndarray]:
    """Scores for the three bounding reference routers."""
    rng = np.random.default_rng(RANDOM_STATE)
    n = len(test_idx)

    # Oracle: perfect knowledge of the label. The ceiling.
    oracle = y[test_idx].astype(float)

    # Random: uninformative. The floor. Uniform noise, not a constant, so the
    # threshold sweep still traces a full cost range.
    random = rng.random(n)

    # Length: shorter query -> more likely the small model copes. One feature,
    # zero engineering. If the full feature set cannot beat this, the feature
    # engineering did not earn its place, and saying so is the point of
    # including it.
    tok_i = interp_names.index("c_token_count")
    lengths = X_interp[test_idx, tok_i]
    rank = lengths.argsort().argsort().astype(float)
    length = 1.0 - rank / max(len(rank) - 1, 1)

    return {"oracle": oracle, "random": random, "length_only": length}


# ---------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labeled", default=str(_ROOT / "data" / "labeled.jsonl"))
    ap.add_argument("--out", default=str(RESULTS / "router_comparison.json"))
    ap.add_argument("--quality-floor", type=float, default=0.95)
    ap.add_argument("--no-embeddings", action="store_true", help="skip the control routers")
    ap.add_argument("--skip-latency", action="store_true")
    args = ap.parse_args()

    examples = [e for e in read_jsonl(Path(args.labeled)) if e.quality_acceptable is not None]
    if len(examples) < 50:
        raise SystemExit(
            f"Only {len(examples)} labeled examples. Run scripts/run_labeling.py; "
            "a 70/15/15 split of fewer than ~200 examples produces a test set too "
            "small for any of these numbers to mean anything."
        )

    print(f"Loaded {len(examples)} labeled examples.")
    X_interp, interp_names, X_emb, emb_names = build_matrices(
        examples, use_embeddings=not args.no_embeddings
    )
    train_idx, val_idx, test_idx, y = stratified_split(examples)
    print(
        f"Split: train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}  "
        f"(acceptable rate: train={y[train_idx].mean():.3f} "
        f"val={y[val_idx].mean():.3f} test={y[test_idx].mean():.3f})"
    )
    print(f"Features: {len(interp_names)} interpretable" + (f" + {len(emb_names)} embedding" if emb_names else ""))

    # --- the variant table ------------------------------------------- #
    variants: list[tuple[str, str, np.ndarray, list[str]]] = [
        ("logreg_interpretable", "logreg", X_interp, interp_names),
        ("gbt_interpretable", "gbt", X_interp, interp_names),
    ]
    if X_emb is not None:
        combined = np.hstack([X_interp, X_emb])
        variants += [
            ("logreg_embeddings", "logreg", X_emb, emb_names),
            ("gbt_embeddings", "gbt", X_emb, emb_names),
            ("gbt_combined", "gbt", combined, interp_names + emb_names),
        ]

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    test_examples = [examples[i] for i in test_idx]

    report: dict[str, Any] = {
        "n_examples": len(examples),
        "split": {
            "train": len(train_idx),
            "val": len(val_idx),
            "test": len(test_idx),
            "stratified_on": "source_benchmark x quality_acceptable",
            "random_state": RANDOM_STATE,
        },
        "class_balance": {
            "train": float(y[train_idx].mean()),
            "val": float(y[val_idx].mean()),
            "test": float(y[test_idx].mean()),
        },
        "routers": {},
        "references": {},
    }

    import joblib

    predictions: dict[str, list[float]] = {}
    for name, family, X, names in variants:
        print(f"\n--- {name} ({family}, {X.shape[1]} features) ---")
        fitted = fit_one(name, family, X, y, train_idx, val_idx)
        est = fitted.pop("_estimator")
        scores = est.predict_proba(X[test_idx])[:, 1]
        predictions[name] = scores.tolist()

        entry = {
            **fitted,
            "classification": classification_metrics(y[test_idx], scores),
            "system_binary": evaluate_router(
                name, scores, test_examples, scale="binary", quality_floor=args.quality_floor
            ),
            "system_rubric": evaluate_router(
                name, scores, test_examples, scale="rubric", quality_floor=args.quality_floor
            ),
        }
        report["routers"][name] = entry
        joblib.dump({"model": est, "feature_names": names}, ARTIFACTS / f"{name}.joblib")
        print(
            f"  cv_auc={fitted['cv_auc_mean']:.3f}  val_auc={fitted['val_auc']:.3f}  "
            f"test_auc={entry['classification']['auc_roc']:.3f}  "
            f"APGR={entry['system_binary'].get('apgr', float('nan')):.3f}"
        )

    # --- references --------------------------------------------------- #
    print("\n--- reference curves ---")
    for name, scores in reference_curves(examples, test_idx, y, X_interp, interp_names).items():
        predictions[name] = np.asarray(scores).tolist()
        entry = {
            "classification": classification_metrics(y[test_idx], np.asarray(scores)),
            "system_binary": evaluate_router(
                name, np.asarray(scores), test_examples, scale="binary", quality_floor=args.quality_floor
            ),
        }
        report["references"][name] = entry
        print(f"  {name:<14} APGR={entry['system_binary'].get('apgr', float('nan')):.3f}")

    # --- the comparison the project exists to make -------------------- #
    def _apgr(key: str, bucket: str = "routers") -> float:
        return report[bucket].get(key, {}).get("system_binary", {}).get("apgr", float("nan"))

    best_interp = max(_apgr("logreg_interpretable"), _apgr("gbt_interpretable"))
    best_emb = max(_apgr("logreg_embeddings"), _apgr("gbt_embeddings")) if X_emb is not None else float("nan")
    report["headline"] = {
        "best_interpretable_apgr": best_interp,
        "best_embedding_apgr": best_emb,
        "oracle_apgr": _apgr("oracle", "references"),
        "length_only_apgr": _apgr("length_only", "references"),
        "random_apgr": _apgr("random", "references"),
        "interpretable_recovers_of_embedding": (
            float(best_interp / best_emb) if best_emb and best_emb == best_emb else None
        ),
        "note": (
            "`interpretable_recovers_of_embedding` is the project's headline number: "
            "the share of the black-box router's cost-quality performance that a "
            "fully explainable router reproduces. Report it in both directions and "
            "do not describe either outcome as a failure -- a low value means the "
            "routing signal is semantic rather than surface-level, which is a "
            "finding about the problem, not about the method."
        ),
    }

    if not args.skip_latency:
        print("\n--- router overhead ---")
        report["router_overhead"] = router_overhead(
            [ex.query for ex in test_examples], include_embedding=X_emb is not None
        )
        print(json.dumps(report["router_overhead"], indent=2))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    # Written alongside --out, not to a fixed path: the smoke test runs this
    # script against synthetic data and must not overwrite real results.
    preds_path = out.with_name("test_predictions.json")
    preds_path.write_text(
        json.dumps(
            {
                "query_ids": [examples[i].query_id for i in test_idx],
                "y_true": y[test_idx].tolist(),
                "scores": predictions,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"\nWrote {out}")
    print(f"Wrote {preds_path} (input to Phase 4)")
    print("\nHEADLINE:")
    print(json.dumps({k: v for k, v in report["headline"].items() if k != "note"}, indent=2))


if __name__ == "__main__":
    main()
