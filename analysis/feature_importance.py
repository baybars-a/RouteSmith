"""Phase 4.2 — what the router actually learned, and what it could lose.

    python analysis/feature_importance.py

Three views, deliberately redundant, because each is wrong in a different way:

1. **Logistic-regression coefficients** on standardized features. Signed and
   directly readable: "one standard deviation more entity rarity multiplies the
   odds the small model copes by X". Wrong when features are correlated -- the
   coefficient splits arbitrarily between collinear features -- so the
   correlation table is printed next to it rather than left for the reader to
   wonder about.

2. **SHAP values** for the tree model. Handles interactions and correlation far
   better, and gives a per-example attribution. Wrong in the sense that a large
   SHAP value means "the model used this", not "this is causal".

3. **Group ablation** -- retrain with a whole feature family removed and measure
   the drop in *system-level APGR*, not in AUC. This is the only one of the
   three that answers "what would I lose if I deleted this", and it is the test
   of the project's thesis: a feature family that can be deleted with no APGR
   cost was never explaining anything, however large its coefficient.

The ablation is scored on APGR rather than AUC on purpose. A feature can improve
ranking quality in a region of the score distribution nobody operates in; APGR
weights the whole cost-quality frontier, which is what the router is for.
"""

from __future__ import annotations

import argparse
import json
import sys as _sys
import warnings
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_ROOT))

import numpy as np
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

from data.schema import read_jsonl
from evaluation.system_metrics import apgr, cost_vectors, quality_vectors, sweep
from features.extract import FEATURE_GROUPS, FeatureExtractor, extract_many, group_of
from models.train import candidate_models, stratified_split


# ---------------------------------------------------------------------- #
def logreg_coefficients(model, names: list[str], top: int = 20) -> list[dict[str, Any]]:
    """Signed coefficients from the fitted standardized pipeline.

    Positive => raises P(small model is acceptable) => pushes toward the cheap
    model. Reported as an odds ratio per standard deviation, which is the form
    that can be read aloud in a sentence.
    """
    clf = model.named_steps["clf"] if hasattr(model, "named_steps") else model
    coefs = np.ravel(clf.coef_)
    order = np.argsort(-np.abs(coefs))[:top]
    return [
        {
            "rank": r + 1,
            "feature": names[j],
            "group": group_of(names[j]),
            "coefficient": round(float(coefs[j]), 4),
            "odds_ratio_per_sd": round(float(np.exp(coefs[j])), 4),
            "direction": "favours SMALL model" if coefs[j] > 0 else "favours LARGE model",
        }
        for r, j in enumerate(order)
    ]


def solo_auc(X: np.ndarray, y: np.ndarray, names: list[str], top: int = 10) -> list[dict[str, Any]]:
    """AUC of each feature used alone.

    The spec asks for the top predictive individual features, and a solo AUC is
    the cleanest way to state one: "entity rarity alone separates acceptable
    from unacceptable at AUC 0.74" is a result that stands without a model
    behind it. Direction is normalized so the reported AUC is always >= 0.5, and
    the sign is reported separately.
    """
    out = []
    for j, name in enumerate(names):
        col = X[:, j]
        if col.std() == 0:
            continue
        try:
            a = roc_auc_score(y, col)
        except ValueError:
            continue
        out.append(
            {
                "feature": name,
                "group": group_of(name),
                "auc": round(float(max(a, 1 - a)), 4),
                "direction": "higher => small model copes" if a >= 0.5 else "higher => small model fails",
            }
        )
    out.sort(key=lambda d: -d["auc"])
    return out[:top]


def redundancy(X: np.ndarray, names: list[str], threshold: float = 0.9) -> list[dict[str, Any]]:
    """Feature pairs correlated above `threshold`.

    Printed next to the coefficient table because collinearity is the specific
    reason a logistic-regression coefficient can be misleading. A pair listed
    here means neither coefficient should be read in isolation.
    """
    keep = X.std(0) > 0
    idx = np.where(keep)[0]
    if len(idx) < 2:
        return []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        C = np.corrcoef(X[:, idx], rowvar=False)
    pairs = []
    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            r = C[a, b]
            if abs(r) >= threshold:
                pairs.append(
                    {
                        "feature_a": names[idx[a]],
                        "feature_b": names[idx[b]],
                        "pearson_r": round(float(r), 4),
                    }
                )
    pairs.sort(key=lambda d: -abs(d["pearson_r"]))
    return pairs


def shap_importance(model, X_fit: np.ndarray, names: list[str], top: int = 20) -> dict[str, Any]:
    try:
        import shap
    except ImportError:
        return {"available": False, "reason": "shap not installed (pip install shap)"}
    try:
        explainer = shap.TreeExplainer(model)
        vals = explainer.shap_values(X_fit)
        if isinstance(vals, list):
            vals = vals[-1]
        vals = np.asarray(vals)
        if vals.ndim == 3:  # (n, features, classes)
            vals = vals[..., -1]
        mean_abs = np.abs(vals).mean(0)
        mean_signed = vals.mean(0)
        order = np.argsort(-mean_abs)[:top]
        return {
            "available": True,
            "top": [
                {
                    "rank": r + 1,
                    "feature": names[j],
                    "group": group_of(names[j]),
                    "mean_abs_shap": round(float(mean_abs[j]), 5),
                    "mean_signed_shap": round(float(mean_signed[j]), 5),
                    "direction": "favours SMALL model" if mean_signed[j] > 0 else "favours LARGE model",
                }
                for r, j in enumerate(order)
            ],
            "group_totals": {
                g: round(
                    float(sum(mean_abs[j] for j, n in enumerate(names) if group_of(n) == g)), 5
                )
                for g in list(FEATURE_GROUPS) + ["other"]
            },
        }
    except Exception as exc:  # noqa: BLE001 — SHAP is diagnostic, not load-bearing
        return {"available": False, "reason": f"{type(exc).__name__}: {exc}"}


# ---------------------------------------------------------------------- #
def ablation(
    X: np.ndarray,
    y: np.ndarray,
    names: list[str],
    examples,
    train_idx,
    val_idx,
    test_idx,
    family: str = "logreg",
) -> dict[str, Any]:
    """Drop each feature group, retrain, and measure the loss in APGR and AUC."""
    est, _ = candidate_models()[family]
    fit_idx = np.concatenate([train_idx, val_idx])
    test_examples = [examples[i] for i in test_idx]

    q_small, q_large, mask = quality_vectors(test_examples, scale="binary")
    kept = [ex for ex, m in zip(test_examples, mask) if m]
    cost_small, cost_large = cost_vectors(kept)
    acceptable = np.array([bool(ex.quality_acceptable) for ex in kept])

    def score_subset(cols: np.ndarray) -> tuple[float, float]:
        m = clone(est)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.fit(X[np.ix_(fit_idx, cols)], y[fit_idx])
            s = m.predict_proba(X[np.ix_(test_idx, cols)])[:, 1]
        auc = roc_auc_score(y[test_idx], s) if len(set(y[test_idx])) > 1 else float("nan")
        curve = sweep(s[mask], q_small[mask], q_large[mask], cost_small, cost_large, acceptable)
        return float(auc), apgr(curve)

    all_cols = np.arange(X.shape[1])
    base_auc, base_apgr = score_subset(all_cols)

    results = []
    for group, prefix in FEATURE_GROUPS.items():
        cols = np.array([j for j, n in enumerate(names) if not n.startswith(prefix)])
        n_removed = X.shape[1] - len(cols)
        if len(cols) == 0 or n_removed == 0:
            continue
        auc, ap = score_subset(cols)
        results.append(
            {
                "removed_group": group,
                "n_features_removed": int(n_removed),
                "auc_without": round(auc, 4),
                "auc_delta": round(auc - base_auc, 4),
                "apgr_without": round(ap, 4),
                "apgr_delta": round(ap - base_apgr, 4),
                "verdict": (
                    "load-bearing" if base_apgr - ap > 0.02
                    else "marginal" if base_apgr - ap > 0.005
                    else "removable — this group is not doing work"
                ),
            }
        )
    results.sort(key=lambda d: d["apgr_delta"])

    # The other direction: each group *alone*. A group that carries most of the
    # signal by itself is the finding; a group that is useless alone but
    # load-bearing in the ablation is contributing through interactions.
    solo = []
    for group, prefix in FEATURE_GROUPS.items():
        cols = np.array([j for j, n in enumerate(names) if n.startswith(prefix)])
        if len(cols) == 0:
            continue
        auc, ap = score_subset(cols)
        solo.append(
            {
                "group_alone": group,
                "n_features": int(len(cols)),
                "auc": round(auc, 4),
                "apgr": round(ap, 4),
                "apgr_share_of_full": round(ap / base_apgr, 4) if base_apgr else None,
            }
        )
    solo.sort(key=lambda d: -d["apgr"])

    return {
        "family": family,
        "baseline": {"auc": round(base_auc, 4), "apgr": round(base_apgr, 4)},
        "leave_one_group_out": results,
        "group_alone": solo,
        "reading": (
            "leave_one_group_out answers 'what do I lose by deleting this family'. "
            "group_alone answers 'how far does this family get on its own'. A family "
            "that scores well alone but shows a small ablation delta is redundant with "
            "the others -- its signal is available elsewhere. A family that scores "
            "poorly alone but shows a large ablation delta is contributing through "
            "interactions with other families."
        ),
    }


# ---------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labeled", default=str(_ROOT / "data" / "labeled.jsonl"))
    ap.add_argument("--out", default=str(_ROOT / "results" / "feature_importance.json"))
    ap.add_argument("--artifacts", default=str(_ROOT / "models" / "artifacts"))
    args = ap.parse_args()

    examples = [e for e in read_jsonl(Path(args.labeled)) if e.quality_acceptable is not None]
    if len(examples) < 50:
        raise SystemExit(f"Only {len(examples)} labeled examples — run the pipeline first.")

    X, names = extract_many([ex.query for ex in examples], FeatureExtractor())
    train_idx, val_idx, test_idx, y = stratified_split(examples)
    fit_idx = np.concatenate([train_idx, val_idx])

    report: dict[str, Any] = {
        "n_examples": len(examples),
        "n_features": len(names),
        "top_solo_predictors": solo_auc(X[fit_idx], y[fit_idx], names),
        "feature_redundancy_r_ge_0.9": redundancy(X[fit_idx], names),
    }

    import joblib

    art = Path(args.artifacts)
    lr_path, gbt_path = art / "logreg_interpretable.joblib", art / "gbt_interpretable.joblib"

    if lr_path.exists():
        bundle = joblib.load(lr_path)
        report["logreg_coefficients"] = logreg_coefficients(bundle["model"], bundle["feature_names"])
    else:
        report["logreg_coefficients"] = {"error": f"{lr_path} not found — run models/train.py"}

    if gbt_path.exists():
        bundle = joblib.load(gbt_path)
        report["shap"] = shap_importance(bundle["model"], X[fit_idx], bundle["feature_names"])
    else:
        report["shap"] = {"available": False, "reason": f"{gbt_path} not found"}

    print("Running group ablation (retrains once per group)...")
    report["ablation"] = ablation(X, y, names, examples, train_idx, val_idx, test_idx)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\nTop solo predictors (single-feature AUC):")
    for d in report["top_solo_predictors"]:
        print(f"  {d['auc']:.3f}  {d['feature']:<30} [{d['group']}]  {d['direction']}")

    print("\nLeave-one-group-out ablation (APGR delta):")
    for d in report["ablation"]["leave_one_group_out"]:
        print(f"  -{d['removed_group']:<12} APGR {d['apgr_delta']:+.4f}  AUC {d['auc_delta']:+.4f}  {d['verdict']}")

    print("\nEach group alone:")
    for d in report["ablation"]["group_alone"]:
        print(f"  {d['group_alone']:<12} APGR {d['apgr']:.4f}  ({d['apgr_share_of_full']} of full)  AUC {d['auc']:.4f}")

    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
