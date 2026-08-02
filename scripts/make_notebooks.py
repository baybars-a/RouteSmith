"""Generate the three analysis notebooks the project spec calls for.

    python scripts/make_notebooks.py

The notebooks are generated rather than hand-authored so their content is
version-controlled as readable Python here, and so a stale notebook can be
regenerated instead of silently drifting from the modules it calls. They are
written unexecuted: running them is the reader's job, and their outputs depend
on data that must be produced first.

Each notebook is thin on purpose. The logic lives in analysis/*.py and
evaluation/*.py, which are importable, testable, and runnable from
scripts/run_full_pipeline.sh. A notebook that reimplements analysis in cells is
a notebook whose numbers cannot be reproduced by a script.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "analysis"

BOOT = """\
import json, sys
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "analysis" else Path.cwd()
sys.path.insert(0, str(ROOT))

import numpy as np, pandas as pd, matplotlib.pyplot as plt
pd.set_option("display.max_rows", 120)
pd.set_option("display.width", 160)
plt.rcParams["figure.dpi"] = 110
"""


def md(*lines: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": "\n".join(lines)}


def code(src: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": src.rstrip(),
    }


def notebook(cells: list[dict]) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.13"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


# ---------------------------------------------------------------------- #
FEATURE_EXPLORATION = notebook([
    md(
        "# Feature exploration (Phase 2.2)",
        "",
        "**Run this before training anything.** The project spec's Phase 2 checkpoint is:",
        "if no individual feature reaches AUC > 0.6, the feature set is not capturing the",
        "right signal and the answer is to rethink the features, not to train a bigger model.",
        "",
        "This notebook answers four questions:",
        "1. Which features correlate with `quality_acceptable`?",
        "2. How do the distributions differ between acceptable and unacceptable cases?",
        "3. Which five features are the strongest *solo* predictors, by AUC?",
        "4. Which features are redundant with each other?",
        "",
        "> A finding like *\"entity rarity has an AUC of 0.74 as a solo predictor\"* is a",
        "> result worth presenting in its own right. It does not need a model behind it.",
        "",
        "**Prerequisite:** `data/labeled.jsonl` (run `scripts/run_labeling.py`).",
    ),
    code(BOOT),
    code(
        'from data.schema import read_jsonl\n'
        'from features.extract import FeatureExtractor, extract_many, group_of\n'
        '\n'
        'examples = [e for e in read_jsonl(ROOT / "data" / "labeled.jsonl")\n'
        '            if e.quality_acceptable is not None]\n'
        'print(f"{len(examples)} labeled examples")\n'
        '\n'
        'X, names = extract_many([e.query for e in examples], FeatureExtractor())\n'
        'y = np.array([int(bool(e.quality_acceptable)) for e in examples])\n'
        'df = pd.DataFrame(X, columns=names)\n'
        'df["acceptable"] = y\n'
        'df["benchmark"] = [e.source_benchmark for e in examples]\n'
        'df["label_source"] = [e.metadata.get("label_source") for e in examples]\n'
        '\n'
        'print(f"\\nAcceptability rate overall: {y.mean():.3f}")\n'
        'display(df.groupby("benchmark")["acceptable"].agg(["count", "mean"]))'
    ),
    md(
        "## 1. Correlation of each feature with the label",
        "",
        "Point-biserial correlation, which for a binary outcome is just Pearson's r.",
        "Sign matters: positive means the feature rises when the small model copes.",
    ),
    code(
        'corr = (df[names].corrwith(df["acceptable"])\n'
        '        .rename("r_with_acceptable").to_frame())\n'
        'corr["abs_r"] = corr["r_with_acceptable"].abs()\n'
        'corr["group"] = [group_of(n) for n in corr.index]\n'
        'corr = corr.sort_values("abs_r", ascending=False)\n'
        'display(corr.head(20).round(4))\n'
        '\n'
        'fig, ax = plt.subplots(figsize=(8, 7))\n'
        'top = corr.head(20).iloc[::-1]\n'
        'ax.barh(top.index, top["r_with_acceptable"],\n'
        '        color=["#00798c" if v > 0 else "#d1495b" for v in top["r_with_acceptable"]])\n'
        'ax.axvline(0, color="#333", lw=1)\n'
        'ax.set_xlabel("correlation with quality_acceptable  (>0 => small model copes)")\n'
        'ax.set_title("Feature correlation with the routing label")\n'
        'ax.spines[["top", "right"]].set_visible(False)\n'
        'plt.tight_layout()'
    ),
    md(
        "## 2. Distributions: acceptable vs. unacceptable",
        "",
        "Correlation summarizes a relationship into one number and hides the shape.",
        "A feature can have near-zero r and still separate the classes non-monotonically,",
        "which a tree model would exploit and a linear one would not.",
    ),
    code(
        'top_feats = corr.head(9).index.tolist()\n'
        'fig, axes = plt.subplots(3, 3, figsize=(14, 10))\n'
        'for ax, feat in zip(axes.ravel(), top_feats):\n'
        '    for label, colour in ((1, "#00798c"), (0, "#d1495b")):\n'
        '        vals = df.loc[df["acceptable"] == label, feat]\n'
        '        ax.hist(vals, bins=25, alpha=0.55, color=colour, density=True,\n'
        '                label="acceptable" if label else "unacceptable")\n'
        '    ax.set_title(feat, fontsize=10)\n'
        '    ax.spines[["top", "right"]].set_visible(False)\n'
        'axes.ravel()[0].legend(fontsize=8)\n'
        'plt.tight_layout()'
    ),
    md(
        "## 3. Top solo predictors — the Phase 2 checkpoint",
        "",
        "**Gate: at least one feature must exceed AUC 0.60.** If nothing does, stop and",
        "rethink the feature set before training. Passing this gate with a thin margin is",
        "also information: it predicts a low ceiling for the interpretable router.",
    ),
    code(
        'from analysis.feature_importance import solo_auc\n'
        '\n'
        'solo = pd.DataFrame(solo_auc(X, y, names, top=15))\n'
        'display(solo)\n'
        '\n'
        'best = solo["auc"].max()\n'
        'print(f"\\nBest single-feature AUC: {best:.4f}")\n'
        'if best > 0.60:\n'
        '    print("PHASE 2 CHECKPOINT: PASS — at least one feature carries real signal.")\n'
        'else:\n'
        '    print("PHASE 2 CHECKPOINT: FAIL — no single feature exceeds AUC 0.60.")\n'
        '    print("Rethink the feature set before training models. Adding capacity will not help.")'
    ),
    md(
        "## 4. Redundancy",
        "",
        "Highly correlated features split a coefficient arbitrarily between themselves,",
        "which makes the logistic-regression story unreliable. Pairs listed here should",
        "not have their coefficients read in isolation.",
    ),
    code(
        'from analysis.feature_importance import redundancy\n'
        '\n'
        'pairs = pd.DataFrame(redundancy(X, names, threshold=0.9))\n'
        'display(pairs if len(pairs) else "No pairs with |r| >= 0.9.")\n'
        '\n'
        'sub = corr.head(25).index.tolist()\n'
        'fig, ax = plt.subplots(figsize=(11, 9))\n'
        'im = ax.imshow(df[sub].corr(), cmap="RdBu_r", vmin=-1, vmax=1)\n'
        'ax.set_xticks(range(len(sub))); ax.set_xticklabels(sub, rotation=90, fontsize=7)\n'
        'ax.set_yticks(range(len(sub))); ax.set_yticklabels(sub, fontsize=7)\n'
        'plt.colorbar(im, fraction=0.045)\n'
        'ax.set_title("Correlation among the 25 most label-correlated features")\n'
        'plt.tight_layout()'
    ),
    md(
        "## 5. Does the signal hold within each benchmark?",
        "",
        "A feature can look predictive purely because it separates benchmarks, and the",
        "benchmarks have different acceptability rates. That is a confound, not a finding:",
        "such a feature would not generalize to a new task distribution. A feature that",
        "keeps its sign *within* every benchmark is carrying real signal.",
    ),
    code(
        'rows = []\n'
        'for feat in corr.head(12).index:\n'
        '    row = {"feature": feat, "overall": df[feat].corr(df["acceptable"])}\n'
        '    for b, g in df.groupby("benchmark"):\n'
        '        row[b] = g[feat].corr(g["acceptable"]) if g[feat].std() > 0 else np.nan\n'
        '    rows.append(row)\n'
        'within = pd.DataFrame(rows).set_index("feature").round(3)\n'
        'display(within)\n'
        'print("\\nFeatures whose sign flips across benchmarks are confounded with task type —")\n'
        'print("treat their coefficients with suspicion and say so in results/summary.md.")'
    ),
])

# ---------------------------------------------------------------------- #
FEATURE_IMPORTANCE = notebook([
    md(
        "# Feature importance (Phase 4.2)",
        "",
        "Three views of what the router learned, each wrong in a different way:",
        "",
        "| View | Answers | Fails when |",
        "|---|---|---|",
        "| LR coefficients | \"which direction, how strongly\" | features are collinear |",
        "| SHAP | \"what did the tree actually use\" | you read it as causal |",
        "| Ablation | \"what would I lose by deleting this\" | never — this is the real test |",
        "",
        "**Prerequisites:** `models/train.py` and `analysis/feature_importance.py` have run.",
    ),
    code(BOOT),
    code(
        'imp = json.loads((ROOT / "results" / "feature_importance.json").read_text())\n'
        'print(f\'{imp["n_examples"]} examples, {imp["n_features"]} interpretable features\')'
    ),
    md("## 1. Logistic-regression coefficients", "",
       "Standardized, so magnitudes are comparable. The odds ratio column is the",
       "reader-friendly form: *one standard deviation more of this feature multiplies",
       "the odds the small model copes by X*."),
    code(
        'coefs = pd.DataFrame(imp["logreg_coefficients"])\n'
        'display(coefs)\n'
        '\n'
        'from analysis.plots import feature_importance_bars\n'
        'feature_importance_bars(imp, ROOT / "results" / "figures" / "feature_coefficients.png")\n'
        'plt.show()'
    ),
    md("## 2. SHAP", "",
       "Tree model attributions. `group_totals` aggregates mean |SHAP| by feature family",
       "and is the cleanest single answer to *which hypothesis about small-model failure",
       "carries the most weight*."),
    code(
        'shap_info = imp.get("shap", {})\n'
        'if shap_info.get("available"):\n'
        '    display(pd.DataFrame(shap_info["top"]))\n'
        '    totals = pd.Series(shap_info["group_totals"]).sort_values(ascending=False)\n'
        '    ax = totals.plot.bar(figsize=(7, 4), color="#00798c", alpha=0.9)\n'
        '    ax.set_ylabel("total mean |SHAP|"); ax.set_title("Feature-family contribution")\n'
        '    ax.spines[["top", "right"]].set_visible(False)\n'
        '    plt.tight_layout(); plt.show()\n'
        'else:\n'
        '    print("SHAP unavailable:", shap_info.get("reason"))'
    ),
    md("## 3. Ablation — the test that matters", "",
       "Scored on **APGR**, not AUC: a feature can improve ranking in a score region",
       "nobody operates in, and APGR weights the whole cost-quality frontier.",
       "",
       "Read the two tables together. A family that scores well *alone* but shows a small",
       "ablation delta is redundant — its signal is available elsewhere. A family that",
       "scores poorly alone but shows a large delta is contributing through interactions."),
    code(
        'abl = imp["ablation"]\n'
        'print("baseline:", abl["baseline"])\n'
        'display(pd.DataFrame(abl["leave_one_group_out"]))\n'
        'display(pd.DataFrame(abl["group_alone"]))\n'
        '\n'
        'from analysis.plots import ablation_bars\n'
        'ablation_bars(imp, ROOT / "results" / "figures" / "ablation.png")\n'
        'plt.show()'
    ),
    md("## 4. Write down the answer", "",
       "Before moving on, state in one sentence each:",
       "",
       "- Which feature family is load-bearing, and what that says about *why* the small model fails.",
       "- Which family is removable, and whether that means the hypothesis was wrong or just redundant.",
       "- Whether the top coefficients survive the collinearity check from `feature_exploration.ipynb`.",
       "",
       "These sentences go into `results/summary.md` §4 and `analysis/failure_taxonomy.md` §4."),
])

# ---------------------------------------------------------------------- #
PARETO = notebook([
    md(
        "# The Pareto curve (Phase 3.3 / 5.1)",
        "",
        "> *\"The Pareto curve is the deliverable. Everything else supports it. If the Pareto",
        "> curve isn't compelling, the project failed. If it is, the project succeeded.\"*",
        "",
        "**Prerequisite:** `models/train.py` has written `results/router_comparison.json`.",
        "",
        "Read the curve like this:",
        "- **x** = cost saved against always-large. **y** = quality kept. Up and right is better.",
        "- The **oracle** is the ceiling. The gap between your router and the oracle is",
        "  router error; the gap between the oracle and the top-right corner is small-model",
        "  incapability. Those two gaps call for completely different next investments.",
        "- **`length_only`** is the honest baseline. A router that does not beat sorting by",
        "  token count did not earn its feature engineering.",
        "- Quality retention **above 100%** is real, not a plotting artifact — see",
        "  `evaluation/system_metrics.py`.",
    ),
    code(BOOT),
    code(
        'report = json.loads((ROOT / "results" / "router_comparison.json").read_text())\n'
        'print("split:", report["split"])\n'
        'print("class balance:", {k: round(v, 3) for k, v in report["class_balance"].items()})\n'
        'print()\n'
        'print(json.dumps({k: v for k, v in report["headline"].items() if k != "note"}, indent=2))'
    ),
    md("## 1. The router comparison table", "",
       "Everything the spec's §5.1 item 3 asks for: every variant, its AUC, and its",
       "system-level metrics side by side."),
    code(
        'rows = []\n'
        'for bucket in ("routers", "references"):\n'
        '    for name, e in report.get(bucket, {}).items():\n'
        '        sysm = e.get("system_binary", {})\n'
        '        rec = sysm.get("recommended", {})\n'
        '        rows.append({\n'
        '            "router": name, "kind": bucket[:-1],\n'
        '            "n_features": e.get("n_features"),\n'
        '            "test_auc": e.get("classification", {}).get("auc_roc"),\n'
        '            "test_auc_pr": e.get("classification", {}).get("auc_pr"),\n'
        '            "APGR": sysm.get("apgr"),\n'
        '            "CPT(50%)": sysm.get("cpt", {}).get("cpt_50"),\n'
        '            "CPT(80%)": sysm.get("cpt", {}).get("cpt_80"),\n'
        '            "cost_reduction@floor": rec.get("cost_reduction"),\n'
        '            "quality_retention@floor": rec.get("quality_retention"),\n'
        '            "failure_rate@floor": rec.get("failure_rate"),\n'
        '        })\n'
        'table = pd.DataFrame(rows).sort_values("APGR", ascending=False).round(4)\n'
        'display(table)\n'
        'table.to_csv(ROOT / "results" / "router_comparison.csv", index=False)\n'
        'print("wrote results/router_comparison.csv")'
    ),
    md("## 2. The figures"),
    code(
        'from analysis.plots import regenerate_all\n'
        'for p in regenerate_all():\n'
        '    print("wrote", p.relative_to(ROOT))'
    ),
    code(
        'from IPython.display import Image, display as show\n'
        'for f in ("pareto_curve.png", "pgr_vs_calls.png", "failure_rate.png", "apgr_comparison.png"):\n'
        '    show(Image(filename=str(ROOT / "results" / "figures" / f)))'
    ),
    md("## 3. The recommended operating point", "",
       "Chosen by an explicit policy — *retain at least the quality floor, then save as",
       "much as possible* — not by maximizing a blended score after seeing the data.",
       "Vary the floor below to see how the recommendation moves; that sensitivity is",
       "itself worth reporting, because it tells a buyer how much the choice of floor matters."),
    code(
        'from data.schema import read_jsonl\n'
        'from evaluation.system_metrics import evaluate_router\n'
        '\n'
        'ROUTER = "logreg_interpretable"\n'
        'print(report["routers"][ROUTER]["system_binary"]["recommended"].get("statement", ""))\n'
        '\n'
        'preds = json.loads((ROOT / "results" / "test_predictions.json").read_text())\n'
        'by_id = {e.query_id: e for e in read_jsonl(ROOT / "data" / "labeled.jsonl")}\n'
        'test_examples = [by_id[q] for q in preds["query_ids"]]\n'
        'scores = np.asarray(preds["scores"][ROUTER])\n'
        '\n'
        'rows = []\n'
        'for floor in (0.90, 0.92, 0.95, 0.97, 0.99, 1.00):\n'
        '    r = evaluate_router(ROUTER, scores, test_examples, quality_floor=floor)["recommended"]\n'
        '    rows.append({"quality_floor": floor, **({k: r.get(k) for k in\n'
        '        ("found", "threshold", "frac_small", "quality_retention",\n'
        '         "cost_reduction", "failure_rate", "pgr")})})\n'
        'display(pd.DataFrame(rows).round(4))'
    ),
    md("## 4. Sanity checks before you quote any of this", "",
       "Run these. A Pareto curve that fails them is not a result."),
    code(
        'checks = []\n'
        'best = report["headline"]["best_interpretable_apgr"]\n'
        'checks.append(("beats the random reference",\n'
        '               best > report["headline"]["random_apgr"]))\n'
        'checks.append(("beats routing by query length alone",\n'
        '               best > report["headline"]["length_only_apgr"]))\n'
        'checks.append(("stays below the oracle ceiling",\n'
        '               best <= report["headline"]["oracle_apgr"] + 1e-9))\n'
        'checks.append(("test set is large enough to mean anything (n >= 100)",\n'
        '               report["split"]["test"] >= 100))\n'
        'checks.append(("class balance is similar across splits",\n'
        '               max(report["class_balance"].values()) -\n'
        '               min(report["class_balance"].values()) < 0.10))\n'
        'ov = report.get("router_overhead", {}).get("interpretable_features", {})\n'
        'if ov:\n'
        '    checks.append((f\'router overhead p99 {ov["p99_ms"]:.1f}ms under the 100ms budget\',\n'
        '                   ov["p99_ms"] < 100))\n'
        '\n'
        'for label, ok in checks:\n'
        '    print(("PASS  " if ok else "FAIL  ") + label)\n'
        'if not all(ok for _, ok in checks):\n'
        '    print("\\nAt least one check failed. Resolve it before writing results/summary.md.")'
    ),
])


def main() -> None:
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    for name, nb in (
        ("feature_exploration.ipynb", FEATURE_EXPLORATION),
        ("feature_importance.ipynb", FEATURE_IMPORTANCE),
        ("pareto_curve.ipynb", PARETO),
    ):
        path = ANALYSIS / name
        path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
        print(f"wrote {path.relative_to(ROOT)}  ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
