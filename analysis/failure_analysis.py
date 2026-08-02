"""Phase 4.1 — error taxonomy for the router's wrong decisions.

    python analysis/failure_analysis.py

Writes analysis/failure_taxonomy.md and results/failure_taxonomy.json.

This is what separates the project from a leaderboard entry. Every prior system
in research/prior_art.md reports *that* its router is N% accurate; none reports
*why* the residual errors happen. "The router is 78% accurate" and "the router's
residual errors are 60% knowledge gaps, which is a retrieval problem rather than
a routing problem" are different claims, and only the second one tells anyone
what to build next.

Two error directions, with sharply different costs
--------------------------------------------------
**False positive** (routed small, answer unacceptable) -- quality lost. The
dangerous direction. Categorized in detail, because the category determines the
remedy: a knowledge gap argues for retrieval, an instruction-following failure
argues for a better small model or a constrained decoder, and a format failure
argues for a validator, which is far cheaper than either.

**False negative** (routed large unnecessarily) -- money wasted. Diagnosed
through the feature values that pushed the router toward caution, so the answer
to "why was it wrong" is a specific misleading feature rather than a shrug.

Categorizing the false positives
--------------------------------
Where the LLM judge ran, it already emitted `primary_weakness` for the failing
response -- a categorization produced at scoring time by a model that read the
answer, which is better evidence than any post-hoc heuristic. That is used
first. Where it is unavailable (the objective slice), the benchmark's own
failure mode supplies the category: an MBPP test that raises AssertionError is a
reasoning failure, a SyntaxError is a format failure, a timeout is a reasoning
failure. Only what neither covers falls back to the heuristics here, and the
provenance of every label is recorded so a reader can discount the weak ones.
"""

from __future__ import annotations

import argparse
import json
import sys as _sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_ROOT))

import numpy as np

from data.schema import RoutingExample, read_jsonl
from features.extract import FeatureExtractor, feature_names

CATEGORIES = {
    "knowledge_gap": "Small model lacked the factual knowledge the query required.",
    "instruction_following": "Small model did not follow an explicit instruction or constraint.",
    "reasoning_failure": "Small model produced an incorrect reasoning or computation chain.",
    "format_failure": "Small model produced the wrong structure, syntax, or output shape.",
    "confabulation": "Small model fabricated content stated confidently as fact.",
    "incomplete": "Small model answered only part of what was asked.",
    "other": "Does not fit the categories above; see the examples.",
}

# LLM-judge `primary_weakness` -> taxonomy category.
_JUDGE_MAP = {
    "factual_error": "knowledge_gap",
    "fabrication": "confabulation",
    "instruction_violation": "instruction_following",
    "format_error": "format_failure",
    "reasoning_error": "reasoning_failure",
    "incomplete": "incomplete",
    "none": "other",
    "other": "other",
}

# Execution error text -> category, for the MBPP slice.
_EXEC_MAP = [
    ("SyntaxError", "format_failure"),
    ("IndentationError", "format_failure"),
    ("no code block found", "format_failure"),
    ("NameError", "instruction_following"),  # wrong function name = ignored the spec
    ("TypeError", "reasoning_failure"),
    ("AssertionError", "reasoning_failure"),
    ("IndexError", "reasoning_failure"),
    ("KeyError", "reasoning_failure"),
    ("ValueError", "reasoning_failure"),
    ("ZeroDivisionError", "reasoning_failure"),
    ("RecursionError", "reasoning_failure"),
    ("timeout", "reasoning_failure"),
    ("ImportError", "format_failure"),
    ("ModuleNotFoundError", "format_failure"),
]


def categorize(ex: RoutingExample) -> tuple[str, str]:
    """Return (category, provenance) for a failing small-model response."""
    judged = ((ex.metadata.get("judge") or {}).get("small") or {})
    if judged.get("ok") and judged.get("primary_weakness") in _JUDGE_MAP:
        cat = _JUDGE_MAP[judged["primary_weakness"]]
        if cat != "other":
            return cat, "llm_judge"

    obj = ((ex.metadata.get("objective_grade") or {}).get("small") or {})
    err = str(obj.get("error", ""))
    if err:
        for needle, cat in _EXEC_MAP:
            if needle in err:
                return cat, "execution_error"
    if obj.get("extracted") is None and ex.metadata.get("grader") == "mcq_letter":
        return "format_failure", "answer_unextractable"

    # MMLU: the model picked a letter and the letter was wrong. On a
    # knowledge benchmark with no reasoning chain to inspect, that is a
    # knowledge gap by construction -- and saying so is honest, because the
    # benchmark cannot distinguish "didn't know" from "reasoned badly".
    if ex.metadata.get("grader") == "mcq_letter" and obj.get("correct") is False:
        return "knowledge_gap", "benchmark_by_construction"

    if judged.get("ok"):
        return _JUDGE_MAP.get(judged.get("primary_weakness", "other"), "other"), "llm_judge"
    return "other", "uncategorized"


# ---------------------------------------------------------------------- #
def analyze(
    examples: list[RoutingExample],
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    route_small = scores >= threshold
    fx = FeatureExtractor()
    names = list(feature_names())
    X = np.array([[fx.extract(ex.query).get(n, 0.0) for n in names] for ex in examples])

    fp_idx = np.where(route_small & (y_true == 0))[0]   # routed small, was bad
    fn_idx = np.where((~route_small) & (y_true == 1))[0]  # routed large, needn't have
    tp_idx = np.where(route_small & (y_true == 1))[0]
    tn_idx = np.where((~route_small) & (y_true == 0))[0]

    # --- false positives: the dangerous direction --------------------- #
    fp_cats: Counter = Counter()
    fp_prov: Counter = Counter()
    by_bench: dict[str, Counter] = defaultdict(Counter)
    examples_by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for i in fp_idx:
        ex = examples[i]
        cat, prov = categorize(ex)
        fp_cats[cat] += 1
        fp_prov[prov] += 1
        by_bench[ex.source_benchmark][cat] += 1
        if len(examples_by_cat[cat]) < 3:
            judged = ((ex.metadata.get("judge") or {}).get("small") or {})
            obj = ((ex.metadata.get("objective_grade") or {}).get("small") or {})
            examples_by_cat[cat].append(
                {
                    "query_id": ex.query_id,
                    "benchmark": ex.source_benchmark,
                    "router_score": float(scores[i]),
                    "query": ex.query[:400],
                    "small_response": (ex.small_model_response or "")[:400],
                    "evidence": judged.get("justification") or obj.get("error") or "",
                    "provenance": prov,
                }
            )

    # --- false negatives: which feature misled the router? ------------ #
    # Standardize against the true-positive population (queries the router
    # correctly trusted). A feature that is several sigma higher on the
    # false negatives is what made the router flinch.
    fn_drivers: list[dict[str, Any]] = []
    if len(fn_idx) >= 3 and len(tp_idx) >= 3:
        mu = X[tp_idx].mean(0)
        # Scale by the std over the WHOLE test set, not over the true positives.
        # A feature that happens to be constant among correctly-trusted queries
        # gives a near-zero denominator and produces a meaningless z in the
        # millions; the global std is the stable scale and is what "one standard
        # deviation" should mean here anyway. Features that are constant across
        # the entire test set carry no information and are dropped outright.
        sigma_global = X.std(0)
        informative = sigma_global > 1e-8
        z = np.zeros(X.shape[1])
        z[informative] = (X[fn_idx].mean(0)[informative] - mu[informative]) / sigma_global[informative]

        order = [j for j in np.argsort(-np.abs(z)) if informative[j]][:10]
        fn_drivers = [
            {
                "feature": names[j],
                "z_vs_correctly_trusted": round(float(z[j]), 3),
                "mean_on_false_negatives": round(float(X[fn_idx, j].mean()), 3),
                "mean_on_true_positives": round(float(mu[j]), 3),
                "test_set_sd": round(float(sigma_global[j]), 4),
                "reading": (
                    f"{names[j]} runs {abs(z[j]):.2f} sd "
                    f"{'higher' if z[j] > 0 else 'lower'} on wasted large-model calls than on "
                    "queries the router correctly trusted; the router read it as a difficulty "
                    "signal and the small model coped anyway."
                ),
            }
            for j in order
        ]

    n = len(examples)
    return {
        "threshold": float(threshold),
        "n_test": n,
        "confusion": {
            "routed_small_ok": int(len(tp_idx)),
            "routed_small_bad_FALSE_POSITIVE": int(len(fp_idx)),
            "routed_large_needed_it": int(len(tn_idx)),
            "routed_large_wasted_FALSE_NEGATIVE": int(len(fn_idx)),
        },
        "rates": {
            "failure_rate_all_queries": round(len(fp_idx) / n, 4),
            "waste_rate_all_queries": round(len(fn_idx) / n, 4),
            "failure_rate_among_routed_small": (
                round(len(fp_idx) / (len(fp_idx) + len(tp_idx)), 4)
                if (len(fp_idx) + len(tp_idx))
                else None
            ),
        },
        "false_positive_taxonomy": {
            "counts": dict(fp_cats.most_common()),
            "percentages": {
                k: round(100 * v / max(len(fp_idx), 1), 1) for k, v in fp_cats.most_common()
            },
            "label_provenance": dict(fp_prov.most_common()),
            "by_benchmark": {k: dict(v) for k, v in by_bench.items()},
            "representative_examples": dict(examples_by_cat),
        },
        "false_negative_drivers": fn_drivers,
    }


# ---------------------------------------------------------------------- #
def to_markdown(report: dict[str, Any], router: str) -> str:
    fp = report["false_positive_taxonomy"]
    conf = report["confusion"]
    n_fp = conf["routed_small_bad_FALSE_POSITIVE"]

    lines = [
        "# Failure Taxonomy",
        "",
        f"Router: `{router}`  |  operating threshold: {report['threshold']:.3f}  "
        f"|  test set: {report['n_test']} queries",
        "",
        "Generated by `analysis/failure_analysis.py`. Every count below is "
        "reproducible from `results/test_predictions.json` and `data/labeled.jsonl`.",
        "",
        "## 1. Where the router's decisions land",
        "",
        "| Outcome | Count | Share of test set | Cost of this error |",
        "|---|---:|---:|---|",
        f"| Routed small, answer fine | {conf['routed_small_ok']} | "
        f"{100 * conf['routed_small_ok'] / report['n_test']:.1f}% | none — this is the win |",
        f"| Routed small, answer bad (**false positive**) | {n_fp} | "
        f"{100 * report['rates']['failure_rate_all_queries']:.1f}% | **quality lost** |",
        f"| Routed large, needed it | {conf['routed_large_needed_it']} | "
        f"{100 * conf['routed_large_needed_it'] / report['n_test']:.1f}% | none — correct caution |",
        f"| Routed large, didn't need to (**false negative**) | "
        f"{conf['routed_large_wasted_FALSE_NEGATIVE']} | "
        f"{100 * report['rates']['waste_rate_all_queries']:.1f}% | money wasted |",
        "",
        "The two error rows are not interchangeable. The failure rate "
        f"({100 * report['rates']['failure_rate_all_queries']:.1f}% of all traffic) is the "
        "number that determines whether this is deployable; the waste rate only "
        "determines how much of the possible saving was left on the table.",
        "",
        "## 2. False positives — why the small model's answer was not good enough",
        "",
        f"All {n_fp} false positives, categorized.",
        "",
        "| Category | Count | % of false positives | What it means |",
        "|---|---:|---:|---|",
    ]
    for cat, count in fp["counts"].items():
        lines.append(
            f"| `{cat}` | {count} | {fp['percentages'][cat]}% | {CATEGORIES.get(cat, '')} |"
        )

    lines += [
        "",
        "**Where these labels come from** (weaker provenance is disclosed, not hidden):",
        "",
        "| Source | Count | Strength |",
        "|---|---:|---|",
    ]
    strength = {
        "execution_error": "strong — the interpreter's own error type",
        "llm_judge": "medium — the judge read the response and named the weakness at scoring time",
        "answer_unextractable": "strong — no parseable answer was produced",
        "benchmark_by_construction": "weak — MMLU cannot separate 'did not know' from 'reasoned badly'",
        "uncategorized": "none — no evidence available",
    }
    for prov, count in fp["label_provenance"].items():
        lines.append(f"| `{prov}` | {count} | {strength.get(prov, '')} |")

    if fp["by_benchmark"]:
        lines += ["", "**By benchmark** — failure modes are not uniform across task types:", "",
                  "| Benchmark | " + " | ".join(f"`{c}`" for c in fp["counts"]) + " |",
                  "|---|" + "---:|" * len(fp["counts"])]
        for bench, cats in fp["by_benchmark"].items():
            lines.append(
                f"| {bench} | " + " | ".join(str(cats.get(c, 0)) for c in fp["counts"]) + " |"
            )

    lines += ["", "### Representative examples", ""]
    for cat, items in fp["representative_examples"].items():
        lines += [f"#### `{cat}`", ""]
        for it in items:
            lines += [
                f"- **{it['query_id']}** ({it['benchmark']}, router score "
                f"{it['router_score']:.3f}, label from `{it['provenance']}`)",
                f"  - Query: `{it['query'][:220].replace(chr(10), ' ')}`",
                f"  - Small model said: `{it['small_response'][:220].replace(chr(10), ' ')}`",
                f"  - Evidence: {it['evidence'][:300]}",
            ]
        lines.append("")

    lines += [
        "## 3. False negatives — which feature made the router flinch",
        "",
        "Features standardized against the queries the router *correctly* trusted. "
        "A large positive z means the feature was elevated on queries the router "
        "sent to the expensive model even though the cheap one handled them.",
        "",
        "| Feature | z vs. correctly-trusted | mean (wasted) | mean (correctly trusted) |",
        "|---|---:|---:|---:|",
    ]
    for d in report["false_negative_drivers"]:
        lines.append(
            f"| `{d['feature']}` | {d['z_vs_correctly_trusted']:+.2f} | "
            f"{d['mean_on_false_negatives']} | {d['mean_on_true_positives']} |"
        )
    if not report["false_negative_drivers"]:
        lines.append("| _(too few false negatives to characterize)_ | | | |")

    lines += [
        "",
        "## 4. What this implies",
        "",
        "Fill this section in against the numbers above once the real pipeline has run. "
        "The categories map to different remedies, and naming the remedy is the point "
        "of the taxonomy:",
        "",
        "| Dominant category | What it argues for | Not a routing fix |",
        "|---|---|---|",
        "| `knowledge_gap` | Retrieval augmentation for the small model | Correct — a better router cannot manufacture knowledge |",
        "| `instruction_following` | A stronger small model, or constrained decoding | Partly — better features may predict it |",
        "| `format_failure` | An output validator with retry; by far the cheapest fix | Correct — catch it after generation, not before |",
        "| `reasoning_failure` | Route these to the large model; add reasoning-depth features | This *is* a routing fix |",
        "| `confabulation` | Do not route unverifiable factual queries small at any threshold | This is a policy fix |",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labeled", default=str(_ROOT / "data" / "labeled.jsonl"))
    ap.add_argument("--predictions", default=str(_ROOT / "results" / "test_predictions.json"))
    ap.add_argument("--comparison", default=str(_ROOT / "results" / "router_comparison.json"))
    ap.add_argument("--router", default="logreg_interpretable")
    ap.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="default: the recommended operating point from results/router_comparison.json",
    )
    ap.add_argument("--out-md", default=str(_ROOT / "analysis" / "failure_taxonomy.md"))
    ap.add_argument("--out-json", default=str(_ROOT / "results" / "failure_taxonomy.json"))
    args = ap.parse_args()

    preds = json.loads(Path(args.predictions).read_text(encoding="utf-8"))
    if args.router not in preds["scores"]:
        raise SystemExit(
            f"No predictions for router {args.router!r}. Available: {sorted(preds['scores'])}"
        )

    threshold = args.threshold
    if threshold is None:
        comp = json.loads(Path(args.comparison).read_text(encoding="utf-8"))
        rec = comp["routers"][args.router]["system_binary"]["recommended"]
        if not rec.get("found"):
            raise SystemExit(
                "No recommended operating point exists for this router "
                f"({rec.get('reason')}). Pass --threshold explicitly."
            )
        threshold = rec["threshold"]
        print(f"Using recommended operating threshold {threshold:.3f} from {args.comparison}")

    by_id = {ex.query_id: ex for ex in read_jsonl(Path(args.labeled))}
    examples = [by_id[q] for q in preds["query_ids"] if q in by_id]
    if len(examples) != len(preds["query_ids"]):
        raise SystemExit("Prediction query_ids do not all resolve — labeled.jsonl is stale.")

    report = analyze(
        examples,
        np.asarray(preds["y_true"]),
        np.asarray(preds["scores"][args.router]),
        threshold,
    )
    report["router"] = args.router

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    Path(args.out_md).write_text(to_markdown(report, args.router), encoding="utf-8")

    print(json.dumps({k: v for k, v in report.items() if k != "false_positive_taxonomy"}, indent=2))
    print("\nFalse-positive categories:")
    for cat, count in report["false_positive_taxonomy"]["counts"].items():
        pct = report["false_positive_taxonomy"]["percentages"][cat]
        print(f"  {cat:<24} {count:>4}  ({pct}%)")
    print(f"\nWrote {args.out_md}\nWrote {args.out_json}")


if __name__ == "__main__":
    main()
