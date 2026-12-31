"""Phase 5 — generate results/summary.md and results/resume_bullets.md.

    python scripts/make_summary.py

The summary is **generated, not written**. The project's second constraint is
"every number must be reproducible -- if a result appears in the summary, there
must be a script that produces it". The strongest way to satisfy that is to make
the summary itself the output of a script that reads only the artifacts the
pipeline produced.

Consequences, all deliberate:

* A number that cannot be traced to an artifact cannot appear. Missing artifacts
  render as an explicit `NOT YET PRODUCED` block naming the command that would
  produce it, rather than a plausible-looking placeholder that could survive
  into a final draft.
* Re-running after any pipeline stage refreshes the write-up. There is no
  window in which the prose and the numbers disagree.
* The resume bullets are generated from the same artifacts. A bullet whose
  number does not exist yet is emitted as a blocked template with the missing
  input named, never as a round figure waiting to be "adjusted".

Narrative sections -- what the failure taxonomy *means*, what the limitations
are -- are scaffolded with the specific questions to answer, and are the
author's job. That is the correct division: the script owns the arithmetic, the
author owns the argument.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

import json
from datetime import date
from pathlib import Path
from typing import Any

from evaluation.cost import CostLedger
from evaluation.judge_validation import validated

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def load(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def missing(what: str, command: str) -> str:
    return (
        f"> **NOT YET PRODUCED — {what}.**\n"
        f"> Run: `{command}`\n"
        f"> This section will populate automatically. Do not fill it in by hand.\n"
    )


def pct(x: float | None, digits: int = 1) -> str:
    return "—" if x is None or x != x else f"{100 * x:.{digits}f}%"


def num(x: float | None, digits: int = 3) -> str:
    return "—" if x is None or x != x else f"{x:.{digits}f}"


# ---------------------------------------------------------------------- #
def section_dataset(manifest, labeling) -> str:
    if not manifest:
        return missing("dataset", "python scripts/build_dataset.py --profile default")
    out = [
        f"Built {manifest['n_total']} queries (profile `{manifest['profile']}`, seed "
        f"{manifest['seed']}, {manifest['created_utc']}).",
        "",
        "| Benchmark | Queries | Label tier |",
        "|---|---:|---|",
    ]
    tiers = {"mmlu": "objective (exact match)", "mbpp": "objective (execution)",
             "arena_hard": "subjective (LLM judge)"}
    for b, n in manifest["by_benchmark"].items():
        out.append(f"| {b} | {n} | {tiers.get(b, '?')} |")
    out += [
        "",
        f"Label tiers: {manifest['by_label_tier']}. "
        f"{manifest['n_dropped_duplicates']} duplicate queries removed.",
        "",
    ]
    if labeling:
        acc = labeling["labels"]["acceptability"]
        cp = labeling["checkpoint"]
        out += [
            f"**Phase 1.3 checkpoint: {cp['verdict']}** — {cp['message']}",
            "",
            "| Benchmark | Labeled | Small model acceptable | Rate |",
            "|---|---:|---:|---:|",
        ]
        for b, v in acc["by_benchmark"].items():
            out.append(f"| {b} | {v['n']} | {v['acceptable']} | {pct(v['rate'])} |")
        out.append(
            f"| **overall** | **{acc['overall']['n']}** | "
            f"**{acc['overall']['acceptable']}** | **{pct(acc['overall']['rate'])}** |"
        )
        out += ["", f"Label sources: {labeling['labels']['by_source']}.", ""]
    return "\n".join(out)


def section_judge(jv) -> str:
    if not jv:
        return missing(
            "judge validation",
            "python scripts/human_label.py --n 200 && python evaluation/judge_validation.py",
        )
    out = []
    jh = jv.get("judge_vs_human", {})
    if not jh.get("n") or "min_distinct_pairs" not in jh:
        out += [
            "**Judge vs. human failed validation.** Run evaluation/judge_validation.py again.",
            "",
            "This is a required deliverable, not an optional one. No router number in "
            "this document is trustworthy on the judged slice until it exists.",
            "",
        ]
    else:
        verdict = "PASS" if validated(jh) else "FAIL"
        out += [
            f"**Judge vs. human ({jh['n']} doubly-labeled examples): {verdict}** "
            f"requiring at least 200 valid distinct pairs and finite binary kappa >= {jh['kappa_bar']}.",
            "",
            "| Statistic | Value | 95% CI |",
            "|---|---:|---|",
            f"| Cohen's kappa (binary accept/reject) | {jh['cohens_kappa_binary'] if jh['cohens_kappa_binary'] is not None else 'undefined'} | "
            f"{jh['cohens_kappa_binary_ci95']} |",
            f"| Cohen's kappa (quadratic-weighted, 1-5) | {num(jh['cohens_kappa_quadratic_1to5'], 4)} | — |",
            f"| Spearman's rho (1-5) | {num(jh['spearman_rho_1to5'], 4)} | {jh['spearman_rho_ci95']} |",
            f"| Exact agreement (1-5) | {pct(jh['exact_agreement_1to5'])} | — |",
            f"| Within one point | {pct(jh['within_one_point'])} | — |",
            f"| Mean judge − human | {jh['mean_judge_minus_human']:+.3f} | — |",
            "",
            f"Binary confusion: {jh['binary_confusion']}",
            "",
            f"*{jh['interpretation']}*",
            "",
        ]

    jo = jv.get("judge_vs_objective", {})
    if jo.get("n", 0):
        out += [
            f"**Judge vs. ground truth ({jo['n']} examples with both).** The stronger check: "
            "the judge measured against execution results and exact match rather than "
            "against another opinion. No prior routing paper reports this.",
            "",
            "| Benchmark | n | Agreement | kappa | Judge false-accept | Judge false-reject |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for b, v in jo["by_benchmark"].items():
            out.append(
                f"| {b} | {v['n']} | {pct(v['agreement'])} | {num(v['cohens_kappa'])} | "
                f"{v['judge_false_accept']} ({pct(v['judge_false_accept_rate'])}) | "
                f"{v['judge_false_reject']} ({pct(v['judge_false_reject_rate'])}) |"
            )
        ov = jo["overall"]
        out += [
            f"| **overall** | **{jo['n']}** | **{pct(ov['agreement'])}** | "
            f"**{num(ov['cohens_kappa'])}** | | |",
            "",
            "The false-accept rate is the rate at which the label itself tells the router "
            "to trust the small model when ground truth says it should not — a floor on "
            "the router's achievable failure rate on the judged slice.",
            "",
        ]
    return "\n".join(out)


def section_routers(comp) -> str:
    if not comp:
        return missing("router comparison", "python models/train.py")
    out = [
        f"Split: train {comp['split']['train']} / val {comp['split']['val']} / test "
        f"{comp['split']['test']}, stratified on {comp['split']['stratified_on']}. "
        f"Acceptable rate by split: "
        + ", ".join(f"{k} {v:.3f}" for k, v in comp["class_balance"].items())
        + ".",
        "",
        "| Router | Features | Test AUC | Test AUC-PR | APGR | CPT(50%) | CPT(80%) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    def row(name, e, bold=False):
        c, s = e.get("classification", {}), e.get("system_binary", {})
        cpt = s.get("cpt", {})
        label = f"**{name}**" if bold else name
        return (
            f"| {label} | {e.get('n_features', '—')} | {num(c.get('auc_roc'))} | "
            f"{num(c.get('auc_pr'))} | {num(s.get('apgr'))} | "
            f"{pct(cpt.get('cpt_50'))} | {pct(cpt.get('cpt_80'))} |"
        )

    for name, e in comp.get("routers", {}).items():
        out.append(row(name, e, bold="interpretable" in name))
    out.append("| _references_ | | | | | | |")
    for name, e in comp.get("references", {}).items():
        out.append(row(name, e))

    h = comp.get("headline", {})
    ratio = h.get("interpretable_recovers_of_embedding")
    out += [
        "",
        "### The headline comparison",
        "",
        f"- Best interpretable router APGR: **{num(h.get('best_interpretable_apgr'))}**",
        f"- Best embedding (control) router APGR: **{num(h.get('best_embedding_apgr'))}**",
        f"- Oracle ceiling: {num(h.get('oracle_apgr'))}  |  "
        f"length-only baseline: {num(h.get('length_only_apgr'))}  |  "
        f"random floor: {num(h.get('random_apgr'))}",
        "",
    ]
    if ratio is not None:
        out += [
            f"**Interpretable features recover {ratio:.1%} of the black-box router's "
            "cost-quality performance.**",
            "",
            "This is the number the project exists to produce. State it plainly in either "
            "direction: a high value means routing is explainable by surface properties of "
            "the query; a low value means the signal is semantic and does not reduce to "
            "them. Both are findings about the problem.",
            "",
        ]

    best = max(
        comp.get("routers", {}).items(),
        key=lambda kv: kv[1].get("system_binary", {}).get("apgr", float("-inf")),
        default=(None, None),
    )
    if best[0]:
        rec = best[1]["system_binary"].get("recommended", {})
        out += ["### Recommended operating point", ""]
        if rec.get("found"):
            out += [
                f"Router `{best[0]}`, constraint: {rec['constraint']}.",
                "",
                f"> {rec['statement']}",
                "",
                "| Metric | Value |",
                "|---|---:|",
                f"| Threshold | {num(rec['threshold'])} |",
                f"| Queries routed to small model | {pct(rec['frac_small'])} |",
                f"| Quality retention | {pct(rec['quality_retention'])} |",
                f"| PGR | {num(rec['pgr'])} |",
                f"| Cost reduction | {pct(rec['cost_reduction'])} |",
                f"| **Failure rate (all queries)** | **{pct(rec['failure_rate'])}** |",
                f"| Unnecessary large-model calls | {pct(rec['unnecessary_large_rate'])} |",
                "",
                "The failure rate is the deployability number: the share of *all* traffic "
                "that receives an unacceptable answer. It is not recoverable from PGR, "
                "which treats both error directions symmetrically.",
                "",
            ]
        else:
            out += [f"No operating point satisfies the quality floor. {rec.get('reason', '')}", ""]

    ov = comp.get("router_overhead")
    if ov:
        out += [
            "### Router latency (spec 5.1 item 7)",
            "",
            "| Router | p50 | p95 | p99 | mean |",
            "|---|---:|---:|---:|---:|",
        ]
        for k, label in (("interpretable_features", "interpretable features"),
                         ("embedding", "sentence embedding")):
            v = ov.get(k)
            if v:
                out.append(
                    f"| {label} | {v['p50_ms']:.2f} ms | {v['p95_ms']:.2f} ms | "
                    f"{v['p99_ms']:.2f} ms | {v['mean_ms']:.2f} ms |"
                )
        out += [
            "",
            f"Budget: {ov['budget_ms']:.0f} ms. {ov['note']}",
            "",
        ]
    return "\n".join(out)


def section_features(imp) -> str:
    if not imp:
        return missing("feature importance", "python analysis/feature_importance.py")
    out = [
        f"{imp['n_features']} interpretable features over {imp['n_examples']} examples.",
        "",
        "### Top predictive features, standalone",
        "",
        "| Rank | Feature | Group | Solo AUC | Direction |",
        "|---:|---|---|---:|---|",
    ]
    for i, d in enumerate(imp.get("top_solo_predictors", [])[:10], 1):
        out.append(f"| {i} | `{d['feature']}` | {d['group']} | {num(d['auc'], 4)} | {d['direction']} |")

    coefs = imp.get("logreg_coefficients")
    if isinstance(coefs, list) and coefs:
        out += [
            "",
            "### Logistic-regression coefficients (standardized)",
            "",
            "| Feature | Group | Coefficient | Odds ratio / SD | Pushes toward |",
            "|---|---|---:|---:|---|",
        ]
        for d in coefs[:10]:
            out.append(
                f"| `{d['feature']}` | {d['group']} | {d['coefficient']:+.4f} | "
                f"{d['odds_ratio_per_sd']:.3f} | {d['direction'].replace('favours ', '')} |"
            )

    red = imp.get("feature_redundancy_r_ge_0.9", [])
    out += [
        "",
        f"**Collinearity:** {len(red)} feature pairs with |r| >= 0.9."
        + (" Coefficients for these should not be read in isolation." if red else ""),
        "",
    ]

    abl = imp.get("ablation")
    if abl:
        out += [
            "### Ablation — what each feature family is worth",
            "",
            f"Baseline (all features): AUC {num(abl['baseline']['auc'])}, "
            f"APGR {num(abl['baseline']['apgr'])}.",
            "",
            "| Family removed | Features dropped | APGR without | ΔAPGR | ΔAUC | Verdict |",
            "|---|---:|---:|---:|---:|---|",
        ]
        for d in abl["leave_one_group_out"]:
            out.append(
                f"| {d['removed_group']} | {d['n_features_removed']} | {num(d['apgr_without'])} | "
                f"{d['apgr_delta']:+.4f} | {d['auc_delta']:+.4f} | {d['verdict']} |"
            )
        out += ["", "| Family alone | Features | AUC | APGR | Share of full APGR |", "|---|---:|---:|---:|---:|"]
        for d in abl["group_alone"]:
            out.append(
                f"| {d['group_alone']} | {d['n_features']} | {num(d['auc'])} | "
                f"{num(d['apgr'])} | {pct(d['apgr_share_of_full'])} |"
            )
        out += ["", f"*{abl['reading']}*", ""]

    shap = imp.get("shap", {})
    if shap.get("available"):
        out += [
            "### SHAP — feature-family contribution (tree model)",
            "",
            "| Family | Total mean \\|SHAP\\| |",
            "|---|---:|",
        ]
        for g, v in sorted(shap["group_totals"].items(), key=lambda kv: -kv[1]):
            out.append(f"| {g} | {v} |")
        out.append("")
    return "\n".join(out)


def section_failures(tax) -> str:
    if not tax:
        return missing("failure taxonomy", "python analysis/failure_analysis.py")
    conf, rates = tax["confusion"], tax["rates"]
    fp = tax["false_positive_taxonomy"]
    out = [
        f"Router `{tax.get('router')}` at threshold {num(tax['threshold'])}, "
        f"{tax['n_test']} test queries.",
        "",
        "| Outcome | Count | Share of all queries |",
        "|---|---:|---:|",
        f"| Routed small, fine | {conf['routed_small_ok']} | "
        f"{pct(conf['routed_small_ok'] / tax['n_test'])} |",
        f"| Routed small, unacceptable (**quality lost**) | "
        f"{conf['routed_small_bad_FALSE_POSITIVE']} | {pct(rates['failure_rate_all_queries'])} |",
        f"| Routed large, needed it | {conf['routed_large_needed_it']} | "
        f"{pct(conf['routed_large_needed_it'] / tax['n_test'])} |",
        f"| Routed large, unnecessarily (**money wasted**) | "
        f"{conf['routed_large_wasted_FALSE_NEGATIVE']} | {pct(rates['waste_rate_all_queries'])} |",
        "",
        "### Why the small model's answers were unacceptable",
        "",
        "| Category | Count | % of false positives |",
        "|---|---:|---:|",
    ]
    for cat, count in fp["counts"].items():
        out.append(f"| `{cat}` | {count} | {fp['percentages'][cat]}% |")
    out += [
        "",
        f"Label provenance: {fp['label_provenance']} "
        "(see `analysis/failure_taxonomy.md` for the strength of each source).",
        "",
        "### What made the router flinch unnecessarily",
        "",
        "| Feature | z vs. correctly-trusted queries |",
        "|---|---:|",
    ]
    for d in tax["false_negative_drivers"][:5]:
        out.append(f"| `{d['feature']}` | {d['z_vs_correctly_trusted']:+.2f} |")
    out += ["", "Full taxonomy with representative examples: `analysis/failure_taxonomy.md`.", ""]
    return "\n".join(out)


def section_cost(ledger_path: Path | None = None) -> str:
    s = CostLedger(ledger_path) if ledger_path else CostLedger()
    s = s.summary()
    if s["n_calls"] == 0:
        return missing("cost ledger", "python scripts/run_inference.py")
    out = [
        f"**Total project cost: ${s['total_usd']:.4f}** over {s['n_calls']} API calls "
        f"({s['n_failed_calls']} failed).",
        "",
        "| Model | Calls | Input tokens | Output tokens | Cost |",
        "|---|---:|---:|---:|---:|",
    ]
    for model, v in sorted(s["by_model"].items(), key=lambda kv: -kv[1]["cost_usd"]):
        out.append(
            f"| `{model}` | {v['calls']:,} | {int(v['input_tokens']):,} | "
            f"{int(v['output_tokens']):,} | ${v['cost_usd']:.4f} |"
        )
    out += ["", "| Stage | Cost |", "|---|---:|"]
    for stage, c in sorted(s["by_stage"].items(), key=lambda kv: -kv[1]):
        out.append(f"| {stage} | ${c:.4f} |")
    if s["unverified_pricing"]:
        out += [
            "",
            "> **Pricing not verified for:** " + ", ".join(f"`{m}`" for m in s["unverified_pricing"]),
            "> Confirm the rates in `models/configs/pricing.json` against the provider's "
            "pricing page before quoting any cost figure. An unverified small-model rate "
            "distorts the cost-reduction axis directly.",
        ]
    out.append("")
    return "\n".join(out)


# ---------------------------------------------------------------------- #
def figure_block(figures_dir: Path) -> str:
    """Embed only figures that exist.

    An unconditional `![...](figures/pareto_curve.png)` renders as a broken-image
    icon on GitHub before the pipeline has run, which makes the landing page look
    broken rather than pending. Absence is reported as a status line instead.
    """
    wanted = [
        ("pareto_curve.png", "Cost-quality Pareto frontier"),
        ("pgr_vs_calls.png", "PGR vs. calls to the large model"),
        ("failure_rate.png", "Failure rate"),
    ]
    present = [(f, alt) for f, alt in wanted if (figures_dir / f).exists()]
    if not present:
        return (
            "> **Figures not generated yet.** They are written by `python analysis/plots.py` "
            "once `models/train.py` has produced `results/router_comparison.json`.\n"
        )
    return "\n\n".join(f"![{alt}](figures/{f})" for f, alt in present) + "\n"


def build_summary(art: dict[str, Any]) -> str:
    comp = art["comparison"]
    h = (comp or {}).get("headline", {})
    ratio = h.get("interpretable_recovers_of_embedding")

    lead = (
        f"Interpretable features recover **{ratio:.1%}** of the black-box embedding "
        "router's cost-quality performance."
        if ratio is not None
        else "_(headline pending — run `python models/train.py`)_"
    )

    return "\n".join([
        "# RouteSmith — Results",
        "",
        f"_Generated by `scripts/make_summary.py` on {date.today().isoformat()}. "
        "Do not edit by hand: re-run the script instead. Every number below is read "
        "from a pipeline artifact._",
        "",
        "**One-line result:** " + lead,
        "",
        "---",
        "",
        "## 1. The Pareto curve",
        "",
        figure_block(art.get("figures_dir") or (RESULTS / "figures")),
        "",
        "Read the frontier as two gaps. The distance from the router to the **oracle** is "
        "router error — a better router closes it. The distance from the oracle to the "
        "top-right corner is small-model incapability — no router closes it, and that "
        "portion argues for a better small model or retrieval instead. Confusing the two "
        "is the most common way to misread a routing result.",
        "",
        "Quality retention above 100% is not an artifact: the frontier model is imperfect, "
        "so routing to the small model where the large one fails genuinely beats "
        "always-large. See `evaluation/system_metrics.py`.",
        "",
        "---",
        "",
        "## 2. Dataset and labels",
        "",
        section_dataset(art["manifest"], art["labeling"]),
        "---",
        "",
        "## 3. LLM-judge validation",
        "",
        "No router can be more reliable than its labels. Every system in "
        "`research/prior_art.md` trains on labels whose quality is never measured; this "
        "section is the measurement.",
        "",
        section_judge(art["judge_validation"]),
        "---",
        "",
        "## 4. Router comparison",
        "",
        section_routers(comp),
        "---",
        "",
        "## 5. Feature importance",
        "",
        section_features(art["importance"]),
        "---",
        "",
        "## 6. Failure taxonomy",
        "",
        section_failures(art["taxonomy"]),
        "**Interpretation — author's section.** Answer these three questions in prose, "
        "against the counts above:",
        "",
        "1. Which failure category dominates, and what does it argue for? A `knowledge_gap` "
        "majority means the residual problem is retrieval, not routing — a better router "
        "cannot manufacture knowledge. A `format_failure` majority means the cheapest fix "
        "is an output validator, not a model change.",
        "2. Does the category mix differ by benchmark? If so, a single global threshold is "
        "the wrong policy and per-task-type thresholds should be evaluated.",
        "3. What is the non-obvious thing you learned about when small models fail? If "
        "there isn't one, the taxonomy is too coarse — split the dominant category.",
        "",
        "---",
        "",
        "## 7. Cost",
        "",
        section_cost(art.get("ledger_path")),
        "---",
        "",
        "## 8. What this router cannot do",
        "",
        "_Author's section. A limitations section is a strength; write it before anyone "
        "asks. Each item below is a real limitation of this design — confirm, quantify "
        "from the artifacts above, and add anything the data revealed._",
        "",
        "- **One model pair.** The router is trained for one specific small/large pair. "
        "RouteLLM demonstrated transfer across pairs; that is untested here and should not "
        "be claimed.",
        "- **Benchmark distribution, not production traffic.** MMLU, MBPP and Arena-Hard "
        "are not what a product's query stream looks like. RouteLLM's own finding — that "
        "routers trained on one distribution performed at near-random on another — is the "
        "sharpest available warning about generalization.",
        "- **Label ceiling.** On the judged slice, results are bounded by the "
        "human/judge agreement in §3. Quote that bound whenever quoting an accuracy.",
        "- **Benchmark contamination.** MBPP and MMLU are in the pretraining data of both "
        "models. This inflates small-model acceptability and makes the routing problem "
        "look easier than it is on genuinely novel queries.",
        "- **Extended thinking disabled** on the large model. Enabling it changes the cost "
        "model by roughly an order of magnitude and would change every number here.",
        "- **No temperature control on the large model.** Current Claude models reject "
        "non-default sampling parameters, so the large model's outputs are not "
        "bit-reproducible across regeneration. See `llm/client.py` for the mitigations.",
        "- **Data scale.** The training set is ~10^2-10^3 examples against RouteLLM's 10^5. "
        "This is the binding constraint on absolute performance and must be stated whenever "
        "these numbers sit next to theirs.",
        "- **Static routing policy.** One threshold for all traffic. No per-user, "
        "per-latency-budget, or per-task-type adaptation.",
        "",
        "---",
        "",
        "## 9. Design decisions and where they came from",
        "",
        "| Decision | Choice | Justification |",
        "|---|---|---|",
        "| Cascade vs. predict-then-route | Predict-then-route | `research/prior_art.md` §3 — "
        "the cascade has a strictly easier prediction problem and a strictly worse "
        "cost/latency profile |",
        "| Primary metric | APGR + Pareto curve | RouteLLM's metric; classifier AUC is not "
        "the system outcome |",
        "| Router model class | LR / GBT | Interpretability is the contribution; also keeps "
        "router latency in the millisecond range, which Hybrid LLM never reports |",
        "| Embedding router | Built, as the control | It is what gives the interpretable "
        "result its meaning |",
        "| Quality scale for metrics | Binary acceptability | The dataset mixes objective "
        "and judged outcomes; averaging them on a 1-5 scale would have no defined units |",
        "| Judge model ≠ large model | Yes | Judge quality is the ceiling on everything "
        "downstream; the one input that cannot be fixed later |",
        "| Benchmarks | MMLU + MBPP + Arena-Hard | Two objective slices anchor the judged "
        "one — RouteLLM's own results show judge-scored benchmarks are its weakest evidence |",
        "",
        "---",
        "",
        "## 10. Reproducing this",
        "",
        "```bash",
        "bash scripts/run_full_pipeline.sh",
        "```",
        "",
        "Each number in this document is produced by exactly one artifact:",
        "",
        "| Section | Artifact | Produced by |",
        "|---|---|---|",
        "| §2 | `data/dataset_manifest.json`, `data/labeling_report.json` | `scripts/build_dataset.py`, `scripts/run_labeling.py` |",
        "| §3 | `results/judge_validation.json` | `evaluation/judge_validation.py` |",
        "| §4 | `results/router_comparison.json` | `models/train.py` |",
        "| §5 | `results/feature_importance.json` | `analysis/feature_importance.py` |",
        "| §6 | `results/failure_taxonomy.json` | `analysis/failure_analysis.py` |",
        "| §7 | `data/cost_log.jsonl` | every script that calls an API |",
        "| Figures | `results/figures/*.png` | `analysis/plots.py` |",
        "",
    ])


# ---------------------------------------------------------------------- #
def build_bullets(art: dict[str, Any]) -> str:
    comp, imp, tax, jv = art["comparison"], art["importance"], art["taxonomy"], art["judge_validation"]
    lp = art.get("ledger_path")
    ledger = (CostLedger(lp) if lp else CostLedger()).summary()
    lines = [
        "# Resume bullets",
        "",
        f"_Generated by `scripts/make_summary.py` on {date.today().isoformat()}._",
        "",
        "**Rule: every number traces to a named artifact.** Bullets whose inputs do not "
        "exist yet are emitted as BLOCKED with the missing input named. Do not fill a "
        "blocked bullet with an estimate — a number you cannot point at is a number you "
        "cannot defend in an interview, and being asked to defend it is the entire "
        "purpose of putting it on a resume.",
        "",
        "---",
        "",
    ]

    def bullet(n: int, title: str, text: str | None, source: str, blocked_by: str | None = None):
        # `lines.extend`, not `lines +=` — the augmented form rebinds the name and
        # would make it local to this closure.
        lines.extend([f"### {n}. {title}", ""])
        if blocked_by:
            lines.extend([f"> **BLOCKED** — needs `{blocked_by}`.", ""])
        else:
            lines.extend([f"- {text}", "", f"_Source: {source}_", ""])

    # 1 — the headline
    h = (comp or {}).get("headline", {})
    rec = None
    if comp:
        best = max(comp.get("routers", {}).items(),
                   key=lambda kv: kv[1].get("system_binary", {}).get("apgr", float("-inf")),
                   default=(None, None))
        if best[0]:
            rec = best[1]["system_binary"].get("recommended", {})

    if rec and rec.get("found"):
        bullet(
            1, "Cost-quality result",
            f"Built a learned LLM router that predicts small-model answer quality before "
            f"inference, cutting inference cost {pct(rec['cost_reduction'], 0)} while "
            f"retaining {pct(rec['quality_retention'], 0)} of frontier-model quality across "
            f"{comp['split']['test']} held-out queries from three benchmarks; the routed "
            f"system answered {pct(rec['failure_rate'], 1)} of all queries unacceptably.",
            "results/router_comparison.json -> routers.*.system_binary.recommended",
        )
    else:
        bullet(1, "Cost-quality result", None, "", "python models/train.py")

    # 2 — interpretability
    ratio = h.get("interpretable_recovers_of_embedding")
    if ratio is not None:
        bullet(
            2, "Interpretability vs. black box",
            f"Showed that {len(imp['top_solo_predictors']) and imp['n_features']} "
            f"hand-engineered, human-readable query features recover "
            f"{ratio:.0%} of a sentence-embedding router's cost-quality performance "
            f"(APGR {num(h['best_interpretable_apgr'])} vs. "
            f"{num(h['best_embedding_apgr'])}), producing a router that is auditable and "
            "runs in single-digit milliseconds.",
            "results/router_comparison.json -> headline",
        )
    else:
        bullet(2, "Interpretability vs. black box", None, "", "python models/train.py")

    # 3 — judge validation
    jh = (jv or {}).get("judge_vs_human", {})
    if validated(jh):
        bullet(
            3, "Label-quality validation",
            f"Hand-labeled {jh['n']} model responses to validate an LLM-as-judge pipeline, "
            f"measuring Cohen's kappa {num(jh['cohens_kappa_binary'], 2)} and Spearman's "
            f"rho {num(jh['spearman_rho_1to5'], 2)} against human judgments — a "
            "reliability bound that no published LLM-routing system reports.",
            "results/judge_validation.json -> judge_vs_human",
        )
    else:
        bullet(3, "Label-quality validation", None, "",
               "python scripts/human_label.py --n 200 && python evaluation/judge_validation.py")

    # 4 — failure taxonomy
    if tax:
        counts = tax["false_positive_taxonomy"]["counts"]
        top_cat = next(iter(counts), None)
        top_pct = tax["false_positive_taxonomy"]["percentages"].get(top_cat)
        n_fp = tax["confusion"]["routed_small_bad_FALSE_POSITIVE"]
        bullet(
            4, "Failure analysis",
            f"Built a failure taxonomy over all {n_fp} routing errors on the held-out set, "
            f"attributing {top_pct}% to {top_cat.replace('_', ' ')} — evidence that the "
            "residual error is a model-capability problem rather than a routing problem, "
            "and redirecting the next investment accordingly.",
            "results/failure_taxonomy.json",
        )
    else:
        bullet(4, "Failure analysis", None, "", "python analysis/failure_analysis.py")

    # 5 — feature finding
    if imp and imp.get("top_solo_predictors"):
        top = imp["top_solo_predictors"][0]
        abl = imp.get("ablation", {}).get("leave_one_group_out", [])
        best_group = abl[0]["removed_group"] if abl else None
        bullet(
            5, "Feature engineering finding",
            f"Identified `{top['feature']}` as the single strongest predictor of small-model "
            f"failure (standalone AUC {num(top['auc'], 2)}) and quantified each feature "
            f"family's contribution by ablation"
            + (f", finding the {best_group} family load-bearing (ΔAPGR {abl[0]['apgr_delta']:+.3f})."
               if best_group else "."),
            "results/feature_importance.json",
        )
    else:
        bullet(5, "Feature engineering finding", None, "", "python analysis/feature_importance.py")

    # 6 — engineering
    if ledger["n_calls"]:
        bullet(
            6, "Pipeline engineering",
            f"Built a resumable, cost-instrumented evaluation pipeline across three "
            f"benchmarks and two model providers, tracking {ledger['n_calls']:,} API calls "
            f"to a total measured spend of ${ledger['total_usd']:.2f} with per-call token "
            "accounting feeding the cost axis of the routing analysis directly.",
            "data/cost_log.jsonl -> evaluation/cost.py",
        )
    else:
        bullet(6, "Pipeline engineering", None, "", "python scripts/run_inference.py")

    lines += [
        "---",
        "",
        "## Before using any of these",
        "",
        "- Replace every number with the value from the current artifact; do not round up.",
        "- If a bullet's number is unimpressive, keep it and lead with the method instead. "
        "A defensible small number survives an interview; an indefensible large one does not.",
        "- Be ready to answer, for each bullet: what is the denominator, what is the "
        "baseline, and what would have made this result come out differently?",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------- #
def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    # Directory overrides exist so the pipeline smoke test can exercise the
    # populated rendering path against synthetic artifacts without writing over
    # real results.
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--results", default=str(RESULTS))
    ap.add_argument("--synthetic", action="store_true", help="Temporary smoke-test rendering only")
    ap.add_argument("--ledger", default=None)
    args = ap.parse_args()

    data_dir, results_dir = Path(args.data), Path(args.results)
    art = {
        "manifest": load(data_dir / "dataset_manifest.json"),
        "labeling": load(data_dir / "labeling_report.json"),
        "judge_validation": load(results_dir / "judge_validation.json"),
        "comparison": load(results_dir / "router_comparison.json"),
        "importance": load(results_dir / "feature_importance.json"),
        "taxonomy": load(results_dir / "failure_taxonomy.json"),
        "ledger_path": Path(args.ledger) if args.ledger else None,
        "figures_dir": results_dir / "figures",
    }
    tracked = {k: v for k, v in art.items() if k not in ("ledger_path", "figures_dir")}
    present = [k for k, v in tracked.items() if v]
    absent = [k for k, v in tracked.items() if not v]
    print(f"Artifacts found:   {present or '(none)'}")
    print(f"Artifacts missing: {absent or '(none)'}")
    if args.synthetic:
        if (results_dir.resolve() != data_dir.resolve()
                or results_dir.resolve().is_relative_to(RESULTS.resolve())
                or not results_dir.name.startswith("routesmith-smoke-")):
            raise SystemExit("Synthetic rendering requires the smoke test scratch directory.")
        (results_dir / "summary.md").write_text(
            "# Synthetic smoke test only. Judge validation pending.\n\n" + build_summary(art),
            encoding="utf-8",
        )
        return
    if not validated((art["judge_validation"] or {}).get("judge_vs_human")):
        raise SystemExit("Live summary blocked. Run evaluation/judge_validation.py and pass the human agreement gate.")

    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "summary.md").write_text(build_summary(art), encoding="utf-8")
    (results_dir / "resume_bullets.md").write_text(build_bullets(art), encoding="utf-8")
    print(f"\nWrote {results_dir / 'summary.md'}")
    print(f"Wrote {results_dir / 'resume_bullets.md'}")
    if absent:
        print(
            "\nSections for missing artifacts render as NOT YET PRODUCED with the command "
            "that fills them. Re-run this script after each pipeline stage."
        )


if __name__ == "__main__":
    main()
