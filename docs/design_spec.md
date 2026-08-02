# RouteSmith — Design Specification

The plan this repository implements. Written before any code, and kept as written except where
the implementation forced a documented divergence (see [Divergences](#divergences) at the end).

**Goal.** Build a classifier that predicts whether a cheap small LLM will produce an acceptable
answer for a given query, *before calling it*, so expensive frontier models are only invoked when
necessary.

**What this is not:**
- Not a serving-infrastructure project. No FastAPI, no Docker, no frontend.
- Not a demo. It is a research artifact with real evaluation.
- Not a wrapper around existing tools. The predictor and the analysis are built here.

**What it is:**
- A well-evaluated classifier with deliberate feature engineering
- A cost-quality tradeoff analysis with Pareto curves
- A failure analysis that explains *why* the router gets it wrong
- A project that survives 45 minutes of technical questioning

---

## Phase 0 — Prior art

No code until `research/prior_art.md` exists and has substance. Systems to review: **RouteLLM**
(LMSYS), **Martian**, **FrugalGPT** (Stanford), **AutoMix**, **Hybrid LLM** (Microsoft Research).
For each: approach, models routed between, features used, benchmarks, reported results, and
specific gaps.

The review must end in a **"Where RouteSmith Fits"** section identifying an angle prior work has
not closed out. Candidates: interpretable features that explain *why* small models fail; explicit
cost-quality Pareto analysis with configurable operating points; a failure-mode taxonomy of
routing errors.

---

## Phase 1 — Data

### 1.1 Benchmark selection

At least two established benchmarks with ground-truth quality signals. Each gets a loader in
`data/loaders/` emitting one standard record:

```python
@dataclass
class RoutingExample:
    query_id: str
    query: str                    # the input prompt
    reference_answer: str | None  # ground truth if available
    category: str                 # task category
    source_benchmark: str
    small_model_response: str     # filled in 1.2
    large_model_response: str     # filled in 1.2
    small_model_quality: float    # filled in 1.3
    large_model_quality: float    # filled in 1.3
    quality_acceptable: bool      # the label the router predicts
    metadata: dict
```

### 1.2 Dual-model inference

Every query through both models. Small: a 7–8B instruct model. Large: a frontier model.
Consistent generation parameters, same system prompt for both (or none), `max_tokens` appropriate
to the benchmark. Raw responses to `data/responses/` as JSONL, with per-call wall-clock latency.

**Cost tracking:** token count and cost for every call, in a running ledger at
`data/cost_log.jsonl`. This becomes part of the final analysis, not an afterthought.

### 1.3 Quality labeling

The most critical step. The output is one binary label: *was the small model's answer
acceptable?*

**Tier 1 — objective benchmarks.** Exact match or execution-based evaluation. No judge needed.

**Tier 2 — human labels, minimum 200.** Hand-grade a random sample on 1–5:

| Score | Meaning |
|---|---|
| 5 | Indistinguishable from or better than the large model |
| 4 | Minor quality gap, still fully acceptable |
| 3 | Noticeable gap but the answer is usable |
| 2 | Meaningful errors or missing information |
| 1 | Wrong, harmful, or useless |

Acceptable = score ≥ 3. Stored in `data/human_labels.jsonl`.

**Tier 3 — LLM-as-judge, for scale.** The judge prompt must see only the query and the small
model's response — **not** the large model's, to avoid anchoring — score on the same 1–5 rubric,
and give a one-sentence justification.

**Validation gate, not optional.** Compute Spearman's ρ and Cohen's κ between Tier 2 and Tier 3
on the overlapping 200 examples. Report the number. **If κ < 0.6 the judge is not reliable
enough: revise the judge prompt, not the bar.** Implemented in `evaluation/judge_validation.py`.

---

## Phase 2 — Feature engineering

This is where the project becomes interesting or stays boring. Do **not** just embed the query
and train on embeddings. Build interpretable features that capture *why* small models fail.

`features/extract.py` takes a query string and returns a feature vector, across four families:

**Query complexity** — token count; sentence count; number of distinct sub-questions or
instructions; reasoning depth (logical dependencies: "if… then", "given that", "assuming");
multi-step math; cyclomatic complexity of the instruction (branching, conditions).

**Knowledge demand** — named-entity count and entity *rarity* (rare entities suggest niche
knowledge the small model may lack); temporal reference detection; domain classification;
whether the query references specific facts, statistics, or citations.

**Format / constraint** — structured output requested (JSON, table, list, code); length
constraints; persona or tone requirements; count of explicit constraints.

**Linguistic** — query perplexity; vocabulary sophistication; ambiguity signals (pronouns without
clear antecedents, vague instructions like "make it better").

**Embeddings** — a sentence embedding of the query, kept as a **feature group to compare
against**, not as the primary model.

### 2.2 Feature analysis, before any training

In `analysis/feature_exploration.ipynb`: correlation of each feature with the label; feature
distributions for acceptable vs. unacceptable; the top five individual predictors by AUC; a
redundancy check across features.

**This analysis is as important as the model.** A finding like *"entity rarity has an AUC of 0.74
as a solo predictor"* is a result worth presenting on its own.

---

## Phase 3 — Router training

### 3.1 Variants to compare

1. Logistic regression on interpretable features — the interpretable baseline. If this works
   well it is the *best* answer: fast, explainable, deployable.
2. Gradient-boosted trees on interpretable features — captures nonlinear interactions.
3. Logistic regression on embeddings — the comparison that gives feature engineering its meaning.
4. GBT on embeddings — same comparison.
5. GBT on interpretable + embeddings — the kitchen sink.
6. *(Optional)* A small neural network, only if the above are insufficient.

### 3.2 Protocol

- 70/15/15 train/val/test, stratified by `source_benchmark` **and** `quality_acceptable`
- 5-fold cross-validation on the training set for hyperparameter tuning
- **Do not tune on the test set.** Select on validation; report test numbers once.

### 3.3 The metrics that actually matter

Classification metrics are secondary. What matters is the system-level outcome:

- **Quality retention** — what percentage of the large model's quality the routed system retains
- **Cost reduction** — measured in money, from real token counts
- **Quality-cost Pareto curve** — sweep the decision threshold from 0 to 1; at each point plot
  (quality retention, cost reduction). **This is the single most important artifact of the
  project.**
- **Failure rate** — the percentage of queries routed to the small model *and* answered
  unacceptably. This is the number an enterprise buyer cares about.
- **Router overhead** — milliseconds added by feature extraction plus prediction. Over 100 ms is
  a problem.

Implemented in `evaluation/system_metrics.py`.

---

## Phase 4 — Failure analysis

This is what separates a 7/10 project from a 9/10 project.

### 4.1 Error taxonomy

Every test-set example where the router decided wrongly, categorized.

**False negatives** (routed large unnecessarily — money wasted): why did the router think the
small model would fail? Was a feature misleadingly high?

**False positives** (routed small, got a bad answer — quality lost). The dangerous direction.
Categorize every one: knowledge gap, instruction-following failure, wrong reasoning chain,
wrong format or structure, confabulation, other.

Output: `analysis/failure_taxonomy.md`, with counts and representative examples per category.

### 4.2 Feature importance

SHAP values for the tree models; coefficient analysis for logistic regression; and an ablation
study answering *which features, if removed, hurt performance most?*

---

## Phase 5 — Deliverables

`results/summary.md` contains: the Pareto curve; a recommended operating point with
justification; the router comparison table; the top-10 feature importance ranking; the failure
taxonomy with counts; the LLM-judge validation metrics; router latency (p50/p95/p99); and the
total project cost from the ledger.

`results/resume_bullets.md` — 4–5 bullets drafted from **actual measured results**, never
placeholders. Every number must trace to a specific evaluation script.

### Repository layout

```
routesmith/
├── README.md          research/       data/       features/
├── models/            evaluation/     analysis/   results/
└── scripts/           run_inference.py, run_full_pipeline.sh
```

---

## Constraints and principles

1. **No infrastructure theater.** No Docker, no FastAPI, no dashboard. Notebooks, scripts, markdown.
2. **Every number reproducible.** If a result appears in the summary, a script produces it.
3. **Track costs religiously.** Every API call logged; total project cost reported.
4. **Interpretability over accuracy.** A logistic regression on interpretable features that
   performs 2% worse than an opaque neural net is the better result here. The goal is to explain
   *why* small models fail, not only to predict it.
5. **Acknowledge limitations honestly.** A section on what the router cannot do and where it
   would break in production is a strength.
6. **Prior-art awareness.** Every design decision references whether prior work made the same
   choice, and why we diverged.
7. **Depth over breadth.** Running low on time or budget means fewer benchmarks done properly,
   not more done shallowly.
8. **The Pareto curve is the deliverable.** Everything else supports it.

---

## Execution order and checkpoints

```
Phase 0  →  1.1  →  1.2  →  1.3  →  Phase 2  →  Phase 3  →  Phase 4  →  Phase 5
research   bench   infer   label    features    training    failures    writeup
```

**Checkpoint after 1.3.** If the small model is acceptable on >90% of queries, there is nothing
to route — use a harder benchmark or a weaker small model. Below 30%, the small model is too weak
to be worth routing to. The target band is **50–75%**.

**Checkpoint after Phase 2.** If no individual feature reaches AUC > 0.6, the feature set is not
capturing the right signal. Rethink it before training; adding model capacity will not help.

## Definition of done

Someone can (1) read the README and understand problem, approach and results in three minutes;
(2) look at the Pareto curve and immediately grasp the tradeoff; (3) read the failure taxonomy
and learn something non-obvious about when small models fail; (4) reproduce every number with
`scripts/run_full_pipeline.sh`; and (5) ask "why X over Y?" about any design decision and find
the answer in the code, comments, or research doc.

---

## Divergences

Where the implementation departed from this spec, and why. Each is also recorded at the point of
divergence in the code.

| Spec | Implementation | Reason |
|---|---|---|
| MT-Bench listed as a benchmark option | **Arena-Hard** used instead | MT-Bench is 80 questions and multi-turn; too small to split, and RouteSmith routes single queries. Arena-Hard is 500 single-turn prompts selected to separate strong from weak models. |
| `temperature=0.0` on both models for reproducibility | Small model only | Current frontier models reject non-default sampling parameters. Raw responses are cached so results are reproducible from stored artifacts; a fresh generation run would not be bit-identical. Disclosed in the limitations section. |
| Quality stored as 1–5 for all examples | Metrics computed on **binary acceptability** | The dataset mixes objective outcomes with judged scores; averaging a projected 5 against a judged 4 has no defined units. The 1–5 scale is reported separately as a robustness check. |
| Flat directory layout | Added `llm/` and `analysis/*.py` | The inference runner and the judge need identical token and latency accounting; duplicating it would guarantee drift. Analysis lives in modules so notebooks call tested code rather than reimplementing it in cells. |
| Judge may be the same model as the large model | Judge is a **different, stronger** model | Judge quality bounds every downstream number and is the one input that cannot be corrected later. |
| — | Added `oracle`, `random`, and `length-only` reference curves | Without them a Pareto curve has no scale. Length-only in particular decides whether the feature engineering earned its place. |
