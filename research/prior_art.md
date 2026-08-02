# Prior Art Review — Learned Routing and Cascading for LLM Cost Reduction

**Status:** Phase 0 deliverable. Written before any code.
**Last updated:** 2026-08-02
**Purpose:** Establish what has already been solved, what each system's evidence actually supports, and identify a defensible angle for RouteSmith that prior work has not closed out.

A note on epistemic hygiene: every quantitative claim below is attributed to a source. Numbers taken from blog posts / secondary summaries rather than the camera-ready paper are marked `[secondary]` and must be re-verified against the primary PDF before they are cited in `results/summary.md` or in an interview.

---

## 1. RouteLLM (LMSYS / UC Berkeley, Anyscale, Canva)

**Paper:** *RouteLLM: Learning to Route LLMs with Preference Data* — arXiv:2406.18665, ICLR 2025.
**Code:** `github.com/lm-sys/RouteLLM` (open source, includes trained routers and an OpenAI-compatible server).

### Problem formulation

Binary routing between a fixed **strong** model and a fixed **weak** model. Given query `q`, learn `P(strong model wins | q)`, then route to the strong model when that probability exceeds a threshold `α`. The threshold is the cost-quality dial: sweeping `α` traces out a cost-quality curve.

Main experimental pair: **GPT-4-1106-preview (strong) vs. Mixtral-8x7B (weak)**. Transfer experiments swap in other pairs (e.g., Claude Opus / Llama 3 8B) *without retraining* the router.

### Training data — the central idea

The router is trained on **human preference data from Chatbot Arena** (~55k pairwise comparisons), not on task-specific correctness labels. The insight is that preference data encodes a general notion of "which class of query needs a stronger model," and is model-pair-agnostic when the models are represented by their Arena identity rather than by name.

Because raw Arena data is thin and off-distribution for reasoning benchmarks, they add two augmentation sources:
- **Golden-labeled data:** the MMLU validation split (~1.5k questions, <2% of total training data) with objective correctness labels.
- **LLM-judge-labeled data:** the Nectar dataset scored by a GPT-4 judge (~120k comparison labels).

### Four router architectures

| Router | Mechanism |
|---|---|
| Similarity-weighted (SW) ranking | Bradley–Terry model whose per-pair weights are scaled by embedding similarity between the incoming query and training queries. Non-parametric, no training step. |
| Matrix factorization | Bilinear scoring function over (query embedding, model identity); learns a latent "what this model is good at" space. Best performer overall. |
| BERT classifier | Fine-tuned BERT-base + logistic head predicting which model wins. |
| Causal LLM classifier | Llama 3 8B fine-tuned to emit the win label as a token. Strongest raw capacity, highest inference cost. |

### Metrics — worth copying

RouteLLM's evaluation vocabulary is better than plain accuracy and RouteSmith should adopt it directly:

- **PGR (Performance Gap Recovered)** at a given routing budget:
  `PGR = (r(router) − r(weak)) / (r(strong) − r(weak))`
  i.e., what fraction of the quality gap between the two models the router recovers. PGR = 0 means "no better than always-weak"; PGR = 1 means "matches always-strong."
- **APGR (Average PGR):** the integral of PGR over the full sweep of cost constraints — a single scalar summarizing the whole cost-quality curve. This is the AUC of the Pareto curve, and it is the right way to compare routers without cherry-picking an operating point.
- **CPT(x%) (Call-Performance Threshold):** the minimum percentage of calls to the strong model needed to reach PGR = x%. Lower is better. `CPT(50%)` is their headline number.

### Reported results

Benchmarks: **MT Bench, MMLU, GSM8K**.

| Benchmark | Best CPT(50%) (with augmentation) | APGR |
|---|---|---|
| MT Bench | 13.4% | 0.802 |
| MMLU | 35.4% | 0.603 |
| GSM8K | 33.6% | 0.622 |

Headline framing: **up to ~3.66× cost reduction on MT Bench at comparable quality**; the LMSYS blog states **85% cost reduction on MT Bench while retaining 95% of GPT-4 performance**, 45% on MMLU, 35% on GSM8K `[secondary]`. Matrix factorization reached 95% of GPT-4 performance using only **14% of GPT-4 calls** on MT Bench `[secondary]`.

### Limitations and gaps (this is where RouteSmith's opening is)

1. **Zero interpretability.** Every router is embedding-based or a fine-tuned transformer. The paper can tell you *that* a query should go to GPT-4; nothing in the system says *why*. There is no feature attribution, no error taxonomy, no analysis of the properties of a query that predict weak-model failure. This is the single largest gap.
2. **Distribution mismatch is severe and admitted.** Routers trained on Arena data alone performed "at near-random level" on MMLU. The fix was targeted golden-label augmentation — which means the general-preference story is weaker than the headline suggests, and generalization to a new domain requires new labeled data.
3. **Benchmark spread is uneven.** MT Bench (the strongest result) is the benchmark with the noisiest labels — LLM-judge 1–10 scores over 80 questions. The objective benchmarks (MMLU, GSM8K) give CPT(50%) around 33–35%, i.e., roughly 3× worse than the MT Bench headline. The number people quote is the weakest-evidence number.
4. **No failure-cost asymmetry.** Routing a query to the weak model and getting a bad answer is treated as symmetric with the reverse error. In production these have wildly different costs.
5. **Unexplained variance across routers** — the authors say performance differences between router architectures lack a clear explanation.
6. Extension beyond two models is left as future work.

---

## 2. Martian (withmartian.com)

**Type:** Commercial product, not a peer-reviewed method. Seed round of $9M (NEA, Prosus Ventures, Carya, General Catalyst).

**Claimed approach:** a proprietary technique called **"model mapping"** — described as converting model weights into "simpler, human-readable forms" (e.g., programs), positioned as a mechanistic-interpretability result, with the router marketed as "the first commercial application of large-scale AI interpretability." The router selects the best model per query across a pool of providers, and they claim it can **outperform GPT-4** by picking the right model per request rather than defaulting to the single best model.

**How it differs from RouteLLM:**
- Multi-model (a pool of providers) rather than strong/weak binary.
- Claims to base routing on internal model structure rather than only on query features / preference data.
- Framed around *quality gain* (beating GPT-4 by picking the right specialist) rather than only *cost reduction at fixed quality*.

**Assessment — be blunt about this in interviews:** the "model mapping" claim is not backed by a public paper, an ablation, or a reproducible benchmark. It is press-release evidence. What is genuinely useful to borrow is the *framing*: routing as a per-query model-selection problem where the pool includes specialists, and the outcome metric is a frontier, not an accuracy number. What is not usable is any of the method.

**Relevance to RouteSmith:** near-zero methodologically; useful as a market-context data point (someone raised $9M on this problem being real) and as a contrast case for "interpretability" claims — RouteSmith's interpretability is *feature-level and measurable*, which is a weaker claim than mechanistic interpretability but an actually verifiable one.

---

## 3. FrugalGPT (Stanford — Chen, Zaharia, Zou)

**Paper:** *FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance* — arXiv:2305.05176 (TMLR).

### Approach: cascade, not router

Three techniques are proposed (prompt adaptation, LLM approximation via caching/fine-tuning, and **LLM cascade** — the part that matters here).

The cascade is **sequential and post-hoc**:
1. Query the cheapest model.
2. Score the *generated answer* with a **DistilBERT regression scorer** trained to predict whether the answer is reliable, given (query, answer).
3. If the score exceeds a learned per-position threshold, return it. Otherwise escalate to the next model in the chain (up to 12 commercial APIs).

The router learns both the *order* of the API chain and the *thresholds*, jointly, as a constrained optimization under a cost budget.

### Results

| Dataset | Domain | Size | Baseline | Reported saving |
|---|---|---|---|---|
| HEADLINES | Finance | 10,000 | GPT-4 | ~98% cost reduction at matched accuracy |
| OVERRULING | Law | 2,400 | GPT-4 | ~73% |
| COQA | Reading comp. | 7,982 | GPT-3 | ~59% |

Also reported: 80% cost reduction with +1.5% accuracy in one configuration; only **16.6% of queries reach GPT-4** `[secondary]`.

### Cascade vs. predict-then-route — the key structural difference

This distinction is the most interview-relevant thing in the prior art, and RouteSmith must state its position on it explicitly:

| | Cascade (FrugalGPT) | Predict-then-route (RouteLLM, Hybrid LLM, RouteSmith) |
|---|---|---|
| Information available at decision time | Query **+ the small model's actual answer** | Query only |
| Cost of an escalation | You pay for the small model **and** the large model | You pay for exactly one model |
| Latency | Additive on escalation (serial calls) | Single call + router overhead (~ms) |
| Ceiling on accuracy of the decision | Higher — verifying an answer is easier than predicting whether one will be good | Lower — strictly less information |
| Worst case | Pathological on hard queries: pay twice, wait twice | Bounded: one call, one wrong decision |

The honest framing: **the cascade has a strictly easier prediction problem and a strictly worse cost/latency profile.** Predict-then-route is the harder ML problem and the better systems problem. FrugalGPT's 98% figure is not comparable to RouteLLM's 85% because the cost model differs — FrugalGPT's savings include the fact that its cheapest models are extremely cheap and its datasets are classification-like tasks with short outputs. Do not benchmark against it directly.

### Stated limitations

- Requires labeled training data from the same distribution as test data.
- The cascade optimization itself costs money; only amortizes at high query volume.
- No rigorous uncertainty quantification — explicitly flagged as unsuitable for risk-critical use.
- Does not address latency, fairness, or privacy.

---

## 4. AutoMix (CMU / Google / IIT Delhi — Aggarwal, Madaan et al.)

**Paper:** *AutoMix: Automatically Mixing Language Models* — arXiv:2310.12963, NeurIPS 2024.

### Approach

Also a cascade, but the escalation signal comes from the small model itself:

1. **Few-shot self-verification.** The small model is prompted to verify its own output against the provided context ("is this answer entailed by the context?"). No trained verifier, no labeled data — this is the appealing part.
2. **POMDP meta-verifier.** Self-verification is noisy, so the routing decision is modeled as a POMDP where the true correctness is a latent state and the self-verification score is a noisy observation. The meta-verifier is deliberately **not** an LLM, to avoid compounding hallucination.

### Results

Across five models and five context-grounded datasets: **>50% reduction in computational cost at comparable performance**; the POMDP meta-verifier beats verifier-self-consistency by **up to 42%**.

### Techniques worth stealing

- **Treating the routing signal as a noisy observation of a latent correctness variable** is the right probabilistic framing, and it maps directly onto RouteSmith's LLM-judge noise problem: the judge label is not ground truth, it is a noisy observation of human-perceived quality. RouteSmith's Phase 1.3 human-vs-judge kappa is exactly the observation-noise measurement AutoMix formalizes. **This is the strongest single justification for why the judge-validation step is non-negotiable.**
- **Meta-verification as a separate, cheap, non-LLM layer** — an argument for keeping the router itself simple and auditable rather than making it another LLM.
- **Requires grounding context.** AutoMix's self-verification only works when there is a context to verify against (reading-comprehension style). It does not apply to open-ended generation. This limits its scope substantially and is a reason RouteSmith should not depend on self-verification.

---

## 5. Hybrid LLM (Microsoft Research)

**Paper:** *Hybrid LLM: Cost-Efficient and Quality-Aware Query Routing* — arXiv:2404.14618, ICLR 2024.

### Approach — closest sibling to RouteSmith

Binary small/large routing decided **before generation**, from the query alone. The router is a **DeBERTa-v3-large encoder** trained to predict the **quality gap** between the small and large model's responses for that query.

Crucially, the quality gap is measured with **BART Score** rather than an LLM judge — chosen because it "is less computationally expensive than LLM-based metrics such as GPT-ranking while still correlating well with ground truth."

### Three router variants

1. **Deterministic router (`r_det`)** — assumes model outputs are fixed; binary labels ("does the large model win?").
2. **Probabilistic router (`r_prob`)** — treats the quality gap as a random variable and trains on **soft** probability labels. This handles the case where the two models are genuinely close and the label is near-arbitrary.
3. **Probabilistic router with data transformation (`r_trans`)** — adds a threshold parameter `t` that sharpens the training signal when the quality gap is large, deliberately down-weighting ties.

### Setup and results

- Models spanning **FLAN-T5, Llama-2, and GPT-3.5-turbo**.
- Dataset: **MixInstruct** (large-scale real-world instructions).
- Headline: **up to 40% fewer calls to the large model with no drop in response quality.**
- The desired quality level is a **test-time tunable knob**, not a retraining decision — the same design RouteSmith needs for its Pareto sweep.

### Limitations

1. Same interpretability gap as RouteLLM: a fine-tuned DeBERTa is a black box. No feature analysis, no failure taxonomy.
2. BART Score as the quality target is a proxy for a proxy — it correlates with human judgment but was never validated against human labels *in this paper*. RouteSmith's Tier-2 human validation is a direct improvement on this.
3. Single dataset (MixInstruct); no cross-benchmark or cross-domain generalization study.
4. A DeBERTa-v3-large forward pass as the router is not cheap — routing overhead is real and not reported as a latency budget.

---

## 6. Cross-cutting synthesis

| System | Decision timing | Signal | Model class | Interpretable? | Tunable at test time? | Judge validated vs. humans? |
|---|---|---|---|---|---|---|
| RouteLLM | Pre-generation | Query embedding + preference data | MF / BERT / Llama-3-8B | No | Yes (threshold α) | No |
| Martian | Pre-generation | Undisclosed ("model mapping") | Undisclosed | Claimed, unverifiable | Unknown | No |
| FrugalGPT | Post-generation | Query + small model's answer | DistilBERT scorer | No | Yes (thresholds) | No |
| AutoMix | Post-generation | Small model's self-verification | POMDP meta-verifier | Partially (explicit latent state) | Yes | No |
| Hybrid LLM | Pre-generation | Query embedding | DeBERTa-v3-large | No | Yes (quality level) | No (BART Score proxy) |
| **RouteSmith** | **Pre-generation** | **Interpretable query features (+ embeddings as a control)** | **LR / GBT** | **Yes, by construction** | **Yes (threshold sweep)** | **Yes (Tier-2 human vs. Tier-3 judge, κ reported)** |

### Three observations that shape RouteSmith's design

1. **Every published router is a black box.** Five systems, five opaque decision functions. Nobody has published the answer to "what property of a query predicts that a 7B model will fail?" — they have only published systems that behave *as if* they knew.
2. **Nobody validates their quality labels against humans.** RouteLLM uses Arena preferences (human, but for a different question — pairwise preference, not "is this acceptable"). Hybrid LLM uses BART Score. FrugalGPT uses task accuracy. AutoMix uses self-verification. None report a human-vs-automatic-label agreement statistic for the specific label they train on. The entire literature's results rest on unvalidated label quality.
3. **Cost models are incomparable across papers.** "98% cost reduction" (FrugalGPT), "85%" (RouteLLM), "40% fewer calls" (Hybrid LLM), ">50%" (AutoMix) measure different things over different tasks with different model pairs. Any honest comparison must re-derive the cost model explicitly. RouteSmith reports cost reduction *and* the token-level cost model that produced it.

---

## 7. Where RouteSmith Fits

RouteSmith does not claim a better cost-quality frontier than RouteLLM. Beating a matrix-factorization router trained on 120k judge-labeled pairs with a logistic regression on ~1k examples is not a realistic goal and claiming it would be a red flag. **RouteSmith claims a different deliverable: an explanation, validated.**

### The angle: interpretable failure prediction, with the black box as the control condition

**Thesis:** *The routing decision can be substantially explained by measurable, human-legible properties of the query — and we can quantify exactly how much accuracy that explanation costs relative to an embedding-based black box.*

Four concrete contributions, each of which prior work leaves open:

**(a) Interpretable features as first-class, with embeddings as the ablation control.**
Every prior system routes on embeddings. RouteSmith inverts the experiment: interpretable features (complexity, knowledge demand, format constraints, perplexity, entity rarity) are the primary model; embeddings are the *control* that upper-bounds what the query can possibly tell us. The headline result is the **gap** between them. If interpretable features recover, say, 85% of the embedding router's APGR, that is a strong, deployable, auditable result and a genuinely novel measurement. If they recover 50%, that is also a real finding — it means routing signal lives in semantics that don't reduce to surface features, which is itself worth reporting. **Both outcomes are publishable; the experiment is not rigged.**
→ *Diverges from:* RouteLLM (embeddings only), Hybrid LLM (DeBERTa only).

**(b) A failure-mode taxonomy of routing errors, not just an error rate.**
No prior work categorizes *why* the router was wrong. RouteSmith's Phase 4 produces a labeled taxonomy over false positives (knowledge gap / instruction-following / reasoning / format / confabulation), with counts and representative examples. This turns "the router is 78% accurate" into "the router's residual errors are 60% knowledge gaps, which is a retrieval problem, not a routing problem." That is the sentence an enterprise buyer or a Staff interviewer actually wants.
→ *Diverges from:* all five prior systems.

**(c) Label-quality validation as a reported result, not an assumption.**
Following AutoMix's insight that the routing signal is a noisy observation of a latent correctness variable, RouteSmith measures the noise: Spearman ρ and Cohen's κ between ≥200 human labels and the LLM judge, reported in the summary with a stated go/no-go bar (κ ≥ 0.6). Any router's ceiling is bounded by its label quality; no prior paper reports where that ceiling is.
→ *Diverges from:* all five prior systems.

**(d) Asymmetric-cost operating point selection.**
Prior work sweeps a threshold and reports a curve. RouteSmith additionally reports the **failure rate** — the fraction of *all* queries that get routed small *and* come back unacceptable — and selects a recommended operating point against it. This is the metric that determines whether the system is deployable, and it is a different quantity from PGR at a given call budget.
→ *Extends:* RouteLLM's CPT/APGR framing, which treats both error directions symmetrically.

### Metrics RouteSmith adopts from prior art (with attribution)

- **PGR / APGR / CPT(x%)** from RouteLLM — adopted verbatim so results are directly comparable to the strongest published baseline. `evaluation/system_metrics.py` must implement these under these names.
- **Test-time tunable quality knob** from Hybrid LLM — the threshold sweep, not a retrained model per operating point.
- **Explicit noisy-observation framing of labels** from AutoMix — motivates `evaluation/judge_validation.py`.
- **Cost ledger over actual token counts** from FrugalGPT — cost is measured, not assumed from list prices on estimated token counts.

### Scope limits stated up front

- Two models only (one small, one large). Multi-model routing is out of scope, consistent with RouteLLM's own stated future work.
- Pre-generation routing only. No cascade variant — the cascade's cost/latency profile is a different product, and mixing them would muddy the Pareto comparison. FrugalGPT is cited as the alternative design point, not reimplemented.
- Data scale will be ~10²–10³ labeled examples, not 10⁵. This is the binding constraint on absolute performance and must be stated whenever RouteSmith's numbers sit next to RouteLLM's.

### Design decisions this review has already settled

| Decision | Choice | Justified by |
|---|---|---|
| Cascade vs. predict-then-route | Predict-then-route | §3 comparison table — cost/latency profile, and it is the harder, more interesting prediction problem |
| Quality target for labels | LLM judge, human-validated | Improves on Hybrid LLM's unvalidated BART Score; validation bar κ ≥ 0.6 |
| Benchmarks | Must include ≥1 objective benchmark | RouteLLM's own finding that MT-Bench-style results are its weakest evidence |
| Primary metric | APGR + Pareto curve, not classifier AUC | RouteLLM §metrics; classifier AUC is not the system outcome |
| Router model class | LR / GBT, not a fine-tuned transformer | Interpretability is the contribution; also keeps router latency in the ms range, which Hybrid LLM never reports |
| Embedding router | Built, but as a control | It is the ablation that gives the interpretable-features result its meaning |

---

## Sources

- [RouteLLM: Learning to Route LLMs with Preference Data (arXiv:2406.18665)](https://arxiv.org/abs/2406.18665)
- [RouteLLM — LMSYS blog](https://www.lmsys.org/blog/2024-07-01-routellm/)
- [RouteLLM — ICLR 2025 proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/hash/5503a7c69d48a2f86fc00b3dc09de686-Abstract-Conference.html)
- [FrugalGPT (arXiv:2305.05176)](https://arxiv.org/abs/2305.05176)
- [FrugalGPT — TMLR version](https://lingjiaochen.com/papers/2024_FrugalGPT_TMLR.pdf)
- [AutoMix: Automatically Mixing Language Models (arXiv:2310.12963)](https://arxiv.org/abs/2310.12963)
- [AutoMix — NeurIPS 2024 proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/file/ecda225cb187b40ea8edc1f46b03ffda-Paper-Conference.pdf)
- [Hybrid LLM: Cost-Efficient and Quality-Aware Query Routing (arXiv:2404.14618)](https://arxiv.org/abs/2404.14618)
- [Hybrid LLM — Microsoft Research publication page](https://www.microsoft.com/en-us/research/publication/hybrid-llm-cost-efficient-and-quality-aware-query-routing/)
- [Hybrid LLM — ICLR 2024 proceedings PDF](https://proceedings.iclr.cc/paper_files/paper/2024/file/b47d93c99fa22ac0b377578af0a1f63a-Paper-Conference.pdf)
- [Introducing Martian — company blog](https://withmartian.com/post/introducing-martian---better-ai-tools-through-better-understanding)
- [Martian $9M funding announcement](https://finance.yahoo.com/news/martian-invents-model-router-beats-190000381.html)

## Open items to verify against primary PDFs before citing in `results/summary.md`

1. RouteLLM's exact 85% / 95% MT Bench claim — currently from the LMSYS blog, not the camera-ready.
2. FrugalGPT's per-dataset cost table — confirm against the TMLR version, not the arXiv v1.
3. Hybrid LLM's "40% fewer calls" — confirm which router variant and which model pair produces it.
4. AutoMix's ">50% cost reduction" — confirm the cost model (tokens vs. dollars vs. FLOPs).
