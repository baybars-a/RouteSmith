# RouteSmith

RouteSmith uses properties of a prompt to choose a language model before generation. It asks whether **67 interpretable features** earn their cost over a length threshold, a few counts, a local embedding or a fixed model when the workload changes.

**Historical result.** On 3,729 xRouteBench test prompts, the four-model logistic router earned 68.94% full credit at an estimated $0.10884 per 1,000 calls. Always choosing GPT‑OSS‑20B earned 69.46% for $0.01449. The strongest evidence for routing came from the simpler decision between two models. A feature-based tree earned 72.29% at $0.10283. That is 0.67 percentage points above a random cheap/premium mix at equal expected spend, an exploratory result.

[Results and uncertainty](docs/BENCHMARK_RESULTS.md) · [All strategies](results/xroutebench/summary.md) · [Reproduction](docs/REPRODUCIBILITY.md) · [Error cases](docs/ERROR_ANALYSIS.md) · [Limitations](docs/LIMITATIONS.md)

## V3 · Can a retry finish on time?

In exploratory replay, the budget- and time-aware controller trailed the four-count one-call router by **1.50 points at 8 seconds** and led by **2.38 points at 10 seconds**. Its 10-second p95 was 10.35 seconds. Independent replication remains pending.

Run `python scripts/run_v3.py --smoke` or `python scripts/run_v3.py --repeat` with the pinned local inputs. [Findings and reproduction](docs/V3_RESULTS.md) · [Decision table](results/xroutebench_v3/decision.csv) · [Unseen-panel runner](docs/V3_REPLICATION.md)

## V2 · When is a second call worth it?

On the same previously inspected test set, retrying only blank GPT‑OSS answers with Cogito recovered **340 of 676** blanks. Full credit reached **78.57%** at **$0.14240 per 1,000 requests**, with **11.34 s p95** simulated latency. With one call, predicting incremental gain raised quality at the 25% target but spent more. Its advantage at equal spend was inconclusive. These are exploratory historical estimates.

```sh
python scripts/run_v2.py --smoke
python scripts/run_v2.py --repeat
python scripts/audit_v2.py
```

The smoke test is synthetic and network-free. Full replay needs the local pinned panel and cached GPT‑2 tokenizer. Omit `--repeat` for one run. [Protocol](docs/V2_PROTOCOL.md) · [Results, recommendations and limitations](docs/V2_RESULTS.md) · [Decision table](results/xroutebench_v2/decisions.csv) · [Reproduction record](results/xroutebench_v2/manifest.json)

## Architecture

```mermaid
flowchart LR
    A[Prompt] --> B[Feature extraction]
    B --> C[Routing policy]
    C --> D[Model selection]
    D --> E[Offline outcome lookup]
    E --> F[Cost and quality evaluation]
    G[(Historical grades and token counts)] --> E
    H[Live query pool] --> I[Paired provider calls]
    I --> J[Objective grading and human or judge labels]
    J --> K[Separate live training and evaluation]
```

Only user prompt text enters the replay feature pipeline. Four feature groups describe complexity, knowledge demand, format constraints and linguistic cues. The tokenizer supplies token counts and a subword rarity proxy. MiniLM is the local embedding control. Original paired policies predict whether the cheap candidate succeeds and apply a threshold. Four-way extensions compare a penalized score for each candidate. A validation partition determines the rule before test lookup.

The original **live experiment remains pending**. Its provider calls, labels, judge checks, PGR/APGR/CPT and [generated report](results/summary.md) are independent of the historical evaluation. The synthetic smoke tests validate implementation only.

## Historical benchmark

The primary target is 25% of the gap between cheap and premium validation spend, or $0.12429 per 1,000. Test spend varies. Quality means the fraction receiving full credit under the recorded task grader. Values average five seeds. Intervals use 2,000 paired question-cluster resamples. Estimated savings are relative to fixed Cogito and may come with lower quality. CPU medians are separate local measurements for 128 single prompts. A dash means unmeasured or inapplicable.

| Policy | Full credit (95% CI) | USD / 1k | Savings | CPU p50 ms |
|---|---:|---:|---:|---:|
| Cheapest · GPT‑OSS‑20B | 69.46% (67.91–70.90) | 0.01449 | 96.8% | — |
| Validation best and premium · Cogito | 80.32% (78.98–81.59) | 0.45768 | 0.0% | — |
| Uniform random | 69.24% (68.02–70.46) | 0.20382 | 55.5% | — |
| Token threshold | 68.92% (67.40–70.44) | 0.15939 | 65.2% | 0.118 |
| Four-count logistic | 60.54% (59.03–62.08) | 0.08964 | 80.4% | 0.452 |
| **67-feature logistic** | **68.94% (67.45–70.37)** | **0.10884** | **76.2%** | **1.234** |
| Same model counts, shuffled | 62.69% (61.39–63.96) | 0.08593 | 81.2% | — |
| MiniLM logistic | 68.30% (66.83–69.75) | 0.11369 | 75.2% | 21.183 |
| Two-model 67-feature tree | 72.29% (70.80–73.66) | 0.10283 | 77.5% | 0.710 |
| Hindsight oracle | 87.40% (86.35–88.39) | 0.06623 | 85.5% | — |

The oracle uses logged outcomes and cannot be deployed. The [complete table](results/xroutebench/summary.md) includes every fixed candidate, all five original variants and the expanded policies. [Raw aggregate tables and figures](results/xroutebench/) include realized budget deviations, seed variation, task scores, price scenarios and local timing.

![Estimated spend and full credit, with frontier and random endpoint mixture](results/xroutebench/figures/pareto.png)

### What changed the conclusion

- **Same target, different expenditure.** The primary router beat four-count logistic by 8.39 points (95% CI 7.34 to 9.47), spending $0.01920 more per 1,000. At its own realized spend it trailed the cheap/premium lottery by 2.83 points. Exact-mix shuffling reduced quality by 6.24 points and also reduced cost.
- **Two models were often enough.** At the 50% target the paired tree reached 76.71% at $0.24064 per 1,000. That exceeded its target by $0.00616. A random endpoint mix at the same quality would cost about $0.31061. These are historical estimates before local serving costs.
- **Feature importance depends on the workload.** Format cues and punctuation influenced predictions. Token-only logistic nearly always selected cheap and matched its overall score. With whole families withheld, four-model logistic fell to 62.22%, while the paired feature tree reached 72.37%. Its aggregate performance concealed overspending on math and programming.
- **The source has a material anomaly.** GPT‑OSS logged zero output tokens on 676 test questions. All received zero credit and remain in the results. [Conditional analysis](docs/ERROR_ANALYSIS.md) explains why excluding them would favor a particular candidate.

![Paired differences after withholding sources and families](results/xroutebench/figures/transfer.png)

## Reproduce

From the repository root in a Python 3.13 environment, run the following. The first full run downloads public Parquet files, GPT‑2 tokenizer assets and MiniLM weights. It needs no inference credentials.

```bash
python -m pip install -r requirements-replay.txt
python scripts/run_xroutebench.py --config configs/xroutebench.json
```

For implementation checks and independent verification use these commands. The smoke test needs no data downloads. The last command needs a completed local replay.

```bash
python scripts/run_xroutebench.py --smoke
python -m pytest -q tests
python scripts/generate_figures.py
python scripts/audit_xroutebench.py
```

Read the [dataset audit](docs/DATASET.md), [leakage checks](docs/DATA_LEAKAGE_PREVENTION.md), [design](docs/EXPERIMENT_DESIGN.md), [related work](docs/RELATED_WORK.md) and [validation log](docs/VALIDATION_LOG.md). The [pinned source](https://huggingface.co/datasets/ulab-ai/xRouteBench/tree/ea4b6e1b29d9a734f55f0a637baf326bad6aa681) is from [Feng et al.](https://arxiv.org/abs/2608.06867). Raw data, per-prompt traces and weights remain in ignored local caches.

## Original live protocol

The [design specification](docs/design_spec.md), [prior notes](research/prior_art.md), [model roles](models/configs/models.json) and [prices](models/configs/pricing.json) remain available. The live pipeline pairs MMLU, sanitized MBPP and Arena-Hard prompts with model responses. The live report now requires at least 200 distinct valid human/judge pairs and finite unrounded binary Cohen’s κ ≥ 0.6. V1 documentation describes the earlier gate. Historical replay is independent of judge validation.

```bash
python -m pip install -r requirements.txt
python scripts/smoke_test.py
```

With independent provider credentials, verified live prices and an isolated grading environment, `bash scripts/run_full_pipeline.sh --pilot` and `bash scripts/run_full_pipeline.sh` start the paid workflow. The MBPP subprocess timeout alone does not isolate untrusted code. `bash scripts/run_full_pipeline.sh --offline` expects previously acquired live artifacts. None of those three live commands is required for historical replay.

## Limits and next questions

The replay covers one historical workload and four selected candidates. Exact full credit is stringent for fractional F1. Old token counts, response times and rates cannot establish current bills or latency. Intervals condition on the logged generations and fitted seeds. Local timings reflect one CPU. The [limitations](docs/LIMITATIONS.md) and [repository audit](docs/REPOSITORY_AUDIT.md) describe missing evidence.

A follow-up should preregister the paired tree on a second workload, compare calibrated per-model gains against balanced classifiers, test how much template cues drive transfer, and measure budget drift under live traffic with independently validated labels.

## Public research evidence

This repository includes the V1, V2 and V3 implementations,
frozen protocols, aggregate results, statistical comparisons,
figures and original reproducibility manifests.

The original datasets, individual historical examples, private
evaluation traces, model caches and original review archive remain
outside the public repository.

The V1 error analysis and V3 findings are public aggregate editions.
Archived manifests retain the fingerprints of the original study,
including privately retained files. Full archival verification
requires those original authorized inputs.

Synthetic fixtures verify implementation behavior. Independent
empirical replication on a genuinely unseen workload remains pending.
