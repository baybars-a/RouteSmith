# xRouteBench data audit

This experiment uses the [Feng et al. release](https://huggingface.co/datasets/ulab-ai/xRouteBench/tree/ea4b6e1b29d9a734f55f0a637baf326bad6aa681) at `ea4b6e1b29d9a734f55f0a637baf326bad6aa681`. Retrieved 2026-12-28 UTC. [Machine-readable inventory](../results/xroutebench/dataset_summary.json) includes the file hashes, local download timestamps (cache modification times), prices' model IDs, distributions, coverage, task counts and partition fingerprints.

Run `python scripts/prepare_xroutebench.py --config configs/xroutebench.json`. The adapter verifies the published SHA-256 digests before reading from the ignored `data/raw/xroutebench` cache. It reads two native Parquet files in `llmrouter_generic` and the Parquet training table in `llm_candidates`. No remote dataset scripts, precomputed tensor files, generation or model-output execution are involved. The [dataset card](https://huggingface.co/datasets/ulab-ai/xRouteBench) also describes the Datasets API. Its 17 configurations cover generic, two memory sets, time series, video, two multimodal sets and personalized scenarios, eight corresponding raw-query sets and the price catalog. The raw-query validation splits lack routing outcomes.

The inspected Hub metadata contains no explicit dataset license and the pinned file listing has no LICENSE. Public access alone does not establish redistribution rights. Retrieve from the source, check upstream and component terms before reuse, and keep raw text, model outputs, vectors and question-level results local. Cite [Feng et al., LLMRouter](https://arxiv.org/abs/2608.06867). No permission to redistribute this corpus is implied.

## What was actually present

| Source split | Rows | Source groups | Distinct prompts | Models per group | Missing outcomes |
|---|---:|---:|---:|---:|---:|
| Train | 80,802 | 4,489 | 4,487 | 18 | 0 |
| Test | 67,122 | 3,729 | 3,729 | 18 | 0 |

Each Parquet row is one candidate outcome. The stored query, task, metric and candidate are strings, tokens and embedding index are integers, performance and elapsed seconds are doubles. The reference column is a string here. The adapter projects out references, choices, task IDs and responses. Many task IDs are null or reused. Embedding indices restart by split. Within split and source index all rows agree on prompt, task and metric. Each model occurs exactly once, with no unknown identifiers or duplicated candidate records. There are 36 repeated train prompt/model pairs across distinct groups. One duplicate prompt spans MATH and AIME, another occurs twice in ARC. Keep the first index after test precedence, then remove 13 near overlaps from development. No exact train/test prompt overlap. The final panel has 8,203 questions, including all official test prompts.

| Task | Fit | Validation | Test |
|---|---:|---:|---:|
| AIME 2020–24 | 83 | 23 | 13 |
| ARC Challenge | 340 | 107 | 500 |
| BoolQ | 317 | 81 | 50 |
| CommonsenseQA | 315 | 85 | 50 |
| GSM8K | 369 | 81 | 500 |
| HellaSwag | 317 | 83 | 50 |
| HumanEval | 105 | 27 | 16 |
| MATH | 359 | 89 | 500 |
| MBPP | 277 | 55 | 500 |
| MMLU | 353 | 97 | 500 |
| MMLU-Pro | 54 | 9 | 500 |
| OpenBookQA | 360 | 89 | 500 |
| SQuAD | 332 | 67 | 50 |
| **Total** | **3,581** | **893** | **3,729** |

All source scores lie in [0,1]. MC, numeric, symbolic math and code metrics are binary. SQuAD uses fractional F1. Only 8 of 900 SQuAD test outcomes across the 18 candidates earn full credit. This is a stringent endpoint. We also report results omitting SQuAD. All token totals reconcile. Of 67,122 test records, 1,120 have zero output tokens, including 676 GPT‑OSS‑20B outcomes in the selected panel. Retain these source failures. Dropping questions because one candidate failed would condition the sample on an outcome. The mean input count is identical across the four test candidates, consistent with common accounting. Treat all tokens and times as logged proxies. Historical seconds range from 0.123 to 90.574 on test. Outliers remain.

## Model pool and unit checks

We held service constant at Together and used full training coverage. Every selected candidate also covers all validation questions. Selection used the rate table and development expenditure, with no test quality ranking. Dollar rates below are for one million tokens. API identifiers are recorded in the inventory.

| Source key | Input | Output | Reason |
|---|---:|---:|---|
| gpt-oss-20b | 0.05 | 0.20 | Lowest mean logged training cost and input rate |
| qwen2.5-7b-instruct-turbo | 0.30 | 0.30 | Lower intermediate symmetric 7B option |
| llama-3.3-70b-instruct-turbo | 0.88 | 0.88 | Higher intermediate symmetric 70B option |
| cogito-v2-1-671b | 1.25 | 1.25 | Highest training spend and input rate |

Compute USD as `(input_tokens * input_rate + output_tokens * output_rate) / 1_000_000`. No caching discounts, retries, volume tiers, compute charge or live rate overrides. The first and last configured model are cheap and premium. These labels refer to the historical training panel. Other requests or mixes can reverse the ranking. The validation-best fixed choice is determined separately.
