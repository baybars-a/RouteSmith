# When is a second model worth calling?

**Use the V1 paired failure tree as the conservative one-call default for a mixed workload. If a second call is acceptable and the latency budget allows it, start with blank-only retry.** The latter recovered 340 answers without having to predict which prompts would fail. Neither policy guarantees a spending limit. For a fixed service deadline, measure real end-to-end tails before adopting a retry.

This follow-up reuses an inspected test panel. Every result here is exploratory. The [protocol](V2_PROTOCOL.md) preceded V2 fitting. The [original four-way result](BENCHMARK_RESULTS.md) still stands. All costs below are historical USD **per 1,000 original requests**, including every simulated call. Quality is the fraction earning exactly full credit. Differences in quality are percentage points (pp).

## 1. Frozen decisions first

The 25% target was **$0.12429**. The table shows the standard fit, averaged over five seeds on all 3,729 test questions. Brackets are pointwise 95% paired cluster bootstrap intervals. Macro weights the 13 tasks equally. The premium endpoint exceeded the validation allowance and serves as a reference.

| One call | Micro % [95% interval] | Macro % | USD | Deviation | Mean s | p50 s | p95 s |
|---|---:|---:|---:|---:|---:|---:|---:|
| GPT-OSS | 69.46 [67.91, 70.90] | 56.32 | 0.01449 | −0.10980 | 3.205 | 2.369 | 8.787 |
| Cogito | 80.32 [78.98, 81.59] | 64.08 | 0.45768 | +0.33339 | 2.521 | 2.333 | 5.560 |
| 25% premium lottery | 72.17 [70.82, 73.47] | 58.26 | 0.12529 | +0.00100 | 3.034 | 2.356 | 7.589 |
| Paired token length | 71.52 [70.06, 72.93] | 58.48 | 0.07619 | −0.04809 | 3.123 | 2.377 | 8.196 |
| Failure, 4 counts | 74.37 [72.94, 75.75] | 59.42 | 0.18858 | +0.06429 | 2.832 | 2.204 | 6.524 |
| Failure, 67 features | 72.29 [70.80, 73.66] | 57.81 | 0.10283 | −0.02146 | 2.965 | 2.244 | 7.290 |
| Gain, 4 counts | 73.02 [71.64, 74.36] | 58.75 | 0.11474 | −0.00955 | 2.910 | 2.227 | 7.157 |
| Gain, 67 features | 73.56 [72.20, 74.91] | 59.04 | 0.13024 | +0.00595 | 2.777 | 2.123 | 6.832 |
| Gain, 67, constant cost | 72.70 [71.29, 74.06] | 58.79 | 0.10061 | −0.02368 | 2.963 | 2.275 | 7.363 |

**Primary contrast.** Gain67 beat failure67 by **1.28 pp [0.68, 1.91]**, spent **$0.02741 more [0.01994, 0.03507]** and reduced mean time by **0.188 s [0.142, 0.239]**. Its p95 was 0.458 s lower. The bill difference was 22% of the target, above the protocol's 5% materiality threshold. The quality increase does not establish an equal-spend advantage.

At the secondary **50%** target of **$0.23447**, the direction reversed. Gain67 scored 76.00% at $0.22604 against 76.71% at $0.24064. Differences were −0.71 pp [−1.28, −0.10], −$0.01459 [−0.02257, −0.00654] and +0.068 s [0.027, 0.111]. Failure67 overspent by $0.00616. Its p95 was 5.703 s against 5.820 s for gain67.

**Do the extra features help?** At 25%, gain67 minus gain4 was +0.55 pp [0.00, 1.08] with $0.01550 extra spend. For the failure classifiers the corresponding result was −2.08 pp [−2.85, −1.33] with $0.08575 less spend. Relative to constant cost, gain67 added 0.87 pp [0.41, 1.34] for $0.02963 more. At 50%, the intervals for both gain67 comparisons include zero. A four-count gain router is a reasonable low-overhead alternative on a similar mix.

### Up to two calls

| Sequential policy, 25% | Micro % [95% interval] | Macro % | USD | Deviation | Calls/1k | Escalated | Recovered | Blanks left | Mean / p50 / p95 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Retry every blank | 78.57 [77.19, 79.84] | 62.94 | 0.14240 | +0.01811 | 1,181.28 | 18.13% | 340 | 0 | 3.900 / 2.378 / 11.335 |
| Calibrated retry | 78.57 [77.19, 79.84] | 62.94 | 0.14240 | +0.01811 | 1,181.28 | 18.13% | 340 | 0 | 3.900 / 2.378 / 11.335 |
| Gain67 plus retry | 79.64 [78.33, 80.90] | 63.55 | 0.17890 | +0.05461 | 1,161.59 | 16.16% | 301.68 | 0.24 | 3.612 / 2.224 / 11.013 |

Recovered and residual counts are expectations over 3,729 questions. Full fallback cost just $0.10047 on validation, so the calibrated probability saturated at one by 25%. Blank prevalence increased from 116/893 (13.0%) on validation to 676/3,729 (18.1%) on test. The test bill was **14.6% above target**. The learned combination spent 43.9% above target even after joint calibration of the first choice and retry probability.

Against simple retry, a learned first choice gained **1.06 pp [0.65, 1.49]** at **+$0.03650 [0.03351, 0.03955]**, with −0.288 s mean [−0.329, −0.248] and −0.322 s p95. At 50%, it achieved 80.00% at $0.24996 with p95 9.979 s. That is +1.43 pp [0.84, 2.02] over retry at +$0.10756. At that allowance simple retry beat the one-call failure tree by 1.86 pp [0.98, 2.75] while spending $0.09824 less, but its p95 was 5.632 s longer.

At 5%, validation set the retry probability to 0.25514. The analytic test expectation was 71.78% at $0.04713 for 1,046.25 calls per 1,000. Five seeded realizations ranged from 71.60% to 72.14% and $0.04730 to $0.04896. Randomization controls expected expenditure only.

[All targets and family rows](../results/xroutebench_v2/metrics.csv) · [Paired differences](../results/xroutebench_v2/contrasts.csv) · [Validation settings](../results/xroutebench_v2/validation_rules.csv) · [Seed expectations and realizations](../results/xroutebench_v2/seeds.csv) · [Decisions by call allowance](../results/xroutebench_v2/decisions.csv)

## 2. Equal spend is a different question

![Cost and full credit at the primary target](../results/xroutebench_v2/cost_quality.png)

At the original tree's actual **$0.10283**, the descriptive blend of cheap and full retry uses a **69.06%** retry probability on blanks. It achieves **75.75%** versus the tree's **72.29%**, a difference of **+3.47 pp [2.77, 4.14]**. It uses 1,125.20 calls per 1,000 and takes 3.685 s on average, **+0.720 s [0.656, 0.785]**. Median time goes from 2.244 to 2.377 s and p95 from 7.290 to **10.757 s**. This probability uses test expenditure and must never be copied into a live router.

![Tail latency and full credit at the primary target](../results/xroutebench_v2/latency_quality.png)

| Reference spend | Interpolated policy minus reference | Difference, pp [95% interval] | Valid draws |
|---|---|---:|---:|
| Failure67, $0.10283 | Gain67 − failure67 | +0.44 [−0.06, 0.97] | 2,000 |
| Failure67, $0.10283 | Failure4 − failure67 | −0.34 [−0.88, 0.17] | 2,000 |
| Gain67, $0.13024 | Failure67 − gain67 | −0.40 [−0.94, 0.12] | 2,000 |
| Gain67, $0.13024 | Gain4 − gain67 | −0.22 [−0.71, 0.31] | 2,000 |
| Gain67, $0.13024 | Constant cost − gain67 | +0.01 [−0.36, 0.36] | 2,000 |
| Simple retry, $0.14240 | Learned first plus retry − simple retry | −1.13 [−1.49, −0.79] | 2,000 |
| Failure67, $0.24064 | Gain67 − failure67 | −0.41, interval withheld | 1,999 |

Simple retry led the learned combination at the same expected spend, with a 0.659 s longer p95. The cheap-to-retry segment cannot reach the tree's 50% bill. At gain67's 25% bill that segment supported 1,972 draws. We suppress intervals whenever even one draw falls outside the segment. The [interpolation table](../results/xroutebench_v2/matched.csv) reports each pair and direction. Mixture percentiles come from combined path distributions. They are never averages of percentiles.

## 3. What blank recovery explains

The [response audit](../results/xroutebench_v2/blank_audit.csv) joined the retained source split, question group and candidate one to one. All 32,812 retained candidate rows agreed on stripped blank versus zero output tokens. No missing, non-string or malformed responses were found. Only GPT-OSS had blanks. It earned 2,590 full credits and zero on every blank. Cogito recovered 340 of 676 (50.3%), leaving 336 failures after escalation. The resulting 2,930 full credits are an improvement of 9.12 pp [8.19, 10.02] over cheap alone. A returned nonblank error never triggers a retry. The data do not identify why responses were empty.

The one-call tree did not observe blank status. Its [hindsight decomposition](../results/xroutebench_v2/decomposition.csv) uses 676 blank and 3,053 nonblank prompts. Each entry divides the group's net full-credit change by **all 3,729**. One global lottery probability applies to both groups at each cost.

| Tree minus comparator | Blank contribution, pp | Nonblank contribution, pp | Total pp |
|---|---:|---:|---:|
| 25%, cheap | 2.027 | 0.805 | 2.832 |
| 25%, matched lottery | 0.210 | 0.457 | 0.667 |
| 50%, cheap | 5.750 | 1.507 | 7.257 |
| 50%, matched lottery | 1.097 | 0.618 | 1.715 |

Blanks account for most of the 25% difference against cheap, yet less than a third of the smaller advantage over the matched lottery. The V1 paired classifier uses only its cheap-success head. Reconstructing its cuts, both tree targets, four family holds and four-way LR reproduced the [reference values](../results/xroutebench_v2/v1_reconciliation.csv) to 1e−12. Four-way LR remains 2.83 pp below the equal-cost endpoint lottery at $0.10884.

## 4. Budget failures and recommendations

Each family was excluded from both fit and validation, including linked prompt clusters. Pooled holdouts use each official test question once. Under the 25% target failure67 retained 72.37% at $0.09265, while gain67 reached 70.43% at $0.05857 and gain4 71.47% at $0.13444. Calibrated retry achieved 76.85% at $0.12014 and the learned combination 74.73% at $0.10720. These bills differ. The pooled cap of $0.12136 is weighted by held-out request counts.

| Policy | Math USD (deviation from $0.11981) | Programming USD (deviation from $0.12663) |
|---|---:|---:|
| Failure4 | 0.17816 (+0.05835) | 0.27140 (+0.14477) |
| Failure67 | 0.19268 (+0.07287) | 0.25244 (+0.12581) |
| Gain4 | 0.14484 (+0.02503) | 0.06422 (−0.06241) |
| Gain67 | 0.08949 (−0.03032) | 0.02908 (−0.09755) |
| Calibrated retry | 0.19718 (+0.07737) | 0.09983 (−0.02681) |
| Gain67 plus retry | 0.20592 (+0.08612) | 0.10061 (−0.02602) |

**Largest family-holdout overspend** among validation-feasible settings was failure4 on programming, 114% above its target. Even without withholding a family, failure67 spent $0.30131 on reading against $0.12429 and earned **zero of 50** strict full credits. GPT-OSS earned one. Strict SQuAD F1 excludes partial answers, and this small sample provides little precision. On standard-fit math the learned combination spent $0.28757, more than twice the target. A traffic shift can invalidate a pooled budget.

* **One call.** Keep failure67 when overhead is acceptable and the workload may change. It has demonstrated assignment value versus the lottery and retained its overall score under family exclusion. Gain67's extra quality at 25% costs more, disappears at comparable spend and reverses at 50%. For low CPU overhead on a similar workload, consider gain4. For a hard financial limit, none of these validation targets is a guarantee.
* **Escalation permitted.** Try cheap first and retry blanks if an approximately 11.3 s logged p95 is tolerable. Use the validation fraction when the full bill is unaffordable. The cheap response itself gives a useful signal and retry preserves every nonblank success. The learned first choice shortens the tail somewhat but did worse at simple retry's spend. If the tail dominates, keep one call. Fixed Cogito had the shortest p95 among the 25% references but cost $0.45768.

## 5. Evidence boundaries and reproduction

The [manifest](../results/xroutebench_v2/manifest.json) records the dataset checksums, split and source fingerprints, package versions, audit and repeat comparison. The dataset revision is `ea4b6e1b29d9a734f55f0a637baf326bad6aa681`. Training used 3,581 eligible questions, validation 893 and testing 3,729 across 3,722 clusters. Each seed used the same 90% fit sample across policies. The 67-feature matrix reused the V1 prompt and tokenizer fingerprint. New fits, blank status and path traces are local under `data/raw/xroutebench_v2/`. No response text is included in the aggregate outputs.

Use the [pinned environment](../requirements-replay.txt), the three local Parquet files named in [V1 config](../configs/xroutebench.json) under `data/raw/xroutebench/<revision>/` and the cached GPT-2 tokenizer at its pinned revision. No embedding encoder, paid key or human labels are used by V2. From the repository root run

```sh
python scripts/run_v2.py --smoke
python -m pytest -q tests
python scripts/run_v2.py --repeat
python scripts/audit_v2.py
```

A single `python scripts/run_v2.py` refits, scores, draws both figures and runs the independent audit. The repeat option refits in a temporary directory and checks deterministic aggregate CSVs byte for byte, excluding local timing. The audit independently pivots original Parquet rows, reconstructs prices and final grades, and checks 168 pooled policy settings, weighted latencies and the primary and matched-retry intervals using cluster sums. V1 results and the original review archive are checked before and after replay.

**Local verification, 2026-12-28.** All 64 tests passed, as did the two historical replay smoke commands and all ten checks in the legacy synthetic pipeline run from an isolated copy. The independent V1 audit checked 2,461,140 direct assignments and 3,500 permutations. The V2 repeat reproduced all nine deterministic CSVs exactly. All 44 V1 result files and the original ZIP retained their hashes. Separate synthetic 200-pair fixtures confirmed that both the judge CLI and summary gate reject κ = 0.5999599959996 and accept κ = 0.6. Remote CI was not checked.

Median first-stage CPU times were 1.171 ms for failure67, 0.096 ms for gain4 and 0.919 ms for gain67. Simple retry's fixed first choice took 0.001 ms. The subsequent synthetic blank check and coin draw took 0.0006 ms. The legacy smoke run also used this machine during verification, so these timings are approximate.

In the CSVs `standard` means the original fit and `held_out` means separate family exclusions. `feasible` concerns validation expenditure. Quality ranks are descriptive within call allowance and exclude validation-infeasible arms. Read them with the actual expenditure and deviation columns. The open setting has no cap. In contrasts, subtract the control from the policy. In matched rows, subtract the reference from the interpolated policy.

Five-seed SD at 25% was 0.23 pp for failure67 and 0.22 pp for gain67. The 2,000 percentile draws resample question clusters after averaging seeds per question. Intervals condition on those fits and recorded generations, with no simultaneous coverage. Proportions of escalations and counts are analytical expectations except for rows explicitly labeled realized. The [local timing sample](../results/xroutebench_v2/local_timing.csv) uses the first seed, one warmup and 128 single requests, plus a separate synthetic blank-check microbenchmark. CPU time is excluded from logged latency and token cost. Calls were independently logged. Actual retries, billing rules, queues, error causes and service times may differ. These results support no production savings or general reasoning claim.

**Deviations.** No changes to the frozen analysis or routing parameters. A reconciliation join initially confused the math task with the entire math family. Matching both the holdout type and name corrected the audit. For the independent percentile check, rounding residue in a zero path weight was clipped to zero after checking path validity.

**Replication is pending.** No genuinely unseen compatible paired panel was available locally. The [replication configuration](../configs/xroutebench_v2_replication.json) fixes the fit source, rules, contrasts and eligibility checks for a fresh workload. Neither repeat fitting nor the independent arithmetic check supplies that evidence. Live judge validity is also pending. The separate live publication gate now rejects insufficient, duplicate-only, invalid or undefined evidence and compares unrounded binary κ against 0.6 after at least 200 valid distinct pairs.
