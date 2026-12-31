# Does prompt analysis pay for itself?

**Sometimes, for the original two-model decision.** The four-candidate logistic extension improved on a weak four-count learner but lost to a simple model lottery at the same expected spend. Restricting the choice to GPT‑OSS‑20B and Cogito gave more useful results at intermediate budgets. The study does not establish that all 67 features are necessary.

[All 20 rows with intervals and overhead](../results/xroutebench/summary.md) · [Design](EXPERIMENT_DESIGN.md) · [Data](DATASET.md) · [Error analysis](ERROR_ANALYSIS.md) · [Reproduction](REPRODUCIBILITY.md)

## Five findings

1. **Supported by evidence at the specified cap.** On 3,729 official test prompts, four-candidate 67-feature logistic regression (LR) increased full credit from 60.54% to 68.94% over four-count LR. The paired difference was +8.39 percentage points (95% interval +7.34 to +9.47). It also spent $0.01920 more per 1,000 (interval +$0.01478 to +$0.02364). Both budgets were calibrated to $0.12429. The realized bills were $0.10884 and $0.08964. This contrast alone cannot establish an economic advantage.
2. **Contradicted by evidence for the main four-way policy.** At $0.10884, a prompt-independent lottery between cheap and premium has an expected 71.77% full-credit rate. The actual router trailed it by 2.83 points (−4.00 to −1.69). Always cheap alone earned 69.46% at $0.01449. Its quality difference from LR is uncertain (LR minus cheap −0.52 points, −1.86 to +0.74), but LR cost 7.51 times as much. The best fixed candidate was premium on validation and reached 80.32% on test. LR saved 76.2% of that bill while giving up 11.38 points.
3. **Supported by evidence for assignment signal.** Shuffling LR's exact model counts across prompts 100 times for each of five seeds gave 62.69% versus 68.94%. LR gained 6.24 points (+5.33 to +7.17), also spending $0.02292 more per 1,000 (+$0.01787 to +$0.02822). The amount of work shifted to each model matters even at identical counts. Intelligent allocation within a weak mix can still lose to a different fixed mix.
4. **Suggestive, exploratory evidence for a narrower decision.** The two-model 67-feature tree earned 72.29% at $0.10283. Against the endpoint lottery at equal expected spend, the estimated advantage was +0.67 points (+0.16 to +1.19). At the 50% target it reached 76.71% at $0.24064, about +1.71 points at equal spend. Many policies were examined, and a new workload is needed for confirmation.
5. **Unsupported as a general transfer claim.** With a whole task family withheld, four-candidate LR fell to 62.22%. Cheap stayed at 69.46%. The paired tree retained 72.37% overall but spent more than its validation budget on math and programming. The pooled average masks substantial budget risk.

## What was compared

Results average the same five seeds per question. Validation performance selects the best fixed endpoint and thresholds. Every fixed row is shown even where its cost exceeds the common cap. Rates are [historical token estimates](DATASET.md). The primary metric is micro full credit. It weights the 500-question tasks much more heavily than HumanEval (16) or AIME (13). Macro full credit instead weights the 13 source tasks equally. It was 62.74% for LR, 56.32% for cheap, 57.81% for the paired tree and 64.08% for premium. Omitting the fractional F1 task entirely gives 69.87%, 70.37%, 73.27% and 81.41%, respectively. Choosing the averaging rule changes the question.

The paired policies reproduce the original model families and small-success decision, with new data, validation and settings. They route to premium when predicted cheap success is at or below the threshold. The multi-model extension applies the same class-balanced estimator to each candidate and penalizes its mean fit-set spend divided by the most expensive mean. We searched zero plus 160 log-spaced multipliers from 0.001 to 100 and fixed anchors. Length selects a GPT‑2 count threshold, either direction, over all ordered pairs. Simple LR uses characters, whitespace words, question marks and punctuation. Trees use 60 rounds, seven leaves, learning rate 0.05, minimum child size 20 and 80% column sampling. LR uses standard scaling and C=0.1.

Balanced heads change the effective class priors. Comparing their raw scores across candidates may overvalue a model with low average accuracy. LR sent 59.27% to Qwen, which earned 56.82% as a fixed policy, while simple LR sent 79.38%. This pattern motivates a future test of calibrated gain prediction. It cannot isolate a causal explanation.

## Budget economics

![Frozen policies and observed frontier](../results/xroutebench/figures/pareto.png)

The staircase uses observed points only. The dashed line shows the expected quality of choosing premium independently of prompt with probability p and cheap otherwise. Under validation prices the expected spend at p equals the target at that fraction of the validation cost gap. On test, a fixed p of 0.25 yields 72.17% and $0.12529. Holding actual spend equal is a separate diagnostic. For each router cost C, solve p = (C − cheap cost) / (premium cost − cheap cost), then compare quality. Reverse the calculation at fixed quality. This is interpolation of expected outcomes, never a test-calibrated routing rule. Recompute the line in each bootstrap draw. Blank cells indicate lack of overlap or insufficient interval support.

| Validation fraction | Cap, USD/1k | Four-way LR quality / USD | Paired tree quality / USD | Paired tree gain at equal spend, points (95% CI) |
|---|---:|---:|---:|---:|
| 0% | 0.01410 | 69.47% / 0.01451 | 69.46% / 0.01449 | 0.00 |
| 5% | 0.03614 | 68.44% / 0.04052 | 69.46% / 0.01449 | 0.00 |
| 25% | 0.12429 | 68.94% / 0.10884 | 72.29% / 0.10283 | +0.67 (+0.16, +1.19) |
| 50% | 0.23447 | 70.97% / 0.19321 | 76.71% / 0.24064 | +1.71 (+1.12, +2.32) |
| 75% | 0.34466 | 70.97% / 0.19321 | 78.54% / 0.31745 | +1.66 (+1.14, +2.18) |
| 100% | 0.45485 | 80.32% / 0.45768 | 79.98% / 0.42144 | +0.55 (+0.35, +0.75) |

The paired tree's 50% setting **exceeded its cap** by $0.00616 per 1,000. At its achieved 76.71% the equal-quality lottery would cost about $0.31061, a difference of $0.06997 ($0.04661 to $0.09416) per 1,000. At 25% the analogous difference was $0.02722 ($0.00630 to $0.04949). Those small margins are the available allowance for local serving and operational overhead before estimated savings disappear. No CPU dollar cost was measured. The two lowest tree targets reduce to always cheap. Premium is the highest-quality deployable fixed reference here.

At the paired tree’s observed 17.94% premium share, an exact shuffle has expected quality 71.40% at $0.09398 per 1,000. These expectations follow by weighting the two fixed-model means by their selection shares. The actual tree gained 0.88 points while spending $0.00885 more. Holding spend equal reduces its advantage to 0.67 points.

[Budget rows](../results/xroutebench/budget_results.csv) mark dominance across all eligible deterministic and uniform operating points. Hindsight and exact-mix shuffles are ineligible. The cheapest attainable oracle allocation exceeds the lowest cap, so there is no 0% oracle row. At 5% the budget oracle achieves 83.35%. At 25% it already attains the unconstrained 87.40% at $0.06623. It picks the cheapest realized answer first and buys one additional pass at a time in increasing incremental-cost order. This is optimal for binary success and infeasible online.

[Fixed comparison](../results/xroutebench/fixed_comparison.csv) contains the endpoint analysis. [Matched envelopes](../results/xroutebench/matched.csv) additionally search pairs of observed settings per strategy and all fixed candidates. They are optimistic descriptive summaries. At the main LR spend, even the best four-count mixture reaches 71.75% versus 71.78% for the best LR mixture. The single LR setting actually scored 68.94%. No extrapolation is used.

## Feature signal, cost and transfer

At the main target, LR and length were effectively tied in observed full credit (+0.02 points, −1.31 to +1.32), with LR spending $0.05054 less per 1,000. Length spent $0.15939, above target. Against MiniLM LR the difference was +0.63 points (−0.42 to +1.64) and −$0.00485 (−$0.01114 to +$0.00143). Neither comparison establishes a quality win. Uniform routing earned 69.24% at $0.20382.

The [ablation](../results/xroutebench/ablation_results.csv) refits and recalibrates every reduced LR model independently. Removing format lowered full credit by 1.67 points and removing linguistic features by 1.08. Removing complexity or knowledge yielded −0.50 or −0.36 points, with intervals crossing zero. No original group alone matched all features at its observed point. Token-only LR matched cheap's 69.46% at $0.01449 by selecting it 99.99% of the time. This favors a simple default. Feature equivalence remains unproven. [Validation permutation losses](../results/xroutebench/importance.csv) were highest for Markdown requests, punctuation density and structured output. A heading in a benchmark template can trigger a Markdown indicator. Permutation can also break correlations. Neither importance nor ablation proves causality.

![Feature ablations](../results/xroutebench/figures/ablation.png)

| Policy | Standard | Unseen task | Unseen family | Unseen family USD/1k |
|---|---:|---:|---:|---:|
| Always cheap | 69.46% | 69.46% | 69.46% | 0.01449 |
| Length | 68.92% | 66.69% | 61.30% | 0.07959 |
| Four-count LR | 60.54% | 61.55% | 60.03% | 0.09413 |
| 67-feature LR | 68.94% | 65.49% | 62.22% | 0.07218 |
| MiniLM LR | 68.30% | 65.40% | 66.67% | 0.09528 |
| Paired 67-feature tree | 72.29% | 73.45% | 72.37% | 0.09265 |

We withheld each of 13 sources and then multiple choice, math and programming as whole groups. Reading is the SQuAD holdout. Pooling uses each test prompt once per design. Four-way LR lost 3.45 points for unseen tasks (−4.19 to −2.74) and 6.71 for unseen families (−7.94 to −5.51). The paired tree's family change was +0.09 points (−0.43 to +0.62), with programming spending $0.25244 against $0.12663 and math $0.19268 against $0.11981. Its choice spend was just $0.00801. Recalibration, training size and label composition all change. These estimates do not isolate distribution shift at constant spend.

![Held-out deltas](../results/xroutebench/figures/transfer.png)

## Local and hypothetical evidence

On a CPU with 128 single requests, medians were 0.118 ms for length, 0.452 ms for four counts plus LR, 1.234 ms for 67 features plus LR, 0.710 ms for the paired tree and 21.183 ms for MiniLM plus LR. LR extraction and prediction medians were 0.640 and 0.581 ms. Individual percentiles need not add. Uncached MiniLM generation alone took 19.894 ms median on the LR path. In-memory lookup and copy took 0.0006 ms. Reconstructing tokenizer and encoder objects from local assets took 7,866 ms and 134 ms in sequence, with first extraction and encoding of 2.28 ms and 85.51 ms. The tokenizer timer included lazy imports. These are single object starts inside a running process. Import order affects these measurements. Process peak was 1,080 MiB including training, replay and libraries. Historical mean response times were 3.205 s cheap, 2.521 s premium and 2.158 s for four-way LR. The logs cannot predict current serving latency.

With **hypothetical** half, historical and double premium rates at the original $0.12429 cap, LR premium share moved from 19.37% to 5.51% to 1.29%. Full credit moved from 70.97% to 68.94% to 68.15%. Savings versus each scenario's premium were 47.0%, 76.2% and 89.2%. The paired tree fell back entirely to cheap at double price. Repricing does not simulate a provider changing model behavior.

## Statistical interpretation

One designated contrast, 2,000 paired percentile resamples of prompt clusters, five fit subsamples. LR's between-seed SD was 0.24 points and $0.00847 per 1,000. Intervals condition on these fitted policies. They do not cover new training corpora or new generations. Other contrasts, including after-the-fact diagnostics for equal-cost lotteries and zero output, are exploratory with pointwise intervals. We make no simultaneous significance or winner claim. See [limitations](LIMITATIONS.md).
