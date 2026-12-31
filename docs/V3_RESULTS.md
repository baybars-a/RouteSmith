# Can a second call earn its cost before the deadline?

**One call was preferable for on-time quality at 5 and 8 seconds. At 10 and 12 seconds, the controller recovered enough answers to beat the four-count one-call router at similar average cost.** Retrying every blank still gave more on-time answers than the controller, but exceeded the primary allowance. None of these comparisons identifies a production deadline.

All results below are exploratory. The inspected panel has 3,729 original requests in 3,722 prompt clusters. Each answer earns one on-time credit only if its **final** recorded grade is exactly 1 and its **entire** path finishes by the deadline. A late or incorrect answer stays in the denominator. Both calls are fully charged, including late and failed retries. A fixed deadline is illustrative. The two responses were logged independently.

[Before scoring](V3_PROTOCOL.md) we froze two separate questions. **Prospective V2 replication is pending.** Its [runner and input contract](V3_REPLICATION.md) preserve the original gain67 versus failure67 question. The results below evaluate an engineering decision on existing logs only.

## Decision under the original allowance

The standard 25% validation cost-gap target was **$0.12429 per 1,000 original requests**. These are frozen-policy results averaged across five shuffled orders. Intervals are paired, pointwise 95% estimates using 2,000 prompt-cluster draws. Differences are controller minus comparator, in percentage points. Cost is historical USD per 1,000. p95 is the average of per-run path percentiles.

| Deadline | Controller on time | Eventual | USD | p95 s | vs. gain4 [95% interval] | vs. every blank [95% interval] |
|---|---:|---:|---:|---:|---:|---:|
| 5 s | 64.28% | 69.46% | 0.01449 | 8.79 | −4.82 [−5.53, −4.12] | −0.43 [−0.64, −0.24] |
| 8 s | 70.28% | 73.39% | 0.06853 | 9.58 | −1.50 [−2.26, −0.74] | −0.95 [−1.25, −0.66] |
| 10 s | 74.73% | 76.20% | 0.11103 | 10.35 | +2.38 [1.51, 3.21] | −0.35 [−0.57, −0.19] |
| 12 s | 76.04% | 76.89% | 0.11957 | 10.55 | +3.50 [2.62, 4.28] | −0.44 [−0.82, −0.26] |
| Unlimited | 77.21% | 77.21% | 0.12371 | 11.05 | +4.19 [3.57, 5.09] | −1.36 [−1.82, −1.02] |

[Compact CSV](../results/xroutebench_v3/decision.csv) · [All costs and outcomes](../results/xroutebench_v3/metrics.csv) · [Paired differences](../results/xroutebench_v3/paired.csv)

![On-time differences, with pointwise 95% intervals and zero lines](../results/xroutebench_v3/deadlines.png)

**At 10 seconds**, cheap alone earned 68.46% on time for $0.01449. The V1 paired tree (failure67) earned 71.52% for $0.10283, and the four-count incremental gain router (gain4) earned 72.35% for $0.11474. Against gain4, the controller spent $0.00371 less [−0.01294, +0.00420]. Its average spend difference was within the protocol's $0.00621 materiality band, although the interval allows larger differences. Its p95 rose from 7.12 to 10.35 s. Against failure67 it gained 3.22 points [2.35, 4.08] at **+$0.00820**, a material spend difference. At 8 seconds the advantage over failure67 was inconclusive at −0.64 points [−1.41, +0.11].

**Against fixed retry**, every blank produced 75.09% on time at 10 seconds with a bill of $0.14240 and p95 of 11.34 s. V2's calibrated fraction saturated at one on standard validation, so these two controls coincide. The controller saved an estimated $0.03137 [0.02727, 0.03727] in historical charges per 1,000 while giving up 0.35 points. It attempted 4,235 calls on average, including 506 retries. Of 251.4 eventual recoveries, 233.8 were on time. It skipped 165 blanks on time and another 5 on budget. Full retry made 4,405 calls and recovered 247 on time out of 340 eventual recoveries. Because no cheap blank passed, skipping a blank cannot improve on-time credit over retrying every blank on this static panel. It can reduce spend and the tail.

**Ablations.** At 10 seconds the time check alone earned 74.82% at $0.11192. Adding the ledger cost 0.09 points [−0.19, −0.03] and reduced mean peak debt from $0.00333 to $0.00075 per stream. The budget check alone earned 74.08% at $0.12371. Adding the time check gained 0.65 points [0.09, 0.91] and reduced spend by $0.01269. The two checks together did not maximize on-time quality. The ledger is useful when controlling drift matters.

**Higher allowance.** At the 50% cap of $0.23447, the 10-second controller earned 74.82% at $0.11192. The paired tree earned 76.34% at $0.24064, a controller difference of −1.52 points [−2.47, −0.53]. Gain4 earned 75.24% at $0.23984, a difference of −0.42 [−1.43, +0.53]. Both one-call bills exceeded the target. These are very different realized spends.

## Reproduce the decision and its failures

The controller starts every request with GPT-OSS-20B. A present, stripped-empty response is the only retry trigger. It knows elapsed time and the settled bill, including the current cheap call. Among 893 validation requests there were 116 cheap blanks. Cogito's median duration on those requests was **3.4275 s** and its mean cost was **664.92457 microdollars**. One microdollar is $0.000001.

At arrival number *n*, the available balance is *n* times the per-request allowance minus all charges so far. Start at zero. Pay mandatory calls even if in debt. Accept equal time and cost boundaries, with a $10⁻¹² ledger tolerance. Skip first on time if elapsed plus 3.4275 s exceeds the deadline, then on budget if the estimated cost exceeds the balance. Without validation blanks, skip estimated retries. Otherwise retry once, use Cogito's grade even on failure, add its logged time and settle its actual charge. No advance access to that charge or grade. The policy cannot see family, identifiers, future requests or an unchosen response.

Individual historical trajectories are retained privately. The aggregate controller results and calibration settings are included in this public report.

## What changed with arrival order and workload?

Arrival order is simulated. Each random permutation was also stably grouped by choice, math, programming and reading, then in reverse family order with within-family order preserved. The standard 10-second controller earned 74.73% shuffled, 74.78% forward and 74.70% reversed, costing $0.11103, $0.11132 and $0.10911 respectively. Across shuffled orders its SD was 0.061 points and $0.00078 per 1,000. Without a deadline the forward and reversed bills separated to $0.11912 and $0.12305. These order effects are separate from the paired cluster intervals.

The mixed-stream 10-second average concealed expensive math traffic. Math alone used $0.15736 per 1,000, exceeding the common allowance by $0.03308 while programming used $0.08295. Family slices retain decisions made with the global ledger. Slice debt is computed against only the slice's own allowance.

**Exclude a family from both fitting and calibration** and the result changes. The following dollar pairs give the actual 25% and 50% validation caps for each independent fold. Each on-time comparison uses 10 seconds and the 25% cap. All held-out runs start empty and use shuffled orders.

* **Choice ($0.12069 / $0.21985).** The controller earned 80.53% at $0.05384 versus 83.77% at $0.12958 for full retry. V2's 68.24% fractional retry earned 81.55% at $0.09295.
* **Math ($0.11981 / $0.22798).** The controller earned 62.11% at $0.11913 versus 66.22% at $0.19268 for the paired tree. The difference was −4.11 points [−5.61, −2.19]. Full retry cost $0.19718.
* **Programming ($0.12663 / $0.23986).** The controller earned 66.67% at $0.07984 versus 66.86% at $0.25244 for the tree. The interval for the difference was [−2.93, +2.27] points. Full retry earned 67.64% at $0.09983.
* **Reading ($0.12727 / $0.24075).** Only one of 50 questions received strict full credit under these policies. A zero difference here has limited evidential value.

**Budget failure.** Three of 350 controller streams ended above allowance, all in the math exclusion at seed 43, 25%, at 10 s, 12 s and unlimited. The largest final excess was $0.000136 over the entire stream. The largest temporary excess was $0.002602 on the standard shuffled 12-second run, seed 61. The 10-second standard controller ended within budget in all five orders, with mean peak excess $0.000750. These are soft targets. A later surplus can conceal earlier debt.

[Fold estimates and caps](../results/xroutebench_v3/calibration.csv) · [Per-order aggregates](../results/xroutebench_v3/orders.csv)

## Separate V2 diagnostic at equal expected spend

We ran this regression check before evaluating the new policy. At the paired tree's realized $0.102829705 per 1,000, mixing cheap and full retry retrospectively implies a 69.0644% chance of retrying a blank. This uses test spend and is ineligible for deployment. The right panel of the figure uses this line only. For each deadline the following figures give tree, matched retry and the paired difference with a 95% interval.

* **5 s** — 67.77% versus 64.58%, **−3.20 pp** [−3.88, −2.57].
* **8 s** — 70.92% versus 70.11%, **−0.81 pp** [−1.49, −0.13].
* **10 s** — 71.52% versus 73.04%, **+1.52 pp** [0.87, 2.19].
* **12 s** — 71.76% versus 74.12%, **+2.36 pp** [1.65, 3.07].
* **Unlimited** — 72.29% versus 75.75%, **+3.47 pp** [2.77, 4.14].

The [unrounded diagnostic](../results/xroutebench_v3/diagnostic.csv) agrees independently with Parquet and V1 actions to absolute tolerance 10⁻¹². Display values match the brief. All 2,000 paired draws per deadline supported interpolation after recomputing the global mixture weight. Unsupported points would be reported without extrapolation, with no interval if any draw failed. Retrying every blank recovered 134 full credits by 8 seconds and 247 by 10. The eventual 340 recoveries overstate what a short-deadline service would deliver.

## Methods and limits

The [protocol](V3_PROTOCOL.md) was hashed before the first V3 score. We used V2's GPT-OSS and Cogito historical input/output prices of $0.05/$0.20 and $1.25/$1.25 per million tokens. Saved decisions preserve V2's five fits. The only new policy estimates come from each fold's validation blanks. No routing choice uses the historical crossover or test blank rate.

For each of the five order seeds (17, 29, 43, 61, 97), fixed paths were averaged across the five V2 model or coin seeds. The controller is deterministic given order. We reset its ledger for every stream. Each of 2,000 paired cluster draws with seed 2026 repeats each original request at its sampled cluster multiplicity in the declared order. Every draw replays the controller and ablations from zero. Fixed policies use equivalent weighted outcomes. Percentile intervals condition on these fits, logged generations and order designs. They do not cover all possible service conditions or simultaneous testing. Differences use fractions in CSVs and percentage points here.

The metrics include 1,520 aggregate settings, 7,600 order summaries and 490 paired comparisons. Costs include all attempts. Final and peak excess are positive parts of cumulative spend minus earned allowance, measured in total USD, averaged across runs. Thus a positive mean excess can coexist with a mean bill below cap. A skipped retry is counted under the first failed test. A one-call skip counts only a selected cheap blank. Eventual recoveries require a successful second answer after a failed blank. The [separate warm decision microbenchmark](../results/xroutebench_v3/timing.json) measured 300 ns median and p95 across 1,000 calls on this machine. Timer granularity limits precision. It excludes inference, tokenization, network and scheduling.

## Reproduction

Use [requirements-v3.txt](../requirements-v3.txt) with the existing V1/V2 files. The verified environment was Windows 11 and Python 3.13.7 with NumPy 2.4.0, pandas 2.3.3, PyArrow 23.0.1, scikit-learn 1.8.0, LightGBM 4.6.0 and Numba 0.65.1. The [manifest](../results/xroutebench_v3/manifest.json) includes full versions, SHA-256 pins for code and deterministic outputs, and the [frozen configuration](../configs/xroutebench_v3.json). This local study requires the original review ZIP, V1 and V2 aggregate outputs, pinned Parquet, original question and action caches, and the V1 feature matrix. The separate replication freeze also requires the cached GPT-2 tokenizer. The synthetic smoke suite needs no private data or model download.

```sh
python scripts/audit_xroutebench.py
python scripts/audit_v2.py
python scripts/run_v3.py --smoke
python -m pytest -q tests
python scripts/run_v3.py --repeat
python scripts/run_v3.py --audit
python scripts/replicate_v2.py check-fixtures --run blindness
```

* Protocol SHA-256 is `64be78607339a84e4bd01d150b696e0720a02b2830e1cc847728ab78b7efac03`.
* Configuration SHA-256 is `12a9643fd3bdbbe87cc31596695c9dea80f9ba9b94a8880b86851a1ee2d1908b`.
* Decision CSV SHA-256 is `1c1ed1060edde2f5f05a7810a12e286bebe5ec056c301c9a915c28e430d70132`.
* V1 archive SHA-256 remains `12cd2ffc9732b7325a53ee1e7cc1574dca2248c62881786d26ba95b21117639b`.

**Local verification.** All 92 tests passed, including 28 V3 smoke tests. The V1 and V2 audits passed. An independent balance calculation checked all 350 controller streams from original rows. The V2 diagnostic used a second independent cluster-sum calculation. Two isolated V3 runs matched byte for byte on all seven CSVs and the PNG. Timing was excluded. We verified 114 hash checks including repeated paths across manifests. The original archive and V1/V2 results remained unchanged. The repository had no Git metadata. Remote CI was not assessed.

**Deviations.** None from the frozen policy or analysis. All orders were simulated. Only aggregate results appear in this public edition. The official test set had already been inspected, and no observed order, benefit, retry probability or deadline was used for tuning. Logged times cannot establish live tail behavior or production savings.

## Smallest next experiment

Choose one operational deadline and cap before inspecting a new workload. On an authorized unseen paired cohort with a recorded arrival order, compare the frozen controller with gain4 and full retry using the same on-time endpoint and settled ledger. Include sufficient independent blank-containing clusters to estimate the paired difference. Retain one call if the quality interval overlaps zero or the observed tail misses the service requirement. A true sequential latency claim would additionally require measured retry paths. Keep this engineering check separate from the [original V2 replication](V3_REPLICATION.md).
