# Historical offline replay

Historical replay   /   3,729 test prompts   /   5 seeds   /   25% validation gap   /   95% cluster intervals

Fixed policies may exceed the cap. Oracle uses outcomes. Shuffles are a diagnostic. Local timing excludes inference.

| Strategy | Full credit (95% CI) | USD / 1k | vs premium | CPU p50 ms |
|---|---:|---:|---:|---:|
| Cheapest | 69.46% (67.91%–70.90%) | 0.01449 | 96.8% | — |
| Validation best | 80.32% (78.98%–81.59%) | 0.45768 | 0.0% | — |
| Premium | 80.32% (78.98%–81.59%) | 0.45768 | 0.0% | — |
| Qwen2.5 fixed | 56.82% (55.24%–58.40%) | 0.05910 | 87.1% | — |
| Llama fixed | 70.96% (69.55%–72.43%) | 0.27539 | 39.8% | — |
| Uniform | 69.24% (68.02%–70.46%) | 0.20382 | 55.5% | — |
| Four counts · LR | 60.54% (59.03%–62.08%) | 0.08964 | 80.4% | 0.452 |
| 67 features · LR | 68.94% (67.45%–70.37%) | 0.10884 | 76.2% | 1.234 |
| Shuffled mix | 62.69% (61.39%–63.96%) | 0.08593 | 81.2% | — |
| 67 features · trees | 69.42% (67.99%–70.91%) | 0.08709 | 81.0% | 0.835 |
| MiniLM · LR | 68.30% (66.83%–69.75%) | 0.11369 | 75.2% | 21.183 |
| MiniLM · trees | 67.04% (65.64%–68.49%) | 0.10680 | 76.7% | 21.831 |
| Combined · trees | 69.31% (67.93%–70.79%) | 0.07627 | 83.3% | 23.524 |
| Token threshold | 68.92% (67.40%–70.44%) | 0.15939 | 65.2% | 0.118 |
| Pair · 67 features · LR | 72.20% (70.71%–73.58%) | 0.11680 | 74.5% | 0.886 |
| Pair · 67 features · trees | 72.29% (70.80%–73.66%) | 0.10283 | 77.5% | 0.710 |
| Pair · MiniLM · LR | 72.25% (70.84%–73.60%) | 0.11033 | 75.9% | 20.535 |
| Pair · MiniLM · trees | 71.94% (70.47%–73.34%) | 0.10528 | 77.0% | 20.896 |
| Pair · Combined · trees | 72.20% (70.72%–73.56%) | 0.09744 | 78.7% | 21.420 |
| Oracle (hindsight) | 87.40% (86.35%–88.39%) | 0.06623 | 85.5% | — |

![Frontier](figures/pareto.png)

[Interpretation and caveats](../../docs/BENCHMARK_RESULTS.md)
