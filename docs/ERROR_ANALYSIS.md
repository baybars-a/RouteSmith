# Routing errors on the historical panel

The primary router is the four-candidate 67-feature logistic policy at the 25% target. Counts average five seeds over 3,729 questions. Individual historical records are retained privately. This public report contains aggregate findings.

## What could have gone differently?

- On 1,639 questions every candidate passed. On 470 none passed. This leaves 1,620 with potential quality gains. The selected model missed 688.4 obtainable passes on average. In 181.2 of these misses the selected candidate was GPT‑OSS‑20B.
- A cheaper call matched or improved the selected binary score in 2,464.4 cases. Substituting the least expensive acceptable alternative in hindsight could remove $0.29837 from $0.40588 total estimated spend. This includes failing more cheaply when every model fails. Maximizing quality first, then minimizing cost, instead saves $0.15891. These are different counterfactuals and cannot be added.
- GPT‑OSS‑20B alone would have matched or beaten a higher-priced selection at lower cost 2,421.4 times. Among long prompts (at least 110 local tokens), this happened 522.8 times. Among short prompts (at most 47), the router chose cheap and missed a possible success 24 times. The separate length rule actually preferred Llama for at most 93 tokens and cheap above that. Validation did not favor the conventional long-means-hard direction.
- MiniLM LR won 227.6 head-to-head disagreements and lost 251.2. Length won 331.2 and lost 331.8. Four-count LR won 98.2 and lost 411.2. These are overlapping sets. The similar average of length and LR hides hundreds of disagreements.
- Removing MATH training and validation examples cut LR performance on that task from 41.72% to 26.64% (500 questions). Removing HumanEval cut it from 68.75% to 40.00%, based on just 16 prompts. The broad multiple-choice holdout declined from 77.16% to 67.67%. Lexical and format cues may encode familiar templates without conveying the reasoning a specific item requires.

## A material logging caveat

All 676 zero-output GPT‑OSS records scored zero. On the 3,053 remaining test questions cheap passed 84.83%, LR 78.96% and paired trees 85.82%. On the zero-output subset LR recovered 23.67% and paired trees 11.18%. This [retrospective diagnostic](../results/xroutebench/zero_output_diagnostic.csv) uses information unavailable at routing time. We did not filter these records or infer the cause. The corpus cannot distinguish provider failures, truncation, empty generation and accounting errors with enough certainty to regrade those calls.
