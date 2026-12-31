# Offline validation checklist

- [x] 1. Repository and sources inspected. Five live variants in code, six claimed in old prose. Commit unavailable in this archive.
- [x] 2. Primary contrast and controls specified in EXPERIMENT_DESIGN.md before test scoring.
- [x] 3. Three SHA-256 checks passed, 147,924 rows. Two repeated training groups removed.
- [x] 4. Removed 13 near overlaps. All 3,729 test questions preserved. Isolation tests passed.
- [x] 5. Fixed, random, mix, learned, length and hindsight rules tested on small fixtures.
- [x] 6. Reused balanced pipelines, features and MiniLM. Added optional revisions and reduced batch extraction from 67 calls to one per prompt.
- [x] 7. Deterministic two-seed smoke passed. Temporary outputs only.
- [x] 8. Standard replay and six capped settings plus unconstrained replay. 139 aggregate rows, with no feasible lowest-cap oracle. Primary full credit 68.94%.
- [x] 9. Five subsamples, 2,000 paired cluster resamples and 3,500 standard exact-mix shuffles. Primary quality difference +8.39 points and incremental spend $0.01920 per 1,000.
- [x] 10. Nine reduced designs plus full, all 13 task holdouts and three additional family holdouts. Family-held-out primary quality 62.22%.
- [x] 11. Seven error cases, 12 inspected figures in both formats, local CPU timings and hypothetical rate changes. Zero-output calls retained.
- [x] 12. README, study notes, results, commands, limitations, audit and portfolio wording updated.
- [x] 13. 49 pytest cases passed (15 original, 34 new), zero failures. The CI selection passed 47 with two legacy tokenizer tests deselected. Both smoke runs passed, including all 10 original checks.

## Skeptical review

The first full run fit the models and the second reused their numeric predictions. The main metrics, budget and holdout files were byte-identical. Timing was remeasured. A separate empty-cache download verified the actual adapter against the Hub. The manifest captures the final run and local software. The available machine was Windows with installed dependencies. A clean Linux installation and remote Actions run were not observed.

The mathematical checks included a brute-force toy oracle, validation ties, exact costs, membership of grouped training rows and an end-to-end stress test. Reversing every test label and changing all test costs and times left all deployable predictions and actions unchanged. The audit rejoined the four selected model outcomes directly from raw Parquet by SHA-256 and model name. It checked 2,461,140 direct choices across seeds and budgets, every one of 3,500 shuffled totals, 260 task rows, the unconstrained oracle and all 20 primary rows. README table entries, summary, links, source hashes, transfer aggregates, Pareto flags and all 24 image files were checked separately.

Attempts to challenge the result changed the interpretation. At equal spend a static mixture outperformed the four-way logistic policy. The economic case for the paired tree is exploratory. The zero-output slice, highly unequal task sizes, balanced head calibration and budget drift all restrict generalization. The primary design was recorded locally before test scoring. There was no external preregistration or Git history in the supplied directory.

All seven requested offline experiments ran. No paid calls, judge validation, human labeling or production trials were attempted. No offline experiment remains blocked.
