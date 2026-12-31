# Prospective V2 replication

**Real replication is pending.** There was no new authorized paired panel with an access record. The [original V2 template](../configs/xroutebench_v2_replication.json) is unchanged. The [engineering replay](V3_RESULTS.md) and this track have different endpoints.

### Input contract

Supply local Parquet and a private copy of the [provenance example](../configs/v3_provenance.example.json). Its defaults deliberately fail validation. Use the [V3 environment and pinned local resources](V3_RESULTS.md#reproduction). The runner works offline.

* Identify each group by nonempty string `source_split` and `embedding_id` (nonnegative integer or nonempty string). Include exactly one row per `model_name` for `gpt-oss-20b` and `cogito-v2-1-671b`.
* The two rows must agree on `query`, `task_name` and `family`. Use original prompt text and one of `choice`, `math`, `programming`, `reading`. No empty or duplicate stripped prompts. A task belongs to one family.
* Provide finite numeric `performance` in [0,1], nonnegative finite `response_time` in seconds, integer nonnegative `input_tokens` and `output_tokens`, and a present string `response`. Whitespace-only text is blank. Missing, non-string, NUL and replacement-character responses are invalid. Zero tokens are valid. No response is executed.
* Require authorization for local evaluation. Give the source, immutable revision, Parquet SHA-256, collection and sampling method, exact model versions, prompt and generation settings, and a rubric-by-rubric compatibility rationale. Set `authorized` and `compatible` true only when supported.
* Identify a custodian, list who could access prompts and outcomes and when, record a dated evidence reference such as an access log or precollection registration, and use an ISO timestamp with UTC offset for `attested_utc`. Require `unseen_by_policy_designers` true and `used_for_tuning` false. A reviewer should check the evidence independently. Checksums verify identity of bytes. They cannot establish novelty, rights or truthful disclosure.

### Three phases

Use a fresh run name. In PowerShell, from the repository root, substitute the authorized private paths for the two example filenames.

```powershell
python scripts/replicate_v2.py prepare --run cohort01 --panel data/raw/new/pairs.parquet --record data/raw/new/provenance.json
$frozen = python scripts/replicate_v2.py freeze --run cohort01 | ConvertFrom-Json
$frozen
python scripts/replicate_v2.py score --run cohort01 --seal $frozen.seal
```

1. **Prepare** verifies the inputs and projects only pairing and prompt columns. It compares against 8,216 distinct raw original prompts across both source files, including excluded development groups. It strips the V1 wrapper, excludes exact collisions and entire connected components touching the original corpus at binary character five-gram cosine ≥0.90, including transitive links. Retained near duplicates remain together in bootstrap inference. See the private `prepared.json` counts. An empty retained cohort fails.
2. **Freeze** recreates all five original fit subsamples using only V2 training rows. It verifies every reconstructed standard rule and first-choice vector on the original test against V2. It computes the new first choices using prompt features only. The seal binds input, eligibility, code and environment fingerprints, prices, seed samples, original feature and score fingerprints, tokenizer, validation rules and first choices. Retain the printed seal digest separately. Never replace it with a hash recomputed after looking at results.
3. **Score** checks that seal, inputs, environment, code and tokenizer before revealing any new outcomes. Invalid pairs fail the run. It reads grades for the first time and applies frozen escalation probabilities only after cheap blanks. No training, calibration or model selection uses replication results.

All files remain under `data/raw/xroutebench_v3/replication/<run>/`. The first output in `prospective_results/` is `01_primary.json`. It gives gain67 minus failure67 at 25% using micro full credit, both bills and deviations, paired 95% intervals and a materiality flag for an absolute difference above 5% of cap. Average five seeds per question, resample whole clusters 2,000 times with seed 2026, and treat an interval covering zero or a material spend gap as inconclusive. `02_frozen.csv` includes all settings, 50% sensitivity, family slices, call counts and p95. `03_contrasts.csv` and `04_seeds.csv` report paired estimates and variation. Read `05_matched.csv` last. Interpolation is descriptive, unsupported draws suppress intervals, and there is no extrapolation. There is no V3 deadline controller in this track.

### Exercise without new data

```powershell
python scripts/replicate_v2.py fixture --run demo
python scripts/replicate_v2.py prepare --run demo
$frozen = python scripts/replicate_v2.py freeze --run demo | ConvertFrom-Json
python scripts/replicate_v2.py score --run demo --seal $frozen.seal
python scripts/replicate_v2.py check-fixtures --run blindness
```

The fixture command creates a separate, explicitly fictional panel and a matching manifest beside the run. All fictional tables carry `FICTIONAL_PIPELINE_TEST` and are written under `fictional_results/`. `check-fixtures` repeats the full pipeline twice in temporary directories with opposite grades. In this run the scores changed, while the eligibility, reconstruction and first-choice hashes were identical. These checks verify code behavior only.

| Fictional invariant | SHA-256 |
|---|---|
| Eligibility | `72e41753985ec6622d44621cafbc7ea5a0ef0d39e88a44fafabad8120f7b8770` |
| Reconstruction | `5b5e54d28a848769824fe6f692a1578ec2df3f8aa47c2b775329f804be04146e` |
| First choices | `6d86ac5ed5fdfa69ec307a5fddc983d7c5ba75641cf1b36c2f3accf5945f10ed` |

A fresh `python scripts/replicate_v2.py prepare --run external` without a panel or a fixture returns pending. No re-split, replay or fictional result substitutes for independent evidence.
