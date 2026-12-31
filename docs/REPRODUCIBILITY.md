# Reproducing the offline study

Use a fresh Python 3.13 environment in the project root. The commands below work in an activated virtual environment on Windows PowerShell or Linux. A CPU is sufficient. First use needs access to public Hugging Face files. No API keys, response execution or paid provider calls are required.

```bash
python -m pip install -r requirements-replay.txt
python scripts/run_xroutebench.py --config configs/xroutebench.json
```

The runner verifies the three checksummed Parquet objects, partitions prompts, computes local features and embeddings, fits all policies, evaluates all experiments, writes tables, measures CPU latency and regenerates the offline summary and figures. Use `--jobs 1` to run held-out folds sequentially on constrained machines. The default is three concurrent folds, one numerical thread per fit. The PyTorch wheel in the recorded environment included CUDA libraries, but the code explicitly selects CPU. On Linux a CPU-only torch wheel can reduce installation size. Training and numeric results can vary with BLAS, package builds and platform.

## Separate checks

```bash
python scripts/prepare_xroutebench.py --config configs/xroutebench.json
python scripts/run_xroutebench.py --smoke
python -m pytest -q tests
python scripts/generate_figures.py
python scripts/audit_xroutebench.py
```

- Preparation alone validates grouping, prices and partitions. The raw cache timestamps in the summary reflect the local file creation or copy time. Checksums and split fingerprints establish content identity.
- The smoke command uses 120 synthetic rows with deterministic surrogate vectors, two seeds and temporary files. The manual fixture in `tests/test_offline_replay.py` verifies 1/3 for $4, 2/3 for $5 and 3/3 for $8 under its own toy prices. These are implementation checks.
- The full test suite includes two legacy checks requiring GPT‑2 tokenizer assets. GitHub Actions runs the remaining suite and synthetic smoke with the Hub offline. No weights, dataset, credentials or GPU are needed there.
- Figures and the aggregate summary regenerate from saved public tables. The independent audit requires a completed replay with the ignored cache still present. It recomputes quality, seconds and token bills from source records using a separate join, checks every standard seed and target, verifies the shuffled counts and expenses, and reconciles the summaries. It does not rerun training.
- To exercise the original pipeline's synthetic-label smoke, install the original `requirements.txt` and run `python scripts/smoke_test.py`. This uses real benchmark questions and may download them. Run in a fresh working copy if fitted live models are already stored under `models/artifacts`. The original trainer writes there. The live shell has separate prerequisites in the [README](../README.md).

## Reproducible state

The source archive supplied for this run lacked Git metadata. `git_commit` is null. The [manifest](../results/xroutebench/experiment_manifest.json) records source-file SHA-256 fingerprints, configuration, all 67 features, package versions, local hardware, final run times and split identifiers. In a Git checkout HEAD is recorded as well. CPU timing is local evidence and will vary. The authors' dataset, tokenizer and sentence encoder are pinned separately. To replay after a successful cache fill without network probes, set `HF_HUB_OFFLINE=1` in the shell.

The [configuration](../configs/xroutebench.json) is JSON to follow existing RouteSmith conventions. Preserve model order. The first and last keys identify the two endpoints. Model selection, per-million prices, targets, seeds, encoder revisions and tree parameters are explicit. Validation uses 20% of development clusters and seed 2026. Fit seeds 17, 29, 43, 61 and 97 each subsample 90% of eligible fit rows without replacement. Paired and multi-model policies share fitted heads. Cached test scores never enter model selection. Use separate working copies for alternative configurations to preserve the reference result files.

Ignored artifacts are under `data/raw/xroutebench/`. Numeric feature matrices are keyed by prompt text and revisions. Run subdirectories identified by the manifest's `cache_key` store per-fold and per-seed predictions, keyed by configuration, dependency versions, split fingerprints and modeling source. Reruns reuse each completed fit and repeat calibration, scoring and reporting. After changing a dependency that affects embeddings, use a fresh raw cache. Interrupted downloads are checked on next use. Move any corrupted file aside before retrying.

Inside a run cache, `questions.parquet` maps the integer question index to prompt fingerprint, task, family, cluster and split. Under `standard/1.0/`, `actions-<seed>.parquet` records selected model index, recorded grade, estimated USD and historical seconds. The score is the selected penalized head score for a multi-model rule, the unpenalized selected head for a fixed anchor of that search, or the cheap-success score for a paired rule. Non-scoring baselines have null scores. Join `thresholds.csv` by target, seed and policy. `mix-<target>-<seed>.npy` stores repeated assignments in test order. `timings.parquet` holds actual first-seed measurements for 128 prompts, keyed by strategy and question. Timing is sampled, never imputed for unmeasured decisions. Other scenario directories encode withheld group or premium multiplier.

## Reading the outputs

| File under `results/xroutebench/` | Meaning |
|---|---|
| dataset_summary.json, experiment_manifest.json | Source checks, dates, fingerprints, settings and hardware |
| metrics.csv, per_task_metrics.csv, seeds.csv | Main target, task breakdown and seed-level scores |
| budget_results.csv | Every cap and unconstrained run, USD, relative savings, mix shares, intervals and frontier membership |
| matched.csv, fixed_comparison.csv | Exploratory envelopes and cheap/premium lotteries, with no extrapolation |
| statistical_results.json, permutations.csv | Paired differences versus the primary router and every shuffled total |
| generalization.csv, transfer_summary.csv | Held-out groups and pooled same-item changes versus standard training |
| ablation_results.csv, importance.csv | Refit subsets on test, permutation error increases on validation |
| errors.json, zero_output_diagnostic.csv | Failure counts, hashed examples and conditional source anomaly analysis |
| sensitivity.csv | Hypothetical premium multipliers with the original dollar cap |
| overhead.csv, timing.json | Measured single-request times, startup and peak process memory |
| summary.md, figures/ | Generated comparison and 12 PNG/SVG pairs |

Scores and shares in CSV are fractions. `usd_1k` is the estimated USD per thousand questions. Savings are 1 minus the ratio to the reference bill. Negative savings mean higher spend. Blank values indicate unavailable or unsupported comparisons. The budget oracle is absent when even the cheapest realized assignment would exceed the cap. Fixed and uniform rows are shown regardless of feasibility. Mean historical latency excludes local routing.
