#!/usr/bin/env bash
# RouteSmith — end-to-end reproduction.
#
#   bash scripts/run_full_pipeline.sh              # full run
#   bash scripts/run_full_pipeline.sh --pilot      # ~90 queries, cheap, proves the wiring
#   bash scripts/run_full_pipeline.sh --offline    # re-derive every result from cached data
#
# Stages 1-3 cost money. Stages 4-8 are free and read only what is already on
# disk, so `--offline` re-derives every published number from stored artifacts
# without touching an API. That is what makes the results reproducible by a
# reader who has the data directory but not the keys.
#
# Every stage is resumable. Interrupting the script and re-running it never
# repeats a paid call that already succeeded.

set -euo pipefail
cd "$(dirname "$0")/.."

PROFILE="default"
OFFLINE=0
for arg in "$@"; do
  case "$arg" in
    --pilot)   PROFILE="pilot" ;;
    --offline) OFFLINE=1 ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) echo "unknown flag: $arg" >&2; exit 2 ;;
  esac
done

PY="${PYTHON:-python}"
say() { printf '\n\033[1m=== %s ===\033[0m\n' "$*"; }
skip() { printf '\033[2m--- skipped: %s\033[0m\n' "$*"; }

# --------------------------------------------------------------------- #
say "Phase 0 — prior art"
if [ -s research/prior_art.md ]; then
  echo "research/prior_art.md present ($(wc -l < research/prior_art.md) lines)."
else
  echo "MISSING research/prior_art.md." >&2
  echo "Phase 0 is a hard gate: do not proceed to Phase 1 without it." >&2
  exit 1
fi

# --------------------------------------------------------------------- #
say "Phase 1.1 — build the query pool"
if [ -s data/queries.jsonl ] && [ "$OFFLINE" = "1" ]; then
  skip "data/queries.jsonl exists (offline mode)"
else
  $PY scripts/build_dataset.py --profile "$PROFILE"
fi

# --------------------------------------------------------------------- #
say "Phase 1.2 — dual-model inference"
if [ "$OFFLINE" = "1" ]; then
  skip "offline mode — using cached data/responses/responses.jsonl"
  [ -s data/responses/responses.jsonl ] || { echo "No cached responses. Run without --offline." >&2; exit 1; }
else
  echo "Cost estimate first — nothing is called yet:"
  $PY scripts/run_inference.py --dry-run
  echo
  read -r -p "Proceed with real API calls? [y/N] " reply
  case "$reply" in
    [yY]*) $PY scripts/run_inference.py ;;
    *) echo "Stopped before spending. Re-run when ready."; exit 0 ;;
  esac
fi

# --------------------------------------------------------------------- #
say "Phase 1.3 — labeling (Tier 1 objective + Tier 3 judge)"
if [ "$OFFLINE" = "1" ]; then
  # Tier 1 is free and local; only the judge costs money, and its results are
  # cached in data/labeled.jsonl and reused.
  $PY scripts/run_labeling.py --no-judge
else
  $PY scripts/run_labeling.py
fi

# --------------------------------------------------------------------- #
say "Phase 1.3 — judge validation (Tier 2 gate)"
HUMAN_N=0
[ -f data/human_labels.jsonl ] && HUMAN_N=$(wc -l < data/human_labels.jsonl | tr -d ' ')
echo "Human labels on file: $HUMAN_N (spec minimum: 200)"
if [ "$HUMAN_N" -lt 200 ]; then
  cat <<'EOF'

  The judge is not yet validated. This is a required deliverable, not an
  optional one: every result on the open-ended slice is bounded by an
  agreement number that does not exist yet.

    python scripts/human_label.py --n 200

  Continuing so the rest of the pipeline can be exercised. The generated
  summary will say plainly that judge validation is missing.

EOF
fi
$PY evaluation/judge_validation.py || echo "  (judge validation did not pass or has no data — see the report)"

# --------------------------------------------------------------------- #
say "Phase 3 — train and compare routers"
$PY models/train.py

# --------------------------------------------------------------------- #
say "Phase 4 — failure taxonomy and feature importance"
$PY analysis/failure_analysis.py
$PY analysis/feature_importance.py

# --------------------------------------------------------------------- #
say "Phase 5 — figures and write-up"
$PY analysis/plots.py
$PY scripts/make_notebooks.py
$PY scripts/make_summary.py

# --------------------------------------------------------------------- #
say "Done"
cat <<'EOF'
Artifacts:
  results/summary.md              the write-up (generated — do not hand-edit)
  results/resume_bullets.md       bullets, each traced to an artifact
  results/figures/pareto_curve.png    THE deliverable
  analysis/failure_taxonomy.md    error taxonomy with examples
  results/router_comparison.json  every router, every metric
  data/cost_log.jsonl             every API call, priced

Then run the notebooks for the interactive analysis:
  jupyter lab analysis/
EOF
