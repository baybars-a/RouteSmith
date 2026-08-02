"""Phase 1.1 — assemble the query pool from all benchmarks.

    python scripts/build_dataset.py --profile default

Writes data/queries.jsonl (queries only; responses and labels are filled in by
later stages) plus data/dataset_manifest.json recording exactly what was drawn,
so the sample is reproducible from the manifest alone.

Sizing rationale
----------------
The binding constraint is inference + judging cost, which scales as
2 x N (generation) + N (judging) API calls. The `default` profile of ~1000
queries is chosen so that:

  * each benchmark slice is large enough to survive a 70/15/15 split and still
    leave a usable per-benchmark test set (>= 35 examples per slice);
  * the objective slices (MMLU + MBPP, ~700) outnumber the judge-dependent
    slice (~300), so the headline result does not rest on unvalidated labels;
  * total spend stays in the low tens of dollars.

Use --profile pilot (~90 queries) to smoke-test the whole pipeline end to end
before spending money on the full run. Always do this.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401  (sys.path side effect)

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from data.loaders import LOADERS, dedupe
from data.schema import RoutingExample, write_jsonl

ROOT = Path(__file__).resolve().parents[1]

# name -> {benchmark: n_examples}
PROFILES: dict[str, dict[str, int | None]] = {
    # End-to-end smoke test. Cheap enough to run repeatedly.
    "pilot": {"mmlu": 40, "mbpp": 30, "arena_hard": 20},
    # The real run.
    "default": {"mmlu": 400, "mbpp": 300, "arena_hard": 300},
    # If the Phase 1.3 checkpoint says we need more signal.
    "large": {"mmlu": 800, "mbpp": None, "arena_hard": 500},
}


def build(profile: str, seed: int, out: Path) -> tuple[list[RoutingExample], dict]:
    spec = PROFILES[profile]
    examples: list[RoutingExample] = []
    drawn: dict[str, int] = {}

    for bench, n in spec.items():
        loader = LOADERS[bench]()
        got = loader.load(n=n, seed=seed)
        drawn[bench] = len(got)
        examples.extend(got)
        print(f"  {bench:<12} requested={n if n is not None else 'all':>5}  got={len(got)}")

    before = len(examples)
    examples = dedupe(examples)
    if len(examples) != before:
        print(f"  deduped: {before} -> {len(examples)}")

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "profile": profile,
        "seed": seed,
        "spec": spec,
        "drawn": drawn,
        "n_total": len(examples),
        "n_dropped_duplicates": before - len(examples),
        "by_benchmark": dict(Counter(e.source_benchmark for e in examples)),
        "by_category": dict(Counter(e.category for e in examples)),
        "by_label_tier": dict(
            Counter(e.metadata.get("label_tier", "?") for e in examples)
        ),
        "output": str(out.resolve()),
    }
    return examples, manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", default="default", choices=sorted(PROFILES))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "data" / "queries.jsonl"))
    args = ap.parse_args()

    out = Path(args.out)
    print(f"Building query pool (profile={args.profile}, seed={args.seed})")
    examples, manifest = build(args.profile, args.seed, out)

    write_jsonl(examples, out)
    manifest_path = out.with_name("dataset_manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"\nWrote {len(examples)} queries -> {out}")
    print(f"Manifest              -> {manifest_path}")
    print("\nComposition:")
    for k, v in manifest["by_benchmark"].items():
        print(f"  {k:<12} {v}")
    print("  label tiers:", manifest["by_label_tier"])


if __name__ == "__main__":
    main()
