"""Phase 1.3 — produce the labels the router trains on.

    python scripts/run_labeling.py --responses data/responses/responses.jsonl

Three tiers, run in this order:

  Tier 1  objective grading   (free, local, ground truth)   -- always
  Tier 3  LLM judge           (costs money)                 -- unless --no-judge
  Tier 2  human labels        (costs your time)             -- scripts/human_label.py

Then `evaluation/label.py` resolves the tiers into one `quality_acceptable`
field per example and evaluates the Phase 1.3 checkpoint.

Why the judge runs on the objective slice too (`--judge-scope all`, the default)
--------------------------------------------------------------------------------
It doubles judge spend, and it buys the single strongest piece of evidence in
the project: agreement between the judge and *ground truth* (MBPP execution,
MMLU exact match) on several hundred examples. Human-vs-judge agreement compares
two opinions; this compares an opinion to a fact. No prior routing paper reports
it. Use `--judge-scope subjective` only if budget forces it, and say so in the
limitations section if you do.

Both models' responses are judged, blind and independently. The large model's
score is not decoration -- it is the denominator of Performance Gap Recovered,
so an unjudged large slice makes the headline metric uncomputable.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from data.schema import RoutingExample, read_jsonl, write_jsonl
from evaluation.cost import CostLedger
from evaluation.grade_objective import grade_all, is_objective
from evaluation.judge import judge_response
from evaluation.label import checkpoint_verdict, label_all
from llm import from_role, load_config

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESPONSES = ROOT / "data" / "responses" / "responses.jsonl"
DEFAULT_OUT = ROOT / "data" / "labeled.jsonl"
DEFAULT_HUMAN = ROOT / "data" / "human_labels.jsonl"

_lock = threading.Lock()


def merge_human_labels(examples: list[RoutingExample], path: Path) -> int:
    """Fold data/human_labels.jsonl into the examples by query_id."""
    if not path.exists():
        return 0
    by_id = {ex.query_id: ex for ex in examples}
    n = 0
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            ex = by_id.get(rec.get("query_id"))
            if ex is not None:
                # Last write wins: re-grading an example is a correction.
                ex.metadata["human_label"] = {
                    "score": rec["score"],
                    "note": rec.get("note", ""),
                    "labeled_at": rec.get("labeled_at"),
                }
                n += 1
    return n


def judge_one(ex: RoutingExample, client, ledger) -> str:
    existing = ex.metadata.get("judge") or {}
    out = dict(existing)
    for which in ("small", "large"):
        if out.get(which, {}).get("ok"):
            continue  # resume: don't pay twice for a judgment we already have
        out[which] = judge_response(client, ex, which, ledger=ledger)
    with _lock:
        ex.metadata["judge"] = out
    return ex.query_id


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--responses", default=str(DEFAULT_RESPONSES))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--human-labels", default=str(DEFAULT_HUMAN))
    ap.add_argument("--no-judge", action="store_true", help="Tier 1 + Tier 2 only")
    ap.add_argument(
        "--judge-scope",
        default="all",
        choices=["all", "subjective"],
        help="'all' also judges the objective slice, enabling judge-vs-ground-truth validation",
    )
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    src = Path(args.responses)
    examples = read_jsonl(src)
    if not examples:
        raise SystemExit(f"No responses at {src}. Run scripts/run_inference.py first.")

    # Resume: carry forward judgments already stored in a previous output file.
    out_path = Path(args.out)
    if out_path.exists():
        prior = {e.query_id: e for e in read_jsonl(out_path)}
        for ex in examples:
            old = prior.get(ex.query_id)
            if old and old.metadata.get("judge"):
                ex.metadata["judge"] = old.metadata["judge"]

    usable = [e for e in examples if e.has_responses]
    print(f"Loaded {len(examples)} examples ({len(usable)} with both responses).")

    # --- Tier 1 ------------------------------------------------------- #
    print("\n[Tier 1] Objective grading (MMLU exact match, MBPP execution)...")
    obj_stats = grade_all(usable)
    print(json.dumps(obj_stats, indent=2))
    for which, n_bad in obj_stats["n_unparseable"].items():
        if obj_stats["n_graded"] and n_bad / obj_stats["n_graded"] > 0.10:
            print(
                f"  WARNING: {n_bad}/{obj_stats['n_graded']} {which}-model responses were "
                "unparseable (>10%). That is a harness problem, not a model finding — "
                "fix extraction in evaluation/grade_objective.py before trusting these labels."
            )

    # --- Tier 2 ------------------------------------------------------- #
    n_human = merge_human_labels(usable, Path(args.human_labels))
    print(f"\n[Tier 2] Merged {n_human} human labels.")

    # --- Tier 3 ------------------------------------------------------- #
    if not args.no_judge:
        cfg = load_config()
        judge_client = from_role("judge", cfg)
        targets = usable if args.judge_scope == "all" else [e for e in usable if not is_objective(e)]
        if args.limit:
            targets = targets[: args.limit]
        pending = [
            e
            for e in targets
            if not all(
                (e.metadata.get("judge") or {}).get(w, {}).get("ok")
                for w in ("small", "large")
            )
        ]
        print(
            f"\n[Tier 3] LLM judge ({judge_client.model}), scope={args.judge_scope}: "
            f"{len(pending)} examples pending x2 responses"
        )
        if pending:
            ledger = CostLedger()
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futures = [pool.submit(judge_one, e, judge_client, ledger) for e in pending]
                for i, _ in enumerate(as_completed(futures), 1):
                    if i % 20 == 0 or i == len(pending):
                        print(
                            f"  [{i}/{len(pending)}] judge spend=${ledger.total_usd():.3f}",
                            flush=True,
                        )
            n_failed = sum(
                1
                for e in pending
                for w in ("small", "large")
                if not (e.metadata.get("judge") or {}).get(w, {}).get("ok")
            )
            if n_failed:
                print(f"  {n_failed} judge call(s) failed — re-run to retry just those.")
    else:
        print("\n[Tier 3] Skipped (--no-judge).")

    # --- resolve ------------------------------------------------------ #
    print("\n[Resolve] Applying label precedence (objective > human > judge)...")
    stats = label_all(usable)
    write_jsonl(usable, out_path)
    print(json.dumps(stats, indent=2))

    # --- checkpoint --------------------------------------------------- #
    rate = stats["acceptability"]["overall"]["rate"]
    verdict, message = checkpoint_verdict(rate)
    print("\n" + "=" * 72)
    print(f"PHASE 1.3 CHECKPOINT: {verdict}")
    print(message)
    print("=" * 72)
    for bench, b in stats["acceptability"]["by_benchmark"].items():
        print(f"  {bench:<12} acceptable {b['acceptable']:>4}/{b['n']:<4} = {b['rate']}")

    n_human_total = sum(1 for e in usable if e.metadata.get("human_label"))
    if n_human_total < 200:
        print(
            f"\nTier 2 gate: {n_human_total}/200 human labels. The judge cannot be "
            "validated below 200 — run scripts/human_label.py before Phase 3."
        )

    print(f"\nWrote {len(usable)} labeled examples -> {out_path}")
    checkpoint = out_path.with_name("labeling_report.json")
    checkpoint.write_text(
        json.dumps(
            {"objective": obj_stats, "labels": stats, "checkpoint": {"verdict": verdict, "message": message}},
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Report -> {checkpoint}")


if __name__ == "__main__":
    main()
