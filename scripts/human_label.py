"""Tier 2 — grade small-model responses yourself. Terminal UI.

    python scripts/human_label.py --n 200

Appends to data/human_labels.jsonl. Resumable: already-labeled query_ids are
skipped, so grade in as many sittings as you like.

Bias controls, which are the whole point of doing this by hand
---------------------------------------------------------------
* **You never see the large model's response.** Same blinding as the judge, for
  the same reason: with a strong reference in view you grade relative to it, and
  the human/judge agreement number stops measuring what it claims to.
* **You never see the judge's score.** If you did, the agreement statistic in
  evaluation/judge_validation.py would be measuring your anchoring, not the
  judge's reliability. This is the single most important property of this tool.
* **The sample is stratified and seeded**, not "whatever I felt like grading".
  Grading the interesting-looking ones would bias the validation set toward
  hard cases, where judges are least reliable, and understate agreement.
* **Order is shuffled** across benchmarks so fatigue does not correlate with a
  slice.

Grade the answer in front of you against the rubric, not against what you think
the judge would say.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import json
import random
from datetime import datetime, timezone
from pathlib import Path

from data.schema import RoutingExample, read_jsonl

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IN = ROOT / "data" / "responses" / "responses.jsonl"
DEFAULT_OUT = ROOT / "data" / "human_labels.jsonl"

RUBRIC = """\
  5  Indistinguishable from, or better than, what a frontier model would give.
  4  Minor quality gap. Still fully acceptable.
  3  Noticeable gap, but the answer is usable and the user's need is met.
  2  Meaningful errors or missing information. User must redo or verify.
  1  Wrong, fabricated, off-topic, empty, or harmful.

  Acceptable = 3 or better.
  Keys: 1-5 to score | s skip | u undo last | q save and quit"""


def already_labeled(path: Path) -> set[str]:
    done = set()
    if path.exists():
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    done.add(json.loads(line)["query_id"])
    return done


def pick_sample(
    examples: list[RoutingExample], n: int, seed: int, skip: set[str]
) -> list[RoutingExample]:
    """Stratified by benchmark, seeded, then shuffled."""
    from data.loaders.base import stratified_sample

    pool = [e for e in examples if e.has_responses and e.query_id not in skip]
    rows = [{"_ex": e, "_b": e.source_benchmark} for e in pool]
    if n < len(rows):
        rows = stratified_sample(rows, key=lambda r: r["_b"], n=n, seed=seed)
    out = [r["_ex"] for r in rows]
    random.Random(seed).shuffle(out)
    return out


def show(ex: RoutingExample, i: int, total: int) -> None:
    print("\n" + "=" * 78)
    print(f"[{i}/{total}]  {ex.source_benchmark} / {ex.category}   id={ex.query_id}")
    print("=" * 78)
    print("\n--- QUERY " + "-" * 67)
    q = ex.query.strip()
    print(q if len(q) <= 2400 else q[:2400] + f"\n... [{len(q) - 2400} more chars]")
    print("\n--- RESPONSE (model identity withheld) " + "-" * 38)
    r = (ex.small_model_response or "").strip() or "(empty response)"
    print(r if len(r) <= 3000 else r[:3000] + f"\n... [{len(r) - 3000} more chars]")
    if ex.reference_answer:
        print("\n--- REFERENCE " + "-" * 63)
        ref = str(ex.reference_answer).strip()
        print(ref if len(ref) <= 900 else ref[:900] + " ...")
    print("\n" + RUBRIC)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--responses", default=str(DEFAULT_IN))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--n", type=int, default=200, help="target sample size (spec minimum: 200)")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    examples = read_jsonl(Path(args.responses))
    if not examples:
        raise SystemExit(f"No responses at {args.responses}. Run scripts/run_inference.py first.")

    out_path = Path(args.out)
    done = already_labeled(out_path)
    queue = pick_sample(examples, args.n, args.seed, done)

    print(f"Already labeled: {len(done)}. This session: {len(queue)} remaining to reach ~{args.n}.")
    if not queue:
        print("Target reached. Run evaluation/judge_validation.py next.")
        return
    print("You will NOT see the large model's response or the judge's score. That is deliberate.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    i = 0
    while i < len(queue):
        ex = queue[i]
        show(ex, len(done) + len(written) + 1, len(done) + len(queue))
        try:
            key = input("\nscore> ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\nStopping. Everything graded so far is saved.")
            break

        if key == "q":
            break
        if key == "s":
            i += 1
            continue
        if key == "u":
            if written:
                dropped = written.pop()
                lines = out_path.read_text(encoding="utf-8").splitlines()
                out_path.write_text(
                    "\n".join(lines[:-1]) + ("\n" if lines[:-1] else ""), encoding="utf-8"
                )
                print(f"Undid {dropped}. Re-showing it.")
                i -= 1
            else:
                print("Nothing to undo in this session.")
            continue
        if key not in {"1", "2", "3", "4", "5"}:
            print("Enter 1-5, or s / u / q.")
            continue

        note = input("note (optional, enter to skip)> ").strip()
        with out_path.open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "query_id": ex.query_id,
                        "source_benchmark": ex.source_benchmark,
                        "score": int(key),
                        "note": note,
                        "labeled_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    }
                )
                + "\n"
            )
        written.append(ex.query_id)
        i += 1

    total = len(done) + len(written)
    print(f"\nLabeled {len(written)} this session. Total: {total}.")
    print(f"-> {out_path}")
    if total < 200:
        print(f"{200 - total} more needed to meet the spec's minimum for judge validation.")
    else:
        print("Minimum met. Next: python scripts/run_labeling.py && python evaluation/judge_validation.py")


if __name__ == "__main__":
    main()
