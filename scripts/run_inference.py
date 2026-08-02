"""Phase 1.2 — run every query through both models and record the results.

    python scripts/run_inference.py --queries data/queries.jsonl

Writes data/responses/responses.jsonl (one RoutingExample per line, with both
responses filled in) and appends one row per API call to data/cost_log.jsonl.

Properties that matter for a multi-hour, real-money run:

* **Resumable.** Completed examples are read back from the output file and
  skipped. Killing the run and restarting costs nothing already paid for.
* **Failure-tolerant.** A single failed call is recorded with its error and does
  not abort the run; `--retry-failed` re-attempts only those.
* **Every call priced.** Token counts come from the provider's usage block.
* **Latency measured per call.** Wall clock from request to complete response,
  reported in results/summary.md and used to sanity-check the routing
  cost model (a router that saves money but doubles p95 latency is not a win).

Always do a `--profile pilot` dataset first (scripts/build_dataset.py) and
`--dry-run` after that, before spending on the full set.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from data.schema import RoutingExample, iter_jsonl, read_jsonl
from evaluation.cost import CostLedger, estimate_cost, unverified_models
from llm import LLMClient, MissingCredentials, from_role, load_config

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QUERIES = ROOT / "data" / "queries.jsonl"
DEFAULT_OUT = ROOT / "data" / "responses" / "responses.jsonl"

_write_lock = threading.Lock()


# ---------------------------------------------------------------------- #
def load_done(path: Path) -> dict[str, RoutingExample]:
    """Map query_id -> example for anything already fully generated."""
    done: dict[str, RoutingExample] = {}
    for ex in iter_jsonl(path):
        if ex.has_responses:
            done[ex.query_id] = ex
    return done


def run_one(
    ex: RoutingExample,
    small: LLMClient,
    large: LLMClient,
    ledger: CostLedger,
    max_tokens_by_bench: dict[str, int],
    out_path: Path,
) -> tuple[str, bool]:
    max_tokens = max_tokens_by_bench.get(ex.source_benchmark)

    results = {}
    for role, client in (("small", small), ("large", large)):
        comp = client.complete(ex.query, max_tokens=max_tokens)
        ledger.log(
            stage="inference",
            role=role,
            model=comp.model,
            provider=comp.provider,
            query_id=ex.query_id,
            input_tokens=comp.input_tokens,
            output_tokens=comp.output_tokens,
            latency_ms=comp.latency_ms,
            ok=comp.ok,
            error=comp.error,
            benchmark=ex.source_benchmark,
        )
        results[role] = comp

    ex.small_model_response = results["small"].text
    ex.large_model_response = results["large"].text
    ex.metadata["inference"] = {
        role: {
            "model": c.model,
            "provider": c.provider,
            "input_tokens": c.input_tokens,
            "output_tokens": c.output_tokens,
            "latency_ms": round(c.latency_ms, 2),
            "stop_reason": c.stop_reason,
            "ok": c.ok,
            "error": c.error,
        }
        for role, c in results.items()
    }

    ok = all(c.ok for c in results.values())
    with _write_lock:
        with out_path.open("a", encoding="utf-8") as fh:
            fh.write(ex.to_json() + "\n")
    return ex.query_id, ok


# ---------------------------------------------------------------------- #
def dry_run(examples: list[RoutingExample], cfg: dict, small: LLMClient, large: LLMClient) -> None:
    """Estimate spend without calling anything.

    Deliberately crude: 4 characters per token on the input, and the configured
    `max_tokens` on the output (the worst case). The point is an order of
    magnitude before committing real money, not a precise forecast — the real
    number comes from the ledger afterwards.
    """
    mt = cfg["generation"]["max_tokens_by_benchmark"]
    total = 0.0
    per_role = {}
    for role, client in (("small", small), ("large", large)):
        in_tok = sum(len(e.query) // 4 for e in examples)
        out_tok = sum(mt.get(e.source_benchmark, client.max_tokens) for e in examples)
        try:
            cost = estimate_cost(client.model, in_tok, out_tok)
        except KeyError as exc:
            print(f"  ! {exc}")
            continue
        per_role[role] = (client.model, in_tok, out_tok, cost)
        total += cost

    print(f"\nDry run over {len(examples)} queries (worst case: assumes max_tokens output):")
    for role, (model, i, o, c) in per_role.items():
        print(f"  {role:<6} {model:<45} ~{i:>8,} in  ~{o:>8,} out   ${c:,.2f}")
    print(f"  {'TOTAL':<6} {'':<45} {'':>12} {'':>13}   ${total:,.2f}")

    unverified = unverified_models([c.model for c in (small, large)])
    if unverified:
        print(
            "\n  WARNING: unverified pricing for "
            + ", ".join(unverified)
            + "\n  Confirm rates in models/configs/pricing.json before trusting this estimate"
            "\n  or publishing any cost figure."
        )
    print("\nNo API calls were made. Drop --dry-run to execute.")


# ---------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--queries", default=str(DEFAULT_QUERIES))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--limit", type=int, default=None, help="only the first N pending")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true", help="estimate cost, call nothing")
    ap.add_argument(
        "--retry-failed",
        action="store_true",
        help="also re-run examples whose previous attempt errored",
    )
    args = ap.parse_args()

    queries_path, out_path = Path(args.queries), Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    examples = read_jsonl(queries_path)
    if not examples:
        raise SystemExit(
            f"No queries at {queries_path}. Run scripts/build_dataset.py first."
        )

    cfg = load_config()
    small = from_role("small", cfg)
    large = from_role("large", cfg)

    done = load_done(out_path)
    if args.retry_failed:
        done = {
            qid: ex
            for qid, ex in done.items()
            if all(
                v.get("ok", True)
                for v in (ex.metadata.get("inference") or {}).values()
            )
        }

    pending = [e for e in examples if e.query_id not in done]
    if args.limit:
        pending = pending[: args.limit]

    print(f"queries={len(examples)}  already done={len(done)}  pending={len(pending)}")
    print(f"  small: {small.model} via {small.provider}")
    print(f"  large: {large.model} via {large.provider}")

    if args.dry_run:
        dry_run(pending, cfg, small, large)
        return
    if not pending:
        print("Nothing to do.")
        return

    ledger = CostLedger()
    mt = cfg["generation"]["max_tokens_by_benchmark"]
    n_ok = n_fail = 0

    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(run_one, ex, small, large, ledger, mt, out_path): ex
                for ex in pending
            }
            for i, fut in enumerate(as_completed(futures), 1):
                qid, ok = fut.result()
                n_ok += ok
                n_fail += not ok
                if i % 10 == 0 or i == len(pending):
                    print(
                        f"  [{i}/{len(pending)}] ok={n_ok} failed={n_fail} "
                        f"spend=${ledger.total_usd():.3f}",
                        flush=True,
                    )
    except MissingCredentials as exc:
        raise SystemExit(f"\n{exc}\nSet the key and re-run — completed work is kept.")
    except KeyboardInterrupt:
        print("\nInterrupted. Completed examples are on disk; re-run to resume.")

    summary = ledger.summary()
    print(f"\nWrote responses -> {out_path}")
    print(f"Total spend so far: ${summary['total_usd']:.4f} over {summary['n_calls']} calls")
    if summary["unverified_pricing"]:
        print(
            "  WARNING: unverified pricing for "
            + ", ".join(summary["unverified_pricing"])
        )
    if n_fail:
        print(f"  {n_fail} example(s) had a failed call — re-run with --retry-failed")
    print(json.dumps(summary["by_model"], indent=2))


if __name__ == "__main__":
    main()
