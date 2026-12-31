"""Isolated V3 engineering replay with read-only V1 and V2 dependencies."""

# ruff: noqa: E402
import argparse
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

from _bootstrap import ROOT

for key in ["HF_HUB_OFFLINE", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[key] = "1"

from data.xroutebench import dump
from v2.panel import digest
from v3.inputs import C, OUT, PRIVATE, CONFIG, environment, sources, verify
from v3.audit import check_diagnostic, independent_ledger
from v3.diagnostic import diagnostic
from v3.engineering import experiment
from v3.presentation import publish_local


def run(folder):
    count = verify()
    diagnostic_table = diagnostic()
    check_diagnostic(diagnostic_table)
    print("Deadline regression checks passed for all five scenarios.", flush=True)
    diagnostic_table.to_csv(folder / "diagnostic.csv", index=False, float_format="%.16g")
    cpu = experiment(folder)
    checked = independent_ledger(folder)
    publish_local(folder)
    assert count == verify()
    return dict(
        inputs_verified=count,
        ledger_streams_checked=checked,
        deterministic_sha256={p.name: digest(p) for p in sorted(folder.iterdir())},
    ), cpu


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--repeat", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        import pytest

        sys.exit(pytest.main(["-q", str(ROOT / "tests/test_v3.py")]))
    if args.audit:
        from v2.panel import read
        from v3.inputs import check_files
        import pandas as pd

        m = read(OUT / "manifest.json")
        check_files(m["deterministic_sha256"], OUT)
        check_files(m["source_sha256"])
        check_diagnostic(pd.read_csv(OUT / "diagnostic.csv"))
        print("Verified", verify(), "prior pins and", independent_ledger(OUT), "controller streams")
        return
    PRIVATE.mkdir(exist_ok=True, parents=True)
    before = sources()
    with TemporaryDirectory(dir=PRIVATE) as a:
        first = Path(a)
        result, timing = run(first)
        if args.repeat:
            with TemporaryDirectory(dir=PRIVATE) as b:
                second, _ = run(Path(b))
                if second != result:
                    raise AssertionError("Isolated aggregate results differ")
                print("Both independent runs produced byte-identical aggregates.")
        if sources() != before:
            raise ValueError("Code changed during replay")
        dump(first / "timing.json", timing)
        dump(
            first / "manifest.json",
            result
            | dict(
                evidence="exploratory",
                configuration_sha256=digest(CONFIG),
                config=C,
                environment=environment(),
                source_sha256=before,
                repeat_verified=args.repeat,
                real_replication="pending separate authorized unseen data",
            ),
        )
        OUT.mkdir(exist_ok=True, parents=True)
        for f in first.iterdir():
            shutil.copyfile(f, OUT / f.name)
    print("Original hashes verified again:", verify())


if __name__ == "__main__":
    main()
