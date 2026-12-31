"""Prospective replay of the frozen V2 question, independent of V3 policy tests."""

import argparse
import json
import os
from tempfile import TemporaryDirectory
from pathlib import Path
from _bootstrap import ROOT  # noqa: F401

for key in ["HF_HUB_OFFLINE", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[key] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from v3.prospective import NOTICE, freeze, prepare, score, workspace  # noqa: E402
from v3.fiction import fixture  # noqa: E402


def verify_fixtures(parent):
    """Two full fictional runs. Outcomes differ but the frozen choices must agree."""
    parent.mkdir(parents=True, exist_ok=True)
    seals = []
    summaries = []
    with TemporaryDirectory(dir=parent) as tmp:
        for i in range(2):
            src = Path(tmp) / f"input{i}"
            folder = Path(tmp) / f"replay{i}"
            fixture(src, flip=bool(i))
            prepare(folder, src / "panel.parquet", src / "provenance.json")
            hashes = freeze(folder)
            result = score(folder, hashes.pop("seal"))
            seals.append(hashes)
            summaries.append(result["primary"])
        if seals[0] != seals[1] or summaries[0]["policy_quality"] == summaries[1]["policy_quality"]:
            raise AssertionError("Grade perturbation check failed")
    return dict(
        **seals[0],
        changed_grades=True,
        eligibility_rules_first_choices_identical=True,
        real_replication="pending",
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=["fixture", "prepare", "freeze", "score", "check-fixtures"])
    ap.add_argument("--run", required=True)
    ap.add_argument("--panel")
    ap.add_argument("--record")
    ap.add_argument("--seal")
    ap.add_argument(
        "--flip-grades", action="store_true", help="Only for fictional fixture creation"
    )
    args = ap.parse_args()
    folder = workspace(args.run)
    source = folder.with_name(folder.name + "-input")
    try:
        if args.phase == "check-fixtures":
            result = verify_fixtures(folder.parent)
        elif args.phase == "fixture":
            fixture(source, args.flip_grades)
            result = {"kind": "fictional", "source": str(source)}
        elif args.phase == "prepare":
            if not args.panel and not args.record:
                if not source.is_dir():
                    print(json.dumps({"status": "pending", "reason": NOTICE}))
                    return
                args.panel, args.record = source / "panel.parquet", source / "provenance.json"
            result = prepare(folder, args.panel, args.record)
        elif args.phase == "freeze":
            result = freeze(folder)
        else:
            result = score(folder, args.seal)
        print(json.dumps(result, indent=2))
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    main()
