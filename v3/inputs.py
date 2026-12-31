import hashlib
import platform
from importlib.metadata import version
import numpy as np
import pandas as pd

from data.xroutebench import CACHE, RESULTS, ROOT
from v2.panel import OUT as V2, PRIVATE as TRACES, digest, read

OUT = ROOT / "results/xroutebench_v3"
PRIVATE = ROOT / "data/raw/xroutebench_v3"
CONFIG = ROOT / "configs/xroutebench_v3.json"
TEMPLATE = ROOT / "configs/xroutebench_v2_replication.json"
C = read(CONFIG)
M = read(V2 / "manifest.json")
BASE = M["config"]
SOURCE = CACHE / BASE["revision"]
MODELS = read(TEMPLATE)["candidates"]
V1 = CACHE / read(RESULTS / "experiment_manifest.json")["cache_key"]


def check_files(pins, root=ROOT):
    for name, expected in pins.items():
        path = root / name
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f"Missing or changed pinned input: {name}")


def verify():
    check_files(C["pins"] | {"docs/V3_PROTOCOL.md": C["protocol_sha256"]})
    check_files(M["preserved_v1_sha256"] | M["source_sha256"])
    check_files(M["deterministic_csv_sha256"], V2)
    check_files(BASE["sha256"], SOURCE)
    check_files(M["features"], CACHE)
    return (
        len(C["pins"])
        + 1
        + sum(
            len(x)
            for x in (
                M["preserved_v1_sha256"],
                M["source_sha256"],
                M["deterministic_csv_sha256"],
                BASE["sha256"],
                M["features"],
            )
        )
    )


def environment():
    return dict(
        python=platform.python_version(),
        platform=platform.platform(),
        packages={p: version(p) for p in [*M["packages"], "numba", "llvmlite", "tokenizers"]},
    )


def sources():
    paths = [
        CONFIG,
        ROOT / "docs/V3_PROTOCOL.md",
        ROOT / "scripts/run_v3.py",
        ROOT / "scripts/replicate_v2.py",
        ROOT / "requirements-v3.txt",
        *sorted((ROOT / "v3").glob("*.py")),
    ]
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}


def raw(split):
    df = pd.read_parquet(
        SOURCE / BASE["configuration"] / (split + ".parquet"),
        columns=[
            "query",
            "model_name",
            "embedding_id",
            "performance",
            "response_time",
            "input_tokens",
            "output_tokens",
            "response",
        ],
        filters=[("model_name", "in", MODELS)],
    )
    df["qid"] = df.pop("query").map(lambda q: hashlib.sha256(q.encode()).hexdigest())
    df["blank"] = df.pop("response").str.strip().eq("")
    df["full"] = df.performance.eq(1).astype(float)
    df["bill"] = (
        df.input_tokens * df.model_name.map({k: r[0] for k, r in BASE["models"].items()})
        + df.output_tokens * df.model_name.map({k: r[1] for k, r in BASE["models"].items()})
    ) / 1e6
    return df


def panel(split="test"):
    meta = pd.read_parquet(TRACES / "questions.parquet")
    meta = meta[meta.split == split].reset_index(drop=True)
    df = raw("test" if split == "test" else "train").sort_values("embedding_id")
    df = df.drop_duplicates(["qid", "model_name"])

    def values(column):
        return (
            df.pivot(index="qid", columns="model_name", values=column)
            .loc[meta.qid, MODELS]
            .to_numpy()
        )

    return meta, values("full"), values("bill"), values("response_time"), values("blank")[:, 0]


def deadlines():
    return [(str(t) if t else "unlimited", float(t or np.inf)) for t in C["deadlines"]]


def interval(x):
    return tuple(np.quantile(x, [0.025, 0.975]))
