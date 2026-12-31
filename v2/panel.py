"""Local-only V1 reconstruction. Responses are discarded immediately after classification."""

import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data.xroutebench import CACHE, ROOT, RESULTS, config, prepare
from features import extract
from features.replay import counts

OUT = ROOT / "results/xroutebench_v2"
PRIVATE = ROOT / "data/raw/xroutebench_v2"
KEY = ["source_split", "embedding_id", "model_name"]


def digest(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def status(value):
    if value is None or value is pd.NA or (isinstance(value, float) and np.isnan(value)):
        return "missing"
    if not isinstance(value, str):
        return "non_string"
    if "\0" in value or "\ufffd" in value:
        return "malformed"
    return "blank" if not value.strip() else "text"


def join_status(retained, outcomes):
    joined = retained.merge(
        outcomes, on=KEY, how="left", validate="1:1", sort=False, indicator=True
    )
    if not joined["_merge"].eq("both").all() or not joined.qid.eq(joined.source_qid).all():
        raise ValueError("Missing or misaligned source response")
    return joined.drop(columns=["_merge", "source_qid"])


def blank_table(c, data, out, private):
    models = list(c["models"])
    frames = []
    for split in ("train", "test"):
        path = CACHE / c["revision"] / c["configuration"] / (split + ".parquet")
        frame = pd.read_parquet(
            path,
            columns=["embedding_id", "model_name", "response", "query", "output_tokens"],
            filters=[("model_name", "in", models)],
        )
        frame["source_split"] = split
        frame["source_qid"] = frame.pop("query").map(
            lambda q: hashlib.sha256(q.encode()).hexdigest()
        )
        frame["status"] = frame.pop("response").map(status)
        frames.append(frame)
    records = pd.concat(frames, ignore_index=True)
    # Same first source group per exact query as V1, without relying on Parquet row order.
    sources = (
        records.sort_values(KEY[:2]).drop_duplicates("source_qid").set_index("source_qid")[KEY[:2]]
    )
    keys = data.meta[["split", "task_name", "qid"]].join(sources, on="qid", validate="1:1")
    keys = keys.merge(pd.DataFrame({"model_name": models}), how="cross")
    panel = join_status(keys, records)
    np.testing.assert_array_equal(panel.output_tokens, data.tokens[:, :, 1].ravel())
    panel[KEY + ["status"]].to_parquet(private / "status.parquet", index=False)
    blank = panel.status.eq("blank")
    zero = panel.output_tokens.eq(0)
    audit = panel.assign(
        n=1,
        blank=blank,
        zero=zero,
        both=blank & zero,
        disagree=blank != zero,
        **{s: panel.status.eq(s) for s in ["missing", "non_string", "malformed"]},
    )
    (
        audit.groupby(["source_split", "split", "model_name", "task_name"])[
            ["n", "blank", "zero", "both", "disagree", "missing", "non_string", "malformed"]
        ]
        .sum()
        .to_csv(out / "blank_audit.csv")
    )
    return blank.to_numpy().reshape(-1, len(models))


def features(prompts, c, private):
    key = hashlib.sha256(
        (inspect.getsource(extract) + c["tokenizer_revision"] + "\0".join(prompts)).encode()
    ).hexdigest()
    path = CACHE / f"{key}.npy"
    if not path.exists():
        path = private / f"{key}.npy"
        if not path.exists():
            x, _ = extract.extract_many(
                prompts, extract.FeatureExtractor(tokenizer_revision=c["tokenizer_revision"])
            )
            np.save(path, x)
    x = np.load(path, allow_pickle=False)
    if x.shape != (len(prompts), 67) or not np.isfinite(x).all():
        raise ValueError("Invalid prompt matrix")
    return {"67": x, "4": np.array(list(map(counts, prompts)))}, {path.name: digest(path)}


def load_panel(out=OUT, private=PRIVATE):
    c = config()
    old = read(RESULTS / "experiment_manifest.json")
    if old["config"] != c or list(c["models"]) != list(old["config"]["models"]):
        raise ValueError("Changed V1 protocol or model order")
    for name in c["sha256"]:
        if not (CACHE / c["revision"] / name).is_file():
            raise FileNotFoundError(f"Local xRouteBench resource required: {name}")
    private.mkdir(exist_ok=True, parents=True)
    d = prepare(c, out)
    if read(out / "dataset_summary.json")["partitions"] != old["partitions"]:
        raise ValueError("V1 split fingerprint mismatch")
    old_questions = CACHE / old["cache_key"] / "questions.parquet"
    meta = d.meta.drop(columns="prompt")
    if old_questions.is_file():
        pd.testing.assert_frame_equal(meta, pd.read_parquet(old_questions))
    meta.to_parquet(private / "questions.parquet", index=False)
    clusters = hashlib.sha256(meta.to_csv(index=False, lineterminator="\n").encode()).hexdigest()
    blank = blank_table(c, d, out, private)
    x, feature_hashes = features(d.meta.prompt.tolist(), c, private)
    return (
        c,
        d,
        blank,
        x,
        dict(
            cluster_map_sha256=clusters,
            compared_cached_clusters=old_questions.is_file(),
            features=feature_hashes,
            partitions=old["partitions"],
        ),
    )
