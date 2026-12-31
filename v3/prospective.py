"""Three-phase, local-only replay. Never use new outcomes for model selection."""

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from data.xroutebench import ROOT, clusters, user_text, dump
from evaluation.cost_model import cost
from evaluation.xroute_experiment import Fold, sample
from evaluation.statistical_analysis import weights
from features import extract
from features.replay import counts
from v2.panel import digest, load_panel, read, status
from v2.policy import fit, predictions, tune
from v2.report import intervals, matched, CONTRASTS, seeded
from v2.replay import Outcomes
from v3.inputs import (
    BASE,
    C,
    M,
    MODELS,
    PRIVATE,
    SOURCE,
    TEMPLATE,
    V2,
    TRACES,
    check_files,
    environment,
    sources,
    verify,
)

SPEC = read(TEMPLATE)
PAIR = ["source_split", "embedding_id"]
META = PAIR + ["query", "task_name", "family", "model_name"]
REQUIRED = SPEC["required_panel"]
FICTION = "FICTIONAL_PIPELINE_TEST"
REAL = "PROSPECTIVE_ATTESTED"
NOTICE = "Independent replication pending. Supply an authorized local panel and access record."


def workspace(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,62}", name):
        raise ValueError("Use an alphanumeric run name, optionally with hyphens or underscores")
    return PRIVATE / "replication" / name


def local_file(value):
    if not value or str(value).startswith(("//", "\\\\")) or "://" in str(value):
        raise ValueError(NOTICE)
    p = Path(value).resolve()
    if not p.is_file():
        raise ValueError(NOTICE)
    return p


def text_ok(v):
    return type(v) is str and status(v) == "text"


def provenance(path, record):
    p = local_file(path)
    manifest = read(local_file(record))
    if not isinstance(manifest, dict) or manifest.get("authorized") is not True:
        raise ValueError("Explicit local-use authorization required")
    for k in ["source", "revision", "collection_method", "rubric_compatibility", "model_identity"]:
        if not text_ok(manifest.get(k)):
            raise ValueError(f"Missing documented {k}")
    if manifest.get("models") != MODELS or manifest.get("compatible") is not True:
        raise ValueError("Exact paired model identities and compatible grading required")
    if manifest.get("sha256") != digest(p):
        raise ValueError("Panel checksum mismatch")
    mode = manifest.get("kind")
    if mode not in (REAL, FICTION):
        raise ValueError("Declare prospective or fictional provenance")
    access = manifest.get("access")
    if not isinstance(access, dict) or any(
        not text_ok(access.get(k))
        for k in ("custodian", "previous_access", "evidence", "attested_utc")
    ):
        raise ValueError("Document the custodian, previous access, supporting evidence and date")
    stamp = datetime.fromisoformat(access["attested_utc"].replace("Z", "+00:00"))
    if stamp.tzinfo is None or stamp > datetime.now(timezone.utc):
        raise ValueError("Attestation must be dated, time-zoned and not in the future")
    if mode == REAL:
        if (
            access.get("unseen_by_policy_designers") is not True
            or access.get("used_for_tuning") is not False
        ):
            raise ValueError("Panel must be unseen and unused for tuning")
        if manifest["revision"] == BASE["revision"] or digest(p) in BASE["sha256"].values():
            raise ValueError("Inspected xRouteBench input is ineligible")
        if any(
            word in json.dumps(manifest).lower()
            for word in ["fictional_pipeline", "fictional fixture"]
        ):
            raise ValueError("Fictional inputs must remain labeled")
    return mode


def metadata(frame):
    if frame.empty or frame[META].isna().any().any():
        raise ValueError("Missing prompt or pairing metadata")
    for key in ("source_split", "query", "task_name", "family", "model_name"):
        if not frame[key].map(text_ok).all():
            raise ValueError(f"Invalid text in {key}")
    ids = frame.embedding_id
    if not (
        (
            pd.api.types.is_integer_dtype(ids)
            and not pd.api.types.is_bool_dtype(ids)
            and (ids >= 0).all()
        )
        or ids.map(text_ok).all()
    ):
        raise ValueError("Expected nonnegative integer or nonempty string embedding IDs")
    if not frame.family.isin(C["families"]).all():
        raise ValueError("Use the four V2 family names")
    if not frame.model_name.isin(MODELS).all() or frame.duplicated(PAIR + ["model_name"]).any():
        raise ValueError("Unexpected or duplicate candidate per source group")
    grouped = frame.groupby(PAIR, sort=False)
    if not grouped.size().eq(2).all():
        raise ValueError("Require exactly one row for each candidate per source group")
    if grouped[["query", "task_name", "family"]].nunique().ne(1).any().any():
        raise ValueError("Prompt or metadata differs within pair")
    if frame.groupby("task_name").family.nunique().gt(1).any():
        raise ValueError("Conflicting task families")
    meta = frame[META].drop_duplicates(PAIR).drop(columns="model_name").reset_index(drop=True)
    meta["prompt"] = meta["query"].map(user_text)
    if (
        meta["query"].duplicated().any()
        or meta.prompt.duplicated().any()
        or not meta.prompt.str.len().all()
    ):
        raise ValueError("Repeated or empty prompt after V1 stripping")
    return meta


def originals():
    # Include even the raw groups V1 excluded before its development split.
    result = []
    for split in ["train", "test"]:
        path = SOURCE / BASE["configuration"] / (split + ".parquet")
        result.extend(pd.read_parquet(path, columns=["query"])["query"].unique())
    return list(dict.fromkeys(result))


def eligibility(meta, original):
    raw = set(original)
    old = [user_text(q) for q in original]
    labels = clusters(old + meta.prompt.tolist(), BASE["near"])
    new = labels[len(old) :]
    exact = meta["query"].isin(raw) | meta.prompt.isin(set(old))
    connected = np.isin(new, labels[: len(old)]) | exact.to_numpy()
    retained = meta.assign(cluster=new).loc[~connected].copy()
    if retained.empty:
        raise ValueError("No eligible questions after overlap exclusion")
    log = dict(
        original_unique=len(old),
        pairs=len(meta),
        exact=int(exact.sum()),
        additional_connected=int(connected.sum() - exact.sum()),
        excluded=int(connected.sum()),
        retained=len(retained),
        clusters=int(retained.cluster.nunique()),
    )
    return retained.reset_index(drop=True), log


def prepare(folder, panel, record):
    verify()
    mode = provenance(panel, record)
    panel, record = local_file(panel), local_file(record)
    if folder.exists():
        raise ValueError("Use a fresh run name to preserve prior evidence")
    before = dict(panel=digest(panel), record=digest(record))
    schema = pq.read_schema(panel)
    if not set(REQUIRED) <= set(schema.names) or len(set(schema.names)) != len(schema.names):
        raise ValueError(f"Require unique Parquet columns {REQUIRED}")
    # Only pairing and prompt metadata are projected. No response, token, time or grade read.
    meta = metadata(pd.read_parquet(panel, columns=META))
    if mode == REAL and meta.source_split.str.startswith("fictional").any():
        raise ValueError("Fictional panel cannot count as replication")
    keep, log = eligibility(meta, originals())
    if before != dict(panel=digest(panel), record=digest(record)):
        raise ValueError("Input changed during preparation")
    folder.mkdir(parents=True)
    keep.to_parquet(folder / "eligible.parquet", index=False)
    data = dict(
        kind=mode,
        panel=str(panel),
        record=str(record),
        inputs=before,
        counts=log,
        eligible=digest(folder / "eligible.parquet"),
        source=sources(),
        environment=environment(),
    )
    dump(folder / "prepared.json", data)
    return dict(kind=mode, **log)


def validate_prepared(folder):
    verify()
    prepared = folder / "prepared.json"
    if not prepared.is_file():
        raise ValueError("Missing preparation. " + NOTICE)
    info = read(prepared)
    for key in ("panel", "record"):
        if digest(local_file(info[key])) != info["inputs"][key]:
            raise ValueError(f"Changed {key} since preparation")
    if info["kind"] != provenance(info["panel"], info["record"]):
        raise ValueError("Changed provenance")
    check_files({"eligible.parquet": info["eligible"]}, folder)
    if sources() != info["source"] or environment() != info["environment"]:
        raise ValueError("Changed evaluation code or environment")
    return info


def tokenizer_hash():
    tok = extract._tokenizer(BASE["tokenizer_revision"])
    return hashlib.sha256(tok.backend_tokenizer.to_str().encode()).hexdigest()


def as_bytes(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def reconstruct(folder, kept):
    expected = environment()
    if expected["python"] != M["python"] or any(
        expected["packages"][k] != v for k, v in M["packages"].items()
    ):
        raise ValueError("Use the pinned V2 Python and package versions")
    with TemporaryDirectory(dir=folder) as tmp:
        c, d, blank, x, info = load_panel(Path(tmp) / "summary", Path(tmp) / "local")
    if info["features"] != M["features"] or info["cluster_map_sha256"] != M["cluster_map_sha256"]:
        raise ValueError("Original fit input changed")
    raw = kept.prompt.tolist()
    fx = extract.FeatureExtractor(tokenizer_revision=c["tokenizer_revision"])
    matrix = extract.extract_many(raw, fx)[0]
    if (
        list(extract.feature_names())
        != read(ROOT / "results/xroutebench/experiment_manifest.json")["features"]
    ):
        raise ValueError("Feature schema changed")
    new = {"67": matrix, "4": np.array(list(map(counts, raw)))}
    ref = pd.read_csv(V2 / "validation_rules.csv", float_precision="round_trip")
    ref = ref[ref.family_excluded.eq(SPEC["family_excluded"])]
    fold = Fold.make(d.meta)
    va, te = fold.validation, fold.test
    training = fold.train
    bill = cost(d.tokens, np.array(list(c["models"].values())))
    y = d.success
    from evaluation.cost_model import budgets

    caps = budgets(bill[va], c["targets"])
    choices, fit_hashes = {}, {}
    with np.load(TRACES / "standard.npz") as traces:
        for seed in SPEC["seeds"]:
            tr = sample(training, seed)
            models = fit(x, y, bill, tr, training, seed, c["router"])

            def scores(idx):
                return predictions(models, {k: v[idx] for k, v in x.items()})

            plans = tune(
                scores(va),
                y[va][:, [0, -1]],
                bill[va][:, [0, -1]],
                blank[va, 0],
                caps,
                c["targets"],
            )
            orig = scores(te)
            fresh = predictions(models, new)
            fit_hashes[str(seed)] = dict(
                sample=as_bytes(tr), original_scores={k: as_bytes(v) for k, v in orig.items()}
            )
            saved = ref[ref.seed.eq(seed)].set_index(["target", "policy"], verify_integrity=True)
            if set(plans) != set(saved.index):
                raise ValueError("Incomplete frozen grid")
            for (label, name), plan in plans.items():
                row = saved.loc[label, name]
                if (
                    row.kind,
                    row.parameter,
                    row.left,
                    row.right,
                    row.retry_probability,
                    row.feasible,
                ) != (
                    plan.rule.kind,
                    plan.rule.parameter,
                    plan.rule.left,
                    plan.rule.right,
                    plan.retry,
                    plan.feasible,
                ):
                    raise ValueError(f"Changed V2 rule {seed} {label} {name}")
                np.testing.assert_allclose(caps[label] * 1000, row.cap_1k, atol=1e-13, rtol=0)
                key = label + "_" + name
                old = traces[key][SPEC["seeds"].index(seed)]
                np.testing.assert_array_equal(plan.first(orig, len(te)), old[:, 0])
                choices.setdefault(key, []).append(plan.first(fresh, len(raw)))
    np.savez_compressed(folder / "first.npz", **{k: np.stack(v) for k, v in choices.items()})
    return dict(
        fits=fit_hashes,
        features=as_bytes(matrix),
        tokenizer=tokenizer_hash(),
        seeds=SPEC["seeds"],
        rates={m: c["models"][m] for m in MODELS},
        validation_rules=digest(V2 / "validation_rules.csv"),
        revision=c["revision"],
        training_inputs=c["sha256"],
        feature_source=info["features"],
    )


def freeze(folder):
    if (folder / "seal.json").exists():
        raise ValueError("Already frozen. Use a fresh run for changed inputs")
    info = validate_prepared(folder)
    reconstruction = reconstruct(folder, pd.read_parquet(folder / "eligible.parquet"))
    if validate_prepared(folder) != info:
        raise ValueError("Inputs changed during freeze")
    dump(folder / "reconstruction.json", reconstruction)
    seal = {
        f: digest(folder / f)
        for f in ["prepared.json", "eligible.parquet", "first.npz", "reconstruction.json"]
    }
    dump(folder / "seal.json", seal)
    return dict(
        kind=info["kind"],
        seal=digest(folder / "seal.json"),
        first=seal["first.npz"],
        reconstruction=seal["reconstruction.json"],
        eligible=seal["eligible.parquet"],
    )


def validate_outcomes(df):
    for k in ["input_tokens", "output_tokens"]:
        if df[k].dtype.kind not in "iu" or df[k].isna().any() or (df[k] < 0).any():
            raise ValueError(f"Invalid {k}. Require nonnegative integers including zero")
    for k in ["performance", "response_time"]:
        if (
            df[k].dtype.kind not in "iuf"
            or df[k].isna().any()
            or not np.isfinite(df[k]).all()
            or (df[k] < 0).any()
        ):
            raise ValueError(f"Invalid {k}. Require finite nonnegative numbers")
    if (df.performance > 1).any():
        raise ValueError("Expected performance in [0,1]")
    statuses = df.response.map(status)
    if not statuses.isin(["text", "blank"]).all():
        raise ValueError(
            f"Invalid response types or malformed values: {statuses.value_counts().to_dict()}"
        )
    return statuses.eq("blank")


def resolve(df, meta, first, rules):
    metadata(df[META])
    df = df.assign(blank=validate_outcomes(df))
    keys = meta[PAIR].merge(pd.DataFrame({"model_name": MODELS}), how="cross")
    rows = keys.merge(df, on=PAIR + ["model_name"], validate="1:1", how="left", indicator=True)
    if (
        not rows._merge.eq("both").all()
        or not (rows["query"].to_numpy() == meta["query"].repeat(2).to_numpy()).all()
    ):
        raise ValueError("Frozen eligible pair mismatch")

    def matrix(k):
        return rows[k].to_numpy().reshape(-1, 2)

    y = (matrix("performance") == 1).astype(float)
    blank = matrix("blank")
    bill = cost(
        np.stack([matrix("input_tokens"), matrix("output_tokens")], axis=2),
        np.array([BASE["models"][m] for m in MODELS]),
    )
    paths = {}
    for key, p in first.items():
        target, name = key.split("_", 1)
        r = (
            rules[(rules.target == target) & (rules.policy == name)]
            .set_index("seed")
            .loc[SPEC["seeds"]]
        )
        retry = (1 - p) * blank[:, 0] * r.retry_probability.to_numpy()[:, None]
        paths[target, name] = np.stack([1 - p - retry, p, retry], axis=2)
    return paths, y, bill, matrix("response_time"), blank


def primary_result(paths, meta, y, bill, cap):
    spec = SPEC["primary"]

    def values(name):
        premium = paths[spec["target"], name][:, :, 1].mean(0)
        return np.column_stack([a[:, 0] + premium * (a[:, 1] - a[:, 0]) for a in [y, bill * 1000]])

    a, b = map(values, [spec["policy"], spec["control"]])
    boot = SPEC["bootstrap"]
    w = weights(meta.cluster.to_numpy(), boot["clusters"], boot["seed"])
    diff = a - b
    est = intervals(np.vstack([diff.mean(0), w @ diff]))
    return dict(
        target=spec["target"],
        cap_1k=cap,
        policy=spec["policy"],
        control=spec["control"],
        policy_quality=a[:, 0].mean(),
        control_quality=b[:, 0].mean(),
        policy_usd_1k=a[:, 1].mean(),
        control_usd_1k=b[:, 1].mean(),
        policy_deviation=a[:, 1].mean() - cap,
        control_deviation=b[:, 1].mean() - cap,
        material=bool(abs(est["usd_1k"]) > cap * spec["material_spend_fraction"]),
        includes_zero=bool(est["quality_lo"] <= 0 <= est["quality_hi"]),
        difference=est,
    )


def replication_tables(folder, mode, meta, paths, rules, y, bill, t, blank):
    """Report all frozen costs and deviations before V2 interpolation."""
    frozen, paired, seeds = [], [], []
    caps = rules.groupby("target").cap_1k.first().to_dict()
    boot = SPEC["bootstrap"]

    def save(name, rows):
        frame = pd.DataFrame(rows)
        frame.insert(0, "evidence", mode)
        frame.to_csv(folder / name, index=False)

    for family in [*sorted(meta.family.unique()), "all"]:
        mask = meta.family.eq(family).to_numpy() if family != "all" else np.ones(len(meta), bool)
        selected = meta[mask]
        obs = Outcomes(y[mask], bill[mask], t[mask], blank[mask])
        task_weight = (
            1
            / selected.groupby("task_name").cluster.transform("size").to_numpy()
            / selected.task_name.nunique()
        )
        w = weights(selected.cluster.to_numpy(), boot["clusters"], boot["seed"])
        draws, probs = {}, {}
        for (target, name), trace in paths.items():
            samples = trace[:, mask]
            prob = samples.mean(0)
            probs[target, name] = prob
            obs_values = obs.values(prob)
            draws[target, name] = np.vstack([obs_values.mean(0), w @ obs_values])
            cap = caps[target] if np.isfinite(caps[target]) else np.nan
            summary = obs.summary(prob)
            info = dict(family=family, target=target, policy=name)
            spread = np.array([obs.values(a).mean(0) for a in samples]).std(0, ddof=1)
            frozen.append(
                info
                | summary
                | intervals(draws[target, name])
                | dict(
                    n=mask.sum(),
                    cap_1k=cap,
                    deviation_1k=summary["usd_1k"] - cap,
                    macro=task_weight @ obs_values[:, 0],
                    seed_quality_sd=spread[0],
                    seed_usd_1k_sd=spread[1],
                )
            )
            if family == "all":
                for seed, path in zip(SPEC["seeds"], samples):
                    for method, action in [("expected", path), ("realized", seeded(path, seed))]:
                        seeds.append(info | dict(seed=seed, method=method) | obs.summary(action))
        for target in caps:
            for a, b in CONTRASTS:
                delta = intervals(draws[target, a] - draws[target, b])
                paired.append(
                    dict(
                        family=family,
                        target=target,
                        policy=a,
                        control=b,
                        material=abs(delta["usd_1k"])
                        > SPEC["primary"]["material_spend_fraction"] * caps[target],
                    )
                    | delta
                )
    save("02_frozen.csv", frozen)
    save("03_contrasts.csv", paired)
    save("04_seeds.csv", seeds)
    targets = [f"{v:.0%}" for v in BASE["targets"]] + ["open"]
    save("05_matched.csv", list(matched(draws, probs, obs, "standard", targets)))


def score(folder, expected_seal):
    seal = folder / "seal.json"
    if not seal.exists() or digest(seal) != expected_seal:
        raise ValueError("Supply the original freeze digest")
    check_files(read(seal), folder)
    info = validate_prepared(folder)
    if tokenizer_hash() != read(folder / "reconstruction.json")["tokenizer"]:
        raise ValueError("Changed tokenizer assets")
    meta = pd.read_parquet(folder / "eligible.parquet")
    rules = pd.read_csv(V2 / "validation_rules.csv", float_precision="round_trip")
    rules = rules[rules.family_excluded.eq("none")]
    df = pd.read_parquet(info["panel"], columns=REQUIRED)
    with np.load(folder / "first.npz", allow_pickle=False) as first:
        paths, y, bill, t, blank = resolve(df, meta, first, rules)
    if validate_prepared(folder) != info:
        raise ValueError("Changed input at score")
    check_files(read(seal), folder)
    cap = rules[rules.target.eq(SPEC["primary"]["target"])].cap_1k.iloc[0]
    primary = primary_result(paths, meta, y, bill, cap)
    result = dict(
        kind=info["kind"],
        seal=expected_seal,
        eligibility=info["counts"],
        independence="pending" if info["kind"] == FICTION else "requires provenance review",
        primary=primary,
    )
    out = folder / ("fictional_results" if info["kind"] == FICTION else "prospective_results")
    out.mkdir(exist_ok=False)
    dump(out / "01_primary.json", result)
    replication_tables(out, info["kind"], meta, paths, rules, y, bill, t, blank)
    return result
