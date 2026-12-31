"""Aggregate failure modes without redistributing prompts or responses."""

from pathlib import Path

import numpy as np
import pandas as pd

from data.xroutebench import Data, dump
from evaluation.cost_model import cost
from evaluation.offline_replay import lookup, oracle
from features.extract import feature_names
from models.replay import PRIMARY


def errors(d: Data, x: dict, c: dict, cache: Path, out: Path) -> None:
    test = np.flatnonzero(d.meta.split == "test")
    q = d.success[test]
    expense = cost(d.tokens[test], np.array(list(c["models"].values())))
    best = oracle(q, expense)
    best_cost = lookup(best, expense)
    names = list(feature_names())
    lengths = x["text"][test, names.index("c_token_count")]
    low, high = np.quantile(lengths, [0.25, 0.75])
    examples = []
    aggregates = []
    conditional = []
    zero = d.tokens[test, 0, 1] == 0
    for seed in c["seeds"]:
        frame = pd.read_parquet(cache / "standard" / "1.0" / f"actions-{seed}.parquet")
        target = frame[frame.target == f"{c['primary']:.0%}"].set_index("strategy")

        def actions(name):
            ordered = target.loc[name].sort_values("question")
            np.testing.assert_array_equal(ordered.question, test)
            return ordered.selected.to_numpy()

        a = actions(PRIMARY)
        win = lookup(a, q)
        paid = lookup(a, expense)
        missed = q.max(1) > win
        comparable = np.where(q >= win[:, None], expense, np.inf)
        substitute = comparable.argmin(1)
        waste = paid - comparable.min(1)
        good_cheaper = (q[:, 0] >= win) & (a != 0) & (expense[:, 0] < paid)
        length = actions("length")
        for strategy in target.index.unique():
            action = actions(strategy)
            for is_zero in (True, False):
                mask = zero == is_zero
                if mask.any():
                    conditional.append(
                        dict(
                            seed=seed,
                            strategy=strategy,
                            cheap_zero_output=is_zero,
                            n=mask.sum(),
                            quality=lookup(action, q)[mask].mean(),
                            usd_1k=lookup(action, expense)[mask].mean() * 1000,
                        )
                    )
        summary = dict(
            seed=seed,
            n=len(test),
            all_pass=int(q.min(1).sum()),
            all_fail=int((q.max(1) == 0).sum()),
            short_max_tokens=low,
            long_min_tokens=high,
            missed=int(missed.sum()),
            avoidable_usd=waste.sum(),
            oracle_change_usd=(best_cost - paid).sum(),
            lower_cost_equal_or_better=int((waste > 0).sum()),
            unneeded_upgrade=int(good_cheaper.sum()),
            short_missed_cheap=int(((lengths <= low) & (a == 0) & missed).sum()),
            long_unneeded_upgrade=int(((lengths >= high) & good_cheaper).sum()),
            length_long_unneeded=int(
                (
                    (lengths >= high)
                    & (length != 0)
                    & (q[:, 0] >= lookup(length, q))
                    & (expense[:, 0] < lookup(length, expense))
                ).sum()
            ),
            length_short_cheap_miss=int(
                ((lengths <= low) & (length == 0) & (q.max(1) > q[:, 0])).sum()
            ),
            cheap_missed=int(((a == 0) & missed).sum()),
        )
        for name in ("length", "lr_simple", "lr_embedding", "gbt_embedding"):
            alt = lookup(actions(name), q)
            summary[name + "_wins"] = int((alt > win).sum())
            summary[name + "_losses"] = int((alt < win).sum())
        aggregates.append(summary)
        if seed != c["seeds"][0]:
            continue
        candidates = [
            ("largest avoidable cost", waste > 0, waste),
            ("costly failure", missed, paid),
            ("short cheap miss", (lengths <= low) & (a == 0) & missed, -lengths),
            ("long upgrade", (lengths >= high) & good_cheaper, lengths),
            ("embedding wins", lookup(actions("lr_embedding"), q) > win, paid),
            ("length wins", lookup(length, q) > win, paid),
            ("missed success", missed, paid),
        ]
        seen = set()
        for case, mask, priority in candidates:
            for i in np.argsort(-priority, kind="stable"):
                if i in seen or not mask[i]:
                    continue
                seen.add(i)
                j = test[i]
                other = int(substitute[i] if case == "largest avoidable cost" else best[i])
                examples.append(
                    dict(
                        case=case,
                        hash=d.meta.iloc[j].qid[:12],
                        task=d.meta.iloc[j].task_name,
                        selected=list(c["models"])[a[i]],
                        alternative=list(c["models"])[other],
                        tokens=int(lengths[i]),
                        digit_count=int(x["text"][j, names.index("c_digit_count")]),
                        questions=int(x["text"][j, names.index("c_question_marks")]),
                        chosen_tokens=d.tokens[j, a[i]],
                        alternative_tokens=d.tokens[j, other],
                        original_usd=paid[i],
                        delta_usd=expense[i, other] - paid[i],
                        original_success=win[i],
                        delta_success=q[i, other] - win[i],
                    )
                )
                break
    pd.DataFrame(conditional).to_csv(out / "zero_output_diagnostic.csv", index=False)
    dump(out / "errors.json", {"per_seed": aggregates, "examples_first_seed": examples})
