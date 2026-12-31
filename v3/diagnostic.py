"""Post-hoc only. No outputs from here are read by any router."""

import numpy as np
import pandas as pd
from evaluation.statistical_analysis import weights
from v3.inputs import C, TRACES, deadlines, interval, panel


def matching_share(extra, increment):
    p = np.divide(
        extra, increment, out=np.full_like(extra, np.nan, dtype=float), where=increment > 0
    )
    return np.where((p >= 0) & (p <= 1), p, np.nan)


def diagnostic():
    meta, y, b, t, z = panel()
    with np.load(TRACES / "standard.npz") as paths:
        tree = paths["25%_failure67"][:, :, 0].mean(0)
    w = weights(meta.cluster.to_numpy(), C["draws"], C["seed"])

    def draws(x):
        return np.r_[x.mean(), w @ x]

    share = matching_share(draws(tree * (b[:, 1] - b[:, 0])), draws(z * b[:, 1]))
    valid = np.isfinite(share)
    rows = []
    for label, D in deadlines():
        cheap = y[:, 0] * (t[:, 0] <= D)
        premium = y[:, 1] * (t[:, 1] <= D)
        late_path = y[:, 1] * (t.sum(axis=1) <= D)
        direct = draws(cheap + tree * (premium - cheap))
        retry = draws(cheap) + share * draws(z * (late_path - cheap))
        delta = retry - direct
        row = dict(
            deadline=label,
            tree=direct[0],
            matched_retry=retry[0],
            delta=delta[0],
            usd_1k=(b[:, 0] + tree * (b[:, 1] - b[:, 0])).mean() * 1000,
            share=share[0],
            valid_draws=valid[1:].sum(),
            supported=valid[0],
            full_retry_recovered=int((z * late_path).sum()),
        )
        if valid.all():
            row["lo"], row["hi"] = interval(delta[1:])
        rows.append(row)
    return pd.DataFrame(rows)
