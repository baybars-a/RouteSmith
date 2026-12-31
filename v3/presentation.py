"""Compact aggregate outputs. The descriptive diagnostic is never a control input."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def publish_local(out):
    contrasts = pd.read_csv(out / "paired.csv", keep_default_na=False)
    metrics = pd.read_csv(out / "metrics.csv", keep_default_na=False)
    diagnostic = pd.read_csv(out / "diagnostic.csv")
    selected = contrasts.query("order=='shuffled' and excluded=='none' and target=='25%'")
    controller = metrics.query(
        "order=='shuffled' and excluded=='none' and target=='25%' and breakdown=='all' and policy=='controller'"
    )
    decision = controller[
        [
            "deadline",
            "cap_1k",
            "on_time",
            "eventual",
            "usd_1k",
            "peak_excess_usd",
            "p95_s",
            "attempts",
        ]
    ].copy()
    for name in ("failure67", "gain4", "full_retry"):
        rows = selected[selected.control == name].set_index("deadline")
        for field in ("on_time", "on_time_lo", "on_time_hi", "usd_1k"):
            decision["minus_" + name + "_" + field] = decision.deadline.map(rows[field])
    decision.to_csv(out / "decision.csv", index=False, float_format="%.15g")
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.2), sharey=True)
    ink = "#172e41"
    fig.subplots_adjust(left=0.075, right=0.975, bottom=0.22, top=0.73, wspace=0.11)
    fig.text(
        0.075,
        0.905,
        "How many more requests earn full credit on time?",
        size=18,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.075,
        0.835,
        "Exploratory historical replay    /    3,729 requests    /    25% validation gap    /    Pointwise 95% intervals",
        size=10,
        color="#46596c",
    )
    for ax, title in zip(
        axes, ["Controller on shuffled arrivals", "Retrospective equal-spend comparison"]
    ):
        ax.set_title(title, fontsize=11, loc="left", pad=12, weight="bold", color=ink)
        ax.axhline(0, color=ink, lw=1.3)
        ax.set_xticks(range(5), ["5 s", "8 s", "10 s", "12 s", "No limit"])
        ax.set_xlim(-0.5, 4.5)
        ax.set_ylim(-6, 6.5)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=9, pad=7, colors=ink)
        ax.grid(axis="y", color="#dee5ea", lw=0.7)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("On-time difference (percentage points)", color=ink, fontsize=10)

    def points(ax, mid, low, high, offset, color, label, marker):
        y = np.array(mid) * 100
        err = np.array([y - np.array(low) * 100, np.array(high) * 100 - y])
        ax.errorbar(
            np.arange(5) + offset,
            y,
            yerr=err,
            linestyle="none",
            capsize=3,
            elinewidth=1.5,
            color=color,
            marker=marker,
            ms=6,
            label=label,
        )

    for name, offset, color, label, marker in [
        ("gain4", -0.1, "#006a79", "vs. four-count gain", "o"),
        ("full_retry", 0.1, "#b34512", "vs. every blank", "s"),
    ]:
        r = selected[selected.control == name]
        points(axes[0], r.on_time, r.on_time_lo, r.on_time_hi, offset, color, label, marker)
    points(
        axes[1],
        diagnostic.delta,
        diagnostic.lo,
        diagnostic.hi,
        0,
        "#66509e",
        "Matched retry minus paired tree",
        "D",
    )
    for ax in axes:
        ax.legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.13), frameon=False, ncol=2, fontsize=9
        )
    fig.savefig(out / "deadlines.png", dpi=160)
    plt.close(fig)
