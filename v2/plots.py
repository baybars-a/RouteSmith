"""Two views of the primary target with explicit retrospective markers."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter, StrMethodFormatter


def draw(out):
    frame = (
        pd.read_csv(out / "metrics.csv")
        .query("target=='25%' and design=='standard' and family=='all'")
        .set_index("policy")
    )
    match = (
        pd.read_csv(out / "matched.csv")
        .query(
            "target=='25%' and design=='standard' and reference=='failure67' and interpolated=='full_retry'"
        )
        .iloc[0]
    )
    points = [
        ("cheap", "GPT-OSS", 0, (9, -1), (9, -1)),
        ("premium", "Cogito", 0, (-9, 3), (9, 1)),
        ("length", "Token length", 0, (-9, -1), (9, -1)),
        ("failure67", "Failure tree · 67", 0, (-22, 13), (10, 2)),
        ("gain4", "Gain · 4", 0, (28, -10), (-22, -5)),
        ("gain67", "Gain · 67", 0, (11, 5), (-10, 7)),
        ("full_retry", "Retry every blank", 1, (10, 0), (-12, -3)),
        ("gain67_retry", "Gain · 67 + retry", 1, (10, 3), (-11, 6)),
        ("matched", "Retry at tree spend", 2, (-10, 0), (-10, 0)),
    ]
    colors = ["#146080", "#BA4A19", "#7948A3"]
    markers = ["o", "s", "D"]
    ink = "#152E42"
    for axis, title in [
        ("usd_1k", "What does recovery cost?"),
        ("p95_s", "How long do slow requests take?"),
    ]:
        cost = axis == "usd_1k"
        fig, ax = plt.subplots(figsize=(9.2, 5.4))
        fig.subplots_adjust(left=0.085, right=0.965, top=0.79, bottom=0.205)
        fig.text(0.084, 0.915, title, weight="bold", size=18, color=ink)
        fig.text(
            0.085,
            0.858,
            "Official test  /  3,729 requests  /  25% validation cost gap  /  Exploratory replay",
            size=10,
            color="#435B6B",
        )
        ax.set(ylim=(0.685, 0.815), xlim=((-0.003, 0.48) if cost else (5.2, 11.7)))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DEE6EC", lw=0.8)
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.xaxis.set_major_formatter(StrMethodFormatter("${x:.2f}" if cost else "{x:.0f} s"))
        ax.tick_params(length=0, pad=6, labelsize=9, colors="#465969")
        ax.spines[:].set_visible(False)
        ax.set_xlabel(
            "Historical USD per 1,000 original requests"
            if cost
            else "Historical p95 seconds per original request",
            labelpad=8,
            color=ink,
        )
        ax.text(0, 1.02, "Full credit", transform=ax.transAxes, color=ink, fontsize=9)
        if cost:
            ax.axvline(frame.loc["cheap", "cap_1k"], ls=":", color="#697B85")
            ax.text(
                frame.loc["cheap", "cap_1k"] + 0.004,
                0.81,
                "Validation target",
                size=8,
                color="#53697A",
            )
            ax.plot(
                [match.usd_1k] * 2,
                [match.ref_quality, match.mix_quality],
                ls="--",
                lw=1.2,
                color=colors[2],
            )
        for policy, label, group, a, b in points:
            x, y = (
                (match.usd_1k if cost else match.mix_p95_s, match.mix_quality)
                if policy == "matched"
                else (frame.loc[policy, axis], frame.loc[policy, "quality"])
            )
            dx, dy = a if cost else b
            ax.scatter(
                x,
                y,
                s=68,
                marker=markers[group],
                zorder=3,
                facecolor="white" if group == 2 else colors[group],
                edgecolor=colors[group] if group == 2 else "white",
                lw=1.6,
            )
            ax.annotate(
                label,
                (x, y),
                xytext=(dx, dy),
                textcoords="offset points",
                va="center",
                ha="right" if dx < 0 else "left",
                size=9,
                color=ink,
                arrowprops=dict(arrowstyle="-", color="#92A6B1") if abs(dx) > 18 else None,
            )
        handles = [
            Line2D(
                [0],
                [0],
                lw=0,
                marker=m,
                markerfacecolor="white" if i == 2 else col,
                markeredgecolor=col,
                markersize=7,
                label=name,
            )
            for i, (m, col, name) in enumerate(
                zip(markers, colors, ["One call", "Up to two calls", "Retrospective cost match"])
            )
        ]
        fig.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.015),
            frameon=False,
            ncol=3,
            fontsize=9,
            labelcolor=ink,
        )
        fig.savefig(out / ("cost_quality.png" if cost else "latency_quality.png"), dpi=170)
        plt.close(fig)
