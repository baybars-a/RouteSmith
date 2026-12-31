"""Regenerate the offline research figures and table from public aggregates only."""

from __future__ import annotations

import json

import matplotlib
from _bootstrap import ROOT

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

OUT = ROOT / "results/xroutebench"
INK = "#192b40"
MUTED = "#52657a"
BLUE = "#17659a"
TEAL = "#007c70"
GOLD = "#be6110"
RED = "#b83b56"
VIOLET = "#7353a6"
PALETTE = {
    "lr_text": TEAL,
    "gbt_text": "#59a48a",
    "lr_simple": GOLD,
    "length": VIOLET,
    "lr_embedding": BLUE,
    "gbt_embedding": "#649bd2",
    "gbt_combined": RED,
    "uniform": MUTED,
    "matched_mix": "#8e657a",
    "oracle": INK,
    "premium": "#67556a",
}
LABEL = {
    "lr_text": "67 features · LR",
    "gbt_text": "67 features · trees",
    "lr_simple": "Four counts · LR",
    "length": "Token threshold",
    "lr_embedding": "MiniLM · LR",
    "gbt_embedding": "MiniLM · trees",
    "gbt_combined": "Combined · trees",
    "cheapest": "Cheapest",
    "premium": "Premium",
    "best_fixed": "Validation best",
    "matched_mix": "Shuffled mix",
    "oracle": "Oracle (hindsight)",
    "uniform": "Uniform",
}
FOCUS = ["lr_text", "lr_simple", "length", "lr_embedding", "paired_gbt_text"]
plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": INK,
        "axes.edgecolor": "#c9d1dc",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.axisbelow": True,
        "grid.color": "#dfe6ee",
        "grid.linewidth": 0.7,
        "legend.frameon": False,
        "svg.fonttype": "none",
        "svg.hashsalt": "routesmith",
        "font.family": "DejaVu Sans",
    }
)


def label(name: str) -> str:
    base = name.removeprefix("paired_")
    return ("Pair · " if base != name else "") + LABEL.get(base, base.replace("_", " "))


def color(name: str) -> str:
    return PALETTE.get(name.removeprefix("paired_"), MUTED)


def canvas(title: str, sub: str, height=5.3):
    fig, ax = plt.subplots(figsize=(9.4, height), layout="constrained")
    ax.set_title(title + "\n", loc="left", fontsize=15, fontweight="bold", pad=12)
    ax.text(0, 1.025, sub, transform=ax.transAxes, va="bottom", color=MUTED, fontsize=9)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.grid(axis="x")
    return fig, ax


def save(fig, name):
    folder = OUT / "figures"
    folder.mkdir(exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(
            folder / f"{name}.{ext}",
            dpi=240,
            bbox_inches="tight",
            pad_inches=0.14,
            metadata={"Date": None} if ext == "svg" else {},
        )
    plt.close(fig)


def dots(data, title, sub, k, lo, hi, unit, name, log=False):
    fig, ax = canvas(title, sub, 1.9 + 0.32 * len(data))
    g = data.sort_values(k)
    for i, (key, r) in enumerate(g.iterrows()):
        ax.plot([r[lo], r[hi]], [i, i], color=color(key), lw=2)
        ax.scatter(r[k], i, s=36, color=color(key), zorder=3)
    ax.set_yticks(range(len(g)), [label(n) for n in g.index])
    if log:
        ax.set_xscale("log")
    else:
        ax.set_xlim(left=0)
    ax.set_xlabel(unit)
    save(fig, name)


def render():
    def read(name):
        return pd.read_csv(OUT / f"{name}.csv")

    info = json.loads((OUT / "experiment_manifest.json").read_text())
    config = info["config"]
    models = list(config["models"])
    target = f"{config['primary']:.0%}"
    for i in range(1, len(models) - 1):
        LABEL[f"fixed_{i}"] = models[i].split("-")[0].title() + " fixed"
    m = read("metrics").set_index("strategy")
    b = read("budget_results")
    n = int(m.n.iloc[0])
    nseed = len(config["seeds"])
    sub = f"Historical replay   /   {n:,} test prompts   /   {nseed} seeds"
    note = sub + f"   /   {target} validation gap   /   95% cluster intervals"
    fig, ax = canvas(
        "Quality and realized inference spend",
        sub + "   /   each point is a frozen policy   /   hindsight excluded",
    )
    eligible = b[~b.strategy.isin(["oracle", "matched_mix"])]
    other = eligible[~eligible.strategy.isin(FOCUS)]
    ax.scatter(
        other.usd_1k, other.quality * 100, color="#9baabb", s=28, label="Other policies", alpha=0.8
    )
    front = eligible[eligible.frontier].sort_values("usd_1k")
    endpoints = m.loc[["cheapest", "premium"]]
    ax.plot(
        endpoints.usd_1k, endpoints.quality * 100, ls="--", color=RED, label="Random fixed mix", lw=1.6
    )
    ax.step(front.usd_1k, front.quality * 100, where="post", color=INK, lw=1.4, label="Best under cap")
    for name in FOCUS:
        g = b[b.strategy == name]
        ax.scatter(
            g.usd_1k,
            g.quality * 100,
            color=color(name),
            s=44,
            label=label(name),
            edgecolor="white",
            linewidth=0.6,
            zorder=3,
        )
    ax.set(xlabel="Estimated USD per 1,000 requests", ylabel="Full credit (%)")
    ax.grid(axis="y")
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    save(fig, "pareto")

    fig, ax = canvas(
        "Full credit under shared validation targets",
        sub + "   /   95% cluster intervals   /   actual test bills vary",
    )
    for j, name in enumerate(FOCUS):
        g = b[(b.strategy == name) & b.cap_1k.notna()]
        xx = np.arange(len(g)) + (j - 2) * 0.125
        ax.vlines(xx, g.q_lo * 100, g.q_hi * 100, color=color(name), alpha=0.7, lw=1.7)
        ax.scatter(xx, g.quality * 100, color=color(name), label=label(name), s=30, zorder=3)
    ax.set_xticks(range(len(g)), [f"{r.target}\n${r.cap_1k:.3f}" for r in g.itertuples()])
    ax.set(xlabel="Share of validation cost gap  /  target USD per 1,000", ylabel="Full credit (%)")
    ax.grid(axis="y")
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    save(fig, "budgets")
    dots(
        m,
        "Estimated inference cost by policy",
        note,
        "usd_1k",
        "usd_lo",
        "usd_hi",
        "USD per 1,000 requests",
        "cost",
    )
    dots(
        m,
        "Recorded response time for selected calls",
        note,
        "historical_seconds",
        "seconds_lo",
        "seconds_hi",
        "Mean historical seconds per request",
        "latency",
    )
    fig, ax = canvas(
        "Which models received the requests?",
        sub + f"   /   {target} target   /   shares averaged across seeds",
        7.8,
    )
    g = m.sort_values("usd_1k", ascending=False)
    left = np.zeros(len(g))
    for j, model in enumerate(models):
        v = g[f"share_{j}"].to_numpy()
        ax.barh(
            np.arange(len(g)),
            v,
            left=left,
            label=model,
            color=[TEAL, GOLD, BLUE, VIOLET, RED][j],
            height=0.7,
        )
        left += v
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_yticks(range(len(g)), [label(k) for k in g.index])
    ax.set(xlim=(0, 1), xlabel="Share of test requests")
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.09), fontsize=9)
    save(fig, "allocation")

    tasks = read("per_task_metrics")
    wide = tasks.pivot(index=["task", "n"], columns="strategy", values="quality")[
        FOCUS + ["best_fixed"]
    ]
    fig, ax = canvas(
        "Full credit by task", sub + f"   /   {target} target   /   cells show percentages", 6.6
    )
    ax.grid(False)
    im = ax.imshow(wide.values * 100, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for i, row in enumerate(wide.values):
        for j, v in enumerate(row):
            ax.text(
                j, i, f"{100 * v:.1f}", ha="center", va="center", color="white" if v > 0.57 else INK
            )
    ax.set_yticks(range(len(wide)), [f"{k}  ({v})" for k, v in wide.index])
    ax.set_xticks(
        range(len(wide.columns)), [label(k).replace(" · ", "\n") for k in wide.columns], fontsize=9
    )
    fig.colorbar(im, ax=ax, shrink=0.8, label="Full credit (%)")
    save(fig, "tasks")
    hold = read("generalization")
    g = hold[hold.strategy == "lr_text"].sort_values(["field", "delta_quality"])
    fig, ax = canvas(
        "What changes when training omits the task?",
        f"67 features · LR   /   {nseed} seeds   /   paired 95% cluster intervals   /   caps recalibrated without held-out data",
        7.8,
    )
    ax.axvline(0, color=INK, lw=1)
    for i, r in enumerate(g.itertuples()):
        col = TEAL if r.field == "family" else BLUE
        ax.plot(np.array([r.dq_lo, r.dq_hi]) * 100, [i, i], lw=2, color=col)
        ax.scatter(r.delta_quality * 100, i, color=col, zorder=3)
    ax.set_yticks(
        range(len(g)),
        [
            ("Family · " if r.field == "family" else "") + f"{r.held_out}  ({r.n})"
            for r in g.itertuples()
        ],
    )
    ax.set_xlabel("Withheld minus standard full credit (percentage points)")
    save(fig, "transfer")
    g = read("ablation_results").sort_values("delta_quality")
    fig, ax = canvas(
        "Feature groups and routing quality",
        sub + "   /   paired 95% intervals   /   realized spend varies",
    )
    ax.axvline(0, color=INK, lw=1)
    for i, r in enumerate(g.itertuples()):
        col = TEAL if r.strategy == "lr_text" else BLUE
        ax.plot(np.array([r.dq_lo, r.dq_hi]) * 100, [i, i], color=col, lw=2)
        ax.scatter(r.delta_quality * 100, i, color=col, zorder=3)
    ax.set_yticks(range(len(g)), [f"{label(r.strategy)}  ({r.features})" for r in g.itertuples()])
    ax.set_xlabel("Ablation minus all 67 features (percentage points of full credit)")
    save(fig, "ablation")
    g = read("importance").head(12).iloc[::-1]
    fig, ax = canvas(
        "Which features influence validation predictions?",
        f"Validation only   /   {info['partitions']['validation']['n']} prompts   /   five permutations per feature and seed   /   ±1 seed SD",
    )
    ax.barh(
        range(len(g)),
        1000 * g.validation_mse_increase,
        xerr=1000 * g.seed_sd,
        color=TEAL,
        ecolor=INK,
        height=0.6,
    )
    ax.set_yticks(range(len(g)), g.feature)
    ax.set_xlabel("Increase in mean squared score error (× 10⁻³)")
    save(fig, "importance")
    g = read("permutations")
    g = g[g.target == target]
    fig, ax = canvas(
        "Do the individual assignments help?",
        sub + f"   /   {len(g):,} within-seed shuffles   /   exact model counts preserved",
    )
    ax.hist(g.quality * 100, bins=24, color="#95aabd", label="Shuffled full credit", edgecolor="white")
    ax.axvline(100 * m.loc["lr_text", "quality"], lw=2.5, color=TEAL, label="67 features · LR mean")
    ax.set(xlabel="Full credit (%)", ylabel="Number of permutations")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    save(fig, "shuffles")
    o = read("overhead").set_index("strategy")
    dots(
        o,
        "Warm routing time on CPU",
        f"Local measurement   /   {o.n.iloc[0]} single requests per path   /   median and 5th–95th percentiles   /   uncached",
        "total_p50_ms",
        "total_p05_ms",
        "total_p95_ms",
        "Milliseconds per decision (log scale)",
        "overhead",
        True,
    )
    g = read("sensitivity")
    fig, ax = canvas(
        "Sensitivity to premium token rates",
        f"Hypothetical repricing   /   {n:,} test prompts   /   same dollar cap   /   95% cluster intervals",
    )
    for name in FOCUS:
        h = g[g.strategy == name]
        ax.plot(h.premium_multiplier, h.usd_1k, marker="o", color=color(name), label=label(name))
        ax.fill_between(h.premium_multiplier, h.usd_lo, h.usd_hi, color=color(name), alpha=0.11)
    ax.axhline(m.cap_1k.iloc[0], color=INK, ls="--", label="Target", lw=1)
    ax.set_xticks([0.5, 1, 2], ["0.5×", "1× historical", "2×"])
    ax.set(xlabel="Premium price multiplier", ylabel="Estimated USD per 1,000 requests", ylim=(0, None))
    ax.grid(axis="y")
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    save(fig, "sensitivity")
    lines = [
        "# Historical offline replay",
        "",
        note,
        "",
        "Fixed policies may exceed the cap. Oracle uses outcomes. Shuffles are a diagnostic. Local timing excludes inference.",
        "",
        "| Strategy | Full credit (95% CI) | USD / 1k | vs premium | CPU p50 ms |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, r in m.iterrows():
        t = f"{o.loc[name, 'total_p50_ms']:.3f}" if name in o.index else "—"
        saving = round(r.saving_vs_premium, 8) + 0.0
        lines.append(
            f"| {label(name)} | {r.quality:.2%} ({r.q_lo:.2%}–{r.q_hi:.2%}) | {r.usd_1k:.5f} | {saving:.1%} | {t} |"
        )
    lines += [
        "",
        "![Frontier](figures/pareto.png)",
        "",
        "[Interpretation and caveats](../../docs/BENCHMARK_RESULTS.md)",
    ]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    render()
