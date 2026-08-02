"""Figures. The Pareto curve is the deliverable; everything else supports it.

    python analysis/plots.py     # regenerates every figure into results/figures/

Kept as a module rather than living inside the notebooks so that the figures in
results/figures/ are reproducible by a script, not by remembering to re-run
cells in the right order.

Plot conventions, chosen so the figures can be read without the caption:
* Cost reduction on x, quality retention on y. Up and to the right is better.
* The always-large baseline is a horizontal line at 100% quality / 0% cost
  saved; the always-small baseline is the left-hand end of every curve.
* The oracle is drawn as the achievable ceiling. It is not a competitor -- it is
  the answer to "how much of the remaining headroom is router error rather than
  small-model incapability", which is the question that decides whether to
  invest in a better router or a better small model.
* Quality retention above 100% is not clipped. It is real and it is the most
  interesting region of the plot (see evaluation/system_metrics.py).
"""

from __future__ import annotations

import json
import sys as _sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIGURES = _ROOT / "results" / "figures"

# Interpretable routers warm, embedding (control) routers cool, references grey.
COLORS = {
    "logreg_interpretable": "#d1495b",
    "gbt_interpretable": "#edae49",
    "logreg_embeddings": "#00798c",
    "gbt_embeddings": "#30638e",
    "gbt_combined": "#7b2cbf",
    "oracle": "#2b2d42",
    "random": "#adb5bd",
    "length_only": "#8d99ae",
}
STYLE = {"oracle": "--", "random": ":", "length_only": "-."}


def _apply_style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.grid(alpha=0.25, linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)


def _curves(report: dict[str, Any]) -> dict[str, dict[str, list[float]]]:
    out = {}
    for bucket in ("routers", "references"):
        for name, entry in report.get(bucket, {}).items():
            curve = entry.get("system_binary", {}).get("curve")
            if curve:
                out[name] = curve
    return out


# ---------------------------------------------------------------------- #
def pareto_curve(report: dict[str, Any], path: Path | None = None):
    """THE figure: cost reduction vs. quality retention across all thresholds."""
    fig, ax = plt.subplots(figsize=(9, 6))
    curves = _curves(report)

    for name, c in curves.items():
        x = np.asarray(c["cost_reduction"]) * 100
        y = np.asarray(c["quality_retention"]) * 100
        order = np.argsort(x)
        ax.plot(
            x[order], y[order],
            label=name.replace("_", " "),
            color=COLORS.get(name, "#666"),
            linestyle=STYLE.get(name, "-"),
            linewidth=2.4 if name in ("logreg_interpretable", "gbt_interpretable") else 1.6,
            alpha=0.95 if "interpretable" in name else 0.8,
            zorder=3 if "interpretable" in name else 2,
        )

    ax.axhline(100, color="#2b2d42", linewidth=1.0, linestyle="-", alpha=0.5)
    ax.text(
        0.5, 100.4, "always-large baseline (100% quality, 0% saved)",
        fontsize=8, color="#2b2d42", va="bottom",
    )

    # Mark the recommended operating point on the primary router.
    rec = (
        report.get("routers", {})
        .get("logreg_interpretable", {})
        .get("system_binary", {})
        .get("recommended", {})
    )
    if rec.get("found"):
        ax.scatter(
            [rec["cost_reduction"] * 100], [rec["quality_retention"] * 100],
            s=140, marker="*", color=COLORS["logreg_interpretable"],
            edgecolor="white", linewidth=1.2, zorder=5,
            label=f"recommended (t={rec['threshold']:.2f})",
        )

    _apply_style(
        ax,
        "Cost-quality Pareto frontier: routed system vs. always-large",
        "Cost reduction vs. always-large (%)",
        "Quality retention vs. always-large (%)",
    )
    ax.legend(fontsize=8.5, loc="lower left", framealpha=0.95)
    fig.tight_layout()
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=200)
    return fig


def pgr_vs_calls(report: dict[str, Any], path: Path | None = None):
    """RouteLLM's native view: PGR against fraction of calls to the large model.

    Drawn in the same axes RouteLLM reports so our curve can be laid next to
    theirs without rescaling. The CPT(50%) markers are the number they quote.
    """
    fig, ax = plt.subplots(figsize=(9, 6))
    for name, c in _curves(report).items():
        x = np.asarray(c["frac_large"]) * 100
        y = np.asarray(c["pgr"])
        order = np.argsort(x)
        ax.plot(
            x[order], y[order], label=name.replace("_", " "),
            color=COLORS.get(name, "#666"), linestyle=STYLE.get(name, "-"),
            linewidth=2.4 if "interpretable" in name else 1.6,
        )
    ax.axhline(1.0, color="#2b2d42", linewidth=1.0, alpha=0.5)
    ax.axhline(0.5, color="#adb5bd", linewidth=0.8, linestyle=":")
    ax.text(1, 0.52, "PGR = 0.5 (CPT(50%) is read off here)", fontsize=8, color="#666")
    _apply_style(
        ax,
        "Performance Gap Recovered vs. calls to the large model",
        "Calls routed to the large model (%)",
        "PGR  (0 = always-small, 1 = always-large)",
    )
    ax.legend(fontsize=8.5, loc="lower right", framealpha=0.95)
    fig.tight_layout()
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=200)
    return fig


def failure_rate_curve(report: dict[str, Any], path: Path | None = None):
    """The number the buyer asks about: share of all traffic answered badly."""
    fig, ax = plt.subplots(figsize=(9, 6))
    for name, c in _curves(report).items():
        if name in ("random", "oracle"):
            continue
        x = np.asarray(c["cost_reduction"]) * 100
        y = np.asarray(c["failure_rate"]) * 100
        order = np.argsort(x)
        ax.plot(
            x[order], y[order], label=name.replace("_", " "),
            color=COLORS.get(name, "#666"), linestyle=STYLE.get(name, "-"),
            linewidth=2.2 if "interpretable" in name else 1.5,
        )
    _apply_style(
        ax,
        "Failure rate: queries routed small AND answered unacceptably",
        "Cost reduction vs. always-large (%)",
        "Share of ALL queries answered badly (%)",
    )
    ax.legend(fontsize=8.5, loc="upper left", framealpha=0.95)
    fig.tight_layout()
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=200)
    return fig


def apgr_bars(report: dict[str, Any], path: Path | None = None):
    """One-glance router comparison, with the reference bounds drawn in."""
    rows = []
    for bucket in ("routers", "references"):
        for name, entry in report.get(bucket, {}).items():
            a = entry.get("system_binary", {}).get("apgr")
            if a is not None and a == a:
                rows.append((name, a, bucket))
    rows.sort(key=lambda r: r[1])

    fig, ax = plt.subplots(figsize=(9, max(4, 0.5 * len(rows))))
    names = [r[0].replace("_", " ") for r in rows]
    vals = [r[1] for r in rows]
    colors = [COLORS.get(r[0], "#666") for r in rows]
    bars = ax.barh(names, vals, color=colors, alpha=0.9)
    for bar, v in zip(bars, vals):
        ax.text(v + 0.005, bar.get_y() + bar.get_height() / 2, f"{v:.3f}",
                va="center", fontsize=9)
    _apply_style(ax, "Average Performance Gap Recovered (APGR)", "APGR", "")
    ax.set_xlim(0, max(vals) * 1.15)
    fig.tight_layout()
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=200)
    return fig


def feature_importance_bars(importance: dict[str, Any], path: Path | None = None):
    """Signed logistic-regression coefficients — the interpretability payoff."""
    coefs = importance.get("logreg_coefficients")
    if not isinstance(coefs, list) or not coefs:
        return None
    coefs = list(reversed(coefs[:18]))
    fig, ax = plt.subplots(figsize=(9, max(4, 0.42 * len(coefs))))
    vals = [c["coefficient"] for c in coefs]
    names = [c["feature"] for c in coefs]
    colors = ["#00798c" if v > 0 else "#d1495b" for v in vals]
    ax.barh(names, vals, color=colors, alpha=0.9)
    ax.axvline(0, color="#333", linewidth=1)
    _apply_style(
        ax,
        "What pushes the router toward the cheap model (standardized coefficients)",
        "Log-odds change per standard deviation  (>0 favours SMALL, <0 favours LARGE)",
        "",
    )
    fig.tight_layout()
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=200)
    return fig


def ablation_bars(importance: dict[str, Any], path: Path | None = None):
    """What each feature family is worth, in APGR."""
    abl = (importance.get("ablation") or {}).get("leave_one_group_out")
    if not abl:
        return None
    fig, ax = plt.subplots(figsize=(8, 4.5))
    names = [f"without {d['removed_group']}" for d in abl]
    vals = [d["apgr_delta"] for d in abl]
    ax.barh(names, vals, color=["#d1495b" if v < 0 else "#adb5bd" for v in vals], alpha=0.9)
    ax.axvline(0, color="#333", linewidth=1)
    _apply_style(
        ax,
        "Ablation: APGR lost when a feature family is removed",
        "Change in APGR (negative = the family was doing work)",
        "",
    )
    fig.tight_layout()
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=200)
    return fig


# ---------------------------------------------------------------------- #
def regenerate_all(
    comparison: Path | None = None,
    importance: Path | None = None,
    figures: Path | None = None,
) -> list[Path]:
    comparison = Path(comparison or _ROOT / "results" / "router_comparison.json")
    importance = Path(importance or _ROOT / "results" / "feature_importance.json")
    figures = Path(figures or FIGURES)

    if not comparison.exists():
        raise SystemExit(f"{comparison} not found — run models/train.py first.")
    report = json.loads(comparison.read_text(encoding="utf-8"))

    written = []
    for fn, fname in (
        (pareto_curve, "pareto_curve.png"),
        (pgr_vs_calls, "pgr_vs_calls.png"),
        (failure_rate_curve, "failure_rate.png"),
        (apgr_bars, "apgr_comparison.png"),
    ):
        p = figures / fname
        fn(report, p)
        plt.close("all")
        written.append(p)

    if importance.exists():
        imp = json.loads(importance.read_text(encoding="utf-8"))
        for fn, fname in (
            (feature_importance_bars, "feature_coefficients.png"),
            (ablation_bars, "ablation.png"),
        ):
            p = figures / fname
            if fn(imp, p) is not None:
                written.append(p)
            plt.close("all")
    return written


if __name__ == "__main__":
    for p in regenerate_all():
        print(f"wrote {p}")
