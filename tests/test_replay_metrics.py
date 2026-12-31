import pandas as pd
import pytest

from analysis.replay_mixtures import fixed_comparison
from analysis.replay_results import table


def test_cost_quality_macro_and_pairs(tmp_path):
    def record(q, c):
        return dict(q=[q, q], bill=[[c] * 3] * 2, latency=[[1.0] * 3] * 2, mix=[[0.5, 0.5]] * 2, cap=2)

    rows = {
        ("25%", "cheapest"): record([0, 0, 0], 1),
        ("25%", "premium"): record([1, 1, 1], 3),
        ("25%", "lr_text"): record([1, 1, 0], 2),
    }
    meta = pd.DataFrame(dict(cluster=[1, 2, 3], task_name=["a", "a", "b"], metric="GSM8K"))
    c = dict(bootstrap=100, split_seed=42, seeds=[1, 2], primary=0.25, targets=[0.25], models=[1, 2])
    frame, tasks, comparison, seeds = table(rows, meta, c)
    r = frame.set_index("strategy").loc["lr_text"]
    assert r.quality == pytest.approx(2 / 3) and r.macro == 0.5 and r.usd_success == 3
    assert comparison["25%"]["premium"]["usd_per_1000"] == -1000
    assert r.total_usd == 6 and r.deviation_1k == 0
    fixed_comparison(rows, meta, c, tmp_path)
    result = pd.read_csv(tmp_path / "fixed_comparison.csv").set_index("strategy")
    assert result.loc["lr_text", "matched_quality_gain"] == pytest.approx(1 / 6)
    assert len(tasks) == 6 and len(seeds) == 6
