import pandas as pd
import pytest

from data.xroutebench import assert_isolated, partition


def test_near_and_exact_overlap_removes_train_only():
    prompts = ["A sentence with a small difference at the very end " * 4 + s for s in ("x", "y", "x")]
    d = pd.DataFrame(
        {
            "qid": range(23),
            "query": prompts + [str(i) for i in range(20)],
            "split": ["test"] + ["train"] * 22,
        }
    )
    split = partition(d, {"split_seed": 3, "near": 0.9})
    assert split.split.tolist()[:3] == ["test", "excluded", "excluded"]
    assert set(split.split) == {"test", "excluded", "train", "validation"}


@pytest.mark.parametrize("field", ["cluster", "qid", "prompt"])
def test_group_must_not_cross_splits(field):
    d = pd.DataFrame(
        {
            "qid": [1, 2, 3],
            "cluster": [1, 2, 3],
            "prompt": ["a", "b", "c"],
            "split": ["train", "validation", "test"],
        }
    )
    d[field] = d[field].iloc[0]
    with pytest.raises(ValueError, match="Cross-split"):
        assert_isolated(d)
