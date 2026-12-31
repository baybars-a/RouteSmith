import pandas as pd
import pytest

from data.xroutebench import validate


def rows():
    return pd.DataFrame(
        dict(
            query=["q", "q"],
            metric="GSM8K",
            task_name="math",
            embedding_id=1,
            model_name=["a", "b"],
            input_tokens=2,
            output_tokens=3,
            token_num=5,
            performance=[1.0, 0.0],
            response_time=0.8,
        )
    )


def test_missing_and_duplicate_outcomes():
    d = rows()
    assert validate(d, ["a", "b", "c"])["missing"]["c"] == 1
    assert validate(pd.concat([d, d.assign(embedding_id=2)]), ["a", "b"])["duplicate_questions"] == 1
    with pytest.raises(ValueError, match="Duplicate"):
        validate(pd.concat([d, d]), ["a", "b"])


@pytest.mark.parametrize(
    "col,value",
    [
        ("model_name", "z"),
        ("performance", 1.1),
        ("response_time", -1),
        ("input_tokens", -1),
        ("token_num", 6),
        ("query", None),
    ],
)
def test_bad_data(col, value):
    d = rows()
    d[col] = value
    with pytest.raises(ValueError):
        validate(d, ["a", "b"])
