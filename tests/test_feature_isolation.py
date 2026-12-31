import numpy as np
import pytest

from data.xroutebench import user_text
from features.extract import FeatureExtractor, extract_many
from features.replay import matrices


@pytest.mark.parametrize(
    "key",
    "response ground_truth task_id output_tokens performance response_time cost task_name input_tokens".split(),
)
def test_no_record_inputs(tmp_path, key):
    with pytest.raises(TypeError):
        matrices([{"query": "x", key: 1}], tmp_path, "", "")


def test_original_features_preserved():
    prompts = ["x?", "How many 40,000?", "list the steps"]
    fx = FeatureExtractor(use_tokenizer=False)
    x, names = extract_many(prompts, fx)
    assert len(names) == 67
    for p, row in zip(prompts, x):
        np.testing.assert_array_equal(row, [fx.extract(p)[n] for n in names])
    assert user_text("[System Instruction] MMLU [User Query] hello") == "hello"
