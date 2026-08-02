"""Provider clients shared by the inference runner and the LLM judge.

Lives outside the directory layout in the project spec because two stages
(scripts/run_inference.py and evaluation/judge.py) need identical latency and
token accounting; duplicating it in both would guarantee they drift.
"""

import json
from pathlib import Path
from typing import Any

from llm.client import Completion, LLMClient, MissingCredentials, from_role

CONFIG_PATH = Path(__file__).resolve().parents[1] / "models" / "configs" / "models.json"


def load_config(path: str | Path = CONFIG_PATH) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


__all__ = [
    "Completion",
    "LLMClient",
    "MissingCredentials",
    "from_role",
    "load_config",
    "CONFIG_PATH",
]
