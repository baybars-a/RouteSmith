"""Benchmark loaders. All emit `data.schema.RoutingExample`."""

from data.loaders.arena_hard import ArenaHardLoader
from data.loaders.base import BenchmarkLoader, dedupe, stratified_sample
from data.loaders.mbpp import MBPPLoader
from data.loaders.mmlu import MMLULoader

#: Registry consumed by scripts/build_dataset.py
LOADERS: dict[str, type[BenchmarkLoader]] = {
    "mmlu": MMLULoader,
    "mbpp": MBPPLoader,
    "arena_hard": ArenaHardLoader,
}

__all__ = [
    "ArenaHardLoader",
    "BenchmarkLoader",
    "LOADERS",
    "MBPPLoader",
    "MMLULoader",
    "dedupe",
    "stratified_sample",
]
