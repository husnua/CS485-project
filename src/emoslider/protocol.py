"""Frozen evaluation protocol (configs/test_protocol.yaml, DECISIONS.md D12)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL = REPO_ROOT / "configs" / "test_protocol.yaml"


@dataclass(frozen=True)
class Cell:
    age: int
    gender: str


def load_protocol(path: str | Path = DEFAULT_PROTOCOL) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def seeds(protocol: dict, split: str, limit: int | None = None) -> list[int]:
    """Seeds of a split: 'pilot', 'test', 'validation'. `limit` takes the first n (smoke tests)."""
    if split == "train":
        raise ValueError("train seeds are open-ended; use train_seeds()")
    s = protocol["seeds"][split]
    out = list(s) if isinstance(s, list) else list(range(s["start"], s["start"] + s["count"]))
    return out[:limit] if limit else out


def train_seeds(protocol: dict, n: int) -> list[int]:
    return list(range(protocol["seeds"]["train"]["start"], protocol["seeds"]["train"]["start"] + n))


def cells(protocol: dict) -> list[Cell]:
    return [Cell(a, g) for a in protocol["ages"] for g in protocol["genders"]]


def prompt(protocol: dict, age: int, gender: str, emotion: str) -> str:
    """Pilot prompt. emotion is the word put before 'facial expression' (e.g. 'neutral', 'angry', 'calm')."""
    return " ".join(protocol["prompt_template"].split()).format(age=age, gender=gender, emotion=emotion)
