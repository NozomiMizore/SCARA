"""Check the evaluator package versions without running inference."""

import json
from importlib import metadata
from pathlib import Path


def check(expected):
    actual = {"versions": {key: metadata.version(key) for key in expected["versions"]}}
    if actual != expected:
        raise RuntimeError(f"Evaluator differs from the paper runtime: {actual}")
    print("Evaluator package versions match the benchmark configuration.")


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "configs/evaluation-runtime.json"
    check(json.loads(path.read_text()))
