"""Check the shape, keys and numeric values of a run against the saved reference."""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TOLERANCE = 1e-9


def compare(actual, expected, path):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise ValueError(f"{path}: different keys")
        return max((compare(actual[k], v, f"{path}.{k}") for k, v in expected.items()), default=0.0)
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError(f"{path}: different list lengths")
        return max(
            (compare(a, b, f"{path}[{i}]") for i, (a, b) in enumerate(zip(actual, expected))),
            default=0.0,
        )
    if type(actual) not in (int, float) or not math.isfinite(actual) or not math.isfinite(expected):
        raise ValueError(f"{path}: expected finite numeric values")
    diff = abs(actual - expected)
    if diff > TOLERANCE:
        raise ValueError(f"{path}: {actual} vs {expected} (absolute difference {diff:.2g})")
    return diff


def main():
    actual = json.loads((ROOT / "results/results.json").read_text(encoding="utf-8"))
    expected = json.loads((ROOT / "reference/results_saved_2026-12-12.json").read_text(encoding="utf-8"))
    try:
        if actual.keys() != expected.keys():
            raise ValueError("Different top-level result blocks")
        for key in expected:
            difference = compare(actual[key], expected[key], key)
            print(f"{key:18s} max |difference| = {difference:.2e}")
    except ValueError as exc:
        raise SystemExit(f"DIFFERENCES FOUND: {exc}") from exc
    print("OK: the run reproduces the saved results")


if __name__ == "__main__":
    main()
