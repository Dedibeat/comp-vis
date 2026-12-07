"""Diagnostic evaluator for realistic-v1 (uses the official judge loader, worker & scorer).

Run from ``lab3/``:
  .venv/bin/python generate/evaluate_realistic.py \
    --data data/synthetic/realistic-v1/pilot --candidate detector.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research.corpus import load_export
from research.runner import evaluate
from research.scoring import release_floors


def evaluate_dataset(data_dir: Path, candidate_path: Path, sandbox: bool = False) -> dict:
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    cv2.setNumThreads(1)
    cases = load_export(data_dir, benchmark="realistic-v1")
    metrics = evaluate(candidate_path.read_bytes(), cases, sandbox=sandbox)
    return {
        "dataset": str(data_dir),
        "candidate": str(candidate_path),
        "release_floor_gaps": release_floors(metrics),
        "metrics": metrics,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/synthetic/realistic-v1/pilot")
    parser.add_argument("--candidate", type=Path, default=ROOT / "detector.py")
    parser.add_argument("--sandbox", action="store_true")
    args = parser.parse_args()
    print(json.dumps(
        evaluate_dataset(args.data.resolve(), args.candidate.resolve(), sandbox=args.sandbox),
        indent=2, sort_keys=True, allow_nan=False,
    ))


if __name__ == "__main__":
    main()
