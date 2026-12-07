"""Run from lab3: .venv/bin/python -m research.run --hypothesis 'baseline'."""
import argparse
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import sys

import cv2
import numpy as np
import PIL

from .corpus import ROOT, SUITE_STRESS, SUITES, TEMPLATES, corpus, fingerprint
from .runner import evaluate
from .scoring import DENOMS, EXTENDED_STRESS, STRESS, decide, release_floors


JUDGE_VERSION = "r2"
BASELINE_SHA = "99cf460ad18f94b6dba021afaf8852a3d5e834afcbe1b81101c225c8b890def4"
ROUND_TRIALS = 30
LOGGED_SUITES = ("dev", "dev-full", "dev-r1", "stress-v2", "realistic-pilot", "realistic-full")
DEFAULT_RUN_DIR = {
    "dev": "r2",
    "dev-full": "r2-full",
    "dev-r1": "r1",
    "stress-v2": "stress-v2",
    "realistic-pilot": "realistic-pilot",
    "realistic-full": "realistic-full",
}


def digest(data):
    return sha256(data).hexdigest()


def default_runs_dir(suite):
    return ROOT / "research-runs" / DEFAULT_RUN_DIR.get(suite, suite)


def identity(cases, sandbox, suite="dev"):
    expected = {f"{d}_{s}.jpg" for d in DENOMS for s in ("front", "back")}
    templates = sorted(TEMPLATES.glob("*.jpg"))
    if {p.name for p in templates} != expected:
        raise ValueError("expected exactly the 22 official reference scans")
    protected = [*sorted((ROOT / "research").glob("*.py")), ROOT / "requirements.txt",
                 ROOT / "research/requirements.txt", *templates]
    h = sha256()
    for p in protected:
        h.update(str(p.relative_to(ROOT)).encode() + b"\0" + sha256(p.read_bytes()).digest())
    cpu = next((s.split(":")[-1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                if s.startswith("model name")), platform.machine())
    return {"judge_version": JUDGE_VERSION, "suite": suite, "judge_and_templates": h.hexdigest(),
            "data": fingerprint(cases), "host": platform.node(), "cpu": cpu,
            "core": min(os.sched_getaffinity(0)), "kernel": platform.release(),
            "python": platform.python_version(), "numpy": np.__version__,
            "opencv": cv2.__version__, "pillow": PIL.__version__, "sandbox": sandbox}


def record(path, obj):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, sort_keys=True, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def snapshot(directory, source):
    path = directory / (digest(source) + ".py")
    if not path.exists():
        with path.open("xb") as f:
            f.write(source)
    elif path.read_bytes() != source:
        raise ValueError("candidate archive corrupted")
    return path


def _run_eval(source, cases, sandbox, progress=False):
    if progress:
        return evaluate(source, cases, sandbox, progress=True)
    return evaluate(source, cases, sandbox)


def _deltas(metrics, prior):
    if not prior:
        return None
    out = {
        "score": round(metrics["score"] - prior["score"], 4),
        "p95_ms": round(metrics["p95_ms"] - prior["p95_ms"], 2),
        "p95_ratio": round(metrics["p95_ms"] / max(prior["p95_ms"], 1e-6), 4),
    }
    if "benchmarks" in metrics and "benchmarks" in prior:
        out["benchmarks"] = {
            name: round(metrics["benchmarks"][name]["score"] - prior["benchmarks"][name]["score"], 4)
            for name in prior["benchmarks"] if name in metrics["benchmarks"]
        }
    slices = {}
    for tag in (*STRESS, *EXTENDED_STRESS):
        if tag in metrics.get("slice_f1", {}) and tag in prior.get("slice_f1", {}):
            slices[tag] = round(metrics["slice_f1"][tag] - prior["slice_f1"][tag], 4)
    if slices:
        out["slice_f1"] = slices
    return out


def trial(source, cases, sandbox, prior=None, anchor=None, prior_source=None,
          required_stress=None, progress=False):
    metrics = _run_eval(source, cases, sandbox, progress=progress)
    reasons = decide(metrics, prior, anchor, required_stress=required_stress)
    result = {"metrics": metrics, "reasons": reasons}
    if prior:
        result["delta_vs_incumbent"] = _deltas(metrics, prior)
    if prior and not reasons and metrics["score"] < prior["score"] + 0.25:
        # A speed-only keep needs a fresh, same-session incumbent/candidate pair.
        control = _run_eval(prior_source, cases, sandbox, progress=progress)
        repeat = _run_eval(source, cases, sandbox, progress=progress)
        result["speed_confirmation_p95_ms"] = [control["p95_ms"], repeat["p95_ms"]]
        if (abs(control["score"] - prior["score"]) > 1e-9
                or abs(repeat["score"] - metrics["score"]) > 1e-9
                or decide(repeat, control, anchor, required_stress=required_stress)):
            reasons.append("speed-only improvement did not repeat")
    return result


def dev(args, cases, source, context):
    directory = args.runs
    directory.mkdir(parents=True, exist_ok=True)
    ledger = directory / "trials.jsonl"
    required_stress = SUITE_STRESS.get(args.suite, STRESS)
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        history = [json.loads(s) for s in ledger.read_text().splitlines()] if ledger.exists() else []
        if any(row["context"] != context for row in history):
            raise ValueError("incomparable ledger: judge/data/templates/host changed; curator starts a new round")
        if len(history) >= ROUND_TRIALS:
            raise ValueError("public round budget exhausted; stop and report the best candidate")
        kept = [r for r in history if r["decision"] in ("baseline", "keep")]
        if not kept and digest(source) != BASELINE_SHA:
            raise ValueError("run the shipped baseline first in each new ledger")
        snapshot(directory, source)
        trial_num = len(history) + 1
        row = {"trial": trial_num, "trials_remaining": ROUND_TRIALS - trial_num,
               "suite": args.suite, "candidate": digest(source), "hypothesis": args.hypothesis,
               "context": context, "utc": datetime.now(timezone.utc).isoformat()}
        try:
            incumbent = anchor = prior_source = None
            if kept:
                anchor, incumbent = kept[0]["metrics"], kept[-1]["metrics"]
                prior_source = (directory / (kept[-1]["candidate"] + ".py")).read_bytes()
                if digest(prior_source) != kept[-1]["candidate"]:
                    raise ValueError("incumbent archive corrupted")
            row["compared_to"] = kept[-1]["candidate"] if kept else None
            if kept and row["candidate"] == row["compared_to"]:
                row.update(decision="discard", reasons=["identical incumbent source"])
            else:
                row.update(trial(source, cases, args.sandbox, incumbent, anchor, prior_source,
                                 required_stress=required_stress, progress=getattr(args, "progress", False)))
                row["decision"] = "discard" if row["reasons"] else "keep" if kept else "baseline"
        except (ValueError, OSError, SyntaxError, OverflowError, RecursionError) as exc:
            row.update(decision="invalid", reasons=[str(exc)[:300]])
        row["incumbent_after"] = row["candidate"] if row["decision"] in ("baseline", "keep") else row.get("compared_to")
        record(ledger, row)
    return row


def holdout(args, cases, source, context):
    reference = args.reference.read_bytes()
    if digest(reference) != BASELINE_SHA:
        raise ValueError("private comparator must be the shipped baseline")
    if source == reference:
        raise ValueError("refusing to spend nomination on an identical candidate")
    nomination = {"candidate": digest(source), "reference": digest(reference), "context": context,
                  "utc": datetime.now(timezone.utc).isoformat()}
    # One nomination per sealed corpus, including failed attempts. Only the
    # curator owns this directory; an agent-local marker cannot enforce secrecy.
    with (args.data / "nomination.json").open("x") as f:
        json.dump(nomination, f)
    progress = getattr(args, "progress", False)
    prior = _run_eval(reference, cases, True, progress=progress)
    row = trial(source, cases, True, prior, prior, reference, progress=progress)
    row["reasons"].extend(release_floors(row["metrics"]))
    row.update(decision="reject" if row["reasons"] else "promote", reference_metrics=prior)
    return {**nomination, **row}


def _stderr_summary(row, runs_dir=None):
    decision = row["decision"].upper()
    metrics = row.get("metrics")
    if not metrics:
        reason = "; ".join(row.get("reasons", []))
        sys.stderr.write(f"[{row.get('suite', 'run')}] {decision}: {reason}\n")
        return
    parts = [f"score={metrics['score']:.2f}"]
    delta = (row.get("delta_vs_incumbent") or {}).get("score")
    if delta is not None:
        parts[0] += f" ({delta:+.2f})"
    for name, bm in metrics.get("benchmarks", {}).items():
        parts.append(f"{name}={bm['score']:.2f}")
    parts.append(f"p95={metrics['p95_ms']:.1f}ms")
    if metrics.get("negative_fp_rate") is not None:
        parts.append(f"neg_fp={100 * metrics['negative_fp_rate']:.1f}%")
    if metrics.get("hard_negative_fp_rate") is not None and "benchmarks" in metrics:
        parts.append(f"hard_neg={100 * metrics['hard_negative_fp_rate']:.1f}%")
    prefix = f"[{row['suite']} {row['trial']}/{ROUND_TRIALS}]" if "trial" in row else f"[{row.get('suite', 'run')}]"
    sys.stderr.write(f"{prefix} {decision}  {'  '.join(parts)}\n")
    if row.get("reasons"):
        sys.stderr.write(f"  reasons: {'; '.join(row['reasons'])}\n")
    if runs_dir and row.get("incumbent_after"):
        sys.stderr.write(f"  incumbent: {runs_dir / (row['incumbent_after'] + '.py')}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=SUITES, default="dev")
    parser.add_argument("--candidate", type=Path, default=ROOT / "detector.py")
    parser.add_argument("--hypothesis", help="one falsifiable change (required for logged suites)")
    parser.add_argument("--runs", type=Path, default=None, help="ledger directory (default: research-runs/<suite>)")
    parser.add_argument("--sandbox", action="store_true", help="require Linux bubblewrap; automatic for holdout")
    parser.add_argument("--data", type=Path, help="curator-owned private annotated export, holdout only")
    parser.add_argument("--reference", type=Path, help="frozen comparator source, holdout only")
    parser.add_argument("--progress", action=argparse.BooleanOptionalAction, default=None,
                        help="show query progress on stderr (default: auto on tty)")
    args = parser.parse_args()
    if args.progress is None:
        args.progress = sys.stderr.isatty()
    if args.suite in LOGGED_SUITES and not (args.hypothesis or "").strip():
        parser.error(f"{args.suite} requires --hypothesis")
    if args.suite == "holdout":
        args.sandbox = True
        public_dirs = (ROOT.parent, Path("/usr"), Path("/lib").resolve(),
                       Path("/lib64").resolve(), Path(sys.prefix).resolve())
        if (not args.data or not args.reference
                or any(args.data.resolve().is_relative_to(p) for p in public_dirs)):
            parser.error("holdout requires --reference and --data outside checkout and worker mounts")
    elif args.data or args.reference:
        parser.error("--data and --reference are only valid for holdout")
    if args.runs is None and args.suite in LOGGED_SUITES:
        args.runs = default_runs_dir(args.suite)
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    cv2.setNumThreads(1)
    try:
        source = args.candidate.read_bytes()
        cases = corpus(args.suite, args.data)
        context = identity(cases, args.sandbox, suite=args.suite)
        if args.suite in LOGGED_SUITES:
            row = dev(args, cases, source, context)
        elif args.suite == "holdout":
            row = holdout(args, cases, source, context)
        else:
            row = {"suite": args.suite, "decision": "smoke-only",
                   "metrics": _run_eval(source, cases, args.sandbox, progress=args.progress)}
    except (OSError, ValueError, KeyError, SyntaxError, OverflowError, RecursionError) as exc:
        parser.exit(2, f"Evaluation failed (no score): {exc}\n")
    _stderr_summary(row, args.runs if args.suite in LOGGED_SUITES else None)
    print(json.dumps(row, indent=2, sort_keys=True, allow_nan=False))
    return 2 if row["decision"] == "invalid" else 1 if row["decision"] in ("discard", "reject") else 0


if __name__ == "__main__":
    sys.exit(main())
