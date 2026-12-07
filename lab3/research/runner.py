"""Execute only the candidate in a separate process; time and validate in the judge."""
import ast
from collections import defaultdict
from contextlib import contextmanager
import json
import os
from pathlib import Path
import random
import shutil
import signal
import socket
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

from .corpus import TEMPLATES
from .scoring import summarize, validate


WORKER = Path(__file__).with_name("worker.py")
ENV = {"PATH": "/usr/bin:/bin", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
       "MKL_NUM_THREADS": "1", "OPENCV_OPENCL_RUNTIME": "disabled", "LC_ALL": "C"}
READY_S, IMAGE_S = 5, 2

ALLOWED_MODULES = {
    "numpy", "cv2", "math", "itertools", "collections", "functools",
    "heapq", "bisect", "dataclasses", "typing",
}
BLOCKED_NAMES = {
    "ml", "dnn", "dnn_superres", "face", "objdetect", "FaceDetectorYN", "FaceRecognizerSF",
    "CascadeClassifier", "HOGDescriptor_getDefaultPeopleDetector",
    "HOGDescriptor_getDaimlerPeopleDetector", "SVM", "RTrees", "ANN_MLP", "KNearest",
    "Boost", "DTrees", "NormalBayesClassifier", "EM", "LogisticRegression", "SVMSGD",
    "TextDetectorCNN", "imread", "imreadmulti", "imwrite", "imwritemulti", "imdecode",
    "imencode", "FileStorage", "VideoCapture", "VideoWriter", "load", "save", "savez",
    "savez_compressed", "savetxt", "loadtxt", "genfromtxt", "fromfile", "tofile", "memmap",
    "DataSource", "open", "__import__", "eval", "exec", "compile", "getattr", "setattr",
    "delattr", "globals", "locals", "vars", "breakpoint", "input",
}


def check_source(source):
    """Tripwires for obvious policy violations, NOT a Python security sandbox."""
    if len(source) > 64 * 1024:
        raise ValueError("candidate exceeds 64 KiB")
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module]
            if (getattr(node, "level", 0) or any(m not in ALLOWED_MODULES for m in modules)
                    or any(a.name in BLOCKED_NAMES or a.name == "*" for a in node.names)):
                raise ValueError(f"disallowed import at line {node.lineno}")
        name = node.attr if isinstance(node, ast.Attribute) else node.id if isinstance(node, ast.Name) else ""
        if name in BLOCKED_NAMES or name.startswith("__"):
            raise ValueError(f"disallowed name {name} at line {node.lineno}")


def command(candidate, sandbox):
    if not sandbox:
        return [sys.executable, "-IB", str(WORKER), str(candidate), str(TEMPLATES)]
    if not shutil.which("bwrap") or sys.prefix == sys.base_prefix:
        raise ValueError("isolated judging requires bubblewrap and a dedicated Linux venv")
    # Allowlist mounts. No home, checkout, dataset, agent ledger, GPU or network.
    cmd = ["bwrap", "--unshare-all", "--unshare-user", "--disable-userns", "--die-with-parent", "--new-session",
           "--ro-bind", "/usr", "/usr", "--dev", "/dev"]
    for name in ("/lib", "/lib64"):
        if Path(name).exists():
            cmd += ["--ro-bind", name, name]
    cmd += ["--ro-bind", sys.prefix, "/venv", "--ro-bind", str(WORKER), "/worker.py",
            "--ro-bind", str(candidate), "/candidate.py", "--dir", "/templates"]
    for path in sorted(TEMPLATES.glob("*.jpg")):
        cmd += ["--ro-bind", str(path), f"/templates/{path.name}"]
    return [*cmd, "--remount-ro", "/", "--", "/venv/bin/python", "-IB", "/worker.py",
            "/candidate.py", "/templates"]


def receive(sock, deadline):
    def take(n):
        out = bytearray()
        while len(out) < n:
            left = deadline - monotonic()
            if left <= 0:
                raise TimeoutError("worker deadline exceeded")
            sock.settimeout(left)
            chunk = sock.recv(n - len(out))
            if not chunk:
                raise ValueError("worker exited before a complete response")
            out.extend(chunk)
        return out

    size, = struct.unpack("!I", take(4))
    if not 0 < size <= 16384:
        raise ValueError("invalid worker response length")
    return json.loads(take(size))


@contextmanager
def worker(source, sandbox):
    check_source(source)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "candidate.py"
        path.write_bytes(source)
        parent, child = socket.socketpair()
        with parent, child:
            start = monotonic()
            proc = subprocess.Popen(command(path, sandbox), env=ENV, cwd=tmp, stdin=child,
                                    stdout=child, start_new_session=True)
            child.close()
            try:
                if receive(parent, start + READY_S) != "ready":
                    raise ValueError("invalid startup response")
                yield parent, 1000 * (monotonic() - start)
            finally:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()


def _replay_indices(cases, order, count=3):
    chosen = []
    seen_bench = set()
    for idx in order:
        b = getattr(cases[idx], "benchmark", "default")
        if b not in seen_bench:
            seen_bench.add(b)
            chosen.append(idx)
            if len(chosen) == count:
                return chosen
    for idx in order:
        if idx not in chosen:
            chosen.append(idx)
            if len(chosen) == count:
                break
    return chosen


def evaluate(source, cases, sandbox, progress=False):
    order = list(range(len(cases)))
    random.SystemRandom().shuffle(order)
    replays = _replay_indices(cases, order, count=min(3, len(cases)))
    schedule = order + replays
    predictions = [None] * len(cases)
    times = []
    bench_times = defaultdict(list)
    total_steps = len(schedule)
    with worker(source, sandbox) as (sock, init_ms):
        for step, index in enumerate(schedule):
            start = monotonic()
            pixels = cases[index].pixels()
            remaining = IMAGE_S - (monotonic() - start)
            if remaining <= 0:
                raise TimeoutError("image decode exceeded deadline")
            sock.settimeout(remaining)
            sock.sendall(pixels)
            out = receive(sock, start + IMAGE_S)
            elapsed = monotonic() - start
            if elapsed > IMAGE_S:
                raise TimeoutError("per-image deadline exceeded")
            if isinstance(out, dict) and "error" in out:
                raise ValueError(f"detector error: {out['error']}")
            validate(out)
            if step < len(cases):
                predictions[index] = out
                ms = elapsed * 1000
                times.append(ms)
                bench_times[getattr(cases[index], "benchmark", "default")].append(ms)
            elif out != predictions[index]:
                raise ValueError("non-deterministic replay")
            if progress and ((step + 1) % 25 == 0 or step + 1 == total_steps):
                sys.stderr.write(f"\r[judge] {step + 1}/{total_steps} queries")
                sys.stderr.flush()
    if progress:
        sys.stderr.write("\r" + " " * 32 + "\r")
        sys.stderr.flush()
    result = summarize(cases, predictions)
    result.update(
        init_ms=init_ms,
        mean_ms=float(np.mean(times)),
        p50_ms=float(np.median(times)),
        p95_ms=float(np.percentile(times, 95, method="higher")),
        p99_ms=float(np.percentile(times, 99, method="higher")),
        max_ms=max(times),
    )
    if "benchmarks" in result:
        for name, bm in result["benchmarks"].items():
            bt = bench_times.get(name)
            if bt:
                bm.update(
                    p50_ms=float(np.median(bt)),
                    p95_ms=float(np.percentile(bt, 95, method="higher")),
                    max_ms=max(bt),
                )
    return result
