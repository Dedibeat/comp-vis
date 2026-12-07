"""Pixel-only worker. Invoked as a standalone file; never import judge modules here."""
import importlib.util
import json
import os
from pathlib import Path
import resource
import struct
import sys

import cv2
import numpy as np
from PIL import Image


def reply(obj):
    data = json.dumps(obj, allow_nan=False, separators=(",", ":")).encode()
    if len(data) > 16384:
        raise ValueError("response too large")
    sys.stdout.buffer.write(struct.pack("!I", len(data)) + data)
    sys.stdout.buffer.flush()


def main():
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    templates = {}
    for path in sorted(Path(sys.argv[2]).glob("*.jpg")):
        denom, side = path.stem.split("_")
        with Image.open(path) as image:
            image.draft("RGB", (768, 384))
            image.thumbnail((768, 768))
            arr = np.array(image.convert("RGB"))
            arr.setflags(write=False)
            templates[int(denom), side] = arr
    spec = importlib.util.spec_from_file_location("candidate", sys.argv[1])
    candidate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(candidate)
    if not (callable(getattr(candidate, "prepare", None))
            and callable(getattr(candidate, "detect", None))):
        raise ValueError("candidate must define callable prepare(templates) and detect(rgb, state)")
    state = candidate.prepare(templates)
    reply("ready")
    while pixels := sys.stdin.buffer.read(640 * 480 * 3):
        # Copy-on-write shares the template index, but not results or query state
        # between camera variants. Parent never has filenames or annotations.
        pid = os.fork()
        if pid == 0:
            try:
                rgb = np.frombuffer(pixels, np.uint8).reshape(480, 640, 3)
                reply(candidate.detect(rgb, state))
            except BaseException as exc:
                reply({"error": str(exc)[:200]})
            finally:
                os._exit(0)
        if os.waitpid(pid, 0)[1]:
            raise RuntimeError("detector child exited abnormally")


if __name__ == "__main__":
    main()
