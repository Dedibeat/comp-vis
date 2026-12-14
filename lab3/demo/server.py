#!/usr/bin/env python3
"""Lightweight live camera & photo demo server for classical Mongolian Tugrik detection.

Run from lab3/:
    .venv/bin/python demo/server.py
"""
from __future__ import annotations

import argparse
import base64
import glob
import importlib.util
import io
import json
import os
import signal
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = Path(__file__).resolve().parent

DEFAULT_DETECTORS = {
    "trial29": {
        "label": "Trial 29 · Champion",
        "score": "96.51 F1",
        "desc": "CLAHE RootSIFT + 4D Hough + Homography + Patch NCC",
        "path": ROOT / "research-runs/r2/6e482731bf3a5c3b5a4cfcf67b5a4187ec80a7c29a9671697c616c720065436b.py",
    },
    "baseline": {
        "label": "Trial 1 · Baseline",
        "score": "29.59 F1",
        "desc": "Contour quads + normalized scan correlation",
        "path": ROOT / "detector.py",
    },
}

CURATED_SAMPLES = [
    ("cam_pile8", "Real Photo · 8 Notes", "data/camera/images/IMG_3143.JPG"),
    ("cam_pile6", "Real Photo · Wood Pile", "data/camera/images/IMG_3136.JPG"),
    ("cam_1000b", "Real Photo · 1,000 ₮ Back", "data/camera/images/IMG_3126.JPG"),
    ("pilot_3d", "3D Cycles · Glossy Pile", "data/synthetic/realistic-v1/pilot/images/pilot_pile_light_007_clean.jpg"),
    ("pilot_heavy", "3D Cycles · Heavy Overlap", "data/synthetic/realistic-v1/pilot/images/pilot_pile_heavy_015_white_balance.jpg"),
    ("pilot_neg", "Hard Negative · No Cash", "data/synthetic/realistic-v1/pilot/images/pilot_neg_005_clean.jpg"),
]


def load_templates() -> dict[tuple[int, str], np.ndarray]:
    templates: dict[tuple[int, str], np.ndarray] = {}
    for p in sorted(glob.glob(str(ROOT / "data/templates/*.jpg"))):
        denom_str, side = os.path.basename(p).replace(".jpg", "").split("_")
        bgr = cv2.imread(p)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        scale = min(1.0, 768.0 / max(h, w))
        if scale < 1.0:
            rgb = cv2.resize(
                rgb,
                (int(round(w * scale)), int(round(h * scale))),
                interpolation=cv2.INTER_AREA,
            )
        rgb.setflags(write=False)
        templates[(int(denom_str), side)] = rgb
    return templates


def load_detector_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load detector from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fit_640x480(rgb: np.ndarray) -> np.ndarray:
    """Fit any RGB image cleanly onto a 640x480 frame (preserving aspect ratio)."""
    h, w = rgb.shape[:2]
    if (w, h) == (640, 480):
        out = np.ascontiguousarray(rgb)
        out.setflags(write=False)
        return out
    scale = min(640.0 / w, 480.0 / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(rgb, (nw, nh), interpolation=interp)
    canvas = np.full((480, 640, 3), 15, dtype=np.uint8)
    x0 = (640 - nw) // 2
    y0 = (480 - nh) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    canvas.setflags(write=False)
    return canvas


def decode_uploaded_rgb(raw_bytes: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(raw_bytes)) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        rgb = np.asarray(im, dtype=np.uint8)
    return fit_640x480(rgb)


def encode_jpeg(bgr: np.ndarray, quality: int = 84) -> bytes:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()


class DetectorEngine:
    """Holds prepared classical detectors and runs thread-safe inference."""

    def __init__(self, custom_path: Path | None = None):
        t0 = time.perf_counter()
        templates = load_templates()
        if not templates:
            raise RuntimeError(f"No template scans found under {ROOT / 'data/templates'}")

        self.models: dict[str, dict] = {}
        specs = dict(DEFAULT_DETECTORS)
        if custom_path is not None:
            specs = {
                "custom": {
                    "label": custom_path.stem[:24],
                    "score": "Custom",
                    "desc": str(custom_path.name),
                    "path": custom_path,
                },
                **specs,
            }

        for key, info in specs.items():
            path = Path(info["path"])
            if not path.is_file():
                continue
            mod = load_detector_module(path, f"detector_{key}")
            st = mod.prepare(templates)
            self.models[key] = {
                "id": key,
                "label": info["label"],
                "score": info["score"],
                "desc": info["desc"],
                "module": mod,
                "state": st,
            }

        if not self.models:
            raise RuntimeError("No detector modules could be loaded.")

        self.active_id = next(iter(self.models))
        self.lock = threading.Lock()
        self.init_ms = (time.perf_counter() - t0) * 1000.0

    def list_models(self) -> list[dict]:
        return [
            {
                "id": m["id"],
                "label": m["label"],
                "score": m["score"],
                "desc": m["desc"],
                "active": m["id"] == self.active_id,
            }
            for m in self.models.values()
        ]

    def set_active(self, model_id: str) -> str:
        if model_id not in self.models:
            raise KeyError(f"Unknown model: {model_id}")
        self.active_id = model_id
        return self.active_id

    def detect(self, rgb: np.ndarray, model_id: str | None = None) -> tuple[list[dict], float, str]:
        mid = model_id or self.active_id
        m = self.models[mid]
        if rgb.flags.writeable:
            rgb = rgb.copy()
            rgb.setflags(write=False)
        with self.lock:
            t0 = time.perf_counter()
            dets = m["module"].detect(rgb, m["state"])
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
        clean = [
            {
                "denom": int(d["denom"]),
                "side": str(d["side"]),
                "quad": [[round(float(x), 1), round(float(y), 1)] for x, y in d["quad"]],
            }
            for d in dets
        ]
        return clean, elapsed_ms, mid


class LiveCameraManager:
    """Decoupled 30 FPS camera capture + background classical detection loop."""

    def __init__(self, engine: DetectorEngine, camera_index: int = 0):
        self.engine = engine
        self.camera_index = camera_index

        self._ctrl_lock = threading.Lock()
        self._frame_cond = threading.Condition()
        self._result_cond = threading.Condition()

        self._cap: cv2.VideoCapture | None = None
        self._running = False
        self._paused = False
        self._error: str | None = None

        self._frame_seq = 0
        self._latest_bgr: np.ndarray | None = None
        self._latest_jpeg: bytes | None = None

        self._result_seq = 0
        self._latest_result: dict = {
            "active": False,
            "paused": False,
            "error": None,
            "detections": [],
            "latency_ms": 0.0,
            "hz": 0.0,
            "model": engine.active_id,
            "seq": 0,
        }

        self._cap_thread: threading.Thread | None = None
        self._det_thread: threading.Thread | None = None

    @property
    def running(self) -> bool:
        return self._running

    @property
    def paused(self) -> bool:
        return self._paused

    def status(self) -> dict:
        with self._result_cond:
            return dict(self._latest_result)

    def start(self) -> dict:
        with self._ctrl_lock:
            if self._running:
                self._paused = False
                self._publish_meta()
                return self.status()

            cap = cv2.VideoCapture(self.camera_index, cv2.CAP_V4L2)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(self.camera_index)
            if not cap.isOpened():
                cap.release()
                self._error = f"Could not open camera index {self.camera_index} (/dev/video{self.camera_index})"
                self._publish_meta()
                return self.status()

            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            self._cap = cap
            self._running = True
            self._paused = False
            self._error = None

            self._cap_thread = threading.Thread(target=self._capture_loop, name="cam-capture", daemon=True)
            self._det_thread = threading.Thread(target=self._detect_loop, name="cam-detect", daemon=True)
            self._cap_thread.start()
            self._det_thread.start()
            self._publish_meta()
            return self.status()

    def stop(self) -> dict:
        with self._ctrl_lock:
            self._running = False
            self._paused = False
            cap_t = self._cap_thread
            det_t = self._det_thread
            self._cap_thread = None
            self._det_thread = None
        with self._frame_cond:
            self._frame_cond.notify_all()
        if cap_t and cap_t.is_alive():
            cap_t.join(timeout=1.5)
        if det_t and det_t.is_alive():
            det_t.join(timeout=1.5)
        with self._ctrl_lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None
        self._publish_meta()
        return self.status()

    def set_paused(self, paused: bool) -> dict:
        with self._ctrl_lock:
            self._paused = bool(paused)
        self._publish_meta()
        return self.status()

    def redetect_frozen(self):
        """Re-run active detector on the frozen frame when switching models while paused."""
        with self._frame_cond:
            bgr = None if self._latest_bgr is None else self._latest_bgr.copy()
        if bgr is None or not self._running:
            self._publish_meta()
            return
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb.setflags(write=False)
        dets, ms, mid = self.engine.detect(rgb)
        with self._result_cond:
            self._result_seq += 1
            self._latest_result = {
                "active": self._running,
                "paused": self._paused,
                "error": None,
                "detections": dets,
                "latency_ms": round(ms, 1),
                "hz": self._latest_result.get("hz", 0.0),
                "model": mid,
                "seq": self._result_seq,
            }
            self._result_cond.notify_all()

    def _publish_meta(self):
        with self._result_cond:
            self._result_seq += 1
            self._latest_result = {
                **self._latest_result,
                "active": self._running,
                "paused": self._paused,
                "error": self._error,
                "model": self.engine.active_id,
                "seq": self._result_seq,
            }
            self._result_cond.notify_all()

    def _capture_loop(self):
        fail_count = 0
        while self._running:
            if self._paused:
                time.sleep(0.05)
                continue
            cap = self._cap
            if cap is None:
                break
            ok, frame = cap.read()
            if not ok or frame is None:
                fail_count += 1
                if fail_count > 30:
                    self._error = "Camera stream interrupted"
                    self._running = False
                    self._publish_meta()
                    break
                time.sleep(0.02)
                continue
            fail_count = 0
            if frame.shape[1] != 640 or frame.shape[0] != 480:
                frame = cv2.resize(frame, (640, 480), interpolation=cv2.INTER_AREA)
            jpg = encode_jpeg(frame, quality=82)
            with self._frame_cond:
                self._latest_bgr = frame
                self._latest_jpeg = jpg
                self._frame_seq += 1
                self._frame_cond.notify_all()

    def _detect_loop(self):
        last_seen_seq = -1
        ema_ms = 0.0
        while self._running:
            if self._paused:
                time.sleep(0.05)
                continue
            with self._frame_cond:
                while self._running and not self._paused and (
                    self._latest_bgr is None or self._frame_seq == last_seen_seq
                ):
                    self._frame_cond.wait(timeout=0.25)
                if not self._running or self._paused or self._latest_bgr is None:
                    continue
                bgr = self._latest_bgr.copy()
                last_seen_seq = self._frame_seq

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            rgb.setflags(write=False)
            try:
                dets, ms, mid = self.engine.detect(rgb)
            except Exception as exc:
                self._error = f"Detection error: {exc}"
                self._publish_meta()
                time.sleep(0.2)
                continue

            ema_ms = ms if ema_ms == 0.0 else (0.7 * ema_ms + 0.3 * ms)
            hz = 1000.0 / max(ema_ms, 1.0)
            with self._result_cond:
                self._result_seq += 1
                self._latest_result = {
                    "active": self._running,
                    "paused": self._paused,
                    "error": None,
                    "detections": dets,
                    "latency_ms": round(ms, 1),
                    "hz": round(hz, 1),
                    "model": mid,
                    "seq": self._result_seq,
                }
                self._result_cond.notify_all()

    def wait_for_frame(self, last_seq: int, timeout: float = 0.5) -> tuple[int, bytes | None]:
        with self._frame_cond:
            if self._frame_seq == last_seq and self._running:
                self._frame_cond.wait(timeout=timeout)
            return self._frame_seq, self._latest_jpeg

    def wait_for_result(self, last_seq: int, timeout: float = 1.0) -> tuple[int, dict]:
        with self._result_cond:
            if self._result_seq == last_seq:
                self._result_cond.wait(timeout=timeout)
            return self._result_seq, dict(self._latest_result)


def available_samples() -> list[dict]:
    items = []
    for sid, title, rel_path in CURATED_SAMPLES:
        full = ROOT / rel_path
        if full.is_file():
            items.append({"id": sid, "title": title, "path": full})
    return items


class DemoServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address, engine: DetectorEngine, camera: LiveCameraManager):
        super().__init__(server_address, DemoHandler)
        self.engine = engine
        self.camera = camera
        self.samples = {s["id"]: s for s in available_samples()}


class DemoHandler(BaseHTTPRequestHandler):
    server: DemoServer  # type: ignore[assignment]

    def log_message(self, fmt: str, *args):
        # Keep console output clean and readable.
        pass

    def _send_json(self, payload: dict, status: int = 200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(self, data: bytes, content_type: str, cache: str = "no-store"):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", cache)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _read_body(self, max_bytes: int = 25 * 1024 * 1024) -> bytes:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > max_bytes:
            return b""
        return self.rfile.read(length)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path in ("/", "/index.html"):
            html = (DEMO_DIR / "index.html").read_bytes()
            self._send_bytes(html, "text/html; charset=utf-8")
            return

        if path == "/api/info":
            self._send_json({
                "models": self.server.engine.list_models(),
                "active_model": self.server.engine.active_id,
                "init_ms": round(self.server.engine.init_ms, 1),
                "camera": self.server.camera.status(),
                "samples": [
                    {"id": s["id"], "title": s["title"], "url": f"/api/samples/{s['id']}"}
                    for s in self.server.samples.values()
                ],
            })
            return

        if path.startswith("/api/samples/"):
            sid = path.split("/")[-1]
            sample = self.server.samples.get(sid)
            if not sample:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            self._send_bytes(sample["path"].read_bytes(), "image/jpeg", cache="public, max-age=3600")
            return

        if path == "/api/camera/stream":
            self._handle_mjpeg_stream()
            return

        if path == "/api/camera/events":
            self._handle_sse_events()
            return

        if path == "/api/camera/snapshot":
            _, jpg = self.server.camera.wait_for_frame(-1, timeout=0.5)
            if not jpg:
                self.send_error(HTTPStatus.SERVICE_UNAVAILABLE, "No camera frame available")
                return
            self._send_bytes(jpg, "image/jpeg")
            return

        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/camera/start":
            self._send_json(self.server.camera.start())
            return

        if path == "/api/camera/stop":
            self._send_json(self.server.camera.stop())
            return

        if path == "/api/camera/pause":
            raw = self._read_body()
            body = json.loads(raw.decode("utf-8")) if raw else {}
            paused = body.get("paused", not self.server.camera.paused)
            self._send_json(self.server.camera.set_paused(paused))
            return

        if path == "/api/model":
            raw = self._read_body()
            body = json.loads(raw.decode("utf-8")) if raw else {}
            mid = body.get("model", "")
            try:
                active = self.server.engine.set_active(mid)
            except KeyError as exc:
                self._send_json({"error": str(exc)}, status=400)
                return
            if self.server.camera.paused:
                self.server.camera.redetect_frozen()
            else:
                self.server.camera._publish_meta()
            self._send_json({"active_model": active, "models": self.server.engine.list_models()})
            return

        if path == "/api/detect":
            qs = parse_qs(parsed.query)
            sample_id = qs.get("sample", [None])[0]
            try:
                if sample_id:
                    sample = self.server.samples.get(sample_id)
                    if not sample:
                        self._send_json({"error": "Unknown sample"}, status=404)
                        return
                    bgr = cv2.imread(str(sample["path"]))
                    rgb = fit_640x480(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                else:
                    raw = self._read_body()
                    if not raw:
                        self._send_json({"error": "Empty image payload"}, status=400)
                        return
                    rgb = decode_uploaded_rgb(raw)

                dets, ms, mid = self.server.engine.detect(rgb)
                bgr_out = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                jpg_b64 = base64.b64encode(encode_jpeg(bgr_out, quality=90)).decode("ascii")
                self._send_json({
                    "detections": dets,
                    "latency_ms": round(ms, 1),
                    "model": mid,
                    "image": f"data:image/jpeg;base64,{jpg_b64}",
                })
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)
            return

        self.send_error(HTTPStatus.NOT_FOUND)

    def _handle_mjpeg_stream(self):
        if not self.server.camera.running:
            self.server.camera.start()

        boundary = "frame"
        self.send_response(200)
        self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={boundary}")
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.end_headers()

        last_seq = -1
        try:
            while self.server.camera.running:
                seq, jpg = self.server.camera.wait_for_frame(last_seq, timeout=0.4)
                if jpg is None:
                    continue
                if seq == last_seq and self.server.camera.paused:
                    time.sleep(0.1)
                    continue
                last_seq = seq
                header = (
                    f"--{boundary}\r\n"
                    f"Content-Type: image/jpeg\r\n"
                    f"Content-Length: {len(jpg)}\r\n\r\n"
                ).encode("ascii")
                self.wfile.write(header)
                self.wfile.write(jpg)
                self.wfile.write(b"\r\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def _handle_sse_events(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()

        last_seq = -1
        try:
            while True:
                seq, payload = self.server.camera.wait_for_result(last_seq, timeout=2.0)
                if seq != last_seq:
                    last_seq = seq
                    msg = f"data: {json.dumps(payload)}\n\n".encode("utf-8")
                else:
                    msg = b": keepalive\n\n"
                self.wfile.write(msg)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass


def main():
    parser = argparse.ArgumentParser(description="Live Mongolian Tugrik Detection Demo")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index (default: 0)")
    parser.add_argument("--detector", type=Path, default=None, help="Optional custom detector .py file")
    args = parser.parse_args()

    print("Preparing classical banknote template index (22 scans)...", flush=True)
    engine = DetectorEngine(custom_path=args.detector)
    print(f"Ready in {engine.init_ms:.0f} ms | Models: {', '.join(engine.models.keys())}", flush=True)

    camera = LiveCameraManager(engine, camera_index=args.camera)
    server = DemoServer((args.host, args.port), engine, camera)

    def handle_exit(*_):
        camera.stop()
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, handle_exit)
    signal.signal(signal.SIGTERM, handle_exit)

    url = f"http://{args.host}:{args.port}"
    print(f"Live Demo running at {url}  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    finally:
        camera.stop()
        server.server_close()


if __name__ == "__main__":
    main()
