"""
Runtime self-test for a deployment (container or native install).

Checks, in order:
  1. CUDA is visible to torch (the runner refuses CPU unless --allow-cpu)
  2. TensorRT imports (needed for .engine models and build-engine)
  3. ffmpeg has the CUDA hwaccel and the scale_cuda filter
  4. NVDEC really decodes: a synthetic 1080p H.264 clip is read through the
     runner's own NvdecCapture (the path 8 cameras depend on)
  5. The model loads and runs one inference on the GPU
  6. Optional: the MQTT broker in $MQTT_URL accepts a connection (--broker)

    python -m tools.gpu_selftest [--model PATH] [--broker] [--skip-model]

Exit 0 if every check passed, 1 otherwise.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
from typing import Callable, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DEFAULT_MODEL = "models/yolo26s_thai_traffic_manual_v1_640.pt"


def check_cuda() -> str:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("torch.cuda.is_available() is False (no GPU passed to the container?)")
    name = torch.cuda.get_device_name(0)
    cap = ".".join(map(str, torch.cuda.get_device_capability(0)))
    return f"{name} (sm {cap}), torch {torch.__version__}, CUDA {torch.version.cuda}"


def check_tensorrt() -> str:
    import tensorrt

    return f"TensorRT {tensorrt.__version__}"


def check_ffmpeg() -> str:
    from trt_pipeline.nvdec import ffmpeg_exe

    exe = ffmpeg_exe()
    if not exe:
        raise RuntimeError("ffmpeg not found")
    hw = subprocess.run([exe, "-hide_banner", "-hwaccels"], capture_output=True, text=True, timeout=20).stdout
    filters = subprocess.run([exe, "-hide_banner", "-filters"], capture_output=True, text=True, timeout=20).stdout
    missing = [n for n, ok in (("cuda hwaccel", "cuda" in hw.split()), ("scale_cuda filter", " scale_cuda " in filters))
               if not ok]
    if missing:
        raise RuntimeError(f"{exe} lacks: {', '.join(missing)}")
    return exe


def check_nvdec(frames: int = 30) -> str:
    from trt_pipeline.nvdec import NvdecCapture, ffmpeg_exe

    exe = ffmpeg_exe()
    with tempfile.TemporaryDirectory() as tmp:
        clip = os.path.join(tmp, "selftest.mp4")
        enc = subprocess.run(
            [exe, "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
             "testsrc2=size=1920x1080:rate=25:duration=2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-y", clip],
            capture_output=True, text=True, timeout=60)
        if enc.returncode != 0:
            raise RuntimeError(f"could not encode the test clip: {enc.stderr.strip()[-300:]}")
        cap = NvdecCapture(clip, out_width=640)
        try:
            t0, got, shape = time.perf_counter(), 0, None
            for _ in range(frames):
                ok, frame = cap.read()
                if not ok:
                    break
                got, shape = got + 1, frame.shape
            dt = time.perf_counter() - t0
        finally:
            cap.release()
    if got < frames:
        raise RuntimeError(f"NVDEC delivered {got}/{frames} frames ({cap.last_error or 'no ffmpeg error'})")
    if shape != (360, 640, 3):
        raise RuntimeError(f"unexpected frame shape {shape}, expected (360, 640, 3)")
    return f"{got} frames 1920x1080 -> {shape[1]}x{shape[0]} in {dt:.2f}s"


def check_model(path: str) -> str:
    import numpy as np
    from ultralytics import YOLO

    if not os.path.exists(path):
        raise RuntimeError(f"model not found: {path}")
    model = YOLO(path, task="detect")
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    model.predict(frame, device=0, verbose=False, imgsz=640)  # warm-up
    t0 = time.perf_counter()
    model.predict(frame, device=0, verbose=False, imgsz=640)
    return f"{os.path.basename(path)}: inference {1000 * (time.perf_counter() - t0):.0f} ms after warm-up"


def check_broker() -> str:
    from urllib.parse import urlparse

    import paho.mqtt.client as mqtt

    url = os.environ.get("MQTT_URL") or "mqtt://localhost:1883"
    p = urlparse(url if "://" in url else f"mqtt://{url}")
    host, port = p.hostname or "localhost", p.port or (8883 if p.scheme == "mqtts" else 1883)
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="vision-selftest")
    user = p.username or os.environ.get("MQTT_USERNAME")
    if user:
        client.username_pw_set(user, p.password or os.environ.get("MQTT_PASSWORD"))
    if p.scheme == "mqtts":
        client.tls_set(ca_certs=os.environ.get("MQTT_TLS_CA") or None)
    result = {}
    client.on_connect = lambda c, u, f, rc, props=None: result.setdefault("rc", rc)
    client.connect(host, port, keepalive=10)
    client.loop_start()
    try:
        deadline = time.time() + 5
        while "rc" not in result and time.time() < deadline:
            time.sleep(0.05)
    finally:
        client.loop_stop()
        client.disconnect()
    if "rc" not in result:
        raise RuntimeError(f"no CONNACK from {host}:{port} within 5 s")
    if result["rc"].is_failure:
        raise RuntimeError(f"{host}:{port} refused the connection: {result['rc']}")
    return f"connected to {host}:{port}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=os.environ.get("VISION_MODEL") or DEFAULT_MODEL)
    ap.add_argument("--skip-model", action="store_true", help="Skip the model load/inference check")
    ap.add_argument("--broker", action="store_true", help="Also check the MQTT broker in $MQTT_URL")
    args = ap.parse_args(argv)

    checks: List[Tuple[str, Callable[[], str]]] = [
        ("CUDA", check_cuda),
        ("TensorRT", check_tensorrt),
        ("ffmpeg", check_ffmpeg),
        ("NVDEC decode", check_nvdec),
    ]
    if not args.skip_model:
        checks.append(("model", lambda: check_model(args.model)))
    if args.broker:
        checks.append(("MQTT broker", check_broker))

    failed = 0
    for name, fn in checks:
        try:
            print(f"PASS  {name:<13} {fn()}", flush=True)
        except Exception as exc:  # report every check, not just the first failure
            failed += 1
            print(f"FAIL  {name:<13} {type(exc).__name__}: {exc}", flush=True)
    print(f"\n{len(checks) - failed}/{len(checks)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
