"""
Multi-camera .avi + trained YOLO stress test tool.

Exercises BatchedCameraPipeline against the bundled .avi recordings and trained
YOLO weights, checking runtime stability, latency, memory RSS, gate/corridor
accounting, Schema 2.0 invariants, and controller compatibility.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from collections import Counter
from typing import Any, Dict, List

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)

from run_multi_camera import BatchedCameraPipeline, DEFAULT_CONFIGS, initial_config


class CapturePublisher:
    """In-memory publisher capturing emitted payloads without requiring an MQTT broker."""

    def __init__(self) -> None:
        self.payloads: List[Dict[str, Any]] = []
        self.health: List[Dict[str, Any]] = []

    def start(self) -> None:
        pass

    def stop(self, *args: Any) -> None:
        pass

    def publish(self, payload: Dict[str, Any]) -> bool:
        self.payloads.append(payload)
        return True

    def publish_health(self, health: Dict[str, Any]) -> bool:
        self.health.append(health)
        return True

    def get_stats(self) -> Dict[str, int]:
        return {"sent": len(self.payloads)}


def rss_mb() -> float:
    """Returns peak resident set size in MiB (macOS returns bytes, Linux returns KiB)."""
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return raw / (1024 * 1024)
    return raw / 1024


def run_stress(
    label: str,
    cameras: List[str],
    steps: int,
    model_path: str,
    device: str,
    output_mode: str = "shadow",
    skip_frames: int = 1,
) -> Dict[str, Any]:
    """Runs a multi-camera .avi replay stress pass and returns a diagnostic summary."""
    print("=" * 72)
    print(f"RUN: {label} | cameras={cameras} | steps={steps} | mode={output_mode}")
    print("=" * 72)

    configs = [os.path.join(REPO, DEFAULT_CONFIGS[c]) for c in cameras]
    videos = [os.path.join(REPO, initial_config(cfg)["video"]["path"].lstrip("./")) for cfg in configs]
    ctrl_cfg = os.path.join(REPO, "config", "controller_main.json")

    pub = CapturePublisher()
    t0 = time.perf_counter()
    pipeline = BatchedCameraPipeline(
        camera_names=cameras,
        config_paths=configs,
        video_sources=videos,
        model_path=model_path,
        device=device,
        skip_frames=skip_frames,
        pub_interval=0.5,
        output_mode=output_mode,
        controller_config=ctrl_cfg if output_mode == "controller" else None,
        allow_replay_controller=(output_mode == "controller"),
        publisher=pub,
    )
    t_init = time.perf_counter() - t0
    rss_start = rss_mb()

    pipeline.start()
    warmup_s = pipeline.model_warmup_sec

    step_times: List[float] = []
    infer_times: List[float] = []
    class_det_counts: Counter[str] = Counter()
    schema_count_mismatches = 0
    schema_class_mismatches = 0
    spillback_events = 0
    outgoing_full_events = 0
    stale_or_invalid_cams: Counter[tuple] = Counter()
    errors: List[tuple] = []

    try:
        for i in range(steps):
            s0 = time.perf_counter()
            prev_inf = pipeline.total_inferred_batches
            try:
                pipeline.step()
            except Exception as exc:
                errors.append((i, repr(exc)))
                continue
            dt = time.perf_counter() - s0
            step_times.append(dt)
            if pipeline.total_inferred_batches > prev_inf:
                infer_times.append(dt)
                for c in pipeline.cams:
                    for row in c.last_tracked:
                        cls_id = int(row[5]) if len(row) >= 6 else -1
                        class_det_counts[pipeline.class_names.get(cls_id, str(cls_id))] += 1

            if (i + 1) % 20 == 0:
                p = pipeline.build_payload()
                for st in p["cameras"]:
                    if st["status"] not in ("ok", "degraded", "starting"):
                        stale_or_invalid_cams[(st["name"], st["status"], st["reason"])] += 1
                for lane in p["lanes"]:
                    if not lane.get("valid"):
                        continue
                    q_sum = lane["queuedCount"] + lane["movingCount"] + lane["unknownStateCount"]
                    c_sum = sum(lane["classes"].values())
                    if lane["count"] != q_sum:
                        schema_count_mismatches += 1
                    if lane["count"] != c_sum:
                        schema_class_mismatches += 1
                    if lane.get("spillback"):
                        spillback_events += 1
                if any(p.get("outgoingfull", {}).values()):
                    outgoing_full_events += 1

        pipeline.publish_once()
    finally:
        pipeline.stop()

    rss_end = rss_mb()
    infer_sorted = sorted(infer_times)
    p95 = infer_sorted[int(0.95 * len(infer_sorted))] if infer_sorted else 0.0
    avg_inf = sum(infer_times) / len(infer_times) if infer_times else 0.0
    max_inf = max(infer_times) if infer_times else 0.0

    gate_summary: Dict[str, Any] = {}
    truck_gate_crossings = 0
    for gid, g in pipeline.gate_manager.gates.items():
        gate_summary[gid] = {
            "total": g.count,
            "by_class": {pipeline.class_names.get(k, str(k)): v for k, v in g.class_counts.items()},
            "by_lane": dict(g.lane_counts),
        }
        truck_gate_crossings += g.class_counts.get(3, 0)

    corridor = pipeline.gate_manager.corridor_estimator
    summary: Dict[str, Any] = {
        "init_sec": round(t_init, 3),
        "warmup_sec": warmup_s,
        "rss_start_mb": round(rss_start, 1),
        "rss_end_mb": round(rss_end, 1),
        "steps_done": len(step_times),
        "inferred_batches": len(infer_times),
        "avg_infer_batch_ms": round(avg_inf * 1000, 1),
        "p95_infer_batch_ms": round(p95 * 1000, 1),
        "max_infer_batch_ms": round(max_inf * 1000, 1),
        "effective_batch_fps": round(1.0 / avg_inf, 2) if avg_inf > 0 else 0.0,
        "published_count": len(pub.payloads),
        "controller_delivery": pipeline.controller_delivery,
        "errors": errors,
        "stale_or_invalid_cam_events": {str(k): v for k, v in stale_or_invalid_cams.items()},
        "tracked_class_observations": dict(class_det_counts),
        "gate_summary": gate_summary,
        "truck_cls3_gate_crossings": truck_gate_crossings,
        "moto_pools": {d: dict(p) for d, p in corridor.moto_pools.items()},
        "car_pools": {d: dict(p) for d, p in corridor.car_pools.items()},
        "schema_count_mismatches": schema_count_mismatches,
        "schema_class_mismatches": schema_class_mismatches,
        "spillback_events": spillback_events,
        "outgoing_full_events": outgoing_full_events,
    }
    print(json.dumps(summary, indent=2))
    return summary


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run .avi multi-camera stress test against trained YOLO weights.")
    parser.add_argument(
        "--model",
        default=os.path.join(REPO, "models", "yolo26s_thai_traffic_manual_v1_640.pt"),
        help="Path to trained YOLO .pt or .engine file",
    )
    parser.add_argument("--device", default="mps", help="Inference device (e.g. mps, cuda:0, cpu)")
    parser.add_argument("--shadow-steps", type=int, default=200, help="Steps for 5-camera shadow run")
    parser.add_argument("--controller-steps", type=int, default=120, help="Steps for 6-camera controller run")
    args = parser.parse_args(argv)

    run_stress(
        "5-Camera Standard AVI Stress (Shadow)",
        ["north", "south", "east", "west", "northeast"],
        steps=args.shadow_steps,
        model_path=args.model,
        device=args.device,
        output_mode="shadow",
    )
    run_stress(
        "6-Camera Corridor + North Upstream AVI Stress (Controller)",
        ["north", "south", "east", "west", "northeast", "north_upstream"],
        steps=args.controller_steps,
        model_path=args.model,
        device=args.device,
        output_mode="controller",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
