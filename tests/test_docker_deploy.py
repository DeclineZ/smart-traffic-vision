"""Guards for the container deployment files (Dockerfile, compose, entrypoint, self-test)."""

from __future__ import annotations

import hashlib
import os
import unittest
from unittest import mock

import yaml

from tools import gpu_selftest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _read(rel: str) -> str:
    path = os.path.join(REPO, rel)
    if not os.path.exists(path):  # inside the image: deployment files are not copied in
        raise unittest.SkipTest(f"{rel} not present")
    with open(path, encoding="utf-8", newline="") as f:
        return f.read()


def _env_example() -> dict:
    out = {}
    for line in _read("deploy/docker/vision.docker.env.example").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            out[k] = v
    return out


class ComposeFiles(unittest.TestCase):
    def services(self, rel):
        return yaml.safe_load(_read(rel))["services"]

    def test_vision_gets_the_video_capability_for_nvdec(self):
        for rel in ("docker-compose.yml", "docker-compose.replay.yml"):
            devices = self.services(rel)["vision"]["deploy"]["resources"]["reservations"]["devices"]
            self.assertIn("video", devices[0]["capabilities"], rel)
        self.assertIn("NVIDIA_DRIVER_CAPABILITIES=compute,utility,video", _read("Dockerfile"))

    def test_field_stack_has_no_bundled_broker_and_restarts(self):
        services = self.services("docker-compose.yml")
        self.assertEqual(set(services), {"vision"})
        vision = services["vision"]
        self.assertEqual(vision["restart"], "unless-stopped")
        self.assertEqual(vision["network_mode"], "host")
        self.assertTrue(vision["read_only"])
        self.assertIn("healthcheck", vision["healthcheck"]["test"])

    def test_replay_stack_never_uses_controller_output(self):
        vision = self.services("docker-compose.replay.yml")["vision"]
        self.assertEqual(vision["environment"]["VISION_OUTPUT_MODE"], "shadow")
        self.assertIn("--replay-fps", vision["command"])


class ContainerFiles(unittest.TestCase):
    def test_linux_files_have_lf_endings(self):
        for rel in ("Dockerfile", "deploy/docker/entrypoint.sh", "deploy/docker/traffic-vision-docker-watchdog.sh",
                    "deploy/docker/vision.docker.env.example", "docker-compose.yml", "docker-compose.replay.yml"):
            self.assertNotIn("\r\n", _read(rel), rel)

    def test_image_uses_a_cuda_enabled_ffmpeg(self):
        # imageio-ffmpeg's Linux binary has no CUDA hwaccel/scale_cuda: NVDEC would silently fall back to CPU.
        dockerfile = _read("Dockerfile")
        self.assertIn("VISION_FFMPEG=/usr/bin/ffmpeg", dockerfile)
        self.assertRegex(dockerfile, r"apt-get install[^\n]* ffmpeg ")

    def test_uv_cache_stays_out_of_the_image(self):
        # XDG_CACHE_HOME points into /tmp, so uv must be told to use the cache mount (an 18 GB leak otherwise).
        dockerfile = _read("Dockerfile")
        self.assertIn("--mount=type=cache,target=/root/.cache/uv", dockerfile)
        self.assertIn("UV_CACHE_DIR=/root/.cache/uv", dockerfile)

    def test_healthcheck_never_reports_docker_reserved_exit_2(self):
        script = _read("deploy/docker/entrypoint.sh")
        block = script[script.index("    healthcheck)"):script.index("    build-engine)")]
        self.assertIn("--stale-only", block)
        self.assertIn("|| exit 1", block)

    def test_env_example_pins_the_baked_model(self):
        env = _env_example()
        self.assertTrue(env["VISION_MODEL"].startswith("/app/models/"))
        self.assertEqual(len(env["VISION_MODEL_SHA256"]), 64)
        local = os.path.join(REPO, "models", os.path.basename(env["VISION_MODEL"]))
        if not os.path.exists(local):
            self.skipTest("weights are git-ignored and not present")
        with open(local, "rb") as f:
            self.assertEqual(hashlib.sha256(f.read()).hexdigest(), env["VISION_MODEL_SHA256"])

    def test_dockerignore_ships_the_models_the_image_needs(self):
        ignore = _read(".dockerignore")
        for size in (640, 960):
            self.assertIn(f"!models/yolo26s_thai_traffic_manual_v1_{size}.pt", ignore)
        self.assertNotIn("!videos", ignore)


class SelfTest(unittest.TestCase):
    def test_every_check_runs_and_any_failure_exits_1(self):
        calls = []

        def ok(name):
            return lambda *a, **k: calls.append(name) or "fine"

        def boom(*a, **k):
            calls.append("tensorrt")
            raise ImportError("no tensorrt")

        with mock.patch.multiple(gpu_selftest, check_cuda=ok("cuda"), check_tensorrt=boom,
                                 check_ffmpeg=ok("ffmpeg"), check_nvdec=ok("nvdec")), \
                mock.patch("builtins.print"):
            rc = gpu_selftest.main(["--skip-model"])
        self.assertEqual(rc, 1)
        self.assertEqual(calls, ["cuda", "tensorrt", "ffmpeg", "nvdec"])

    def test_all_pass_exits_0(self):
        with mock.patch.multiple(gpu_selftest, check_cuda=lambda: "x", check_tensorrt=lambda: "x",
                                 check_ffmpeg=lambda: "x", check_nvdec=lambda: "x"), \
                mock.patch("builtins.print"):
            self.assertEqual(gpu_selftest.main(["--skip-model"]), 0)


if __name__ == "__main__":
    unittest.main()
