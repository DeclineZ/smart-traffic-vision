# Running the vision runner in Docker

The container runs the same `run_multi_camera.py` as the native systemd install in
[README.md](README.md), with the same settings, health file, exit codes and output
modes. Use one or the other on a PC, never both at once.

## Files

| File | Purpose |
|---|---|
| `Dockerfile` | Debian 13 + Python 3.12 + torch 2.11 (CUDA 12.8) + TensorRT 11.2 + Debian's ffmpeg 7.1 (CUDA decode, `scale_cuda`), non-root user `traffic` (uid 10001), read-only app |
| `requirements-docker.txt` / `.lock` | Linux dependencies; the lock pins the versions verified on the dev laptop |
| `.dockerignore` | Allow-list: code, calibration, tests and the two approved `.pt` files only |
| `docker-compose.yml` | **Site PC**: vision only, host networking, real broker from `/etc/traffic-vision/vision.env` |
| `docker-compose.replay.yml` | **Rehearsal** (desktop / WSL2): recorded footage + a throwaway Mosquitto, shadow output only |
| `deploy/docker/entrypoint.sh` | Commands: `run`, `check`, `selftest`, `build-engine`, `parity`, `healthcheck` |
| `deploy/docker/vision.docker.env.example` | Template for `/etc/traffic-vision/vision.env` |
| `deploy/docker/traffic-vision-docker-watchdog.*` | Host timer that restarts the container when the runner hangs |
| `tools/gpu_selftest.py` | CUDA, TensorRT, NVDEC decode, model and broker checks (also works natively) |

### Three things that differ from a plain "docker run --gpus all"

1. **NVDEC needs the `video` driver capability.** The image sets
   `NVIDIA_DRIVER_CAPABILITIES=compute,utility,video` and compose requests
   `[gpu, compute, utility, video]`. Without it, decoding falls back to the CPU and the
   log still says `cuda:0`, but 8 cameras no longer keep up. `selftest` catches this.
2. **ffmpeg comes from Debian, not imageio-ffmpeg.** The imageio-ffmpeg binary that
   works on Windows has no CUDA decoding on Linux. The image sets
   `VISION_FFMPEG=/usr/bin/ffmpeg` (Debian 13's ffmpeg 7.1, the same major version
   as the dev laptop's).
3. **TensorRT engines are built on the PC that runs them** (`build-engine`), into the
   `vision-models` volume. Engines from another GPU or TensorRT version are invalid.
   The image ships the `.pt` weights, which run anywhere (slower).

A Docker `HEALTHCHECK` only marks a container *unhealthy*; Docker does not restart it.
On the site PC the watchdog timer does the restart (part B, step 8).

## Build inputs

The weights and footage are git-ignored. Before building from a clone, copy in:

- `models/yolo26s_thai_traffic_manual_v1_640.pt` (sha256 `04b22459…5f55f5`)
- `models/yolo26s_thai_traffic_manual_v1_960.pt` (sha256 `74c33d8c…970225`)
- For rehearsal and engine parity only: `videos/cam44_north.avi`, `cam43_south.avi`,
  `cam03_east.avi`, `cam46_west.avi`, `cam45_northeast.avi`

Check hashes with `sha256sum models/*.pt`. Without the `.pt` files the build fails
at `COPY`.

## Verified on the dev laptop (15 Dec 2026)

Docker Desktop on WSL2, RTX 5060 Laptop, driver 617.42, image built from this repo:

| Check | Result |
|---|---|
| `selftest --broker` | 6/6 PASS: CUDA (torch 2.11.0+cu128), TensorRT 11.2.1.2, `/usr/bin/ffmpeg` with CUDA, NVDEC 1080p -> 640x360, model, broker |
| `build-engine 640` | built in 85 s |
| `parity 640` | PASSED for batch 1-5: 99.9% boxes matched, class agreement 100%, lane occupancy MAE <= 0.006 |
| Replay stack on the engine | 5/5 cameras GPU-decoded and valid, `meta.fps` 12.5, MQTT 0 failures, 0 errors, container `(healthy)`, GPU ~11% |
| Unit tests inside the image | 228 pass; the other 13 need Node.js, the videos or the compose files, which the image leaves out on purpose |

Not yet tested anywhere: Ubuntu host + NVIDIA Container Toolkit, `network_mode: host` with RTSP cameras,
the real broker, the watchdog timer, 8 cameras, and endurance. Those are part B/C.

Known calibration warnings (not Docker issues): lane overlaps on south/west/northeast, and
`config_north.json` references `reference/config_north-20261103T142456790145Z.jpg`, which is not in the repo.

---

## Part A: rehearsal on Windows + WSL2 (Docker Desktop)

Needs: Windows 11, a current NVIDIA driver (≥ 570), Docker Desktop with the WSL2
backend. Docker Desktop passes the GPU through by itself; nothing to install
inside WSL. Run from the repo folder (PowerShell or a WSL shell).

```bash
docker compose -f docker-compose.replay.yml build
docker compose -f docker-compose.replay.yml run --rm vision selftest
```

Expect `5/5 checks passed`. Every line must say PASS; NVDEC decode is the one
that matters most. Then:

```bash
# Engine for this GPU, then compare it with the .pt on the footage (exit 0 = pass)
docker compose -f docker-compose.replay.yml run --rm vision build-engine 640
docker compose -f docker-compose.replay.yml run --rm vision parity 640

# Full stack: runner + local broker
docker compose -f docker-compose.replay.yml up -d
docker compose -f docker-compose.replay.yml logs -f vision        # "GPU decoding h264 ... -> 640x..." per camera
docker compose -f docker-compose.replay.yml exec mosquitto mosquitto_sub -t 'traffic/#' -v -C 3
docker compose -f docker-compose.replay.yml exec vision cat /run/traffic-vision/health.json
docker compose -f docker-compose.replay.yml ps                    # vision shows (healthy) after ~90 s
docker compose -f docker-compose.replay.yml down
```

To run the rehearsal on the engine instead of the `.pt`, add to the `vision`
service's `environment`: `VISION_MODEL: /models/yolo26s_thai_traffic_manual_v1_640.engine`.

Throughput and stability (15 min, recorded footage, results in the log volume):

```bash
docker compose -f docker-compose.replay.yml run --rm vision python -m tools.soak --minutes 15 \
    --model /models/yolo26s_thai_traffic_manual_v1_640.engine --replay-fps 25 \
    --out /var/log/traffic-vision/soak-15min.json
```

WSL2 numbers are indicative only. Sign-off happens on the site PC (part C).

---

## Part B: Ubuntu site PC

### 1. Host software (once)

```bash
# NVIDIA driver >= 570 (CUDA 12.8). Check:
nvidia-smi
# Docker Engine + compose plugin: https://docs.docker.com/engine/install/ubuntu/
# NVIDIA Container Toolkit: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
sudo systemctl enable docker
# The GPU must be visible in a container:
docker run --rm --gpus all ubuntu:24.04 nvidia-smi
```

### 2. Code, configuration and permissions

```bash
sudo mkdir -p /opt/smart-traffic-vision      # clone or copy the repo here, plus the build inputs above
sudo mkdir -p /etc/traffic-vision && sudo chmod 750 /etc/traffic-vision
sudo cp deploy/docker/vision.docker.env.example /etc/traffic-vision/vision.env
sudo cp deploy/sources.example.json /etc/traffic-vision/sources.json
sudo chmod 600 /etc/traffic-vision/vision.env /etc/traffic-vision/sources.json
# The container user (uid 10001) reads sources.json and writes the logs:
sudo chown 10001:10001 /etc/traffic-vision/sources.json
sudo install -d -o 10001 -g 10001 -m 750 /var/log/traffic-vision
```

Edit `/etc/traffic-vision/sources.json` (real RTSP URLs) and `vision.env`
(`MQTT_URL` = the controller's existing broker, credentials, `VISION_OUTPUT_MODE=shadow`
to start). Compose reads `vision.env` on the host; it is not mounted into the container.

### 3. Build

```bash
cd /opt/smart-traffic-vision
sudo docker compose build
```

For a site without internet, build elsewhere and move the image:
`docker save smart-traffic-vision:dev | gzip > stv.tar.gz`, then `docker load < stv.tar.gz`.

### 4. Self-test, including the real broker

```bash
sudo docker compose run --rm vision selftest --broker
```

### 5. TensorRT engine for this GPU (recommended for 5+ cameras)

The parity check needs the five recorded videos in `./videos` and the mount
uncommented in `docker-compose.yml` (`./videos:/app/videos:ro`).

```bash
sudo docker compose run --rm vision build-engine 640     # prints VISION_MODEL and VISION_MODEL_SHA256
sudo docker compose run --rm vision parity 640           # must exit 0
```

Put the printed `VISION_MODEL` and `VISION_MODEL_SHA256` into `vision.env` together.
Comment the videos mount out again afterwards.

### 6. Configuration check (no MQTT, no publishing)

```bash
sudo docker compose run --rm vision check
```

### 7. Start

```bash
sudo docker compose up -d
sudo docker compose logs -f
sudo docker compose ps          # (healthy) after ~90 s
```

`restart: unless-stopped` brings the container back after crashes and reboots.
Exit code 2 (configuration error) keeps restarting with back-off; read the log
and fix the configuration.

### 8. Hung-process watchdog

```bash
sudo cp deploy/docker/traffic-vision-docker-watchdog.service deploy/docker/traffic-vision-docker-watchdog.timer /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now traffic-vision-docker-watchdog.timer
```

The service expects the repo at `/opt/smart-traffic-vision`; edit `ExecStart` otherwise.

### Updating and rolling back

Tag each approved build (`VISION_IMAGE_TAG=2026-12-pilot docker compose build`) and
keep the previous image. To roll back, run `VISION_IMAGE_TAG=<previous> docker compose up -d`.
A new GPU, driver or TensorRT version needs `build-engine` and `parity` again.

---

## Part C: sign-off on the site PC

| Check | How | Pass when |
|---|---|---|
| GPU and decoder | `docker compose run --rm vision selftest --broker` | 6/6 PASS |
| Configuration | `docker compose run --rm vision check` | exit 0 |
| Engine | `parity 640` | exit 0; hash set in `vision.env` |
| Decoder in use | `docker compose logs vision \| grep "GPU decoding"` | one line per camera, no "NVDEC decoding unavailable" warnings |
| Throughput | `meta.fps` in the counts messages (`mosquitto_sub -t traffic/counts/shadow -C 3`): inference batches/s, each batch covers every camera | ≈ 12.5 with 25 FPS cameras and the default `--skip-frames 1` (every camera inferred 12.5 times/s), at the planned camera count |
| Delivery | `controllerDelivery.state` in the health file; subscribe to the topic on the real broker | `publishing`, no `blockers`; messages on `traffic/counts/shadow` (shadow) or `traffic/counts` (controller) |
| Camera outage | unplug one camera for 2 min | its lanes become invalid (not zero); others keep publishing; it recovers |
| Hang recovery | `docker pause traffic-vision` for 3 min, then watch | watchdog restarts it (`journalctl -u traffic-vision-docker-watchdog`) |
| Reboot | reboot the PC | container comes back `(healthy)` without intervention |
| Endurance | 24–72 h in shadow mode | no restarts, flat memory (`docker stats`), throughput steady |

Before trusting throughput numbers, check `nvidia-smi` shows nothing else using the GPU.

---

## Maintenance notes

Regenerate the Linux lock after changing `requirements-docker.txt` (from the repo,
on any OS with `uv`):

```bash
grep -E '^[A-Za-z0-9_.-]+==' requirements-lock.txt | grep -viE '^(torch|torchvision)==' > /tmp/constraints.txt
uv pip compile requirements-docker.txt -c /tmp/constraints.txt --python-version 3.12 \
    --python-platform x86_64-manylinux_2_28 --index-strategy unsafe-best-match \
    --no-header --emit-index-url -o requirements-docker.lock
```

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `selftest`: CUDA FAIL | GPU not passed in: on Ubuntu, NVIDIA Container Toolkit missing or Docker not restarted after `nvidia-ctk runtime configure` |
| `selftest`: NVDEC decode FAIL, CUDA PASS | `video` capability missing (custom compose / `docker run`), or the driver lacks NVDEC (`libnvcuvid`) |
| `Permission denied: /etc/traffic-vision/sources.json` | `chown 10001:10001` on the host file |
| `Permission denied` under `/var/log/traffic-vision` | `install -d -o 10001 -g 10001 /var/log/traffic-vision` |
| `controller output requires VISION_MODEL_SHA256` | Set the model hash in `vision.env` (controller mode refuses an unpinned model) |
| Container `(unhealthy)` but running | Runner hung; the watchdog restarts it within ~30 s. Check the log for the cause |
