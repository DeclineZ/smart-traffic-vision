# syntax=docker/dockerfile:1.7
#
# Smart Traffic Vision runtime image (Linux, NVIDIA GPU).
# Build:   docker compose build            (see deploy/DOCKER.md)
# Needs:   models/yolo26s_thai_traffic_manual_v1_640.pt and _960.pt in the build
#          context. They are git-ignored, so copy them in before building from a clone.
#
# torch, TensorRT and cuDNN come from pip wheels that bundle their own CUDA
# libraries, so a plain Python base is enough. The host only needs an NVIDIA
# driver >= 570 (CUDA 12.8) and the NVIDIA Container Toolkit.
#
# Debian 13 (trixie) because its ffmpeg is 7.1 (the version the NVDEC path was
# tuned and checked with on the dev laptop) and is built with CUDA decoding and
# scale_cuda. The ffmpeg bundled by imageio-ffmpeg on Linux has neither.

FROM python:3.12.16-slim-trixie

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # GPU video decoding (NVDEC) needs the "video" driver capability; the
    # NVIDIA runtime only mounts compute and utility by default.
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,video \
    # The root filesystem is read-only at runtime: keep every cache in /tmp.
    HOME=/tmp \
    XDG_CACHE_HOME=/tmp/cache \
    YOLO_CONFIG_DIR=/tmp/ultralytics \
    MPLCONFIGDIR=/tmp/matplotlib \
    # Never let Ultralytics pip-install packages at runtime.
    YOLO_AUTOINSTALL=false \
    YOLO_OFFLINE=true \
    VISION_FFMPEG=/usr/bin/ffmpeg \
    VISION_HEALTH_FILE=/run/traffic-vision/health.json \
    VISION_LOG_FILE=/var/log/traffic-vision/vision.log \
    VISION_RECORD_PAYLOADS=/var/log/traffic-vision/payloads.jsonl

# ffmpeg: NVDEC decoding (see above). libgl1/libglib2.0-0t64: OpenCV's shared
# libraries. tini: PID 1 that forwards SIGTERM and reaps ffmpeg child processes.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0t64 tini ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.11.28 /uv /usr/local/bin/uv

COPY requirements-docker.lock /tmp/requirements-docker.lock
# The cache mount keeps finished downloads (several GB of CUDA/TensorRT wheels)
# across retries; it is not part of the image. UV_CACHE_DIR must point at the
# mount explicitly: XDG_CACHE_HOME above would otherwise put the cache (~18 GB)
# inside the image under /tmp/cache.
RUN --mount=type=cache,target=/root/.cache/uv \
    UV_CACHE_DIR=/root/.cache/uv UV_HTTP_TIMEOUT=300 UV_HTTP_RETRIES=8 UV_LINK_MODE=copy \
    uv pip install --system --index-strategy unsafe-best-match \
        -r /tmp/requirements-docker.lock \
    && rm /tmp/requirements-docker.lock

RUN groupadd --system --gid 10001 traffic \
    && useradd --system --uid 10001 --gid traffic --home-dir /app --shell /usr/sbin/nologin traffic \
    && install -d -o traffic -g traffic -m 0750 /models /var/log/traffic-vision /run/traffic-vision

WORKDIR /app
# Application source (filtered by .dockerignore), owned by root so the runtime
# user cannot modify it.
COPY . /app
RUN chmod 0755 /app/deploy/docker/entrypoint.sh \
    && python -c "import run_multi_camera, trt_pipeline.nvdec, tools.healthcheck, tools.gpu_selftest"

USER traffic
VOLUME ["/models"]

HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 \
    CMD ["/app/deploy/docker/entrypoint.sh", "healthcheck"]

ENTRYPOINT ["/usr/bin/tini", "--", "/app/deploy/docker/entrypoint.sh"]
CMD ["run"]
