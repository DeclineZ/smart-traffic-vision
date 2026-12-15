#!/bin/sh
# Container entrypoint for Smart Traffic Vision. See deploy/DOCKER.md.
#
#   run [args]            start the measurement runner (default command)
#   check [args]          validate configuration, sources and model, then exit
#   selftest              GPU, TensorRT, NVDEC decoding and broker checks
#   build-engine [640|960]  build a TensorRT engine for THIS GPU into /models
#   parity [640|960]      compare that engine with its .pt on recorded footage
#   healthcheck           Docker HEALTHCHECK: unhealthy only if the runner is hung/dead
#   <anything else>       executed as given (e.g. bash, python -m tools.xyz)
#
# Runner settings come from the environment (vision.env): VISION_MODEL,
# VISION_MODEL_SHA256, VISION_OUTPUT_MODE, VISION_CONTROLLER_CONFIG,
# VISION_SOURCES_FILE, VISION_INTERSECTION_ID, VISION_SOURCE_ID, VISION_DECODER,
# VISION_CAMERAS, MQTT_URL, MQTT_USERNAME, MQTT_PASSWORD, MQTT_TLS_CA.
set -eu

cd /app
# /tmp is an empty tmpfs at runtime; create the cache/config dirs the image's ENV points at.
mkdir -p "${YOLO_CONFIG_DIR:-/tmp/ultralytics}" "${MPLCONFIGDIR:-/tmp/matplotlib}" "${XDG_CACHE_HOME:-/tmp/cache}"

die() {
    echo "entrypoint: $*" >&2
    exit 2
}

model_for() {
    case "$1" in
        640|960) echo "yolo26s_thai_traffic_manual_v1_$1" ;;
        *) die "image size must be 640 or 960, got '$1'" ;;
    esac
}

runner() {
    model_args=""
    if [ -n "${VISION_MODEL:-}" ]; then
        [ -f "$VISION_MODEL" ] || die "VISION_MODEL not found: $VISION_MODEL (engines must be built first: build-engine)"
        model_args="--model $VISION_MODEL"
    fi
    if [ "${VISION_OUTPUT_MODE:-shadow}" = "controller" ] && [ -z "${VISION_MODEL_SHA256:-}" ]; then
        die "controller output requires VISION_MODEL_SHA256 (the approved model's hash)"
    fi
    # VISION_CAMERAS is a space-separated list, e.g. "north south east west northeast".
    # shellcheck disable=SC2086
    exec python run_multi_camera.py $model_args ${VISION_CAMERAS:+--cameras $VISION_CAMERAS} "$@"
}

cmd="${1:-run}"
[ $# -gt 0 ] && shift

case "$cmd" in
    run)
        runner "$@"
        ;;
    check)
        runner --check-config "$@"
        ;;
    selftest)
        exec python -m tools.gpu_selftest "$@"
        ;;
    healthcheck)
        # tools.healthcheck exits 2 for a stale/missing health file. Docker reserves
        # exit 2, so report any failure as 1. Camera or delivery faults (exit 1
        # without --stale-only) must not restart a healthy process.
        python -m tools.healthcheck --file "${VISION_HEALTH_FILE:-/run/traffic-vision/health.json}" \
            --max-age "${VISION_HEALTH_MAX_AGE:-15}" --stale-only --startup-grace 60 || exit 1
        ;;
    build-engine)
        size="${1:-640}"
        name="$(model_for "$size")"
        [ -w /models ] || die "/models is not writable; mount the vision-models volume"
        cp "/app/models/$name.pt" "/models/$name.pt"
        if [ "$size" = "960" ]; then
            # Fixed-size FP32 build: the dynamic 960 export runs out of memory on 8 GB GPUs.
            python export_trt.py --model "/models/$name.pt" --imgsz 960 --batch 8 --no-half --workspace 4 --fixed-size
        else
            python export_trt.py --model "/models/$name.pt" --imgsz 640 --batch 8 --no-half
        fi
        hash="$(sha256sum "/models/$name.engine" | cut -d' ' -f1)"
        echo
        echo "Engine built for this GPU. Run 'parity $size' before using it, then set in vision.env:"
        echo "  VISION_MODEL=/models/$name.engine"
        echo "  VISION_MODEL_SHA256=$hash"
        ;;
    parity)
        size="${1:-640}"
        name="$(model_for "$size")"
        [ -f "/models/$name.engine" ] || die "/models/$name.engine not found; run build-engine $size first"
        ls videos/*.avi >/dev/null 2>&1 || die "parity needs the recorded footage mounted at /app/videos"
        out=/var/log/traffic-vision/trt-parity-$size.json
        [ -w /var/log/traffic-vision ] || out=/tmp/trt-parity-$size.json
        exec python -m tools.trt_parity --engine "/models/$name.engine" --model "/app/models/$name.pt" \
            --imgsz "$size" --out "$out"
        ;;
    *)
        exec "$cmd" "$@"
        ;;
esac
