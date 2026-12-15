#!/bin/sh
# Host-side watchdog for the traffic-vision container (run by the systemd timer).
# Docker's HEALTHCHECK only marks a hung runner "unhealthy"; it never restarts
# it. This restarts the container when that happens. Camera or delivery faults
# do not make the container unhealthy (the healthcheck uses --stale-only), so
# they never trigger a restart.
set -eu
name="${1:-traffic-vision}"
status="$(docker inspect --format '{{if .State.Health}}{{.State.Health.Status}}{{else}}none{{end}}' "$name" 2>/dev/null || echo missing)"
case "$status" in
    unhealthy)
        echo "traffic-vision watchdog: $name is unhealthy (health file stale); restarting"
        docker restart --time 60 "$name"
        ;;
    missing)
        echo "traffic-vision watchdog: container $name not found" >&2
        exit 1
        ;;
    *)
        ;;
esac
