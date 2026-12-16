#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

start_or_create() {
    local name="$1"
    shift
    if podman container exists "$name"; then
        podman start "$name"
    else
        podman run --detach --name "$name" "$@"
    fi
}

podman volume create agrorag-tempo-v1 >/dev/null
podman volume create agrorag-prometheus-v1 >/dev/null
podman volume create agrorag-grafana-v1 >/dev/null

start_or_create agrorag-tempo \
    --network host \
    -v "$HERE/tempo.yaml:/etc/tempo.yaml:ro,Z" \
    -v agrorag-tempo-v1:/var/tempo:U \
    docker.io/grafana/tempo:2.10.10 -config.file=/etc/tempo.yaml

start_or_create agrorag-prometheus \
    --network host \
    -v "$HERE/prometheus.yaml:/etc/prometheus/prometheus.yml:ro,Z" \
    -v agrorag-prometheus-v1:/prometheus:U \
    docker.io/prom/prometheus:v3.17.0 \
    --config.file=/etc/prometheus/prometheus.yml \
    --storage.tsdb.path=/prometheus \
    --storage.tsdb.retention.time=7d \
    --web.listen-address=127.0.0.1:9090

if ! podman container exists agrorag-grafana; then
    read -rs -p "Choose a local Grafana admin password (min 8 chars): " GF_SECURITY_ADMIN_PASSWORD
    echo
    if [ "${#GF_SECURITY_ADMIN_PASSWORD}" -lt 8 ]; then
        echo "Grafana password too short." >&2
        exit 1
    fi
    export GF_SECURITY_ADMIN_PASSWORD
fi

start_or_create agrorag-grafana \
    --network host \
    -e GF_SECURITY_ADMIN_PASSWORD \
    -e GF_SERVER_HTTP_ADDR=127.0.0.1 \
    -e GF_SERVER_HTTP_PORT=3000 \
    -e GF_USERS_ALLOW_SIGN_UP=false \
    -e GF_ANALYTICS_REPORTING_ENABLED=false \
    -e GF_ANALYTICS_CHECK_FOR_UPDATES=false \
    -v agrorag-grafana-v1:/var/lib/grafana:U \
    -v "$HERE/grafana/provisioning:/etc/grafana/provisioning:ro,Z" \
    -v "$HERE/grafana/dashboards:/var/lib/grafana/dashboards:ro,Z" \
    docker.io/grafana/grafana:13.4.0
unset GF_SECURITY_ADMIN_PASSWORD || true

echo "Containers started; verify readiness:"
echo "Grafana: http://127.0.0.1:3000"
echo "Prometheus: http://127.0.0.1:9090/targets"
echo "Tempo: http://127.0.0.1:3200/ready"
