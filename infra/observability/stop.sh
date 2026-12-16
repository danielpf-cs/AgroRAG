#!/usr/bin/env bash
set -euo pipefail
for service in agrorag-grafana agrorag-prometheus agrorag-tempo; do
    if podman container exists "$service"; then
        podman stop "$service"
    fi
done
