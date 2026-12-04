#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
./scripts/compose.sh config --quiet
case "${1:-}" in
  --portable)
    package=${2:?Usage: ./install.sh --portable /path/to/extracted/portable-package}
    package=$(realpath "$package")
    (cd "$package" && sha256sum -c SHA256SUMS.txt)
    if docker info >/dev/null 2>&1; then D=(docker); else D=(sudo docker); fi
    gzip -dc "$package/docker-images.tar.gz" | "${D[@]}" load
    ;;
  ""|--build) ./scripts/compose.sh build ;;
  *) echo 'Usage: ./install.sh [--build | --portable /path/to/portable-package]' >&2; exit 2 ;;
esac
# An existing named volume keeps its old node_modules after an image rebuild.
# Refresh it from the lockfile so pulling dependency changes is sufficient.
./scripts/compose.sh run --rm --no-deps studio npm ci
./start.sh
