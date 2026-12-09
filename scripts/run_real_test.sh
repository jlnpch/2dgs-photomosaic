#!/usr/bin/env bash
# Test réel de référence : Imagenette 160 px, église, 600 photos, 225 splats.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${ROOT}/.venv/bin/python"

"${ROOT}/scripts/download_imagenette.sh"

mkdir -p "${ROOT}/runs"
"${PY}" -m photomosaic train \
  --target "${ROOT}/data/imagenette_church_600/target.png" \
  --catalogue "${ROOT}/data/imagenette_church_600/catalogue" \
  --out "${ROOT}/runs/real_imagenette_church" \
  --preset demo \
  --splats 225 --image-size 128 --texture-size 128 \
  --iterations 300 --phase1 120 --assignment-every 60 \
  --chunk-size 1024 --orbit-frames 16 --orbit-elevation 10 \
  --max-scale 0.55 --coverage-weight 0.2 --angle-weight 0.35 \
  --device cpu

echo
echo "Résultats : ${ROOT}/runs/real_imagenette_church"
