#!/usr/bin/env bash
# Télécharge Imagenette 160 px et prépare le sous-ensemble utilisé pour le test réel.
# Source : https://github.com/fastai/imagenette (sous-ensemble d'ImageNet).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${ROOT}/.venv/bin/python"
DATA="${ROOT}/data"
ARCHIVE="${DATA}/imagenette2-160.tgz"
SRC="${DATA}/imagenette2-160"
OUT="${DATA}/imagenette_church_600"

mkdir -p "${DATA}"
if [[ ! -f "${SRC}/val/n03028079/n03028079_31602.JPEG" ]]; then
  if [[ ! -f "${ARCHIVE}" ]]; then
    curl -L --fail --progress-bar \
      -o "${ARCHIVE}" \
      "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz"
  fi
  tar -xzf "${ARCHIVE}" -C "${DATA}"
fi

"${PY}" "${ROOT}/scripts/prepare_dataset.py" \
  --source "${SRC}/train" \
  --target "${SRC}/val/n03028079/n03028079_31602.JPEG" \
  --out "${OUT}" \
  --count 600 \
  --seed 42 \
  --square-target \
  --target-size 256

echo "Dataset prêt : ${OUT}"
