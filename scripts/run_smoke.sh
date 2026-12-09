#!/usr/bin/env bash
# Smoke test complet : dataset synthétique, entraînement court, orbite.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${ROOT}/.venv/bin/python"
if [[ ! -x "${PY}" ]]; then
  echo "Créez d'abord le venv : python3 -m venv ${ROOT}/.venv && ${ROOT}/.venv/bin/pip install -r ${ROOT}/requirements.txt" >&2
  exit 1
fi

DEMO="${ROOT}/assets/demo"
RUN="${ROOT}/runs/smoke"

"${PY}" -m photomosaic demo --out "${DEMO}" --count 64 --size 64 --seed 11
"${PY}" -m photomosaic train \
  --target "${DEMO}/target.png" \
  --catalogue "${DEMO}/catalogue" \
  --out "${RUN}" \
  --preset quick \
  --splats 64 \
  --iterations 120 \
  --phase1 40 \
  --assignment-every 40 \
  --image-size 64 \
  --texture-size 32 \
  --chunk-size 512 \
  --orbit-frames 16 \
  --device cpu

echo
echo "Terminé."
echo "  Rendu cible   : ${RUN}/render_pov0.png"
echo "  Orbite        : ${RUN}/orbit/orbit.mp4"
echo "  Planche       : ${RUN}/orbit/orbit_contact_sheet.png"
echo "  Métriques     : ${RUN}/metrics.json"
