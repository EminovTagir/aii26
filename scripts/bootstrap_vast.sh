#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${1:-$PWD}"
VENV_DIR="${ROOT_DIR}/.venv"

python3 -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"
python -m pip install --upgrade pip wheel setuptools
python -m pip install -r "${ROOT_DIR}/requirements.txt"

mkdir -p \
  "${ROOT_DIR}/data/raw" \
  "${ROOT_DIR}/artifacts/prepared" \
  "${ROOT_DIR}/artifacts/oof" \
  "${ROOT_DIR}/artifacts/test_preds" \
  "${ROOT_DIR}/artifacts/submissions"

echo "Bootstrap complete: ${VENV_DIR}"

