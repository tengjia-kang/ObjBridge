#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ARTIFACTS="${OBJBRIDGE_ARTIFACTS:?Set OBJBRIDGE_ARTIFACTS to the local Level-1 artifact directory.}"
OUT="${OUT:-${ROOT}/outputs/main}"

PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
  python "${ROOT}/tools/verify_release.py" --repo "${ROOT}" --artifacts "${ARTIFACTS}"
PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
  python "${ROOT}/tools/reproduce_main.py" --artifacts "${ARTIFACTS}" --output "${OUT}"
PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
  python "${ROOT}/tools/make_tables.py" --results "${OUT}/main_results.json" --output "${OUT}/table_main.tex"
echo "Reproduction completed: ${OUT}/main_results.json and ${OUT}/table_main.tex"
