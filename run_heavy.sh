#!/usr/bin/env bash
# Run a long heavy analysis (factscore | nq | math) on the local GPU model.
# Survives terminal disconnect when launched with nohup/tmux/screen.
# Usage:
#   ./run_heavy.sh {factscore|nq|math}            # keep cached results (default)
#   ./run_heavy.sh {factscore|nq|math} --clean    # wipe cached results first
#   CLEAN=1 ./run_heavy.sh {factscore|nq|math}    # same, via env
#   OVERWRITE=1 ./run_heavy.sh {factscore|nq|math} # same, via env
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-${SCRIPT_DIR}}"
PY="${PYTHON:-python3}"
LOCK="${HOME}/.heavy_run.lock"
LOGDIR="${REPO}/out/logs"

TARGET="${1:-}"
shift || true
CLEAN_FLAG=0
for arg in "$@"; do
  case "$arg" in
    --clean|--overwrite|--fresh|-f) CLEAN_FLAG=1 ;;
    *) echo "Unknown option: $arg"; exit 2 ;;
  esac
done
# env overrides
if [ "${CLEAN:-0}" = "1" ] || [ "${OVERWRITE:-0}" = "1" ]; then CLEAN_FLAG=1; fi

case "${TARGET}" in
  factscore) MOD="src.factscore";  PAT="src.factscore"; PREFIX="factscore" ;;
  nq)        MOD="src.nq";        PAT="src.nq";        PREFIX="nq" ;;
  math)      MOD="src.math_data"; PAT="src.math_data"; PREFIX="MATH" ;;
  *) echo "Usage: $0 {factscore|nq|math} [--clean]"; exit 2 ;;
esac

export LOCAL_OPENAI_BASE_URL="${LOCAL_OPENAI_BASE_URL:-http://127.0.0.1:11434/v1}"
export LOCAL_MODEL="${LOCAL_MODEL:-gemma3:27b}"
export OAI_KEY="${OAI_KEY:-ollama}"

mkdir -p "${LOGDIR}" "${REPO}/out"

# 1) GPU busy check
if command -v nvidia-smi >/dev/null 2>&1; then
  UTIL="$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null \
          | tr -d ' ' | sort -rn | head -1)"
  if [ "${UTIL:-0}" -gt 20 ] 2>/dev/null; then
    echo "GPU is busy (utilization=${UTIL}%). Aborting."; exit 1
  fi
  echo "GPU util: ${UTIL}%"
fi

# 2) Already-running heavy process check
if pgrep -af python 2>/dev/null | grep -iE "src\.(factscore|nq|math_data)" | grep -v "$$" >/dev/null; then
  echo "A heavy run is already running:"; pgrep -af python | grep -iE "src\.(factscore|nq|math_data)"
  exit 1
fi

# 3) Acquire exclusive lock (same file as gpu_guard.py)
exec 9>"${LOCK}"
if ! flock -n 9; then
  echo "Lock held by another run (${LOCK}). Aborting."; exit 1
fi
echo $$ >&9
cleanup() { flock -u 9 2>/dev/null || true; }
trap cleanup EXIT INT TERM

cd "${REPO}"

# 4) Decide whether to wipe cached results
WIPE=0
if [ "${CLEAN_FLAG}" = "1" ]; then
  WIPE=1
elif [ -t 0 ]; then
  # interactive TTY: ask the user
  echo ""
  echo "Cached results exist for '${TARGET}' (data/${PREFIX}_annotations.jsonl, out/${PREFIX}_*)."
  read -r -p "Overwrite/wipe previous results and run fresh? [y/N] " ans
  case "${ans}" in
    y|Y|yes|YES) WIPE=1 ;;
    *) WIPE=0 ;;
  esac
else
  # non-interactive (nohup): keep cache unless explicitly requested
  WIPE=0
fi

if [ "${WIPE}" = "1" ]; then
  echo "Wiping generated results for ${TARGET} (annotations + input data are preserved)..."
  # Keep data/{prefix}_annotations.jsonl (annotated input) and out/MATH.json (input dataset).
  rm -f "out/${PREFIX}_subclaims.jsonl" "out/${PREFIX}_subclaims_with_scores.jsonl"
  # wipe generated artifacts (txt/png/jsonl merged) for this prefix only
  find out -maxdepth 1 -type f -name "${PREFIX}_*.txt"  -delete 2>/dev/null || true
  find out -maxdepth 1 -type f -name "${PREFIX}_*.png"  -delete 2>/dev/null || true
  find out -maxdepth 1 -type f -name "${PREFIX}_merged_*.jsonl" -delete 2>/dev/null || true
  find out -maxdepth 1 -type f -name "${PREFIX}_hist_*.png" -delete 2>/dev/null || true
  # remove scores file explicitly (already covered) and any stray merged jsonl
  rm -f "out/${PREFIX}_subclaims_with_scores.jsonl"
  echo "Cache cleared (annotations preserved)."
else
  echo "Keeping cached results (incremental run)."
fi

LOG="${LOGDIR}/${TARGET}_$(date +%Y%m%d_%H%M%S).log"
echo "Starting ${TARGET}  (module ${MOD})"
echo "Log: ${LOG}"
if "${PY}" -m "${MOD}" > "${LOG}" 2>&1; then
  RC=0
else
  RC=$?
fi
echo "EXIT CODE: ${RC}"
exit ${RC}
