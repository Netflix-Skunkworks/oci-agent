#!/usr/bin/env bash
# Full PLM five-arm capability ablation — replication entry point.
#
# Prerequisites (set by the replicator — nothing is hardcoded):
#   ANTHROPIC_BASE_URL   gateway or https://api.anthropic.com
#   ANTHROPIC_API_KEY    replicator's API key (or a gateway placeholder)
#   OPENAI_BASE_URL      unset, unless using an OpenAI-compatible proxy
#
# Usage:
#   export ANTHROPIC_BASE_URL=...
#   export ANTHROPIC_API_KEY=...
#   bash evals/plm/run_replication.sh
#
# Outputs:
#   output/plm_baseline_vs_scaffolded/   per-config arm results + summary.json
#   evals/plm/plot.png                   forest plot
#   output/plm_replication/              timestamped run logs

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-python3}"
MODEL="${MODEL:-claude-sonnet-4-6}"
LOG_DIR="${REPO_ROOT}/output/plm_replication"
TIMESTAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOG="${LOG_DIR}/run_${TIMESTAMP}.log"

mkdir -p "$LOG_DIR"

if [[ -z "${ANTHROPIC_BASE_URL:-}" ]]; then
  echo "ANTHROPIC_BASE_URL is not set (export your gateway or https://api.anthropic.com)." >&2
  exit 1
fi
if [[ -z "${ANTHROPIC_API_KEY:-}" ]]; then
  echo "ANTHROPIC_API_KEY is not set (export your API key)." >&2
  exit 1
fi

{
  echo "=== PLM replication run ==="
  echo "started:  $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "repo:     ${REPO_ROOT}"
  echo "python:   ${PYTHON}"
  echo "model:    ${MODEL}"
  echo

  echo "--- materialize datasets ---"
  env -u OPENAI_BASE_URL "$PYTHON" -m evals.plm.materialize

  echo
  echo "--- five-arm eval (fresh) ---"
  env -u OPENAI_BASE_URL "$PYTHON" -m evals.plm.baseline_vs_scaffolded \
    --model "$MODEL" \
    --fresh

  echo
  echo "--- render forest + scatter plots ---"
  "$PYTHON" -m evals.plm.plot

  echo
  echo "finished: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
} 2>&1 | tee "$LOG"

echo "Log -> ${LOG}"
