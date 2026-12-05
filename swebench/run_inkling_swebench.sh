#!/usr/bin/env bash
# Run SWE-bench Pro V2 (HostMiniSweAgent + local Docker or Modal) against any OpenAI-compatible Inkling endpoint.
#
# Apple Silicon note:
#   SWE-bench Pro V2 task images are linux/amd64 while Harbor's egress sidecar builds natively (linux/arm64).
#   For ENV_TYPE=docker on arm64 Macs, this wrapper automatically pre-pulls missing task images with
#   `docker pull --platform linux/amd64` and then runs Harbor without DOCKER_DEFAULT_PLATFORM so both
#   containers start cleanly.
#
# From the Inkling checkout, set SWEBENCH_ROOT to your SWE-bench Pro checkout.
# If installed under its local_configs/ directory, the wrapper infers that root.
# Examples (after setting SWEBENCH_ROOT):
#   # 1) Colab G4 endpoint (HARD-51, 2 parallel containers on local Docker):
#   OPENAI_API_BASE=http://127.0.0.1:8888/v1 OPENAI_API_KEY=... \
#     ./swebench/run_inkling_swebench.sh openai/Inkling-2-Mini-Derisked sbp-g4-base datasets/hard51 2 docker
#
#   # 2) Bare-metal / local GPU endpoint (single task test):
#   OPENAI_API_BASE=http://127.0.0.1:8899/v1 OPENAI_API_KEY=... \
#     ./swebench/run_inkling_swebench.sh openai/Inkling-2-Mini-Derisked sbp-local-test datasets/hard51 1 docker -i <instance_id>
#
#   # 3) Authoritative fresh-sandbox re-grade (from the SWE-bench Pro checkout):
#   PYTHONPATH=v2/tooling .venv/bin/harbor run -p datasets/hard51 -e docker -n 2 \
#     -a patch_replay:PatchReplayAgent -m replay --ak source_job=jobs/sbp-g4-base --job-name sbp-g4-base-regrade
set -euo pipefail
SCRIPT_DIR="$(CDPATH= cd -- "$(dirname "$0")" && pwd -P)"
ROOT="${SWEBENCH_ROOT:-$SCRIPT_DIR/..}"
MODEL="${1:?Usage: $0 <litellm_model e.g. openai/Inkling-2-Mini-Derisked> <job_name> [dataset_dir=datasets/hard51] [concurrency=2] [env=docker] [extra harbor args...]}"
JOB_NAME="${2:?Missing job_name}"
DATASET="${3:-datasets/hard51}"
CONC="${4:-2}"
ENV_TYPE="${5:-docker}"
shift $(( $# >= 5 ? 5 : $# ))

if [[ ! -f "$ROOT/v2/tooling/host_mini_swe.py" ]]; then
  echo "Set SWEBENCH_ROOT to the SWE-bench Pro V2 checkout containing v2/tooling/host_mini_swe.py (checked $ROOT)." >&2
  exit 1
fi
CDPATH= cd -- "$ROOT"
ROOT="$(pwd -P)"
if [[ ! -x "$ROOT/.venv/bin/harbor" ]]; then
  echo "Install Harbor in $ROOT/.venv before launching the pilot (see the Inkling README)." >&2
  exit 1
fi
if [[ ! -f "$SCRIPT_DIR/mini_inkling_local.yaml" ]]; then
  echo "Expected mini_inkling_local.yaml beside the wrapper in $SCRIPT_DIR." >&2
  exit 1
fi

export OPENAI_API_BASE="${OPENAI_API_BASE:?Set OPENAI_API_BASE (e.g. http://127.0.0.1:8888/v1)}"
export OPENAI_API_KEY="${OPENAI_API_KEY:?Set OPENAI_API_KEY}"
export PYTHONPATH="$ROOT/v2/tooling:${PYTHONPATH:-}"
unset DOCKER_DEFAULT_PLATFORM || true

# Pre-pull linux/amd64 task images when running local Docker on arm64 Macs
if [ "$ENV_TYPE" = "docker" ] && [ "$(uname -m)" = "arm64" ]; then
  # Collect requested -i <id> args if any; otherwise all tasks in $DATASET
  IDS=()
  prev=""
  for a in "$@"; do
    if [ "$prev" = "-i" ] || [ "$prev" = "--task-name" ]; then
      IDS+=("$a")
    fi
    prev="$a"
  done
  if [ "${#IDS[@]}" -eq 0 ]; then
    while IFS= read -r d; do
      IDS+=("$(basename "$d")")
    done < <(find "$DATASET" -mindepth 1 -maxdepth 1 -type d | sort)
  fi
  for id in "${IDS[@]}"; do
    img="ghcr.io/scaleapi/swe-bench_pro-v2:${id}"
    if ! docker image inspect "$img" >/dev/null 2>&1; then
      echo "[swebench-pro] pre-pulling linux/amd64 image: $img"
      docker pull --platform linux/amd64 "$img"
    fi
  done
fi

exec "$ROOT/.venv/bin/harbor" run \
  -p "$DATASET" \
  -e "$ENV_TYPE" \
  -n "$CONC" \
  -a host_mini_swe:HostMiniSweAgent \
  -m "$MODEL" \
  --ak "config_file=$SCRIPT_DIR/mini_inkling_local.yaml" \
  --job-name "$JOB_NAME" \
  "$@"
