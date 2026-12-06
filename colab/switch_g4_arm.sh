#!/usr/bin/env bash
# Switch Colab G4 (RTX PRO 6000 96GB) cleanly between SWE-bench Pro comparison arms:
#   stock    -> Official thinkingmachines/Inkling-2-Mini weights + stock TensorFold v3.5 directly on :8888
#   derisked -> Blackfrost-AI/Inkling-2-Mini-Derisked weights + stock TensorFold v3.5 directly on :8888
#   ours     -> Blackfrost-Research/Zero-Cool-Mini weights + TensorFold v6h (:8889) + Consensus v5.5 proxy (:8888)
#
# Usage:
#   ./switch_g4_arm.sh stock
#   ./switch_g4_arm.sh derisked
#   ./switch_g4_arm.sh ours
set -euo pipefail
ARM="${1:?Usage: $0 <stock|derisked|ours>}"
COLAB_DIR="$(cd "$(dirname "$0")" && pwd)"
COLAB_BIN="${COLAB_BIN:-$HOME/.local/bin/colab}"
SESSION="${SESSION:-inkling2}"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/id_ed25519}"

if [ -f "$COLAB_DIR/tunnel.pid" ]; then
  kill "$(cat "$COLAB_DIR/tunnel.pid")" 2>/dev/null || true
  rm -f "$COLAB_DIR/tunnel.pid"
fi
for pid in $(ps -eo pid,args | awk -v s="$SESSION" '$0 ~ ("colab ssh --proxy-mode -s " s) && !/awk/ {print $1}'); do
  kill "$pid" 2>/dev/null || true
done
sleep 5

SSH_OPTS=(-F /dev/null -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=30 \
  -o "ProxyCommand=${COLAB_BIN} ssh --proxy-mode -s ${SESSION} -i ${SSH_KEY}" \
  -i "$SSH_KEY")

if [ "$ARM" = "stock" ] || [ "$ARM" = "derisked" ]; then
  if [ "$ARM" = "stock" ]; then
    HF_REPO="thinkingmachines/Inkling-2-Mini"
    MDIR="/content/inkling2/models/Inkling-2-Mini"
    MNAME="Inkling-2-Mini"
  else
    HF_REPO="Blackfrost-AI/Inkling-2-Mini-Derisked"
    MDIR="/content/inkling2/models/Inkling-2-Mini-Derisked"
    MNAME="Inkling-2-Mini-Derisked"
  fi
  ssh "${SSH_OPTS[@]}" root@colab "
    set -euo pipefail
    if [ ! -f '$MDIR/config.json' ]; then
      echo '[g4-$ARM] Downloading $HF_REPO to $MDIR...'
      python3 -c 'from huggingface_hub import snapshot_download; snapshot_download(\"$HF_REPO\", local_dir=\"$MDIR\")'
    fi

    for pid in \$(ps -eo pid,args | awk '/consensus_v[45]_proxy\.py|tensorfold-native/ && !/awk/ {print \$1}'); do
      kill \"\$pid\" 2>/dev/null || true
    done
    sleep 2

    if [ ! -x /content/inkling2/v35/native/bin/tensorfold-native ]; then
      mkdir -p /content/inkling2/v35
      tar -xzf /content/inkling2/tensorfold-prebuilt.tar.gz -C /content/inkling2/v35 --strip-components=2 opt/tensorfold 2>/dev/null || \
        tar -xzf /content/inkling2/tensorfold-prebuilt.tar.gz -C /content/inkling2/v35
    fi

    BIN=\$(find /content/inkling2/v35 -name tensorfold-native -type f | head -n 1)
    set -a; source /content/inkling2/secret.env; set +a
    setsid \"\$BIN\" serve '$MDIR' \
      --name '$MNAME' \
      --host 127.0.0.1 --port 8888 \
      --context 262144 --parallel 8 --max-tokens 65536 \
      --temperature 1.0 --top-p 1.0 --top-k 0 \
      --thinking --reasoning-effort max \
      --drafter /content/inkling2/models/Inkling-2-Mini-DFlash2 \
      --vision --vision-max-images 32 --vision-image-tokens 16384 \
      --kv-cache fp8 \
      > /content/inkling2/server_${ARM}.log 2>&1 < /dev/null &
    for i in \$(seq 1 60); do
      if curl -sf http://127.0.0.1:8888/health >/dev/null 2>&1; then
        echo '[g4-$ARM] READY on :8888 ($HF_REPO + stock TensorFold v3.5)'
        exit 0
      fi
      sleep 2
    done
    tail -n 30 /content/inkling2/server_${ARM}.log
    exit 1
  "
elif [ "$ARM" = "ours" ]; then
  PROXY_SRC="${PROXY_SRC:-$(cd "$(dirname "$0")/.." && pwd)/proxy/consensus_v5_proxy.py}"
  ssh "${SSH_OPTS[@]}" root@colab '
    set -euo pipefail
    cat > /content/inkling2/consensus_v5_proxy.py
    chmod +x /content/inkling2/consensus_v5_proxy.py
    for pid in $(ps -eo pid,args | awk "/consensus_v[45]_proxy\.py|tensorfold-native/ && !/awk/ {print \$1}"); do
      kill "$pid" 2>/dev/null || true
    done
    sleep 2

    set -a; source /content/inkling2/secret.env; set +a
    export TF_INKLING2_SHARED_KV=1
    export TF_INKLING2_KV_HOST_GIB=0
    export TF_INKLING2_FULL_KV_BF16=1
    export TF_INKLING2_COST_PROFILE=sm120
    export TF_INKLING2_THINK_WARN_MAX=32768
    export TF_REASONING_FIELD=both
    setsid /opt/tensorfold/native/bin/tensorfold-native serve /content/inkling2/models/Zero-Cool-Mini \
      --name Inkling-2-Mini-Derisked \
      --host 127.0.0.1 --port 8889 \
      --context 262144 --parallel 8 --max-tokens 65536 \
      --temperature 1.0 --top-p 1.0 --top-k 0 \
      --thinking --reasoning-effort max \
      --drafter /content/inkling2/models/Inkling-2-Mini-DFlash2 \
      --vision --vision-max-images 32 --vision-image-tokens 16384 \
      --kv-cache fp8 \
      > /content/inkling2/server_v6h.log 2>&1 < /dev/null &
    for i in $(seq 1 60); do
      if curl -sf http://127.0.0.1:8889/health >/dev/null 2>&1; then
        break
      fi
      sleep 2
    done
    curl -sf http://127.0.0.1:8889/health >/dev/null
    export DEFAULT_CONSENSUS=1
    export TOOL_CONSENSUS_RTOK=6000
    export TOOL_QUORUM_CANCEL=1
    export LOOP_GUARD=1
    export TOOL_THINK_BUDGET=20480
    export CONTEXT_COMPACT=1
    setsid python3 -u /content/inkling2/consensus_v5_proxy.py > /content/inkling2/consensus_v5.log 2>&1 < /dev/null &
    sleep 2
    curl -sf http://127.0.0.1:8888/health >/dev/null
    echo "[g4-ours] READY on :8888 (Zero-Cool-Mini + v6h SHARED_KV=1 FULL_BF16 sm120 + Consensus v5.5 DEFAULT-ON)"
  ' < "$PROXY_SRC"
else
  echo "Unknown arm: $ARM (expected stock, derisked, or ours)" >&2
  exit 1
fi

sleep 6
"$COLAB_DIR/inkling2-colab" tunnel
