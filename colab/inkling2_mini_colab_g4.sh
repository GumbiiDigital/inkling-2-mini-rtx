#!/usr/bin/env bash
# Bare-metal Inkling-2-Mini-Derisked (TensorFold v3.5, patches 0001-0050) for Google Colab G4 (RTX PRO 6000 Blackwell, sm_120).
# Defaults: Blackfrost-AI/Inkling-2-Mini-Derisked, 8 concurrent streams x 256k context (262,144),
# --reasoning-effort max, fp8 KV, DFlash2 drafter, native CUDA vision, TF_REASONING_FIELD=both.
#
# Usage:
#   bash inkling2_mini_colab_g4.sh setup    # install/restore binary, fetch + SHA-256 verify weights
#   bash inkling2_mini_colab_g4.sh start    # launch tensorfold-native serve + smoke test + Derisked readiness gate
#   bash inkling2_mini_colab_g4.sh stop     # stop server and free VRAM
#   bash inkling2_mini_colab_g4.sh all      # setup + start
set -euo pipefail

# --- Pinned upstream recipe constants (MiaAI-Lab v3.5) ---
RECIPE_REPO="${RECIPE_REPO:-https://github.com/MiaAI-Lab/Inkling-2-Mini-RTX-PRO-6000-TensorFold.git}"
TF_REPO="${TF_REPO:-https://github.com/jschmied/TensorFold.git}"
TF_REF="${TF_REF:-dc2ca8a1785df6ee5c8489ee7cd18e29cf7b4568}"
ZIG_VERSION="${ZIG_VERSION:-0.17.0}"
ZIG_SHA256="${ZIG_SHA256:-1cbe9df9f27e6b78d14ccbca43b6703a404ef79ef1c463de901d7f088d4e2026}"
XGRAMMAR_REPO="${XGRAMMAR_REPO:-https://github.com/mlc-ai/xgrammar}"
XGRAMMAR_TAG="v0.2.8"
XGRAMMAR_REF="97787376faee5ed8466cfad57c99855e4ce2f6aa"

# --- Checkpoint selection (defaults to Blackfrost-AI/Inkling-2-Mini-Derisked) ---
DERISKED="${DERISKED:-${RERISKED:-1}}"
WORK_ROOT="${WORK_ROOT:-/content/inkling2}"
if [[ "$DERISKED" == 1 ]]; then
  HF_REPO="${HF_REPO:-Blackfrost-AI/Inkling-2-Mini-Derisked}"
  HF_REV="${HF_REV:-main}"
  SERVED_NAME="${SERVED_NAME:-Inkling-2-Mini-Derisked}"
  MODEL_DIR="${MODEL_DIR:-$WORK_ROOT/models/Inkling-2-Mini-Derisked}"
  SHARD_SHA256="${SHARD_SHA256:-b1156b5d53ddabf927a8e3f209eebc5da610d2b90ed8c14a6a945b78080bef21}"
else
  HF_REPO="${HF_REPO:-thinkingmachines/Inkling-2-Mini}"
  HF_REV="${HF_REV:-7a67ae2314b44ef05c87fd1d4d311c58aaeb18f6}"
  SERVED_NAME="${SERVED_NAME:-Inkling-2-Mini}"
  MODEL_DIR="${MODEL_DIR:-$WORK_ROOT/models/Inkling-2-Mini}"
  SHARD_SHA256="${SHARD_SHA256:-65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1}"
fi
MTP_SHA256="${MTP_SHA256:-7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2}"

DRAFTER_REPO="${DRAFTER_REPO:-incoai/Inkling-2-Mini-DFlash2}"
DRAFTER_REV="${DRAFTER_REV:-4f9088ea66c21f2b99ed657d1941c306b03e84d2}"
DRAFTER_SHA256="${DRAFTER_SHA256:-217980ab00d116693fa5946df7bbfd967caf5fac1f529afd541fbd470ddb54ee}"

# --- Workspace paths ---
RECIPE_DIR="$WORK_ROOT/recipe"
DRAFTER_DIR="${DRAFTER_DIR:-$WORK_ROOT/models/Inkling-2-Mini-DFlash2}"
CACHE_DIR="${CACHE_DIR:-$WORK_ROOT/cache}"
LOG_FILE="$WORK_ROOT/server.log"
PID_FILE="$WORK_ROOT/server.pid"
PREFIX="/opt/tensorfold"
PREBUILT_TAR="${PREBUILT_TAR:-$WORK_ROOT/tensorfold-prebuilt.tar.gz}"
DRIVE_CACHE_DIR="${DRIVE_CACHE_DIR:-}"

# --- Build & Serving config (8 x 256k, max reasoning effort, private API key) ---
SM="${SM:-120}"
ZIG_CPU="${ZIG_CPU:-native}"
INSTALL_CUDA_13_3="${INSTALL_CUDA_13_3:-1}"
NATIVE_FP_DECODE="${NATIVE_FP_DECODE:-1}"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8888}"
CONTEXT="${CONTEXT:-262144}"
PARALLEL="${PARALLEL:-8}"
MAX_TOKENS="${MAX_TOKENS:-65536}"
KV_DTYPE="${KV_DTYPE:-fp8}"
DRAFTS="${DRAFTS:-1}"
DRAFTER="${DRAFTER:-dflash2}"
VISION="${VISION:-1}"
VISION_MAX_IMAGES="${VISION_MAX_IMAGES:-32}"
VISION_IMAGE_TOKENS="${VISION_IMAGE_TOKENS:-16384}"
THINKING="${THINKING:-1}"
REASONING_EFFORT="${REASONING_EFFORT:-max}"
TEMPERATURE="${TEMPERATURE:-1.0}"
TOP_P="${TOP_P:-1.0}"
TOP_K="${TOP_K:-0}"

# Optional secret file (chmod 600) uploaded by controller
if [[ -z "${TENSORFOLD_API_KEY:-}" && -f "$WORK_ROOT/secret.env" ]]; then
  # shellcheck disable=SC1091
  source "$WORK_ROOT/secret.env"
fi

log()  { printf '\033[1;36m[colab-tf]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[colab-tf] WARN:\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31m[colab-tf] ERROR:\033[0m %s\n' "$*" >&2; exit 1; }

detect_nvcc() {
  local candidate
  for candidate in /usr/local/cuda-13.3/bin/nvcc /usr/local/cuda-13.2/bin/nvcc /usr/local/cuda/bin/nvcc "$(command -v nvcc 2>/dev/null || true)"; do
    [[ -n "$candidate" && -x "$candidate" ]] && { echo "$candidate"; return 0; }
  done
  return 1
}

nvcc_ver_num() {
  "$1" --version 2>/dev/null | sed -n 's/.*release \([0-9]\+\)\.\([0-9]\+\).*/\1 \2/p' | awk '{printf "%d%02d", $1, $2}'
}

ensure_cuda_runtime_libs() {
  # Needed if prebuilt binary was compiled with CUDA 13.3 and restored onto a fresh Colab VM
  if [[ -d /usr/local/cuda-13.3/lib64 ]]; then
    return 0
  fi
  if [[ "$INSTALL_CUDA_13_3" == 1 ]]; then
    local ubuntu_ver="ubuntu2204"
    if grep -q 'VERSION_ID="24.04"' /etc/os-release 2>/dev/null; then
      ubuntu_ver="ubuntu2404"
    fi
    if [[ ! -f /etc/apt/sources.list.d/cuda-${ubuntu_ver}-x86_64.list ]]; then
      curl -fsSL -o /tmp/cuda-keyring.deb "https://developer.download.nvidia.com/compute/cuda/repos/${ubuntu_ver}/x86_64/cuda-keyring_1.1-1_all.deb"
      dpkg -i /tmp/cuda-keyring.deb >/dev/null
      rm -f /tmp/cuda-keyring.deb
      apt-get update -qq
    fi
    apt-get install -y -qq --no-install-recommends cuda-cudart-13-3 libcublas-13-3 >/dev/null || true
  fi
}

ensure_cuda_toolchain() {
  local nvcc_bin ver
  nvcc_bin=$(detect_nvcc || true)
  ver=0
  [[ -n "$nvcc_bin" ]] && ver=$(nvcc_ver_num "$nvcc_bin" || echo 0)
  log "Detected nvcc: ${nvcc_bin:-none} (version code: $ver)"

  if (( ver < 1302 )) && [[ "$INSTALL_CUDA_13_3" == 1 ]]; then
    log "Installing CUDA 13.3 nvcc + runtime libs for PTX ISA 9.2 (compatible with Colab driver 580+)..."
    local ubuntu_ver="ubuntu2204"
    if grep -q 'VERSION_ID="24.04"' /etc/os-release 2>/dev/null; then
      ubuntu_ver="ubuntu2404"
    fi
    curl -fsSL -o /tmp/cuda-keyring.deb "https://developer.download.nvidia.com/compute/cuda/repos/${ubuntu_ver}/x86_64/cuda-keyring_1.1-1_all.deb"
    dpkg -i /tmp/cuda-keyring.deb
    rm -f /tmp/cuda-keyring.deb
    apt-get update -qq
    apt-get install -y -qq --no-install-recommends cuda-nvcc-13-3 cuda-cudart-dev-13-3 cuda-crt-13-3 cuda-cccl-13-3 libcublas-dev-13-3
    nvcc_bin=/usr/local/cuda-13.3/bin/nvcc
    ver=$(nvcc_ver_num "$nvcc_bin" || echo 0)
    log "Installed nvcc: $nvcc_bin (version code: $ver)"
  fi

  [[ -n "$nvcc_bin" && -x "$nvcc_bin" ]] || die "nvcc not found"
  if (( ver < 1302 )) && [[ "$NATIVE_FP_DECODE" == 1 ]]; then
    warn "nvcc < 13.2 detected (code $ver); disabling NATIVE_FP_DECODE=0 so build succeeds without PTX ISA 9.2"
    NATIVE_FP_DECODE=0
  fi
  NVCC_BIN="$nvcc_bin"
}

check_gpu() {
  command -v nvidia-smi >/dev/null || die "nvidia-smi not found — make sure Colab runtime is set to G4 GPU"
  local info
  info=$(nvidia-smi --query-gpu=name,memory.total,power.limit,driver_version --format=csv,noheader | head -1)
  log "GPU: $info"
}

build_or_restore_engine() {
  mkdir -p "$WORK_ROOT" "$CACHE_DIR/nv"
  if [[ ! -d "$RECIPE_DIR/.git" ]]; then
    log "Cloning MiaAI-Lab recipe (patches 0001-0050 + tools)..."
    git clone --depth 1 "$RECIPE_REPO" "$RECIPE_DIR"
  fi

  local patch_hash cache_tar=""
  patch_hash=$(cat "$RECIPE_DIR"/patches/*.patch | sha256sum | cut -c1-12)
  if [[ -n "$DRIVE_CACHE_DIR" && -d "$(dirname "$DRIVE_CACHE_DIR")" ]]; then
    mkdir -p "$DRIVE_CACHE_DIR"
    cache_tar="$DRIVE_CACHE_DIR/tensorfold-sm${SM}-nfp${NATIVE_FP_DECODE}-${patch_hash}.tar.gz"
  fi

  if [[ -x "$PREFIX/native/bin/tensorfold-native" && -s "$PREFIX/native/lib/libtfgrammar.so" ]]; then
    log "TensorFold already installed at $PREFIX"
    return 0
  fi

  # Fast restore from local uploaded tarball or Drive cache
  local restore_from=""
  if [[ -s "$PREBUILT_TAR" ]]; then
    restore_from="$PREBUILT_TAR"
  elif [[ -n "$cache_tar" && -s "$cache_tar" ]]; then
    restore_from="$cache_tar"
  fi

  if [[ -n "$restore_from" ]]; then
    log "Restoring prebuilt TensorFold binary from: $restore_from"
    ensure_cuda_runtime_libs
    mkdir -p "$PREFIX"
    tar -xzf "$restore_from" -C /
    ln -sf "$PREFIX/native/bin/tensorfold-native" /usr/local/bin/tensorfold-native
    if [[ -d /usr/local/cuda-13.3/lib64 ]]; then
      export LD_LIBRARY_PATH="/usr/local/cuda-13.3/lib64:${LD_LIBRARY_PATH:-}"
    fi
    log "Restored: $(tensorfold-native --version)"
    return 0
  fi

  log "Installing build dependencies..."
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq
  apt-get install -y -qq --no-install-recommends ca-certificates curl git xz-utils cmake make nasm

  ensure_cuda_toolchain

  # 1. Zig 0.17.0 (SHA-256 verified)
  if [[ ! -x /opt/zig/zig ]]; then
    log "Downloading Zig $ZIG_VERSION..."
    curl -fsSL --retry 3 -o /tmp/zig.tar.xz "https://ziglang.org/download/${ZIG_VERSION}/zig-x86_64-linux-${ZIG_VERSION}.tar.xz"
    echo "${ZIG_SHA256}  /tmp/zig.tar.xz" | sha256sum -c -
    mkdir -p /opt/zig
    tar -xJf /tmp/zig.tar.xz -C /opt/zig --strip-components=1
    rm -f /tmp/zig.tar.xz
  fi
  log "Zig: $(/opt/zig/zig version)"

  # 2. Vision codecs: libturbojpeg 3.1.4.1 & libwebp 1.6.0
  mkdir -p "$PREFIX/native/lib"
  if [[ ! -e "$PREFIX/native/lib/libturbojpeg.so.0" ]]; then
    log "Building libjpeg-turbo 3.1.4.1..."
    curl -fsSL --retry 3 -o /tmp/libjpeg-turbo.tar.gz "https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/3.1.4.1/libjpeg-turbo-3.1.4.1.tar.gz"
    tar -xzf /tmp/libjpeg-turbo.tar.gz -C /tmp
    cmake -S /tmp/libjpeg-turbo-3.1.4.1 -B /tmp/build-jpeg -DCMAKE_BUILD_TYPE=Release -DENABLE_SHARED=ON -DENABLE_STATIC=OFF -DWITH_TURBOJPEG=ON
    cmake --build /tmp/build-jpeg --target turbojpeg -j"$(nproc)"
    cp -a /tmp/build-jpeg/libturbojpeg.so.0* "$PREFIX/native/lib/"
    rm -rf /tmp/libjpeg-turbo* /tmp/build-jpeg
  fi
  if [[ ! -e "$PREFIX/native/lib/libwebpdecoder.so.3" ]]; then
    log "Building libwebp 1.6.0..."
    curl -fsSL --retry 3 -o /tmp/libwebp.tar.gz "https://storage.googleapis.com/downloads.webmproject.org/releases/webp/libwebp-1.6.0.tar.gz"
    tar -xzf /tmp/libwebp.tar.gz -C /tmp
    cmake -S /tmp/libwebp-1.6.0 -B /tmp/build-webp -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
      -DWEBP_BUILD_ANIM_UTILS=OFF -DWEBP_BUILD_CWEBP=OFF -DWEBP_BUILD_DWEBP=OFF -DWEBP_BUILD_GIF2WEBP=OFF \
      -DWEBP_BUILD_IMG2WEBP=OFF -DWEBP_BUILD_VWEBP=OFF -DWEBP_BUILD_WEBPINFO=OFF -DWEBP_BUILD_WEBPMUX=OFF \
      -DWEBP_BUILD_EXTRAS=OFF -DWEBP_BUILD_LIBWEBPMUX=OFF
    cmake --build /tmp/build-webp --target webpdecoder -j"$(nproc)"
    cp -a /tmp/build-webp/libwebpdecoder.so.3* "$PREFIX/native/lib/"
    rm -rf /tmp/libwebp* /tmp/build-webp
  fi

  # 3. Clone TensorFold at pinned commit & apply patches/0001..0050
  rm -rf /tmp/tensorfold
  log "Fetching TensorFold@${TF_REF:0:12} and applying patches 0001-0050..."
  git init -q /tmp/tensorfold
  git -C /tmp/tensorfold remote add origin "$TF_REPO"
  git -C /tmp/tensorfold fetch -q --depth 1 origin "$TF_REF"
  git -C /tmp/tensorfold checkout -q --detach FETCH_HEAD
  test "$(git -C /tmp/tensorfold rev-parse HEAD)" = "$TF_REF"
  for p in "$RECIPE_DIR"/patches/*.patch; do
    git -C /tmp/tensorfold apply --check "$p"
    git -C /tmp/tensorfold apply "$p"
  done

  # 4. Build fatbins + native binary
  local nfp_flag=()
  [[ "$NATIVE_FP_DECODE" == 1 ]] && nfp_flag=(-Dnative-fp-decode=true)
  log "Compiling TensorFold (sm_$SM, cpu=$ZIG_CPU, native-fp-decode=$NATIVE_FP_DECODE) using $(nproc) cores..."
  (
    cd /tmp/tensorfold
    /opt/zig/zig build \
      -Dnvcc="$NVCC_BIN" \
      -Dsm="$SM" \
      -Dcpu="$ZIG_CPU" \
      ${nfp_flag[@]+"${nfp_flag[@]}"} \
      -Doptimize=fast \
      --prefix "$PREFIX" \
      -j"$(nproc)" \
      fatbins native
  )
  test -x "$PREFIX/native/bin/tensorfold-native"

  # 5. Build libtfgrammar.so (xgrammar v0.2.8)
  rm -rf /tmp/xgrammar
  log "Building libtfgrammar.so (xgrammar $XGRAMMAR_TAG)..."
  git clone -q --depth 1 --branch "$XGRAMMAR_TAG" --recurse-submodules --shallow-submodules "$XGRAMMAR_REPO" /tmp/xgrammar
  test "$(git -C /tmp/xgrammar rev-parse HEAD)" = "$XGRAMMAR_REF"
  (
    cd /tmp/tensorfold
    /opt/zig/zig build grammar -Dxgrammar=/tmp/xgrammar -Doptimize=ReleaseFast --prefix "$PREFIX" -j"$(nproc)"
  )
  test -s "$PREFIX/native/lib/libtfgrammar.so"

  rm -rf /tmp/tensorfold /tmp/xgrammar
  ln -sf "$PREFIX/native/bin/tensorfold-native" /usr/local/bin/tensorfold-native
  if [[ -d /usr/local/cuda-13.3/lib64 ]]; then
    export LD_LIBRARY_PATH="/usr/local/cuda-13.3/lib64:${LD_LIBRARY_PATH:-}"
  fi
  log "Built successfully: $(tensorfold-native --version)"

  # Always archive a reusable binary bundle so the Mac controller can cache it locally
  tar -czf "$PREBUILT_TAR" "$PREFIX"
  log "Saved reusable binary archive: $PREBUILT_TAR ($(du -h "$PREBUILT_TAR" | awk '{print $1}'))"

  if [[ -n "$cache_tar" ]]; then
    cp -f "$PREBUILT_TAR" "$cache_tar"
    log "Copied binary bundle to Drive cache: $cache_tar"
  fi
}

fetch_and_verify_weights() {
  mkdir -p "$MODEL_DIR" "$DRAFTER_DIR"

  python3 -m pip install -q -U huggingface_hub hf_transfer
  export HF_HUB_ENABLE_HF_TRANSFER=1

  log "Fetching ${HF_REPO}@${HF_REV} (~19.5 GB) into $MODEL_DIR..."
  python3 - "$HF_REPO" "$HF_REV" "$MODEL_DIR" <<'PY'
import os, sys
from huggingface_hub import snapshot_download

repo_id, revision, local_dir = sys.argv[1], sys.argv[2], sys.argv[3]
snapshot_download(
    repo_id=repo_id,
    revision=revision,
    local_dir=local_dir,
    token=os.environ.get("HF_TOKEN") or None,
    ignore_patterns=["deployment-kit/*", "directions.npz", "*.md.bak"],
)
PY

  if [[ "$DRAFTS" == 1 && "$DRAFTER" == dflash2 ]]; then
    log "Fetching DFlash2 drafter ${DRAFTER_REPO}@${DRAFTER_REV:0:12} (~1 GB) into $DRAFTER_DIR..."
    python3 - "$DRAFTER_REPO" "$DRAFTER_REV" "$DRAFTER_DIR" <<'PY'
import os, sys
from huggingface_hub import snapshot_download

repo_id, revision, local_dir = sys.argv[1], sys.argv[2], sys.argv[3]
snapshot_download(
    repo_id=repo_id,
    revision=revision,
    local_dir=local_dir,
    token=os.environ.get("HF_TOKEN") or None,
    allow_patterns=["config.json", "README.md", "model.safetensors"],
)
PY
  fi

  python3 - "$MODEL_DIR" <<'PY'
import json, os, sys
d = sys.argv[1]
cfg = json.load(open(os.path.join(d, "config.json")))
assert cfg.get("model_type") == "inkling2_loop", f"unexpected model_type: {cfg.get('model_type')}"
q = cfg.get("quantization_config") or {}
assert str(q.get("quant_method", "")).lower() == "modelopt", f"unexpected quant_method: {q.get('quant_method')}"
assert cfg.get("mtp_config"), "missing mtp_config"
print("Checkpoint config OK:", cfg["model_type"], q.get("quant_algo"))
PY

  local stamp_file="$WORK_ROOT/weights-${SERVED_NAME}.verified"
  local stamp
  stamp=$(stat -c '%s %Y' "$MODEL_DIR/model-00001-of-00001.safetensors" "$MODEL_DIR/mtp.safetensors" 2>/dev/null | tr '\n' ' ')
  if [[ -f "$stamp_file" && "$(cat "$stamp_file")" == "$stamp" ]]; then
    log "Weight SHA-256 already verified for current files."
    return 0
  fi

  log "Verifying SHA-256 checksums for $SERVED_NAME..."
  local got
  got=$(sha256sum "$MODEL_DIR/model-00001-of-00001.safetensors" | awk '{print $1}')
  [[ "$got" == "$SHARD_SHA256" ]] || die "Target shard SHA-256 mismatch! got=$got expected=$SHARD_SHA256"
  got=$(sha256sum "$MODEL_DIR/mtp.safetensors" | awk '{print $1}')
  [[ "$got" == "$MTP_SHA256" ]] || die "MTP shard SHA-256 mismatch! got=$got expected=$MTP_SHA256"
  if [[ "$DRAFTS" == 1 && "$DRAFTER" == dflash2 ]]; then
    got=$(sha256sum "$DRAFTER_DIR/model.safetensors" | awk '{print $1}')
    [[ "$got" == "$DRAFTER_SHA256" ]] || die "DFlash2 SHA-256 mismatch! got=$got expected=$DRAFTER_SHA256"
  fi
  printf '%s' "$stamp" > "$stamp_file"
  log "All weight SHA-256 checksums verified OK (target ${SHARD_SHA256:0:12}, MTP ${MTP_SHA256:0:12})."
}

stop_server() {
  if [[ -f "$PID_FILE" ]]; then
    local pid
    pid=$(cat "$PID_FILE")
    if kill -0 "$pid" 2>/dev/null; then
      log "Stopping tensorfold-native (PID $pid)..."
      kill "$pid" || true
      sleep 2
      kill -9 "$pid" 2>/dev/null || true
    fi
    rm -f "$PID_FILE"
  fi
  pkill -f "tensorfold-native serve" 2>/dev/null || true
  log "Server stopped."
}

start_server() {
  stop_server
  mkdir -p "$CACHE_DIR/nv"

  if [[ -d /usr/local/cuda-13.3/lib64 ]]; then
    export LD_LIBRARY_PATH="/usr/local/cuda-13.3/lib64:${LD_LIBRARY_PATH:-}"
  fi

  # Exact v3.5 RTX PRO 6000 tuning environment variables from MiaAI-Lab scripts/config.sh
  export CUDA_CACHE_PATH="$CACHE_DIR/nv"
  export TENSORFOLD_MEMORY_RESERVE_GIB="${TENSORFOLD_MEMORY_RESERVE_GIB:-4}"
  export TF_INKLING2_ATTN_FP8="${TF_INKLING2_ATTN_FP8:-1}"
  export TF_INKLING2_SHARED_COSTS="${TF_INKLING2_SHARED_COSTS:-0}"
  export TF_INKLING2_HOLD_COSTS="${TF_INKLING2_HOLD_COSTS:-0}"
  export TF_NVFP4_SPLIT_DOWN="${TF_NVFP4_SPLIT_DOWN:-1}"
  export TF_INKLING2_PDL="${TF_INKLING2_PDL:-1}"
  export TF_INKLING2_GLOBAL_ZCAP="${TF_INKLING2_GLOBAL_ZCAP:-0}"
  export TF_INKLING2_PREFILL_TC="${TF_INKLING2_PREFILL_TC:-1}"
  export TF_INKLING2_ATTN_FP8_TC="${TF_INKLING2_ATTN_FP8_TC:-1}"

  if [[ "$DERISKED" == 1 ]]; then
    export TF_REASONING_FIELD="${TF_REASONING_FIELD:-both}"
  fi
  if [[ -n "${TENSORFOLD_API_KEY:-}" ]]; then
    export TENSORFOLD_API_KEY
  fi

  local args=(
    serve "$MODEL_DIR"
    --name "$SERVED_NAME"
    --host "$HOST"
    --port "$PORT"
    --context "$CONTEXT"
    --parallel "$PARALLEL"
    --max-tokens "$MAX_TOKENS"
    --temperature "$TEMPERATURE"
    --top-p "$TOP_P"
    --top-k "$TOP_K"
  )
  [[ "$THINKING" == 1 ]] && args+=(--thinking) || args+=(--no-thinking)
  [[ -z "$REASONING_EFFORT" ]] || args+=(--reasoning-effort "$REASONING_EFFORT")
  if [[ "$DRAFTS" != 1 ]]; then
    args+=(--no-drafts)
  elif [[ "$DRAFTER" == dflash2 ]]; then
    args+=(--drafter "$DRAFTER_DIR")
  else
    args+=(--drafter "$MODEL_DIR")
  fi
  if [[ "$VISION" == 1 ]]; then
    args+=(--vision --vision-max-images "$VISION_MAX_IMAGES" --vision-image-tokens "$VISION_IMAGE_TOKENS")
  fi
  [[ "$KV_DTYPE" != bf16 ]] && args+=(--kv-cache "$KV_DTYPE")

  log "Launching: tensorfold-native ${args[*]} (API key: $( [[ -n "${TENSORFOLD_API_KEY:-}" ]] && echo enabled || echo off ))"
  nohup "$PREFIX/native/bin/tensorfold-native" "${args[@]}" > "$LOG_FILE" 2>&1 &
  echo $! > "$PID_FILE"

  local url="http://127.0.0.1:${PORT}"
  local auth_hdr=()
  [[ -n "${TENSORFOLD_API_KEY:-}" ]] && auth_hdr=(-H "Authorization: Bearer ${TENSORFOLD_API_KEY}")

  local start_s=$SECONDS
  log "Waiting for $url/health ..."
  until curl -sf --max-time 5 ${auth_hdr[@]+"${auth_hdr[@]}"} "$url/health" >/dev/null 2>&1; do
    if ! kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
      tail -n 60 "$LOG_FILE"
      die "tensorfold-native exited unexpectedly"
    fi
    (( SECONDS - start_s < 600 )) || { tail -n 60 "$LOG_FILE"; die "Timed out waiting for server"; }
    sleep 3
  done
  log "Server ready in $((SECONDS - start_s))s at $url/v1 (model: $SERVED_NAME, ${PARALLEL}x${CONTEXT}, reasoning_effort=${REASONING_EFFORT})"

  log "Running smoke test..."
  curl -sf --max-time 180 ${auth_hdr[@]+"${auth_hdr[@]}"} "$url/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"$SERVED_NAME\",\"max_tokens\":256,\"temperature\":0,\"chat_template_kwargs\":{\"reasoning_effort\":\"none\"},\"messages\":[{\"role\":\"user\",\"content\":\"Reply with OK.\"}]}" \
    | python3 -c 'import json,sys; r=json.load(sys.stdin); m=r["choices"][0]["message"]; c=(m.get("content") or m.get("reasoning") or m.get("reasoning_content") or "").strip(); assert c; print("Smoke OK:", repr(c[:60]), "tokens:", r["usage"]["completion_tokens"])'

  if [[ "$DERISKED" == 1 ]]; then
    log "Running Derisked readiness gate (verifying both reasoning and content fields at default effort=$REASONING_EFFORT)..."
    curl -sf --max-time 600 ${auth_hdr[@]+"${auth_hdr[@]}"} "$url/v1/chat/completions" \
      -H 'Content-Type: application/json' \
      -d "{\"model\":\"$SERVED_NAME\",\"max_tokens\":2048,\"temperature\":0,\"messages\":[{\"role\":\"user\",\"content\":\"What is 17 + 25? Answer in one sentence.\"}]}" \
      | python3 -c 'import json,sys; m=json.load(sys.stdin)["choices"][0]["message"]; r=(m.get("reasoning") or "").strip(); c=(m.get("content") or "").strip(); assert r and c, f"missing field: reasoning={bool(r)} content={bool(c)}"; print("Derisked readiness OK:", len(r), "reasoning chars,", repr(c[:80]))'
  fi
}

case "${1:-all}" in
  setup) check_gpu; build_or_restore_engine; fetch_and_verify_weights ;;
  start) check_gpu; start_server ;;
  stop)  stop_server ;;
  all)   check_gpu; build_or_restore_engine; fetch_and_verify_weights; start_server ;;
  *)     die "Usage: $0 {setup|start|stop|all}" ;;
esac
