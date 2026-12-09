#!/usr/bin/env bash
# Reproducible Docker + portable tarball builder for TensorFold v6p (Inkling-2-Mini sm_120).
#
# Assembles:
#   1. Upstream TensorFold (PR #4441 C4, pinned commit dc2ca8a1785df6ee5c8489ee7cd18e29cf7b4568)
#   2. Upstream MiaAI-Lab patches 0001..0050 (cloned automatically unless --upstream-patches-dir is set)
#   3. Local v6h foundation patches 0054..0061 (Shared KV, Paged Host RAM Offload, Mixed Full-Layer BF16 KV,
#      Async DMA + Hot-Slot KV, Decode Graph LRU + sm120 zcap, DFlash2 sm120 cost profiles)
#   4. Local v6p patch stack (18 ordered patches: 0062, 0063, 0065..0080 — rejected 0064 omitted):
#      Suffix-Lookup + DFlash2 hybrid spec, NVMe persistent KV cache + multi-threaded pread,
#      SM120 SLIDING_V2 / CONV_V2 / QKV_V2 / COMBINE_V2 kernels, self-healing CUDA graph cache (0075),
#      two-phase answer temperature (0069), soft think landing (0070 + 0078), native reasoning_effort="auto" (0079),
#      and Zig stream unit-test fix (0080)
#   5. Vision codecs (libjpeg-turbo 3.1.4.1 + libwebp 1.6.0) and xgrammar v0.2.8 (libtfgrammar.so)
#
# Usage:
#   ./scripts/build_v6p.sh                                        # local native build -> tensorfold-inkling2:shared-kv-v6p
#   ./scripts/build_v6p.sh --cpu native --tag tensorfold-inkling2:shared-kv-v6p
#   ./scripts/build_v6p.sh --cpu x86_64_v3 --export-tarball       # portable x86_64_v3 build + ./tensorfold-sm120-v6p.tar.gz
#   ./scripts/build_v6p.sh --cpu x86_64_v3 --export-tarball colab/cache/tensorfold-sm120-v6p.tar.gz
#
# Options:
#   --cpu <target>               Zig CPU target (default: native; use x86_64_v3 for portable/Colab binaries)
#   --tag <image:tag>            Docker image tag (default: tensorfold-inkling2:shared-kv-v6p)
#   --sm <arch>                  CUDA SM architecture (default: 120 for RTX 5090 & RTX PRO 6000 Blackwell)
#   --export-tarball [path]      Also export /opt/tensorfold as a portable .tar.gz (default: ./tensorfold-sm<SM>-v6p.tar.gz)
#   --upstream-patches-dir <dir> Reuse an existing local directory containing upstream 0001..0050 *.patch files
#   --no-cache                   Pass --no-cache to docker build
#   -h, --help                   Show this help message
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
LOCAL_PATCHES_DIR="$REPO_ROOT/patches"

# --- Pinned upstream build constants (verified against CUDA 13.3.1 + Zig 0.17.0) ---
TF_REPO="${TF_REPO:-https://github.com/jschmied/TensorFold.git}"
TF_REF="${TF_REF:-dc2ca8a1785df6ee5c8489ee7cd18e29cf7b4568}"
UPSTREAM_RECIPE_REPO="${UPSTREAM_RECIPE_REPO:-https://github.com/MiaAI-Lab/Inkling-2-Mini-RTX-PRO-6000-TensorFold.git}"
ZIG_VERSION="${ZIG_VERSION:-0.17.0}"
XGRAMMAR_REPO="${XGRAMMAR_REPO:-https://github.com/mlc-ai/xgrammar}"
XGRAMMAR_TAG="${XGRAMMAR_TAG:-v0.2.8}"
XGRAMMAR_REF="${XGRAMMAR_REF:-97787376faee5ed8466cfad57c99855e4ce2f6aa}"
CUDA_VERSION="${CUDA_VERSION:-13.3.1}"
UBUNTU="${UBUNTU:-ubuntu24.04}"
BUILD_BASE_IMAGE="${BUILD_BASE_IMAGE:-nvidia/cuda:${CUDA_VERSION}-devel-${UBUNTU}}"
RUNTIME_BASE_IMAGE="${RUNTIME_BASE_IMAGE:-nvidia/cuda:${CUDA_VERSION}-runtime-${UBUNTU}}"
NATIVE_FP_DECODE="${NATIVE_FP_DECODE:-1}"

# --- CLI defaults ---
ZIG_CPU="${ZIG_CPU:-native}"
CPU_EXPLICIT=0
TAG="${IMAGE:-tensorfold-inkling2:shared-kv-v6p}"
SM="${SM:-120}"
EXPORT_TARBALL=0
TARBALL_PATH=""
UPSTREAM_PATCHES_DIR="${UPSTREAM_PATCHES_DIR:-}"
NO_CACHE=0

usage() {
  awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"
}

log() { printf '\033[1;36m[build-v6p]\033[0m %s\n' "$*"; }
die() { printf '\033[1;31m[build-v6p] ERROR:\033[0m %s\n' "$*" >&2; exit 1; }

while (( $# > 0 )); do
  case "$1" in
    --cpu)
      [[ $# -ge 2 ]] || die "--cpu requires a value (e.g., native or x86_64_v3)"
      ZIG_CPU="$2"; CPU_EXPLICIT=1; shift 2 ;;
    --tag)
      [[ $# -ge 2 ]] || die "--tag requires an image:tag value"
      TAG="$2"; shift 2 ;;
    --sm)
      [[ $# -ge 2 ]] || die "--sm requires a numeric CUDA arch (e.g., 120)"
      SM="$2"; shift 2 ;;
    --export-tarball)
      EXPORT_TARBALL=1
      if (( $# >= 2 )) && [[ "$2" != --* ]]; then
        TARBALL_PATH="$2"; shift 2
      else
        shift 1
      fi ;;
    --upstream-patches-dir)
      [[ $# -ge 2 ]] || die "--upstream-patches-dir requires a directory path"
      UPSTREAM_PATCHES_DIR="$2"; shift 2 ;;
    --no-cache)
      NO_CACHE=1; shift 1 ;;
    -h|--help)
      usage; exit 0 ;;
    *)
      die "Unknown argument: $1 (run with --help for usage)" ;;
  esac
done

if [[ "$EXPORT_TARBALL" == 1 && "$CPU_EXPLICIT" == 0 && "$ZIG_CPU" == "native" ]]; then
  log "Portable tarball requested without explicit --cpu; switching ZIG_CPU to x86_64_v3"
  ZIG_CPU="x86_64_v3"
fi
if [[ "$EXPORT_TARBALL" == 1 && -z "$TARBALL_PATH" ]]; then
  TARBALL_PATH="$REPO_ROOT/tensorfold-sm${SM}-v6p.tar.gz"
fi

# --- Host architecture -> pinned Zig release SHA-256 ---
HOST_ARCH="$(uname -m)"
case "$HOST_ARCH" in
  x86_64|amd64)
    ZIG_ARCH="x86_64"
    ZIG_SHA256="${ZIG_SHA256:-1cbe9df9f27e6b78d14ccbca43b6703a404ef79ef1c463de901d7f088d4e2026}"
    ;;
  aarch64|arm64)
    ZIG_ARCH="aarch64"
    ZIG_SHA256="${ZIG_SHA256:-9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8}"
    ;;
  *)
    die "Unsupported host architecture: $HOST_ARCH (expected x86_64 or aarch64)" ;;
esac

command -v docker >/dev/null || die "docker is required"
command -v git >/dev/null || die "git is required"
docker info >/dev/null 2>&1 || die "cannot talk to Docker daemon (is Docker running and accessible?)"
[[ -d "$LOCAL_PATCHES_DIR" ]] || die "Local patches directory not found: $LOCAL_PATCHES_DIR"
[[ -f "$LOCAL_PATCHES_DIR/SHA256SUMS.txt" ]] && (cd "$LOCAL_PATCHES_DIR" && sha256sum -c SHA256SUMS.txt >/dev/null 2>&1 || shasum -a 256 -c SHA256SUMS.txt >/dev/null) || true

CTX="$(mktemp -d "${TMPDIR:-/tmp}/tensorfold-v6p-build.XXXXXX")"
trap 'rm -rf -- "$CTX"' EXIT
mkdir -p "$CTX/patches"

# --- 1. Fetch upstream MiaAI-Lab patches 0001..0050 ---
if [[ -n "$UPSTREAM_PATCHES_DIR" ]]; then
  [[ -d "$UPSTREAM_PATCHES_DIR" ]] || die "Upstream patches directory not found: $UPSTREAM_PATCHES_DIR"
  log "Copying upstream patches from $UPSTREAM_PATCHES_DIR ..."
  cp -- "$UPSTREAM_PATCHES_DIR"/00[0-4][0-9]-*.patch "$UPSTREAM_PATCHES_DIR"/0050-*.patch "$CTX/patches/" 2>/dev/null || \
    cp -- "$UPSTREAM_PATCHES_DIR"/*.patch "$CTX/patches/"
else
  log "Cloning upstream MiaAI-Lab patches (0001..0050) from $UPSTREAM_RECIPE_REPO ..."
  git clone -q --depth 1 "$UPSTREAM_RECIPE_REPO" "$CTX/upstream-recipe"
  cp -- "$CTX/upstream-recipe/patches"/*.patch "$CTX/patches/"
  rm -rf -- "$CTX/upstream-recipe"
fi

# --- 2. Overlay our v6h base (0054..0061) + v6p ordered stack (0062, 0063, 0065..0080) ---
log "Adding v6h (0054..0061) + v6p (0062, 0063, 0065..0080) patches from $LOCAL_PATCHES_DIR ..."
cp -- "$LOCAL_PATCHES_DIR"/005[4-9]-*.patch "$LOCAL_PATCHES_DIR"/006[0-1]-*.patch "$CTX/patches/"
for p in \
  0062-v6i-suffix-lookup-spec.patch \
  0063-v6i-nvme-kv-cache.patch \
  0065-v6j-sm120-op-profiler.patch \
  0066-v6j-sm120-loop-gate-decode.patch \
  0067-v6j-sm120-auto-occupancy.patch \
  0068-v6j-prompt-rows-dynamic.patch \
  0069-v6j-two-phase-answer-temp.patch \
  0070-v6j-auto-think-landing.patch \
  0071-v6k-sm120-sliding-attn-decode.patch \
  0072-v6k-suffix-depth-and-nvme-pread.patch \
  0073-v6l-sm120-moe-decode.patch \
  0074-v6l-sm120-norm-qkv-conv.patch \
  0075-v6l-fix-graph-not-permitted.patch \
  0076-v6m-moe-glue-and-defaults.patch \
  0077-v6n-clean-defaults-and-oproj.patch \
  0078-v6o-fix-auto-answer-max.patch \
  0079-v6p-adaptive-effort-budget.patch \
  0080-v6p-fix-stream-test-slice.patch; do
  [[ -f "$LOCAL_PATCHES_DIR/$p" ]] || die "Missing required v6p patch: $LOCAL_PATCHES_DIR/$p"
  cp -- "$LOCAL_PATCHES_DIR/$p" "$CTX/patches/$p"
done

PATCH_COUNT="$(find "$CTX/patches" -maxdepth 1 -name '*.patch' | wc -l | tr -d ' ')"
PATCHES_HASH="$(LC_ALL=C cat "$CTX"/patches/*.patch | sha256sum | cut -c1-12)"
log "Assembled $PATCH_COUNT patches (sha256=$PATCHES_HASH): tail=$(ls "$CTX/patches" | tail -n 3 | tr '\n' ' ')"

# --- 3. Build multi-stage Docker image ---
NOCACHE_ARGS=()
[[ "$NO_CACHE" == 1 ]] && NOCACHE_ARGS=(--no-cache)

log "Building $TAG (TensorFold@${TF_REF:0:12}, Zig $ZIG_VERSION/$ZIG_ARCH, sm_$SM, cpu=$ZIG_CPU, patches=$PATCHES_HASH) ..."
t0=$(date +%s)
DOCKER_BUILDKIT=1 docker build --progress=plain "${NOCACHE_ARGS[@]}" -t "$TAG" \
  --build-arg BUILD_BASE_IMAGE="$BUILD_BASE_IMAGE" \
  --build-arg RUNTIME_BASE_IMAGE="$RUNTIME_BASE_IMAGE" \
  --build-arg TF_REPO="$TF_REPO" \
  --build-arg TF_REF="$TF_REF" \
  --build-arg SM="$SM" \
  --build-arg NATIVE_FP_DECODE="$NATIVE_FP_DECODE" \
  --build-arg ZIG_CPU="$ZIG_CPU" \
  --build-arg ZIG_VERSION="$ZIG_VERSION" \
  --build-arg ZIG_ARCH="$ZIG_ARCH" \
  --build-arg ZIG_SHA256="$ZIG_SHA256" \
  --build-arg XGRAMMAR_REPO="$XGRAMMAR_REPO" \
  --build-arg XGRAMMAR_TAG="$XGRAMMAR_TAG" \
  --build-arg XGRAMMAR_REF="$XGRAMMAR_REF" \
  --build-arg PATCHES_HASH="$PATCHES_HASH" \
  -f - "$CTX" <<'DOCKERFILE'
ARG BUILD_BASE_IMAGE=nvidia/cuda:13.3.1-devel-ubuntu24.04
ARG RUNTIME_BASE_IMAGE=nvidia/cuda:13.3.1-runtime-ubuntu24.04

FROM ${BUILD_BASE_IMAGE} AS toolchain
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive LC_ALL=C.UTF-8
RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates curl git xz-utils && \
    rm -rf /var/lib/apt/lists/*

FROM toolchain AS codecs
RUN apt-get update && \
    apt-get install -y --no-install-recommends cmake make nasm && \
    rm -rf /var/lib/apt/lists/* && \
    mkdir -p /opt/codecs/lib /opt/codecs/doc && \
    curl -fsSL --retry 3 -o /tmp/libjpeg-turbo.tar.gz "https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/3.1.4.1/libjpeg-turbo-3.1.4.1.tar.gz" && \
    tar -xzf /tmp/libjpeg-turbo.tar.gz -C /tmp && \
    cmake -S /tmp/libjpeg-turbo-3.1.4.1 -B /tmp/build-jpeg -DCMAKE_BUILD_TYPE=Release -DENABLE_SHARED=ON -DENABLE_STATIC=OFF -DWITH_TURBOJPEG=ON && \
    cmake --build /tmp/build-jpeg --target turbojpeg -j"$(nproc)" && \
    cp -a /tmp/build-jpeg/libturbojpeg.so.0* /opt/codecs/lib/ && \
    cp /tmp/libjpeg-turbo-3.1.4.1/LICENSE.md /opt/codecs/doc/libjpeg-turbo-LICENSE.md && \
    curl -fsSL --retry 3 -o /tmp/libwebp.tar.gz "https://storage.googleapis.com/downloads.webmproject.org/releases/webp/libwebp-1.6.0.tar.gz" && \
    tar -xzf /tmp/libwebp.tar.gz -C /tmp && \
    cmake -S /tmp/libwebp-1.6.0 -B /tmp/build-webp -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DWEBP_BUILD_ANIM_UTILS=OFF -DWEBP_BUILD_CWEBP=OFF -DWEBP_BUILD_DWEBP=OFF -DWEBP_BUILD_GIF2WEBP=OFF -DWEBP_BUILD_IMG2WEBP=OFF -DWEBP_BUILD_VWEBP=OFF -DWEBP_BUILD_WEBPINFO=OFF -DWEBP_BUILD_WEBPMUX=OFF -DWEBP_BUILD_EXTRAS=OFF -DWEBP_BUILD_LIBWEBPMUX=OFF && \
    cmake --build /tmp/build-webp --target webpdecoder -j"$(nproc)" && \
    cp -a /tmp/build-webp/libwebpdecoder.so.3* /opt/codecs/lib/ && \
    cp /tmp/libwebp-1.6.0/COPYING /opt/codecs/doc/libwebp-BSD-3-Clause.txt && \
    rm -rf /tmp/libjpeg-turbo* /tmp/build-jpeg /tmp/libwebp* /tmp/build-webp

FROM toolchain AS build
ARG ZIG_VERSION
ARG ZIG_ARCH
ARG ZIG_SHA256
RUN curl -fsSL --retry 3 -o /tmp/zig.tar.xz "https://ziglang.org/download/${ZIG_VERSION}/zig-${ZIG_ARCH}-linux-${ZIG_VERSION}.tar.xz" && \
    echo "${ZIG_SHA256}  /tmp/zig.tar.xz" | sha256sum -c - && \
    mkdir -p /opt/zig && tar -xJf /tmp/zig.tar.xz -C /opt/zig --strip-components=1 && rm /tmp/zig.tar.xz && \
    /opt/zig/zig version
ARG TF_REPO
ARG TF_REF
RUN git init -q /tensorfold && cd /tensorfold && git remote add origin "${TF_REPO}" && \
    git fetch -q --depth 1 origin "${TF_REF}" && git checkout -q --detach FETCH_HEAD && \
    test "$(git rev-parse HEAD)" = "${TF_REF}"
COPY patches /opt/tf-patches
RUN cd /tensorfold && \
    for p in /opt/tf-patches/*.patch; do [ -e "$p" ] || continue; echo "applying $p"; git apply --check "$p" && git apply "$p" || exit 1; done
ARG SM=120
ARG NATIVE_FP_DECODE=1
ARG ZIG_CPU=native
RUN --mount=type=cache,id=tensorfold-zig-global,target=/root/.cache/zig \
    cd /tensorfold && \
    NFP_FLAG=""; if [ "${NATIVE_FP_DECODE}" = "1" ]; then NFP_FLAG="-Dnative-fp-decode=true"; fi && \
    /opt/zig/zig build -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm="${SM}" -Dcpu="${ZIG_CPU}" ${NFP_FLAG} -Doptimize=fast --prefix /opt/tensorfold \
      -j"$(nproc)" fatbins native && \
    test -x /opt/tensorfold/native/bin/tensorfold-native
ARG XGRAMMAR_REPO
ARG XGRAMMAR_TAG
ARG XGRAMMAR_REF
RUN --mount=type=cache,id=tensorfold-zig-global,target=/root/.cache/zig \
    git clone -q --depth 1 --branch "${XGRAMMAR_TAG}" --recurse-submodules --shallow-submodules "${XGRAMMAR_REPO}" /opt/xgrammar && \
    test "$(git -C /opt/xgrammar rev-parse HEAD)" = "${XGRAMMAR_REF}" && \
    cd /tensorfold && /opt/zig/zig build grammar -Dxgrammar=/opt/xgrammar -Doptimize=ReleaseFast --prefix /opt/tensorfold -j"$(nproc)" && \
    test -s /opt/tensorfold/native/lib/libtfgrammar.so && \
    mkdir -p /opt/tensorfold/share/doc/tensorfold/LICENSES-grammar && \
    cp /opt/xgrammar/LICENSE /opt/tensorfold/share/doc/tensorfold/LICENSES-grammar/xgrammar-Apache-2.0.txt && \
    cp /opt/xgrammar/NOTICE /opt/tensorfold/share/doc/tensorfold/LICENSES-grammar/xgrammar-NOTICE.txt && \
    cp /opt/xgrammar/3rdparty/dlpack/LICENSE /opt/tensorfold/share/doc/tensorfold/LICENSES-grammar/dlpack-Apache-2.0.txt
RUN mkdir -p /opt/tensorfold/share/doc/tensorfold && cd /tensorfold && \
    for f in LICENSE LICENSE.md LICENSES NOTICE THIRD_PARTY_NOTICES.md; do \
      if [ -e "$f" ]; then cp -a "$f" /opt/tensorfold/share/doc/tensorfold/ || exit 1; fi; done

FROM ${RUNTIME_BASE_IMAGE}
RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates && \
    rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/tensorfold /opt/tensorfold
COPY --from=codecs /opt/codecs/lib/ /opt/tensorfold/native/lib/
COPY --from=codecs /opt/codecs/doc/ /opt/tensorfold/share/doc/tensorfold/LICENSES-codecs/
RUN ln -s /opt/tensorfold/native/bin/tensorfold-native /usr/local/bin/tensorfold-native && \
    tensorfold-native --version
ARG PATCHES_HASH
ARG SM=120
LABEL tf.patches=${PATCHES_HASH} tf.kernels=embedded tf.sm=${SM} tf.recipe=v6p
ENV CUDA_CACHE_PATH=/cache/nv
WORKDIR /workspace
DOCKERFILE

elapsed=$(( $(date +%s) - t0 ))
log "Built $TAG in ${elapsed}s; verifying v6p symbols inside image ..."
docker run --rm --network none --entrypoint sh "$TAG" -c '
  set -e
  tensorfold-native --version
  for sym in \
    TF_INKLING2_SHARED_KV \
    TF_INKLING2_FULL_KV_BF16 \
    TF_INKLING2_SUFFIX_SPEC \
    TF_INKLING2_KV_DISK_DIR \
    TF_INKLING2_SLIDING_V2 \
    TF_INKLING2_CONV_V2 \
    TF_INKLING2_COMBINE_V2 \
    TF_INKLING2_WIDE_GRAPH_CAP \
    TF_INKLING2_ADAPTIVE_TEMPLATE_EFFORT; do
    cnt=$(grep -a -c "$sym" /opt/tensorfold/native/bin/tensorfold-native || true)
    echo "  symbol $sym: $cnt"
    test "$cnt" -gt 0
  done
  test -s /opt/tensorfold/native/lib/libtfgrammar.so
'

# --- 4. Optional portable tarball export (for bare-metal / Google Colab G4) ---
if [[ "$EXPORT_TARBALL" == 1 ]]; then
  mkdir -p "$(dirname "$TARBALL_PATH")"
  log "Exporting /opt/tensorfold from $TAG -> $TARBALL_PATH ..."
  docker run --rm --network none --entrypoint tar "$TAG" -czf - -C / opt/tensorfold > "$TARBALL_PATH"
  tar -tzf "$TARBALL_PATH" | grep -q '^opt/tensorfold/native/bin/tensorfold-native$' || die "Tarball missing tensorfold-native"
  log "Exported portable tarball: $TARBALL_PATH ($(du -h "$TARBALL_PATH" | awk '{print $1}'))"
fi

log "Done! Image $TAG is ready."
