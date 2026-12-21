#!/usr/bin/env bash
# Build the same llama-server for WSL2/gfx1151 and the remote Linux/gfx1100 host.
set -euo pipefail
arch=${1:-gfx1151}
case "$arch" in
    gfx1151|gfx1100) ;;
    *) echo "Usage: bash scripts/build-hip.sh [gfx1151|gfx1100]" >&2; exit 2 ;;
esac
for tool in git cmake hipconfig; do
    if ! command -v "$tool" >/dev/null; then
        echo "Missing $tool. Install the ROCm development package and build prerequisites first." >&2
        exit 1
    fi
done
tag=b13562
revision=d0a75b311e636c2aee571ba7ef0b555a60370523
root="$HOME/.local/share/skydive-rocm"
src="$root/source-$tag"
build="$root/llama-$tag-$arch"
mkdir -p "$root"
if [[ ! -e "$src" ]]; then
    git clone --depth 1 --branch "$tag" https://github.com/ggml-org/llama.cpp.git "$src"
fi
if [[ "$(git -C "$src" rev-parse HEAD)" != "$revision" ]] ||
   [[ -n "$(git -C "$src" status --porcelain)" ]]; then
    echo "Expected clean llama.cpp $revision at $src. Review this checkout before building." >&2
    exit 1
fi
hip_root=$(hipconfig -R)
hip_clang=$(hipconfig -l)
if [[ ! -x "$hip_clang/clang" || ! -d "$hip_root" ]]; then
    echo "Check hipconfig -R and hipconfig -l. The HIP compiler must be installed." >&2
    exit 1
fi
export HIPCXX="$hip_clang/clang" HIP_PATH="$hip_root" ROCM_PATH="$hip_root"
cmake -S "$src" -B "$build" -DCMAKE_BUILD_TYPE=Release \
    -DGGML_HIP=ON -DGPU_TARGETS="$arch" -DLLAMA_OPENSSL=ON \
    -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build "$build" --target llama-server --parallel "${JOBS:-4}"
"$build/bin/llama-server" --list-devices
printf 'Built %s\n' "$build/bin/llama-server"
