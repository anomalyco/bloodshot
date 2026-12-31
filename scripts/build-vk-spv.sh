#!/usr/bin/env bash
# Maintainers only. Regenerate with glslangValidator 15.1.0 and SPIRV-Tools.
set -euo pipefail
export LC_ALL=C
root=$(cd "$(dirname "$0")/.." && pwd)
vk="$root/src/linux/trace/vk"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
compile_spv() {
  local name="$1"
  local per_line="${2:-320}"
  glslangValidator -V --target-env vulkan1.2 -g0 -o "$tmp/$name.spv" "$vk/shaders/$name.comp"
  spirv-val --target-env vulkan1.2 "$tmp/$name.spv"
  # Up to 320 words per line (3520 chars; stays under the 750-line .inc budget and C23 4095-char limit).
  # Keep the generated array portable across host byte orders.
  od -An -v -tx1 "$tmp/$name.spv" | awk -v w="$per_line" '
    { for (i=1; i<=NF; i+=4) {
        printf "0x%s%s%s%s,", $(i+3), $(i+2), $(i+1), $i
        if (++n%w==0) printf "\n"
    } }
    END { if (n%w) printf "\n" }
  ' > "$tmp/$name.spv.inc"
  cp "$tmp/$name.spv.inc" "$vk/$name.spv.inc"
}
compile_spv path 320
compile_spv denoise 240