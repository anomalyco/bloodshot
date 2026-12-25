#!/usr/bin/env bash
# Install the pinned Blood 0.0.23 compiler, standard library, and consolidated workspace
# packages directly from anomalyco/blood GitHub Releases (no custom bundle required).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VER="0.0.23"
BLOOD_SHA="$(tr -d '[:space:]' < "$ROOT/scripts/BLOOD_SHA")"
# Keep in sync with bloodPkg.source.sha256 in thorn.js.
EXPECTED_SRC_SHA256="c60354962c04f70e8a442c07977edf244d5383e2d626469df023f9e4fc55b4f9"
REV="${VER}-${BLOOD_SHA:0:9}"
TAG="v${VER}"
REPO="${BLOODSHOT_TOOLCHAIN_REPO:-anomalyco/blood}"
DEST="$ROOT/.toolchain/blood-${REV}"

COPY_PKG=1
case "$*" in
  "") ;;
  --no-pkg) COPY_PKG=0 ;;
  -h|--help)
    echo "usage: $0 [--no-pkg]"
    echo "Install the pinned Blood $VER toolchain. Use --no-pkg to leave the workspace packages alone."
    exit 0
    ;;
  *) echo "usage: $0 [--no-pkg]" >&2; exit 2 ;;
esac

case "$(uname -sm)" in
  "Darwin arm64")
    HOST=macos-arm64
    EXPECTED_SHA256="f211878a859e2c230a952092a10b07979783afc18d68ab321f4ea927c3e34355"
    ;;
  "Linux x86_64")
    HOST=linux-x86_64
    EXPECTED_SHA256="22bc7b4896607dfc0d69dab91db54416b94367b81646e77d12054f682866ec9a"
    ;;
  "Linux aarch64")
    HOST=linux-arm64
    EXPECTED_SHA256="d91624e00ac7560d213b17b6e0e44bd147710971a15a4fbd6985bf6efb506d7e"
    ;;
  *)
    printf 'install-toolchain.sh: no bundle for %s; see docs/setup.md for supported platforms\n' "$(uname -sm)" >&2
    exit 1
    ;;
esac

TOP_DIRS=(abi ui audio color timeline noise math materials motion)
MEMBERS="$(grep -Eo '"pkg/[a-z0-9_/]+"' "$ROOT/workspace.blood" | tr -d '"')"
has_packages() {
  local member header
  while IFS= read -r member; do
    [[ ! -L "$1/$member" && -s "$1/$member/package.blood" ]] || return 1
  done <<< "$MEMBERS"
  # The native hosts include these directly, outside Blood's package resolution.
  for header in ui_host_table.h mac/{shaders_msl,ui_abi,ui_types}.h linux/ui_linux.h win/{dwrite_c,ui_win}.h; do
    [[ -s "$1/pkg/ui/$header" ]] || return 1
  done
}

stage_packages_from_src() {
  local src_root="$1" dst_pkg="$2" d m
  mkdir -p "$dst_pkg"
  for d in "${TOP_DIRS[@]}"; do
    mkdir -p "$dst_pkg/$d"
    rsync -a --exclude 'tests/' --exclude '*_tests.blood' "$src_root/pkg/$d/" "$dst_pkg/$d/"
  done
  rm -rf "$dst_pkg/abi/export_tests" "$dst_pkg/math/tex" \
    "$dst_pkg/ui/android" "$dst_pkg/ui/app" "$dst_pkg/ui/desktop" "$dst_pkg/ui/examples" \
    "$dst_pkg/ui/inbox" "$dst_pkg/ui/ios" "$dst_pkg/ui/terminal" "$dst_pkg/ui/web"
  while IFS= read -r member; do
    m="$dst_pkg/${member#pkg/}/package.blood"
    awk '
      {
        t = $0; sub(/^[[:space:]]+/, "", t)
        if (index(t, "Batch { name: \"tests\"") == 1) next
        if (index(t, "test_deps:") == 1) next
        line = $0
        gsub(/"[^"]*_tests\.blood",?[[:space:]]*/, "", line)
        gsub(/,[[:space:]]*\]/, "]", line)
        gsub(/,[[:space:]]*exclude:[[:space:]]*\[[[:space:]]*\]/, "", line)
        print line
      }
    ' "$m" > "$m.tmp"
    mv -f "$m.tmp" "$m"
  done <<< "$MEMBERS"
}

download() {
  local name="blood-${VER}-${HOST}.tar.gz"
  local url="https://github.com/${REPO}/releases/download/${TAG}/${name}"
  local src_url="https://github.com/${REPO}/archive/${BLOOD_SHA}.tar.gz"
  local tmp_base="${RUNNER_TEMP:-${TMPDIR:-/tmp}}"
  mkdir -p "$tmp_base"
  TMP_DL="$(mktemp -d "${tmp_base%/}/bloodshot-tc.XXXXXX")"
  local archive="$TMP_DL/$name"
  local src_archive="$TMP_DL/blood-src.tar.gz"
  printf 'Downloading %s from %s (%s)...\n' "$name" "$REPO" "$TAG" >&2
  if ! command -v curl >/dev/null || ! curl -fsSL --proto '=https' --tlsv1.2 -o "$archive" "$url"; then
    rm -f "$archive"
    if ! command -v gh >/dev/null || ! gh release download "$TAG" -R "$REPO" -p "$name" -D "$TMP_DL"; then
      printf 'install-toolchain.sh: failed to download %s\n' "$url" >&2
      exit 1
    fi
  fi

  local sha=(shasum -a 256)
  if command -v sha256sum >/dev/null; then sha=(sha256sum); fi
  if ! printf '%s  %s\n' "$EXPECTED_SHA256" "$archive" | "${sha[@]}" -c - >/dev/null; then
    echo "install-toolchain.sh: SHA-256 checksum verification failed for $name" >&2
    exit 1
  fi

  mkdir -p "$STAGE/toolchain/bin"
  tar -xzf "$archive" -C "$STAGE/toolchain/bin"
  chmod +x "$STAGE/toolchain/bin/blood"

  printf 'Downloading pinned pkg/ snapshot (%s) from %s...\n' "${BLOOD_SHA:0:9}" "$REPO" >&2
  curl -fsSL --proto '=https' --tlsv1.2 -o "$src_archive" "$src_url"
  if ! printf '%s  %s\n' "$EXPECTED_SRC_SHA256" "$src_archive" | "${sha[@]}" -c - >/dev/null; then
    echo "install-toolchain.sh: SHA-256 checksum verification failed for ${BLOOD_SHA}.tar.gz" >&2
    exit 1
  fi
  mkdir -p "$TMP_DL/src"
  local prefix="blood-${BLOOD_SHA}"
  local extract_paths=()
  for d in "${TOP_DIRS[@]}"; do extract_paths+=("$prefix/pkg/$d"); done
  tar -xzf "$src_archive" -C "$TMP_DL/src" "${extract_paths[@]}"
  stage_packages_from_src "$TMP_DL/src/$prefix" "$STAGE/toolchain/pkg"
  find "$STAGE/toolchain/pkg" -type d -exec chmod u+w {} +

  if [[ ! -s "$STAGE/toolchain/bin/std-store/sysroot.k2" ]] || ! has_packages "$STAGE/toolchain"; then
    echo "install-toolchain.sh: incomplete toolchain archive" >&2
    exit 1
  fi
  printf '%s\n' "$EXPECTED_SHA256" > "$STAGE/toolchain/.sha256"
  rm -rf "$DEST"
  mv "$STAGE/toolchain" "$DEST"
}

# One installer at a time. Publish complete directories on the same filesystem.
mkdir -p "$ROOT/.toolchain"
STAGE="$ROOT/.toolchain/.install-${REV}"
if ! mkdir -m 700 "$STAGE"; then
  echo "install-toolchain.sh: check for another setup before removing $STAGE" >&2
  exit 1
fi
TMP_DL=""
trap 'rm -rf "$STAGE" ${TMP_DL:+"$TMP_DL"}' EXIT

if [[ $COPY_PKG == 1 && ( -e "$ROOT/pkg" || -L "$ROOT/pkg" ) ]]; then
  if [[ -L "$ROOT/pkg" ]] || ! has_packages "$ROOT"; then
    echo "install-toolchain.sh: existing pkg/ is incomplete or a symlink. Move it aside and rerun setup, or use --no-pkg." >&2
    exit 1
  fi
  COPY_PKG=0
fi

if [[ ! -x "$DEST/bin/blood" || ! -s "$DEST/bin/std-store/sysroot.k2" ||
      ! -f "$DEST/.sha256" || "$(cat "$DEST/.sha256")" != "$EXPECTED_SHA256" ]] || ! has_packages "$DEST"; then
  download
fi

# Even on a cache hit a fresh workspace can be missing pkg/.
if [[ $COPY_PKG == 1 ]]; then
  mkdir "$STAGE/pkg"
  for d in "${TOP_DIRS[@]}"; do
    cp -R "$DEST/pkg/$d" "$STAGE/pkg/$d"
  done
  find "$STAGE/pkg" -type d -exec chmod u+w {} +
  mv "$STAGE/pkg" "$ROOT/pkg"
fi
printf 'Blood %s ready (%s).\n' "$REV" "$HOST" >&2
