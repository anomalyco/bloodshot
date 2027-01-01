#!/usr/bin/env bash
# Install the pinned Blood 0.0.30 compiler, standard library, and consolidated workspace
# packages directly from anomalyco/blood GitHub Releases (no custom bundle required).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VER="0.0.30"
BLOOD_SHA="$(tr -d '[:space:]' < "$ROOT/scripts/BLOOD_SHA")"
# Keep in sync with bloodPkg.source.sha256 in thorn.js and $BloodSrcSha256 in scripts/windows-setup.ps1.
EXPECTED_SRC_SHA256="39f95ef60700209a4df1aeeafbdec9ff245df5aa92a552646ff920bee9222ed2"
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

IS_WIN=0
ARCHIVE_EXT="tar.gz"
BIN_NAME="blood"
STD_REL="bin/std-store"
case "$(uname -sm)" in
  "Darwin arm64")
    HOST=macos-arm64
    EXPECTED_SHA256="302e8fa1c7cdf15822870f8c4577eb7fd1f4796f06beedba6f545f2ac55007ed"
    ;;
  "Linux x86_64")
    HOST=linux-x86_64
    EXPECTED_SHA256="634709a5df3dcea0b6922ad6d48c426cfe92987f1457c4a13e678ab4915cf1ab"
    ;;
  "Linux aarch64")
    HOST=linux-arm64
    EXPECTED_SHA256="db755c912a1de54152ba1cb7bebcc0cf7266356416df4f29e650df3bae96a387"
    ;;
  MINGW*\ x86_64|MSYS*\ x86_64|CYGWIN*\ x86_64)
    HOST=windows-x86_64
    IS_WIN=1
    ARCHIVE_EXT="zip"
    BIN_NAME="blood.exe"
    STD_REL="share/blood/std-store"
    EXPECTED_SHA256="cd2afe5aeeb4a63d72cf7800b27bb349a99b069ddbae7592852778dbf9fddbec"
    ;;
  *)
    printf 'install-toolchain.sh: no bundle for %s; see docs/setup.md for supported platforms\n' "$(uname -sm)" >&2
    exit 1
    ;;
esac

is_link_or_junction() {
  [[ -L "$1" ]] && return 0
  if [[ $IS_WIN == 1 && -e "$1" ]] && command -v cygpath >/dev/null 2>&1; then
    local win_dir="${WINDIR:-${windir:-C:\\Windows}}" fsutil wp
    fsutil="$(cygpath -u "$win_dir")/System32/fsutil.exe"
    wp="$(cygpath -w "$1")"
    if [[ -x "$fsutil" ]] && "$fsutil" reparsepoint query "$wp" >/dev/null 2>&1; then
      return 0
    fi
  fi
  return 1
}

TOP_DIRS=(abi gpu ui audio color image timeline noise math materials motion text xml)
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
    cp -R "$src_root/pkg/$d/." "$dst_pkg/$d/"
    chmod -R u+w "$dst_pkg/$d" 2>/dev/null || true
    find "$dst_pkg/$d" -type d -name tests -prune -exec rm -rf {} +
    find "$dst_pkg/$d" -type f -name '*_tests.blood' -exec rm -f {} +
  done
  rm -rf "$dst_pkg/abi/export_tests" "$dst_pkg/image/cabi" "$dst_pkg/math/tex" \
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
  local name="blood-${VER}-${HOST}.${ARCHIVE_EXT}"
  local url="https://github.com/${REPO}/releases/download/${TAG}/${name}"
  local src_url="https://github.com/${REPO}/archive/${BLOOD_SHA}.tar.gz"
  local tmp_base="${RUNNER_TEMP:-${TMPDIR:-/tmp}}"
  if [[ $IS_WIN == 1 ]]; then
    tmp_base="${RUNNER_TEMP:-${TMPDIR:-${TEMP:-/tmp}}}"
    tmp_base="$(cygpath -u "$tmp_base")"
  fi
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

  local win_tar=""
  if [[ "$ARCHIVE_EXT" == "zip" ]]; then
    local win_dir="${WINDIR:-${windir:-C:\\Windows}}"
    win_tar="$(cygpath -u "$win_dir")/System32/tar.exe"
    if [[ ! -x "$win_tar" ]]; then
      echo "install-toolchain.sh: missing $win_tar to extract $name" >&2
      exit 1
    fi
    # The official Windows .zip lays out bin/blood.exe and share/blood/std-store/.
    mkdir -p "$STAGE/toolchain"
    "$win_tar" -xf "$(cygpath -w "$archive")" -C "$(cygpath -w "$STAGE/toolchain")"
  else
    mkdir -p "$STAGE/toolchain/bin"
    chmod go-w "$STAGE/toolchain" "$STAGE/toolchain/bin"
    tar -xzf "$archive" -C "$STAGE/toolchain/bin"
    chmod +x "$STAGE/toolchain/bin/blood"
  fi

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
  if [[ -n "$win_tar" ]]; then
    "$win_tar" -xzf "$(cygpath -w "$src_archive")" -C "$(cygpath -w "$TMP_DL/src")" "${extract_paths[@]}"
  else
    tar -xzf "$src_archive" -C "$TMP_DL/src" "${extract_paths[@]}"
  fi
  stage_packages_from_src "$TMP_DL/src/$prefix" "$STAGE/toolchain/pkg"
  find "$STAGE/toolchain/pkg" -type d -exec chmod u+w {} +

  if [[ ! -x "$STAGE/toolchain/bin/$BIN_NAME" || ! -s "$STAGE/toolchain/$STD_REL/sysroot.k2" ]] || ! has_packages "$STAGE/toolchain"; then
    echo "install-toolchain.sh: incomplete toolchain archive" >&2
    exit 1
  fi
  printf '%s\n' "$EXPECTED_SHA256" > "$STAGE/toolchain/.sha256"
  rm -rf "$DEST"
  mv "$STAGE/toolchain" "$DEST"
}

# One installer at a time. Publish complete directories on the same filesystem.
mkdir -p "$ROOT/.toolchain"
chmod go-w "$ROOT/.toolchain"
STAGE="$ROOT/.toolchain/.install-${REV}"
create_stage() {
  if [[ $IS_WIN == 1 ]]; then
    # Git Bash can create the directory then fail on -m. Acquire the lock
    # with plain mkdir and set its mode only after installing the cleanup trap.
    (umask 077 && mkdir "$STAGE")
  else
    mkdir -m 700 "$STAGE"
  fi
}
if ! create_stage; then
  echo "install-toolchain.sh: check for another setup before removing $STAGE" >&2
  exit 1
fi
TMP_DL=""
trap 'rm -rf "$STAGE" ${TMP_DL:+"$TMP_DL"}' EXIT
if [[ $IS_WIN == 1 ]]; then
  chmod 700 "$STAGE"
fi

if [[ $COPY_PKG == 1 && ( -e "$ROOT/pkg" || -L "$ROOT/pkg" ) ]]; then
  if is_link_or_junction "$ROOT/pkg" || ! has_packages "$ROOT"; then
    echo "install-toolchain.sh: existing pkg/ is incomplete or a symlink. Move it aside and rerun setup, or use --no-pkg." >&2
    exit 1
  fi
  COPY_PKG=0
fi

if [[ ! -x "$DEST/bin/$BIN_NAME" || ! -s "$DEST/$STD_REL/sysroot.k2" ||
      ! -f "$DEST/.sha256" || "$(tr -d '\r' < "$DEST/.sha256")" != "$EXPECTED_SHA256" ]] || ! has_packages "$DEST"; then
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
