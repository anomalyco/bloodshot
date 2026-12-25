#!/usr/bin/env bash
# Build and stamp the standalone Bloodshot CLI binary for release.
# Usage: bash scripts/package-cli.sh --target macos-arm64|linux-x64 --version <ver> --channel <ch> --out <path>
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TARGET=""
VERSION=""
CHANNEL="dev"
OUT=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --target) TARGET="${2:?}"; shift 2 ;;
    --version) VERSION="${2:?}"; shift 2 ;;
    --channel) CHANNEL="${2:?}"; shift 2 ;;
    --out) OUT="${2:?}"; shift 2 ;;
    *) echo "package-cli.sh: unknown argument: $1" >&2; exit 2 ;;
  esac
done

case "$TARGET" in
  macos-arm64|linux-x64) ;;
  *) echo "package-cli.sh: unsupported target '$TARGET' (expected macos-arm64 or linux-x64)" >&2; exit 2 ;;
esac
[[ -n "$VERSION" && -n "$OUT" ]] || { echo "package-cli.sh: --version and --out are required" >&2; exit 2; }
[[ "$VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?$ ]] || { echo "package-cli.sh: invalid version '$VERSION'" >&2; exit 2; }
[[ "$CHANNEL" =~ ^(check|dev|stable)$ ]] || { echo "package-cli.sh: invalid channel '$CHANNEL'" >&2; exit 2; }

bash "$ROOT/scripts/install-toolchain.sh"
BLOOD_SHA="$(tr -d '[:space:]' < "$ROOT/scripts/BLOOD_SHA")"
TC="$ROOT/.toolchain/blood-0.0.23-${BLOOD_SHA:0:9}"
BLOOD="$TC/bin/blood"
export BLOOD_STD_STORE="$TC/bin/std-store"

CACHE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/bloodshot-release-cache.XXXXXX")"
chmod 700 "$CACHE_DIR"
export BLOOD_CACHE_DIR="$CACHE_DIR"

if [[ "$TARGET" == linux-* && -z "${BLOOD_CC:-}" ]]; then
  WGPU_HOME="${WGPU_HOME:-$HOME/.local/opt/wgpu-29}"
  if [[ -f "$WGPU_HOME/lib/libwgpu_native.a" ]]; then
    mkdir -p "$ROOT/target/wgpu-link"
    ln -sfn "$WGPU_HOME/lib/libwgpu_native.a" "$ROOT/target/wgpu-link/libwgpu_native.a"
    CC_DRIVER="${BLOODSHOT_CC:-clang}"
    WRAP="$ROOT/target/package-cli-cc"
    cat > "$WRAP" <<EOF
#!/bin/sh
case " \$* " in
  *" -c "*) exec "$CC_DRIVER" -I"$WGPU_HOME/include" "\$@" ;;
  *) exec "$CC_DRIVER" -I"$WGPU_HOME/include" "\$@" -L"$ROOT/target/wgpu-link" -L"$WGPU_HOME/lib" -Wl,-rpath,"$WGPU_HOME/lib" ;;
esac
EOF
    chmod +x "$WRAP"
    export BLOOD_CC="$WRAP"
  fi
fi

CLI_SRC="$ROOT/src/cli/bloodshot.blood"
ORIG="$(mktemp)"
cp -p "$CLI_SRC" "$ORIG"
restore() {
  cp -p "$ORIG" "$CLI_SRC" 2>/dev/null || true
  rm -f "$ORIG"
  rm -rf "$CACHE_DIR"
}
trap restore EXIT

# Stamp version and release channel (check builds follow the dev feed).
STAMP_CHANNEL="$CHANNEL"
[[ "$STAMP_CHANNEL" == "check" ]] && STAMP_CHANNEL="dev"
STAMP_TMP="$(mktemp "${TMPDIR:-/tmp}/bloodshot-cli-stamp.XXXXXX")"
if ! VERSION="$VERSION" STAMP_CHANNEL="$STAMP_CHANNEL" awk '
  BEGIN {
    ver_pat = "BLOODSHOT_VERSION: str = \"0.0.0-local\""
    ch_pat  = "BLOODSHOT_CHANNEL: str = \"dev\""
    ver_rep = "BLOODSHOT_VERSION: str = \"" ENVIRON["VERSION"] "\""
    ch_rep  = "BLOODSHOT_CHANNEL: str = \"" ENVIRON["STAMP_CHANNEL"] "\""
    got_ver = 0
    got_ch  = 0
  }
  {
    line = $0
    if (!got_ver && (i = index(line, ver_pat)) > 0) {
      line = substr(line, 1, i - 1) ver_rep substr(line, i + length(ver_pat))
      got_ver = 1
    }
    if (!got_ch && (i = index(line, ch_pat)) > 0) {
      line = substr(line, 1, i - 1) ch_rep substr(line, i + length(ch_pat))
      got_ch = 1
    }
    print line
  }
  END {
    if (!got_ver) { print "missing BLOODSHOT_VERSION marker" > "/dev/stderr"; exit 1 }
    if (!got_ch)  { print "missing BLOODSHOT_CHANNEL marker" > "/dev/stderr"; exit 1 }
  }
' "$CLI_SRC" > "$STAMP_TMP"; then
  rm -f "$STAMP_TMP"
  exit 1
fi
mv -f "$STAMP_TMP" "$CLI_SRC"

[[ "$OUT" == /* ]] || OUT="${PWD%/}/$OUT"
mkdir -p "$(dirname "$OUT")" "$ROOT/target"
(
  cd "$ROOT"
  "$BLOOD" load .
  "$BLOOD" build bloodshot.cli.main -o "$OUT" --frozen
)
chmod +x "$OUT"

got="$("$OUT" --version)"
[[ "$got" == "bloodshot $VERSION" ]] || {
  echo "package-cli.sh: expected 'bloodshot $VERSION', got '$got'" >&2
  exit 1
}
echo "Built $OUT ($got, channel=$STAMP_CHANNEL)"
