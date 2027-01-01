#!/usr/bin/env bash
# Build and stamp the standalone Bloodshot CLI binary (or Windows .zip bundle) for release.
# Usage: bash scripts/package-cli.sh --target macos-arm64|linux-x64|windows-x64 --version <ver> --channel <ch> --out <path>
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
  macos-arm64|linux-x64|windows-x64) ;;
  *) echo "package-cli.sh: unsupported target '$TARGET' (expected macos-arm64, linux-x64, or windows-x64)" >&2; exit 2 ;;
esac
[[ -n "$VERSION" && -n "$OUT" ]] || { echo "package-cli.sh: --version and --out are required" >&2; exit 2; }
[[ "$VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?$ ]] || { echo "package-cli.sh: invalid version '$VERSION'" >&2; exit 2; }
[[ "$CHANNEL" =~ ^(check|dev|stable)$ ]] || { echo "package-cli.sh: invalid channel '$CHANNEL'" >&2; exit 2; }
if [[ "$TARGET" == "windows-x64" && "$OUT" != *.zip ]]; then
  echo "package-cli.sh: --target windows-x64 produces a .zip archive; pass --out <path>.zip" >&2
  exit 2
fi

STAGE_DIR=""
TMP_ZIP=""
if [[ "$TARGET" == "windows-x64" ]]; then
  case "${OSTYPE:-$(uname -s 2>/dev/null || echo unknown)}" in
    msys*|cygwin*|win32|MINGW*|MSYS*|CYGWIN*) ;;
    *) echo "package-cli.sh: --target windows-x64 must run on Windows (Git Bash/MSYS2)" >&2; exit 2 ;;
  esac
  WIN_DIR="${WINDIR:-${windir:-C:\\Windows}}"
  WIN_DIR_U="$(cygpath -u "$WIN_DIR")"
  WIN_TAR="$WIN_DIR_U/System32/tar.exe"
  [[ -x "$WIN_TAR" ]] || { echo "package-cli.sh: missing $WIN_TAR" >&2; exit 1; }

  CALLER_BLOOD_BIN="${BLOOD_BIN:-}"
  CALLER_BLOOD_STD_STORE="${BLOOD_STD_STORE:-}"
  if [[ ! -f "$ROOT/target/win/env.sh" ]]; then
    PS_EXE=""
    if command -v pwsh.exe >/dev/null 2>&1; then
      PS_EXE="pwsh.exe"
    elif command -v powershell.exe >/dev/null 2>&1; then
      PS_EXE="powershell.exe"
    else
      PS_EXE="$WIN_DIR_U/System32/WindowsPowerShell/v1.0/powershell.exe"
    fi
    "$PS_EXE" -NoProfile -ExecutionPolicy Bypass \
      -File "$(cygpath -w "$ROOT/scripts/windows-setup.ps1")" -FfmpegLicense lgpl
  fi
  # shellcheck disable=SC1091
  source "$ROOT/target/win/env.sh"
  [[ -n "$CALLER_BLOOD_BIN" ]] && export BLOOD_BIN="$CALLER_BLOOD_BIN"
  [[ -n "$CALLER_BLOOD_STD_STORE" ]] && export BLOOD_STD_STORE="$CALLER_BLOOD_STD_STORE"
  WINDOWS=1
  BIN_SUFFIX=".exe"
  # shellcheck source=scripts/resolve-blood.sh
  source "$ROOT/scripts/resolve-blood.sh"
  [[ -x "$BLOOD" ]] || { echo "package-cli.sh: Blood compiler not found at $BLOOD" >&2; exit 1; }
  [[ -n "${BLOOD_STD_STORE:-}" && -s "$(cygpath -u "$BLOOD_STD_STORE")/sysroot.k2" ]] || {
    echo "package-cli.sh: missing std-store sysroot.k2 (BLOOD_STD_STORE=${BLOOD_STD_STORE:-<unset>})" >&2
    exit 1
  }

  TMP_BASE="$(cygpath -u "${RUNNER_TEMP:-${TMPDIR:-${TEMP:-/tmp}}}")"
  mkdir -p "$TMP_BASE"
  CACHE_DIR="$(mktemp -d "${TMP_BASE%/}/bloodshot-release-cache.XXXXXX")"
  chmod 700 "$CACHE_DIR"
  export BLOOD_CACHE_DIR="$(cygpath -w "$CACHE_DIR")"
else
  bash "$ROOT/scripts/install-toolchain.sh"
  BLOOD_SHA="$(tr -d '[:space:]' < "$ROOT/scripts/BLOOD_SHA")"
  TC="$ROOT/.toolchain/blood-0.0.30-${BLOOD_SHA:0:9}"
  BLOOD="$TC/bin/blood"
  export BLOOD_STD_STORE="$TC/bin/std-store"

  CACHE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/bloodshot-release-cache.XXXXXX")"
  chmod 700 "$CACHE_DIR"
  export BLOOD_CACHE_DIR="$CACHE_DIR"
fi

if [[ "$TARGET" == linux-* ]]; then
  export BLOOD_BIN="$BLOOD"
  # shellcheck source=scripts/lib/env.sh
  source "$ROOT/scripts/lib/env.sh"
fi

CLI_SRC="$ROOT/src/cli/bloodshot.blood"
ORIG="$(mktemp)"
cp -p "$CLI_SRC" "$ORIG"
restore() {
  cp -p "$ORIG" "$CLI_SRC" 2>/dev/null || true
  rm -f "$ORIG" ${TMP_ZIP:+"$TMP_ZIP"}
  rm -rf "$CACHE_DIR" ${STAGE_DIR:+"$STAGE_DIR"}
}
trap restore EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if [[ "$TARGET" == windows-* ]]; then
  STAGE_DIR="$(bs_build_stage bloodshot-release-stage.XXXXXX "$TMP_BASE")"
fi

if [[ "$TARGET" == linux-* ]]; then
  require_linux_ui_headers
  # Link GLU's tessellator statically so the release starts on machines without libGLU.
  GLU_CC="$(command -v "${BLOOD_CC:-${CC:-clang}}")"
  GLU_A="$("$GLU_CC" -print-file-name=libGLU.a)"
  [[ -f "$GLU_A" ]] || { echo "package-cli.sh: missing libGLU.a (Debian/Ubuntu: libglu1-mesa-dev)" >&2; exit 1; }
  ln -s "$GLU_A" "$CACHE_DIR/libGLU.a"
  printf '#!/bin/sh\nexec "%s" -Qunused-arguments -L"%s" "$@"\n' "$GLU_CC" "$CACHE_DIR" > "$CACHE_DIR/cc"
  chmod +x "$CACHE_DIR/cc"
  export BLOOD_CC="$CACHE_DIR/cc"
fi

# Stamp version and release channel (check builds follow the dev feed).
STAMP_CHANNEL="$CHANNEL"
[[ "$STAMP_CHANNEL" == "check" ]] && STAMP_CHANNEL="dev"
STAMP_TMP="$(mktemp "${TMPDIR:-/tmp}/bloodshot-cli-stamp.XXXXXX")"
stamp_rc=0
VERSION="$VERSION" STAMP_CHANNEL="$STAMP_CHANNEL" awk '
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
    if (!got_ver) exit 11
    if (!got_ch)  exit 12
  }
' "$CLI_SRC" > "$STAMP_TMP" || stamp_rc=$?
if [[ $stamp_rc -ne 0 ]]; then
  rm -f "$STAMP_TMP"
  case "$stamp_rc" in
    11) echo "missing BLOODSHOT_VERSION marker" >&2 ;;
    12) echo "missing BLOODSHOT_CHANNEL marker" >&2 ;;
  esac
  exit 1
fi
mv -f "$STAMP_TMP" "$CLI_SRC"

if [[ "$TARGET" == "windows-x64" ]]; then
  OUT="$(cygpath -au -- "$OUT")"
  mkdir -p "$(dirname "$OUT")" "$ROOT/target"
  WIN_BIN="$ROOT/target/win/bin"
  [[ -f "$WIN_BIN/wgpu_native.dll" ]] || {
    echo "package-cli.sh: missing $WIN_BIN/wgpu_native.dll (run scripts/windows-setup.ps1)" >&2
    exit 1
  }

  # Collect runtime DLLs (including transitive swresample-*.dll required by avcodec).
  RUNTIME_DLLS=("wgpu_native.dll")
  for pat in 'avcodec-*.dll' 'avformat-*.dll' 'avutil-*.dll' 'swscale-*.dll' 'swresample-*.dll'; do
    matched=0
    for f in "$WIN_BIN"/$pat; do
      [[ -f "$f" ]] || continue
      RUNTIME_DLLS+=("${f##*/}")
      matched=1
    done
    if [[ $matched -eq 0 ]]; then
      echo "package-cli.sh: missing $WIN_BIN/$pat (run scripts/windows-setup.ps1)" >&2
      exit 1
    fi
  done
  for zdll in zlib1.dll zlib.dll; do
    [[ -f "$WIN_BIN/$zdll" ]] && RUNTIME_DLLS+=("$zdll")
  done

  delay_flags=""
  for d in "${RUNTIME_DLLS[@]}"; do
    case " ${LINK:-} " in
      *" /DELAYLOAD:$d "*) ;;
      *) delay_flags="${delay_flags:+$delay_flags }/DELAYLOAD:$d" ;;
    esac
  done
  case " ${LINK:-} " in
    *" /DEFAULTLIB:delayimp.lib "*) ;;
    *) delay_flags="${delay_flags:+$delay_flags }/DEFAULTLIB:delayimp.lib" ;;
  esac
  [[ -n "$delay_flags" ]] && export LINK="${LINK:+$LINK }$delay_flags"
  excl="${MSYS2_ENV_CONV_EXCL:-}"
  if [[ "$excl" != "*" ]]; then
    for var in LINK _LINK_; do
      case ";$excl;" in
        *";$var;"*) ;;
        *) excl="${excl:+$excl;}$var" ;;
      esac
    done
    export MSYS2_ENV_CONV_EXCL="$excl"
  fi

  EXE_OUT="$STAGE_DIR/bloodshot.exe"
  (
    cd "$ROOT"
    unset BLOOD_DB
    "$BLOOD" load .
    "$BLOOD" build bloodshot.cli.main -o "$(cygpath -w "$EXE_OUT")" --frozen
  )
  [[ -f "$EXE_OUT" ]] || { echo "package-cli.sh: expected built binary at $EXE_OUT" >&2; exit 1; }

  for d in "${RUNTIME_DLLS[@]}"; do
    cp -f "$WIN_BIN/$d" "$STAGE_DIR/$d"
  done

  # Find llvm-readobj to verify DelayImport and discover transitive/CRT DLL imports.
  READOBJ="$(command -v llvm-readobj.exe 2>/dev/null || command -v llvm-readobj 2>/dev/null || true)"
  if [[ -z "$READOBJ" && -n "${CC:-}" ]]; then
    cc_dir="$(dirname "$CC")"
    [[ -x "$cc_dir/llvm-readobj.exe" ]] && READOBJ="$cc_dir/llvm-readobj.exe"
  fi

  list_coff_imports() {
    # Emits "eager <dll>" or "delay <dll>" (lowercased) for each COFF import table entry.
    "$READOBJ" --coff-imports "$(cygpath -w "$1")" | tr -d '\r' | LC_ALL=C awk '
      /^Import \{$/ { sec = "eager"; got = 0; next }
      /^DelayImport \{$/ { sec = "delay"; got = 0; next }
      /^\}$/ { sec = ""; got = 0; next }
      sec != "" && !got && /^[[:space:]]+Name:[[:space:]]*/ {
        sub(/^[[:space:]]+Name:[[:space:]]*/, "", $0)
        sub(/[[:space:]]+$/, "", $0)
        print sec " " tolower($0)
        got = 1
      }
    '
  }

  NEEDED_CRT=()
  if [[ -n "$READOBJ" ]]; then
    exe_imports="$(list_coff_imports "$EXE_OUT")"
    for d in "${RUNTIME_DLLS[@]}"; do
      dl="$(printf '%s' "$d" | tr '[:upper:]' '[:lower:]')"
      if printf '%s\n' "$exe_imports" | grep -qxF "eager $dl"; then
        echo "package-cli.sh: bloodshot.exe eagerly imports $d (expected DelayImport; re-run scripts/windows-setup.ps1)" >&2
        exit 1
      fi
    done

    # Check transitive FFmpeg/zlib imports and collect required MSVC CRT DLLs.
    all_imports="$(
      for bin in "$EXE_OUT" "$STAGE_DIR"/*.dll; do
        [[ -f "$bin" ]] || continue
        list_coff_imports "$bin"
      done | awk '{ print $2 }' | LC_ALL=C sort -u
    )"
    while IFS= read -r imp; do
      [[ -n "$imp" ]] || continue
      case "$imp" in
        avcodec-*.dll|avformat-*.dll|avutil-*.dll|avfilter-*.dll|avdevice-*.dll|swscale-*.dll|swresample-*.dll|zlib*.dll|wgpu_native.dll)
          if [[ ! -f "$STAGE_DIR/$imp" ]]; then
            if [[ -f "$WIN_BIN/$imp" ]]; then
              cp -f "$WIN_BIN/$imp" "$STAGE_DIR/$imp"
            else
              echo "package-cli.sh: missing transitive runtime DLL $imp" >&2
              exit 1
            fi
          fi
          ;;
        msvcp140_*d.dll)
          ;;
        vcruntime140.dll|vcruntime140_1.dll|vcruntime140_threads.dll|msvcp140.dll|msvcp140_*.dll|concrt140.dll|vccorlib140.dll)
          NEEDED_CRT+=("$imp")
          ;;
      esac
    done <<< "$all_imports"
  else
    NEEDED_CRT=("vcruntime140.dll" "vcruntime140_1.dll")
  fi

  # Stage app-local MSVC VC14x CRT DLLs when the Visual Studio Redist directory is present.
  if [[ ${#NEEDED_CRT[@]} -gt 0 ]]; then
    VC_REDIST_DIR=""
    IFS=';' read -r -a lib_dirs <<< "${LIB:-}"
    for ld in ${lib_dirs[@]+"${lib_dirs[@]}"}; do
      [[ -n "$ld" ]] || continue
      ld_u="$(cygpath -u "$ld" 2>/dev/null || true)"
      case "$ld_u" in
        */VC/Tools/MSVC/*/lib/x64)
          vc_root="${ld_u%/Tools/MSVC/*}"
          for cand in "$vc_root"/Redist/MSVC/*/x64/Microsoft.VC14*.CRT; do
            [[ -d "$cand" ]] && VC_REDIST_DIR="$cand"
          done
          ;;
      esac
      [[ -n "$VC_REDIST_DIR" ]] && break
    done
    if [[ -n "$VC_REDIST_DIR" ]]; then
      for crt in "${NEEDED_CRT[@]}"; do
        if [[ -f "$VC_REDIST_DIR/$crt" ]]; then
          cp -f "$VC_REDIST_DIR/$crt" "$STAGE_DIR/$crt"
        fi
      done
    fi
  fi

  for doc in LICENSE THIRD-PARTY-NOTICES.md; do
    [[ -f "$ROOT/$doc" ]] && cp -f "$ROOT/$doc" "$STAGE_DIR/$doc"
  done
  if [[ -f "$ROOT/target/win/share/FFmpeg-LICENSE.txt" ]]; then
    cp -f "$ROOT/target/win/share/FFmpeg-LICENSE.txt" "$STAGE_DIR/FFmpeg-LICENSE.txt"
  fi
  if [[ -f "$ROOT/target/win/share/ffmpeg-flavor.txt" ]]; then
    ff_flavor="$(tr -d '[:space:]' < "$ROOT/target/win/share/ffmpeg-flavor.txt")"
    if [[ "$ff_flavor" == "gpl" ]]; then
      echo "package-cli.sh: note: bundling GPL FFmpeg DLLs from target/win; re-run scripts/windows-setup.ps1 -FfmpegLicense lgpl for MIT-compatible redistribution" >&2
    fi
  fi

  # Verify the staged binary runs with only System32/Windows on PATH.
  got="$(PATH="$WIN_DIR_U/System32:$WIN_DIR_U" "$EXE_OUT" --version)"
  got="${got%$'\r'}"
  [[ "$got" == "bloodshot $VERSION" ]] || {
    echo "package-cli.sh: expected 'bloodshot $VERSION', got '$got'" >&2
    exit 1
  }

  entries=()
  while IFS= read -r entry; do
    [[ -n "$entry" ]] && entries+=("$entry")
  done < <(cd "$STAGE_DIR" && printf '%s\n' * | LC_ALL=C sort)
  TMP_ZIP="$(dirname "$OUT")/.package-cli-$$.zip"
  rm -f "$TMP_ZIP"
  "$WIN_TAR" -a -cf "$(cygpath -w "$TMP_ZIP")" -C "$(cygpath -w "$STAGE_DIR")" "${entries[@]}"
  mv -f "$TMP_ZIP" "$OUT"
  TMP_ZIP=""
  echo "Built $OUT ($got, channel=$STAMP_CHANNEL, ${#entries[@]} files)"
  exit 0
fi

[[ "$OUT" == /* ]] || OUT="${PWD%/}/$OUT"
if [[ -d "$OUT" ]]; then
  echo "package-cli.sh: cannot write binary $OUT: path is a directory" >&2
  exit 1
fi
mkdir -p "$(dirname "$OUT")" "$ROOT/target"
STAGE_DIR="$(mktemp -d "$(dirname "$OUT")/.package-cli.XXXXXX")"
TMP_OUT="$STAGE_DIR/bloodshot"
unset BLOOD_DB
(
  cd "$ROOT"
  "$BLOOD" load .
  "$BLOOD" build bloodshot.cli.main -o "$TMP_OUT" --frozen
)
chmod +x "$TMP_OUT"
if [[ "$TARGET" == linux-* ]]; then
  reject_linux_ui_stub_bin "$TMP_OUT" "bloodshot" "bash scripts/package-cli.sh --target $TARGET --version $VERSION --channel $CHANNEL --out <path>"
  if readelf -d "$TMP_OUT" 2>/dev/null | grep -q 'NEEDED.*libGLU'; then
    echo "package-cli.sh: bloodshot links libGLU dynamically (expected static libGLU.a)" >&2
    exit 1
  fi
fi

got="$("$TMP_OUT" --version)"
[[ "$got" == "bloodshot $VERSION" ]] || {
  echo "package-cli.sh: expected 'bloodshot $VERSION', got '$got'" >&2
  exit 1
}
mv -f "$TMP_OUT" "$OUT"
echo "Built $OUT ($got, channel=$STAMP_CHANNEL)"
