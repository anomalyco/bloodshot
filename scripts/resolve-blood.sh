#!/usr/bin/env bash
# Shared Blood 0.0.30 compiler and std-store discovery.
# Source from scripts/ after ROOT (and optional WINDOWS, BIN_SUFFIX, BLOODSHOT_NATIVE_ROOT,
# or target/win/env.sh) is set. Explicit caller-set BLOOD_BIN and BLOOD_STD_STORE always win.
# Sets BLOOD (and exports BLOOD_STD_STORE when set or a matching store directory exists).

bs_resolve_blood_canon() {
  local p="$1"
  local out=""
  if [[ "$p" != */* && "$p" != *\\* && "$p" != [A-Za-z]:* ]]; then
    out="$(command -v "$p" 2>/dev/null || true)"
    [[ -n "$out" ]] && p="$out"
  elif [[ "$p" == *\\* || "$p" == [A-Za-z]:* ]] && command -v cygpath >/dev/null 2>&1; then
    out="$(cygpath -u "$p" 2>/dev/null || true)"
    [[ -n "$out" ]] && p="$out"
  fi
  if [[ -L "$p" || -e "$p" ]]; then
    out="$(readlink -f "$p" 2>/dev/null || true)"
    [[ -n "$out" ]] && p="$out"
  fi
  printf '%s' "$p"
}

bs_resolve_blood_store_path() {
  local is_win="$1" p="$2"
  if [[ $is_win -eq 1 ]] && command -v cygpath >/dev/null 2>&1; then
    cygpath -w "$p" 2>/dev/null || printf '%s' "$p"
  else
    printf '%s' "$p"
  fi
}

# LLVM's native x86 feature query checks CPUID and OSXSAVE/XCR0 for usable
# AVX state. Ask the installed Clang on each invocation, before running any
# Blood-built helper. No SDK, link step or setup-time machine cache needed.
bs_windows_has_v3() {
  local macros feature
  macros="$("${CC:-clang}" --no-default-config --target=x86_64-pc-windows-msvc \
    -march=native -dM -E -x c - </dev/null 2>/dev/null)" || return 1
  macros=$'\n'"${macros//$'\r'/}"$'\n'
  for feature in __GCC_HAVE_SYNC_COMPARE_AND_SWAP_16 __LAHF_SAHF__ __POPCNT__ \
      __SSE3__ __SSSE3__ __SSE4_1__ __SSE4_2__ __XSAVE__ __AVX__ __AVX2__ \
      __BMI__ __BMI2__ __F16C__ __FMA__ __LZCNT__ __MOVBE__; do
    [[ "$macros" == *$'\n#define '"$feature 1"$'\n'* ]] || return 1
  done
}

# The compiler keys its objects by CPU, but wrappers also reuse complete
# executables. An unmarked Windows binary may predate automatic fallback.
bs_cpu_matches() {
  [[ ${WINDOWS:-0} != 1 ]] || [[ -f "$1.cpu" && "$(<"$1.cpu")" == "${BLOOD_CPU:-x86-64-v3}" ]]
}

# Resolve before entering a nested workspace. Relative overrides always start
# at the checkout, even when the launcher was called from another directory.
bs_build_stage() {
  local base="${BLOODSHOT_STAGE_ROOT:-${2:-$ROOT/target}}"
  if [[ ${WINDOWS:-0} == 1 && ( "$base" == [A-Za-z]:* || "$base" == *\\* ) ]]; then
    base="$(cygpath -u -- "$base")" || return 1
  fi
  [[ -n "$base" ]] || return 1
  [[ "$base" == /* ]] || base="$ROOT/$base"
  mkdir -p "$base" || return 1
  mktemp -d "${base%/}/$1"
}

reject_dir_bin() {
  local bin="$1"
  if [[ -d "$bin" ]]; then
    echo "bloodshot: cannot write binary $bin: path is a directory (move or remove it and retry)" >&2
    return 1
  fi
}

# GNU mv can refuse directory targets even if one appeared after the check.
# BSD mv has no -T; -h also guards against symlinks to directories.
bs_replace_file() {
  reject_dir_bin "$2" || return 1
  if [[ $OSTYPE == darwin* ]]; then
    mv -fh "$1" "$2"
  else
    mv -fT "$1" "$2"
  fi
}

# Standalone launchers do not hold the checkout compiler lock. Serialize
# the two renames so concurrent writers cannot mix CPUs. Invalidate first
# so an interrupted commit is always treated as stale.
bs_publish_windows() (
  reject_dir_bin "$2.cpu" || return 1
  printf '%s\n' "${BLOOD_CPU:-x86-64-v3}" > "$1.cpu" || return 1
  publish_lock="$2.publish.lock"
  if ! mkdir "$publish_lock"; then
    if [[ -d "$publish_lock" ]]; then
      echo "bloodshot: publication locked; wait for other builds to finish and retry." >&2
      printf 'Only after confirming no build is active, remove the empty lock in Git Bash: rmdir %q\n' "$publish_lock" >&2
    fi
    return 1
  fi
  trap 'rmdir "$publish_lock"' EXIT
  reject_dir_bin "$2" || return 1
  rm -f "$2.cpu" || return 1
  bs_replace_file "$1" "$2" || return 1
  bs_replace_file "$1.cpu" "$2.cpu"
)

# A cross-volume mv can copy directly over a good executable. Finish the
# copy in a private directory beside the destination before committing it.
bs_publish_binary() (
  local src="$1" bin="$2" dir="${2%/*}"
  shift 2
  [[ -f "$src" ]] || { echo "bloodshot: missing build output $src" >&2; return 1; }
  reject_dir_bin "$bin" || return 1
  if [[ -n ${BLOODSHOT_STAGE_ROOT:-} || "${src%/*}" != "$dir/"* ]]; then
    publish_dir="$(mktemp -d "$dir/.publish.XXXXXX")" || return 1
    trap 'rm -rf "$publish_dir"' EXIT
    cp "$src" "$publish_dir/${bin##*/}" || return 1
    src="$publish_dir/${bin##*/}"
  fi
  if [[ $# -gt 0 ]] && inputs_changed "$@"; then
    echo "bloodshot: inputs changed while building ${bin##*/}; run the command again" >&2
    return 1
  fi
  if [[ ${WINDOWS:-0} == 1 ]]; then
    bs_publish_windows "$src" "$bin"
  else
    bs_replace_file "$src" "$bin"
  fi
)

bs_resolve_blood() {
  local root="${1:-${ROOT:-}}"
  local native_root="${BLOODSHOT_NATIVE_ROOT:-$root}"
  local is_win="${WINDOWS:-0}"
  local bin_suffix="${BIN_SUFFIX:-}"
  if [[ -z "${WINDOWS:-}" ]]; then
    case "${OSTYPE:-$(uname -s 2>/dev/null || echo unknown)}" in
      msys*|cygwin*|win32|MINGW*|MSYS*|CYGWIN*) is_win=1; bin_suffix=".exe" ;;
    esac
  fi

  if [[ $is_win == 1 && -z "${BLOOD_CPU:-}" ]] && ! bs_windows_has_v3; then
    export BLOOD_CPU=generic
  fi

  local found=""
  local from_toolchain=0
  local pin=""
  local tc=""
  local win_local_blood=""
  if [[ $is_win -eq 1 && -n "${LOCALAPPDATA:-}" ]]; then
    local lad="$LOCALAPPDATA"
    if command -v cygpath >/dev/null 2>&1; then
      lad="$(cygpath -u "$lad" 2>/dev/null || printf '%s' "$lad")"
    fi
    win_local_blood="$lad/Programs/Blood/bin/blood$bin_suffix"
  fi

  if [[ -n "${BLOOD_BIN:-}" ]]; then
    BLOOD="$BLOOD_BIN"
  else
    BLOOD=""
    local host tc_ok=0
    host="$(uname -sm 2>/dev/null || true)"
    case "$host" in
      "Darwin arm64"|"Linux x86_64"|"Linux aarch64"|MINGW*\ x86_64|MSYS*\ x86_64|CYGWIN*\ x86_64)
        tc_ok=1
        ;;
    esac
    if [[ $tc_ok -eq 1 && -n "$root" && -f "$root/scripts/BLOOD_SHA" ]]; then
      pin="$(tr -d '[:space:]' < "$root/scripts/BLOOD_SHA")"
      if [[ "$pin" =~ ^[0-9a-f]{9,40}$ ]]; then
        tc="$root/.toolchain/blood-0.0.30-${pin:0:9}"
        if [[ -x "$tc/bin/blood$bin_suffix" ]]; then
          BLOOD="$tc/bin/blood$bin_suffix"
          from_toolchain=1
        fi
      fi
    fi
    if [[ -n "$BLOOD" ]]; then
      :
    elif found="$(command -v blood-0.0.30 2>/dev/null || true)" && [[ -n "$found" ]]; then
      BLOOD="$found"
    elif [[ $is_win -eq 1 && -n "$root" && -x "$root/target/win/bin/blood-0.0.30$bin_suffix" ]]; then
      BLOOD="$root/target/win/bin/blood-0.0.30$bin_suffix"
    elif [[ $is_win -eq 1 && -n "$root" && -x "$root/target/win/bin/blood$bin_suffix" ]]; then
      BLOOD="$root/target/win/bin/blood$bin_suffix"
    elif [[ -n "$win_local_blood" && -x "$win_local_blood" ]]; then
      BLOOD="$win_local_blood"
    elif [[ -n "${HOME:-}" && -x "$HOME/.local/opt/blood-0.0.30/blood$bin_suffix" ]]; then
      BLOOD="$HOME/.local/opt/blood-0.0.30/blood$bin_suffix"
    elif [[ -n "${HOME:-}" && -x "$HOME/.local/blood-0.0.30/blood$bin_suffix" ]]; then
      BLOOD="$HOME/.local/blood-0.0.30/blood$bin_suffix"
    elif [[ -n "${HOME:-}" && -x "$HOME/.local/bin/blood-0.0.30$bin_suffix" ]]; then
      BLOOD="$HOME/.local/bin/blood-0.0.30$bin_suffix"
    elif found="$(command -v blood 2>/dev/null || true)" && [[ -n "$found" ]]; then
      BLOOD="$found"
    elif [[ -n "${HOME:-}" ]]; then
      BLOOD="$HOME/.local/opt/blood-0.0.30/blood$bin_suffix"
    else
      BLOOD="blood-0.0.30$bin_suffix"
    fi
  fi

  local resolved=""
  resolved="$(bs_resolve_blood_canon "$BLOOD")"
  local dir=""
  [[ "$resolved" == */* ]] && dir="${resolved%/*}"
  local sibling=""
  if [[ -n "$dir" ]]; then
    if [[ -d "$dir/std-store" ]]; then
      sibling="$dir/std-store"
    elif [[ -d "$dir/../share/blood/std-store" ]]; then
      sibling="$(cd "$dir/../share/blood/std-store" 2>/dev/null && pwd || printf '%s' "$dir/../share/blood/std-store")"
    elif [[ -d "$dir/../share/blood/std-store.current" ]]; then
      sibling="$(cd "$dir/../share/blood/std-store.current" 2>/dev/null && pwd || printf '%s' "$dir/../share/blood/std-store.current")"
    fi
  fi

  local chosen=""
  if [[ -n "${BLOOD_STD_STORE:-}" ]]; then
    export BLOOD_STD_STORE
  elif [[ $from_toolchain -eq 1 && -n "$sibling" && -f "$sibling/sysroot.k2" ]]; then
    chosen="$sibling"
  elif [[ $is_win -eq 1 && -n "$root" && -d "$root/target/win/std-store" ]]; then
    if [[ -n "$sibling" && -f "$sibling/sysroot.k2" ]] && ! cmp -s "$root/target/win/std-store/sysroot.k2" "$sibling/sysroot.k2" 2>/dev/null; then
      chosen="$sibling"
    else
      chosen="$root/target/win/std-store"
    fi
  elif [[ -n "$root" && -d "$root/.blood/std-store" ]]; then
    if [[ -n "$sibling" && -f "$sibling/sysroot.k2" ]] && ! cmp -s "$root/.blood/std-store/sysroot.k2" "$sibling/sysroot.k2" 2>/dev/null; then
      chosen="$sibling"
    elif [[ $is_win -eq 1 ]]; then
      chosen="$root/.blood/std-store"
    else
      chosen="$native_root/.blood/std-store"
    fi
  elif [[ -n "$sibling" ]]; then
    chosen="$sibling"
  else
    local base="${resolved##*/}"
    if [[ -n "${HOME:-}" && ( "$base" == "blood-0.0.30" || "$base" == "blood-0.0.30.exe" || "$resolved" == "$HOME/.local/opt/blood-0.0.30/blood$bin_suffix" || "$resolved" == "$HOME/.local/blood-0.0.30/blood$bin_suffix" ) ]]; then
      if [[ -d "$HOME/.local/opt/blood-0.0.30/std-store" ]]; then
        chosen="$HOME/.local/opt/blood-0.0.30/std-store"
      elif [[ -d "$HOME/.local/blood-0.0.30/std-store" ]]; then
        chosen="$HOME/.local/blood-0.0.30/std-store"
      elif [[ -d "$HOME/.local/share/blood/0.0.30/std-store" ]]; then
        chosen="$HOME/.local/share/blood/0.0.30/std-store"
      fi
    fi
  fi
  if [[ -n "$chosen" ]]; then
    BLOOD_STD_STORE="$(bs_resolve_blood_store_path "$is_win" "$chosen")"
    export BLOOD_STD_STORE
  fi
}

bs_resolve_blood "${ROOT:-}"
