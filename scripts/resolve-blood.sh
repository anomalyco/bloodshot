#!/usr/bin/env bash
# Shared Blood 0.0.23 compiler and std-store discovery.
# Source from scripts/ after ROOT (and optional WINDOWS, BIN_SUFFIX, BLOODSHOT_NATIVE_ROOT,
# or target/win/env.sh) is set. Explicit caller-set BLOOD_BIN and BLOOD_STD_STORE always win.
# Sets BLOOD (and exports BLOOD_STD_STORE when set or a matching store directory exists).

bs_resolve_blood_canon() {
  local p="$1"
  local out=""
  if [[ "$p" != */* ]]; then
    out="$(command -v "$p" 2>/dev/null || true)"
    [[ -n "$out" ]] && p="$out"
  fi
  if [[ -L "$p" || -e "$p" ]]; then
    out="$(readlink -f "$p" 2>/dev/null || true)"
    [[ -n "$out" ]] && p="$out"
  fi
  printf '%s' "$p"
}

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

  local found=""
  local from_toolchain=0
  local pin=""
  local tc=""
  if [[ -n "${BLOOD_BIN:-}" ]]; then
    BLOOD="$BLOOD_BIN"
  else
    BLOOD=""
    local host
    host="$(uname -sm 2>/dev/null || true)"
    if [[ $is_win -eq 0 && -n "$root" && -f "$root/scripts/BLOOD_SHA" &&
          ( "$host" == "Darwin arm64" || "$host" == "Linux x86_64" ) ]]; then
      pin="$(tr -d '[:space:]' < "$root/scripts/BLOOD_SHA")"
      if [[ "$pin" =~ ^[0-9a-f]{9,40}$ ]]; then
        tc="$root/.toolchain/blood-0.0.23-${pin:0:9}"
        if [[ -x "$tc/bin/blood" ]]; then
          BLOOD="$tc/bin/blood"
          from_toolchain=1
        fi
      fi
    fi
    if [[ -n "$BLOOD" ]]; then
      :
    elif found="$(command -v blood-0.0.23 2>/dev/null || true)" && [[ -n "$found" ]]; then
      BLOOD="$found"
    elif [[ $is_win -eq 1 && -n "$root" && -x "$root/target/win/bin/blood-0.0.23$bin_suffix" ]]; then
      BLOOD="$root/target/win/bin/blood-0.0.23$bin_suffix"
    elif [[ $is_win -eq 1 && -n "$root" && -x "$root/target/win/bin/blood$bin_suffix" ]]; then
      BLOOD="$root/target/win/bin/blood$bin_suffix"
    elif [[ -n "${HOME:-}" && -x "$HOME/.local/opt/blood-0.0.23/blood$bin_suffix" ]]; then
      BLOOD="$HOME/.local/opt/blood-0.0.23/blood$bin_suffix"
    elif [[ -n "${HOME:-}" && -x "$HOME/.local/blood-0.0.23/blood$bin_suffix" ]]; then
      BLOOD="$HOME/.local/blood-0.0.23/blood$bin_suffix"
    elif [[ -n "${HOME:-}" && -x "$HOME/.local/bin/blood-0.0.23$bin_suffix" ]]; then
      BLOOD="$HOME/.local/bin/blood-0.0.23$bin_suffix"
    elif found="$(command -v blood 2>/dev/null || true)" && [[ -n "$found" ]]; then
      BLOOD="$found"
    elif [[ -n "${HOME:-}" ]]; then
      BLOOD="$HOME/.local/opt/blood-0.0.23/blood$bin_suffix"
    else
      BLOOD="blood-0.0.23$bin_suffix"
    fi
  fi

  local resolved=""
  resolved="$(bs_resolve_blood_canon "$BLOOD")"
  local dir=""
  [[ "$resolved" == */* ]] && dir="${resolved%/*}"
  local sibling=""
  if [[ -n "$dir" && -d "$dir/std-store" ]]; then
    sibling="$dir/std-store"
  fi

  if [[ -n "${BLOOD_STD_STORE:-}" ]]; then
    export BLOOD_STD_STORE
  elif [[ $from_toolchain -eq 1 && -n "$sibling" && -f "$sibling/sysroot.k2" ]]; then
    export BLOOD_STD_STORE="$sibling"
  elif [[ $is_win -eq 1 && -n "$root" && -d "$root/target/win/std-store" ]]; then
    if [[ -n "$sibling" && -f "$sibling/sysroot.k2" ]] && ! cmp -s "$root/target/win/std-store/sysroot.k2" "$sibling/sysroot.k2" 2>/dev/null; then
      export BLOOD_STD_STORE="$sibling"
    else
      export BLOOD_STD_STORE="$native_root/target/win/std-store"
    fi
  elif [[ -n "$root" && -d "$root/.blood/std-store" ]]; then
    if [[ -n "$sibling" && -f "$sibling/sysroot.k2" ]] && ! cmp -s "$root/.blood/std-store/sysroot.k2" "$sibling/sysroot.k2" 2>/dev/null; then
      export BLOOD_STD_STORE="$sibling"
    else
      export BLOOD_STD_STORE="$native_root/.blood/std-store"
    fi
  elif [[ -n "$sibling" ]]; then
    export BLOOD_STD_STORE="$sibling"
  else
    local base="${resolved##*/}"
    if [[ -n "${HOME:-}" && ( "$base" == "blood-0.0.23" || "$base" == "blood-0.0.23.exe" || "$resolved" == "$HOME/.local/opt/blood-0.0.23/blood$bin_suffix" || "$resolved" == "$HOME/.local/blood-0.0.23/blood$bin_suffix" ) ]]; then
      if [[ -d "$HOME/.local/opt/blood-0.0.23/std-store" ]]; then
        export BLOOD_STD_STORE="$HOME/.local/opt/blood-0.0.23/std-store"
      elif [[ -d "$HOME/.local/blood-0.0.23/std-store" ]]; then
        export BLOOD_STD_STORE="$HOME/.local/blood-0.0.23/std-store"
      elif [[ -d "$HOME/.local/share/blood/0.0.23/std-store" ]]; then
        export BLOOD_STD_STORE="$HOME/.local/share/blood/0.0.23/std-store"
      fi
    fi
  fi
}

bs_resolve_blood "${ROOT:-}"
