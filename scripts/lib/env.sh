# shellcheck shell=bash
# Platform environment, toolchain resolution, compiler lock, and film discovery.
# Sourced by scripts/bloodshot after ROOT and EXAMPLE_GROUPS are set.

# Git for Windows (MSYS) and Cygwin are the Windows host. Everything runs out of this
# checkout: no /usr/local, no flock or lockf, and every executable ends in .exe.
case "${OSTYPE:-$(uname -s 2>/dev/null || echo unknown)}" in
  msys*|cygwin*|win32|MINGW*|MSYS*|CYGWIN*) WINDOWS=1 ;;
  *) WINDOWS=0 ;;
esac
BIN_SUFFIX=""
[[ $WINDOWS == 1 ]] && BIN_SUFFIX=".exe"

# Native Windows tools read Windows paths. MSYS2 converts single POSIX-path environment
# variables by default, but MSYS2_ENV_CONV_EXCL can disable that, so pass explicit Windows paths.
_BS_CALLER_BLOOD_BIN="${BLOOD_BIN:-}"
_BS_CALLER_BLOOD_STD_STORE="${BLOOD_STD_STORE:-}"
if [[ $WINDOWS == 1 ]]; then
  BLOODSHOT_NATIVE_ROOT="${BLOODSHOT_NATIVE_ROOT:-$(cygpath -w "$ROOT" 2>/dev/null || printf '%s' "$ROOT")}"
  export BLOODSHOT_NATIVE_ROOT
fi
if [[ -z "${BLOODSHOT_WRAPPER:-}" ]]; then
  if [[ $WINDOWS == 1 ]]; then
    export BLOODSHOT_WRAPPER="${BLOODSHOT_NATIVE_ROOT}\\scripts\\bloodshot"
  else
    export BLOODSHOT_WRAPPER="$ROOT/scripts/bloodshot"
  fi
fi

# The Windows toolchain lives under target/win: windows-setup.ps1 writes include/, lib/,
# bin/ (ffmpeg, ffprobe, wgpu, the compiler) and env.sh there. Caller-set BLOOD_BIN and
# BLOOD_STD_STORE always win; the bin directory is on PATH even before env.sh exists.
if [[ $WINDOWS == 1 ]]; then
  if [[ -f "$ROOT/target/win/env.sh" ]]; then
    # shellcheck disable=SC1091
    source "$ROOT/target/win/env.sh"
    [[ -n "$_BS_CALLER_BLOOD_BIN" ]] && export BLOOD_BIN="$_BS_CALLER_BLOOD_BIN"
    [[ -n "$_BS_CALLER_BLOOD_STD_STORE" ]] && export BLOOD_STD_STORE="$_BS_CALLER_BLOOD_STD_STORE"
  fi
  if [[ -d "$ROOT/target/win/bin" ]]; then
    case ":$PATH:" in
      *":$ROOT/target/win/bin:"*) ;;
      *) PATH="$ROOT/target/win/bin:$PATH" ;;
    esac
  fi
fi

# wgpu-native v29 can live outside /usr/local on Linux.
if [[ $OSTYPE == linux* ]]; then
  export FONTCONFIG_FILE="${FONTCONFIG_FILE:-$ROOT/scripts/fonts-linux.conf}"
  # shellcheck source=scripts/lib/wgpu.sh
  source "$ROOT/scripts/lib/wgpu.sh"
fi

# A tool's path: its environment override, else the one on PATH, else ~/.local/bin/<name>.
# On Windows the checkout's own target/win/bin comes before a global install.
resolve_tool() {
  if [[ -n "$1" ]]; then
    printf '%s\n' "$1"
    return 0
  fi
  local name="$2" found=""
  found="$(command -v "$name" 2>/dev/null || true)"
  if [[ -z "$found" && $WINDOWS == 1 ]]; then
    found="$(command -v "$ROOT/target/win/bin/$name$BIN_SUFFIX" 2>/dev/null || true)"
    [[ -n "$found" ]] || found="$(command -v "$name$BIN_SUFFIX" 2>/dev/null || true)"
  fi
  printf '%s\n' "${found:-$HOME/.local/bin/$name}"
}

# shellcheck source=scripts/resolve-blood.sh
source "$ROOT/scripts/resolve-blood.sh"
export BLOOD_STD_STORE="${BLOOD_STD_STORE:-${BLOODSHOT_NATIVE_ROOT:-$ROOT}/.blood/std-store}"

# Blood's load writes one shared store for all targets in this checkout.
# Hold the advisory lock only in the compiler subshell, never while rendering.
# Git for Windows has neither flock nor lockf; a lock directory is atomic there.
COMPILER_LOCK="$ROOT/target/.compiler.lock.d"
LOCK_HELD=""
LOCK_TOKEN=""
win_pid_alive() {
  local pid="$1" out=""
  [[ "$pid" =~ ^[0-9]+$ ]] || return 0
  if command -v tasklist >/dev/null 2>&1; then
    # Fail closed (treat as alive) on any tasklist error; MSYS_NO_PATHCONV=1 keeps
    # single-slash flags intact even when MSYS2_ARG_CONV_EXCL=* is set.
    if ! out="$(MSYS_NO_PATHCONV=1 tasklist /FO CSV /NH /FI "PID eq $pid" 2>/dev/null)"; then
      return 0
    fi
    [[ -n "$out" ]] || return 0
    [[ "$out" == *"\",\"$pid\",\""* ]]
    return $?
  fi
  return 0
}
release_compiler_lock() {
  [[ -n "$LOCK_HELD" ]] || return 0
  local cur=""
  if [[ -n "$LOCK_TOKEN" ]]; then
    if [[ -f "$COMPILER_LOCK/pid" ]]; then
      read -r cur < "$COMPILER_LOCK/pid" 2>/dev/null || cur=""
      cur="${cur%$'\r'}"
      if [[ "$cur" == "$LOCK_TOKEN" ]]; then
        rm -f "$COMPILER_LOCK/pid" 2>/dev/null || true
        rmdir "$COMPILER_LOCK" 2>/dev/null || true
      fi
    fi
  fi
  LOCK_HELD=""
  LOCK_TOKEN=""
}
lock_compiler() {
  mkdir -p "$ROOT/target"
  if [[ $WINDOWS == 1 ]]; then
    local waited=0 missing_pid=0 owner="" cur_owner="" owner_winpid=""
    local reclaim_lock="$COMPILER_LOCK.reclaim.d" reclaimed=0 stale_dir="" self_msys="" self_win=""
    while ! mkdir "$COMPILER_LOCK" 2>/dev/null; do
      if (( waited > 0 && waited % 5 == 0 )); then
        if [[ -f "$COMPILER_LOCK/pid" ]]; then
          missing_pid=0
          owner=""
          read -r owner < "$COMPILER_LOCK/pid" 2>/dev/null || owner=""
          owner="${owner%$'\r'}"
          owner_winpid="${owner%% *}"
          if [[ "$owner_winpid" =~ ^[0-9]+$ ]] && ! win_pid_alive "$owner_winpid"; then
            if mkdir "$reclaim_lock" 2>/dev/null; then
              reclaimed=0
              cur_owner=""
              if [[ -f "$COMPILER_LOCK/pid" ]]; then
                read -r cur_owner < "$COMPILER_LOCK/pid" 2>/dev/null || cur_owner=""
                cur_owner="${cur_owner%$'\r'}"
              fi
              if [[ -n "$owner" && "$cur_owner" == "$owner" ]]; then
                stale_dir="$COMPILER_LOCK.stale.${BASHPID:-$$}.$RANDOM"
                if mv "$COMPILER_LOCK" "$stale_dir" 2>/dev/null; then
                  rm -rf "$stale_dir" 2>/dev/null || true
                  reclaimed=1
                fi
              fi
              rmdir "$reclaim_lock" 2>/dev/null || true
              if (( reclaimed == 1 )); then
                continue
              fi
            fi
          fi
        else
          # Give a concurrent winner a moment to write pid before reclaiming an empty lock dir.
          missing_pid=$((missing_pid + 1))
          if (( missing_pid >= 3 )); then
            if mkdir "$reclaim_lock" 2>/dev/null; then
              reclaimed=0
              if [[ -d "$COMPILER_LOCK" && ! -f "$COMPILER_LOCK/pid" ]]; then
                stale_dir="$COMPILER_LOCK.stale.${BASHPID:-$$}.$RANDOM"
                if mv "$COMPILER_LOCK" "$stale_dir" 2>/dev/null; then
                  rm -rf "$stale_dir" 2>/dev/null || true
                  reclaimed=1
                fi
              fi
              rmdir "$reclaim_lock" 2>/dev/null || true
              if (( reclaimed == 1 )); then
                missing_pid=0
                continue
              fi
            fi
          fi
        fi
      fi
      sleep 0.2
      waited=$((waited + 1))
      if (( waited > 3000 )); then
        echo "bloodshot: the compiler lock has been held for 10 minutes: $COMPILER_LOCK" >&2
        exit 1
      fi
    done
    self_msys="${BASHPID:-$$}"
    self_win=""
    if [[ -r "/proc/$self_msys/winpid" ]]; then
      read -r self_win < "/proc/$self_msys/winpid" 2>/dev/null || self_win=""
      self_win="${self_win%$'\r'}"
    fi
    [[ "$self_win" =~ ^[0-9]+$ ]] || self_win=""
    LOCK_TOKEN="${self_win:-unknown} $self_msys $RANDOM"
    printf '%s\n' "$LOCK_TOKEN" > "$COMPILER_LOCK/pid"
    LOCK_HELD=1
    trap release_compiler_lock EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
  else
    exec 9>>"$ROOT/target/.compiler.lock"
    if [[ $OSTYPE == linux* ]]; then
      flock 9
    else
      lockf 9
    fi
  fi
}

# Fail early with an actionable hint when a fresh clone or worktree has not
# populated the gitignored upstream workspace packages under pkg/.
require_pkg() {
  if [[ -f "$ROOT/workspace.blood" ]] && grep -q 'pkg/abi' "$ROOT/workspace.blood" && [[ ! -d "$ROOT/pkg/abi" ]]; then
    echo "bloodshot: missing workspace packages (pkg/abi); run ./scripts/bloodshot setup first" >&2
    exit 1
  fi
}

ensure_loaded() {
  require_pkg
  # Blood 0.0.23+ keeps the default workspace store in <cache>/v1/ws/<key>/f36/
  # and syncs it incrementally inside lint, test, map, check, and build.
  # (Do not run `load --stage-only` here: it refuses to replace an existing head
  # with unchecked edits.)
  :
}

# Keep film assets relative to the repository, but resolve explicit outputs before changing cwd.
caller_path() {
  if [[ $WINDOWS == 1 ]]; then
    cygpath -am -- "$1"
    return
  fi
  if [[ "$1" == /* ]]; then
    printf '%s\n' "$1"
  else
    printf '%s/%s\n' "$PWD" "$1"
  fi
}

group_blurb() {
  case "$1" in
    flagship) echo "shipped hero films" ;;
    bgrep) echo "bgrep motion studies and variants" ;;
    hex) echo "earlier Hex studies and experiments" ;;
    studies) echo "engine showcases, demos and prototypes" ;;
  esac
}

group_names() {
  local f d
  {
    for f in "$ROOT"/src/examples/"$1"/*.blood; do
      [[ -f "$f" ]] || continue
      f="${f##*/}"
      echo "${f%.blood}"
    done
    for f in "$ROOT"/src/examples/"$1"/*/main.blood; do
      [[ -f "$f" ]] || continue
      d="${f%/main.blood}"
      echo "${d##*/}"
    done
  } | LC_ALL=C sort
}

film_entry_path() {
  local g="$1" n="$2"
  if [[ -f "$ROOT/src/examples/$g/$n.blood" ]]; then
    echo "$ROOT/src/examples/$g/$n.blood"
  else
    echo "$ROOT/src/examples/$g/$n/main.blood"
  fi
}

# The first sentence of a film's leading `///` block, cut at a word boundary.
film_blurb() {
  local locale="${LC_ALL:-${LANG:-C}}"
  if [[ $WINDOWS == 1 ]]; then locale=C.UTF-8; fi
  LC_ALL="$locale" awk -v w=72 '
    /^\/\/\// {
      line = $0
      sub(/^\/\/\/ ?/, "", line)
      if (line == "") exit
      s = (s == "" ? line : s " " line)
      next
    }
    { exit }
    END {
      if (match(s, /\. /)) s = substr(s, 1, RSTART)
      if (length(s) > w) { s = substr(s, 1, w); sub(/ [^ ]*$/, "", s); s = s " ..." }
      print s
    }' "$1"
}

list_examples() {
  local only="" names=0 g n total=0 shown=0
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --names) names=1 ;;
      -*) echo "bloodshot list: unknown flag '$1' (usage: $0 list [folder] [--names])" >&2; exit 2 ;;
      *) only="$1" ;;
    esac
    shift
  done
  if [[ -n "$only" ]]; then
    local known=0
    for g in "${EXAMPLE_GROUPS[@]}"; do [[ "$g" == "$only" ]] && known=1; done
    if [[ $known -eq 0 ]]; then
      echo "bloodshot list: no folder src/examples/$only (folders: ${EXAMPLE_GROUPS[*]})" >&2
      exit 1
    fi
  fi
  for g in "${EXAMPLE_GROUPS[@]}"; do
    [[ -z "$only" || "$only" == "$g" ]] || continue
    if [[ $names -eq 1 ]]; then
      group_names "$g"
      continue
    fi
    local entries
    entries="$(group_names "$g")"
    if [[ -z "$entries" && -z "$only" ]]; then continue; fi
    [[ $shown -eq 0 ]] || echo
    shown=1
    printf '%s/  %s\n' "$g" "$(group_blurb "$g")"
    while IFS= read -r n; do
      [[ -n "$n" ]] || continue
      printf '  %-24s%s\n' "$n" "$(film_blurb "$(film_entry_path "$g" "$n")")"
      total=$((total + 1))
    done <<< "$entries"
  done
  if [[ $names -eq 0 ]]; then
    printf '\n%d films under src/examples/. Name one by its short name: %s render <name>\n' "$total" "$0"
  fi
}

_bs_resolve_cc_cmd() {
  local raw="$1"; cc_cmd=()
  [[ -n "$raw" ]] || return 1
  if [[ -x "$raw" && ! -d "$raw" ]] || command -v "$raw" >/dev/null 2>&1; then cc_cmd=("$raw"); return 0; fi
  read -r -a cc_cmd <<< "$raw"
  (( ${#cc_cmd[@]} > 0 )) && command -v "${cc_cmd[0]}" >/dev/null 2>&1
}

# Probe the exact headers gating UI_LINUX_HAS_SHELL and UI_LINUX_HAS_WAYLAND_PROTO
# in pkg/ui/linux/ui_linux.h (which uses __has_include directly, not pkg-config).
# Without them, pkg/ui/linux/shell_linux.c silently compiles a fail-closed stub
# that breaks even headless renders, and Blood caches that C object across installs.
# Prints one "<header>:<debian-pkg>" line per missing header.
linux_missing_ui_headers() {
  local cc_bin="${BLOOD_CC:-${CC:-clang}}"
  [[ $# -gt 0 ]] && cc_bin="$1"
  local specs=(
    "wayland-client.h:libwayland-dev" "wayland-util.h:libwayland-dev" "xcb/xcb.h:libxcb1-dev"
    "xkbcommon/xkbcommon.h:libxkbcommon-dev" "xkbcommon/xkbcommon-keysyms.h:libxkbcommon-dev"
  )
  local probe="" spec hdr out="" rc=0 cc_cmd=()
  if ! _bs_resolve_cc_cmd "$cc_bin"; then
    for spec in "${specs[@]}"; do
      hdr="${spec%%:*}"
      [[ -f "/usr/include/$hdr" || -f "/usr/local/include/$hdr" ]] || printf '%s\n' "$spec"
    done
    return 0
  fi
  # Match Blood 0.0.23's CC_SCRUBBED_ENV so headers visible only through ambient
  # include-path variables do not pass the probe and then compile as a stub.
  local -a scrub_env=(
    env -u CPATH -u C_INCLUDE_PATH -u CPLUS_INCLUDE_PATH
    -u OBJC_INCLUDE_PATH -u OBJCPLUS_INCLUDE_PATH -u CCC_OVERRIDE_OPTIONS
  )
  for spec in "${specs[@]}"; do
    hdr="${spec%%:*}"
    probe+="#if !defined(__has_include) || !__has_include(<$hdr>)"$'\n'"#error BS_MISSING:$hdr"$'\n'"#endif"$'\n'
  done
  out="$(printf '%s' "$probe" | "${scrub_env[@]}" "${cc_cmd[@]}" -E -x c - 2>&1 >/dev/null)" || rc=$?
  (( rc == 0 )) && return 0
  for spec in "${specs[@]}"; do
    hdr="${spec%%:*}"
    if [[ "$out" == *"BS_MISSING:"* ]]; then
      [[ "$out" == *"BS_MISSING:$hdr"* ]] && printf '%s\n' "$spec"
    else
      printf '#include <%s>\n' "$hdr" | "${scrub_env[@]}" "${cc_cmd[@]}" -E -x c - >/dev/null 2>&1 || printf '%s\n' "$spec"
    fi
  done
  return 0
}

_BS_LINUX_UI_STUB_MARKER='ui linux: built without Wayland/XCB/xkbcommon headers'

_bs_linux_ui_recovery_hint() {
  local rebuild_cmd="${1:-./scripts/bloodshot build <example>}"
  if [[ -n "${BLOOD_DB:-}" ]]; then
    printf 'BLOOD_DB is set (%s) and overrides BLOOD_CACHE_DIR; unset BLOOD_DB and rebuild with a fresh 0700 BLOOD_CACHE_DIR outside the checkout (or point BLOOD_DB at a fresh store directory):\n' "$BLOOD_DB" >&2
    printf '  cache="$(mktemp -d "${TMPDIR:-/tmp}/bloodshot-cache.XXXXXX")"\n' >&2
    printf '  env -u BLOOD_DB BLOOD_CACHE_DIR="$cache" %s\n' "$rebuild_cmd" >&2
  else
    printf 'Rebuild with a fresh 0700 BLOOD_CACHE_DIR outside the checkout (and reuse it for subsequent builds):\n' >&2
    printf '  cache="$(mktemp -d "${TMPDIR:-/tmp}/bloodshot-cache.XXXXXX")"\n' >&2
    printf '  BLOOD_CACHE_DIR="$cache" %s\n' "$rebuild_cmd" >&2
  fi
}

_bs_linux_ui_headers_hint() {
  printf 'Debian/Ubuntu: sudo apt-get install -y %s\n' "$*" >&2
  printf 'If you already built without these headers, Blood may reuse the cached stub after installing them.\n' >&2
  _bs_linux_ui_recovery_hint
}

require_linux_ui_headers() {
  [[ $OSTYPE == linux* && -f "$ROOT/pkg/ui/linux/ui_linux.h" ]] || return 0
  local cc_bin="${BLOOD_CC:-${CC:-clang}}" cc_cmd=() missing=() pkgs=() spec hdr pkg
  if ! _bs_resolve_cc_cmd "$cc_bin"; then
    printf 'bloodshot: C compiler not found (%s); install clang or set BLOOD_CC\n' "$cc_bin" >&2
    return 1
  fi
  while IFS= read -r spec; do
    [[ -n "$spec" ]] || continue
    hdr="${spec%%:*}"; pkg="${spec#*:}"
    missing+=("$hdr ($pkg)")
    [[ " ${pkgs[*]:-} " == *" $pkg "* ]] || pkgs+=("$pkg")
  done < <(linux_missing_ui_headers "$cc_bin")
  (( ${#missing[@]} == 0 )) && return 0
  printf 'bloodshot: missing Linux UI headers required by pkg/ui/linux (even for headless renders):\n' >&2
  for spec in "${missing[@]}"; do printf '  - %s\n' "$spec" >&2; done
  printf 'Without them, pkg/ui silently compiles and caches a stub that fails at runtime.\n' >&2
  _bs_linux_ui_headers_hint "${pkgs[@]}"
  return 1
}

# Refuse to publish a freshly built Linux binary that linked the headerless
# pkg/ui/linux stub (for example from a stale compiler cache or mismatched BLOOD_CC).
# Fails closed if the binary cannot be read or scanned.
reject_linux_ui_stub_bin() {
  [[ $OSTYPE == linux* && -f "$ROOT/pkg/ui/linux/ui_linux.h" ]] || return 0
  local bin="$1" name="$2" rebuild_cmd="${3:-./scripts/bloodshot build $2}" rc=0
  if [[ ! -f "$bin" || ! -r "$bin" ]]; then
    printf 'bloodshot: cannot inspect built binary %s for the pkg/ui/linux stub\n' "$bin" >&2
    return 1
  fi
  LC_ALL=C grep -aFq -- "$_BS_LINUX_UI_STUB_MARKER" "$bin" || rc=$?
  if (( rc == 1 )); then
    return 0
  fi
  if (( rc != 0 )); then
    printf 'bloodshot: failed to inspect %s for the pkg/ui/linux stub (grep exit %d)\n' "$name" "$rc" >&2
    return 1
  fi
  printf 'bloodshot: %s linked the headerless pkg/ui/linux stub even though the required headers are present.\n' "$name" >&2
  printf 'Verify BLOOD_CC matches the compiler used by blood (CPATH and C_INCLUDE_PATH are ignored by blood build).\n' >&2
  _bs_linux_ui_recovery_hint "$rebuild_cmd"
  return 1
}

# Verify required Linux build compiler, headers, and wgpu-native library matching
# src/package.blood's linux Link block and src/linux/ includes. Prints every
# missing dependency in one pass and returns 1 when any are absent.
# Called by `./scripts/bloodshot setup` on Linux (not scripts/install-toolchain.sh,
# so CI can install the Blood toolchain before downloading FFmpeg and wgpu-native).
check_linux_build_deps() {
  local missing=() inc_dirs=() inc_flags=() lib_dirs=() parts=()
  local cc_bin="" has_pkg_config=0 wgpu_home="${WGPU_HOME:-${WGPU_NATIVE_DIR:-$HOME/.local/opt/wgpu-29}}"
  local d spec name header found

  if [[ -n "${BLOOD_CC:-}" ]]; then
    if command -v "$BLOOD_CC" >/dev/null 2>&1; then
      cc_bin="$BLOOD_CC"
    else
      missing+=("compiler (BLOOD_CC=$BLOOD_CC not found)")
    fi
  elif command -v clang >/dev/null 2>&1; then
    cc_bin="clang"
  else
    missing+=("clang (install Clang with C23 #embed or set BLOOD_CC)")
    if command -v cc >/dev/null 2>&1; then
      cc_bin="cc"
    fi
  fi

  command -v pkg-config >/dev/null 2>&1 && has_pkg_config=1

  # Mirror src/package.blood linux c_flags plus WGPU_HOME and CPATH.
  inc_dirs=(/usr/include /usr/include/fribidi /usr/include/freetype2 /usr/include/harfbuzz /usr/local/include)
  [[ -d "$wgpu_home/include" ]] && inc_dirs+=("$wgpu_home/include")
  if [[ -n "${CPATH:-}" ]]; then
    IFS=':' read -r -a parts <<< "$CPATH"
    for d in ${parts[@]+"${parts[@]}"}; do [[ -n "$d" ]] && inc_dirs+=("$d"); done
  fi
  for d in "${inc_dirs[@]}"; do [[ -d "$d" ]] && inc_flags+=("-I$d"); done

  _bs_has_header() {
    local hdr="$1" dir
    if [[ -n "$cc_bin" ]]; then
      printf '#include <%s>\n' "$hdr" | "$cc_bin" -E -x c ${inc_flags[@]+"${inc_flags[@]}"} - >/dev/null 2>&1
      return $?
    fi
    for dir in "${inc_dirs[@]}"; do [[ -f "$dir/$hdr" ]] && return 0; done
    return 1
  }

  local specs=(
    "libavcodec:libavcodec/avcodec.h"
    "libavformat:libavformat/avformat.h"
    "libavutil:libavutil/mem.h"
    "libswscale:libswscale/swscale.h"
    "libpng:png.h"
    "zlib:zlib.h"
    "cairo:cairo/cairo.h"
    "freetype2:ft2build.h"
    "fontconfig:fontconfig/fontconfig.h"
    "harfbuzz:hb-ft.h"
    "fribidi:fribidi/fribidi.h"
    "libexif:libexif/exif-data.h"
    "glu:GL/glu.h"
    "icu-uc:unicode/utf8.h"
  )
  for spec in "${specs[@]}"; do
    name="${spec%%:*}"
    header="${spec#*:}"
    if (( has_pkg_config )) && pkg-config --exists "$name" 2>/dev/null; then
      continue
    fi
    _bs_has_header "$header" || missing+=("$name ($header)")
  done

  for header in webgpu/webgpu.h webgpu/wgpu.h; do
    _bs_has_header "$header" || missing+=("wgpu-native header ($header)")
  done

  local ui_pkgs=() pkg
  while IFS= read -r spec; do
    [[ -n "$spec" ]] || continue
    header="${spec%%:*}"; pkg="${spec#*:}"
    missing+=("$pkg ($header)")
    [[ " ${ui_pkgs[*]:-} " == *" $pkg "* ]] || ui_pkgs+=("$pkg")
  done < <(linux_missing_ui_headers "$cc_bin")

  lib_dirs=("$wgpu_home/lib" /usr/local/lib /usr/lib /usr/lib64 /usr/lib/x86_64-linux-gnu /usr/lib/aarch64-linux-gnu)
  if [[ -n "${LIBRARY_PATH:-}" ]]; then
    IFS=':' read -r -a parts <<< "$LIBRARY_PATH"
    for d in ${parts[@]+"${parts[@]}"}; do [[ -n "$d" ]] && lib_dirs+=("$d"); done
  fi
  found=0
  for d in "${lib_dirs[@]}"; do
    if [[ -f "$d/libwgpu_native.a" || -f "$d/libwgpu_native.so" ]]; then
      found=1
      break
    fi
  done
  (( found )) || missing+=("wgpu-native library (libwgpu_native.a or libwgpu_native.so in WGPU_HOME/lib or /usr/local/lib)")

  unset -f _bs_has_header

  if (( ${#missing[@]} > 0 )); then
    printf 'bloodshot setup: NOT ready — missing %d required Linux build %s:\n' \
      "${#missing[@]}" "$( (( ${#missing[@]} == 1 )) && echo dependency || echo dependencies )" >&2
    for d in "${missing[@]}"; do printf '  - %s\n' "$d" >&2; done
    (( ${#ui_pkgs[@]} > 0 )) && _bs_linux_ui_headers_hint "${ui_pkgs[@]}"
    printf 'See docs/setup.md#linux-headless for install instructions.\n' >&2
    return 1
  fi
  printf 'Linux build dependencies ready.\n' >&2
  return 0
}
