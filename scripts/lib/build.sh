# shellcheck shell=bash
# Example resolution, incremental rebuild detection, compilation, warmup, and test runner.
# Sourced by scripts/bloodshot and the standalone tool launchers.

resolve_example() {
  local raw="${1:-}"
  if [[ -z "$raw" ]]; then
    echo "usage: $0 <subcommand> <example> [...]" >&2
    exit 1
  fi
  # A film is named by its short name (`celadon`), whichever folder holds it; `flagship/celadon`,
  # a multi-file film folder (`src/examples/studies/foo`), and a path from the repo root work too.
  raw="${raw%/}"
  local base="${raw##*/}"
  base="${base%.blood}"
  local file="" dir="" hits=0 f
  if [[ -f "$ROOT/$raw" ]]; then
    file="$ROOT/$raw"
    hits=1
  elif [[ -f "$ROOT/$raw/main.blood" ]]; then
    file="$ROOT/$raw/main.blood"
    hits=1
  else
    for f in "$ROOT"/src/examples/*/"$base".blood "$ROOT"/src/examples/*/"$base"/main.blood; do
      [[ -f "$f" ]] || continue
      file="$f"
      hits=$((hits + 1))
    done
  fi
  if [[ $hits -eq 0 ]]; then
    echo "bloodshot: unknown example '$raw' (no src/examples/*/${base}.blood or src/examples/*/${base}/main.blood; run '$0 list')" >&2
    exit 1
  fi
  if [[ $hits -gt 1 ]]; then
    echo "bloodshot: '$base' names $hits films under src/examples/; short names must be unique" >&2
    exit 1
  fi
  if [[ "$file" == "$ROOT"/src/examples/*/*/main.blood ]]; then
    local ex_rel="${file#"$ROOT"/src/examples/}"
    local ex_rest="${ex_rel#*/}"
    if [[ "${ex_rest#*/}" != "main.blood" ]]; then
      echo "bloodshot: '$raw' is a subdirectory of a multi-file film, not a film root" >&2
      exit 1
    fi
    dir="${file%/main.blood}"
    base="${dir##*/}"
  fi
  local ns
  ns="$(awk '/^namespace[[:space:]]+/ { sub(/;$/, "", $2); print $2; exit }' "$file")"
  if [[ -z "$ns" ]]; then
    ns="bloodshot.${base}"
  fi
  EXAMPLE_NAME="$base"
  EXAMPLE_FILE="$file"
  EXAMPLE_DIR="$dir"
  EXAMPLE_ENTRY="${ns}.main"
  EXAMPLE_BIN="$ROOT/target/${base}${BIN_SUFFIX}"
}

# A staged source can keep its old mtime. Its status-change time still
# records the copy; directory times also catch a removed or renamed input.
# Keep the warm path to one walk. A failed walk cannot establish freshness.
inputs_changed() {
  local since="$1" hit
  shift
  local prune=()
  if [[ "${1:-}" == --prune ]]; then
    prune=(-path "$2" -prune -o)
    shift 2
  fi
  hit="$(find "$@" ${prune[@]+"${prune[@]}"} \( -newer "$since" -o -cnewer "$since" \) -print -quit)" || return 0
  [[ -n "$hit" ]]
}

bloodshot_inputs=(
  "$ROOT/workspace.blood" "$ROOT/src" "$ROOT/pkg"
  "$ROOT/scripts/lib/env.sh" "$ROOT/scripts/lib/build.sh" "$ROOT/scripts/lib/wgpu.sh"
)
# Films under src/examples/ never import sibling films, and standalone tools in
# src/cli/ never import src/examples/, so editing a film only invalidates its
# own binary while engine, pkg/, workspace.blood, and build-wrapper edits still
# invalidate all targets once (golden keeps watching all of bloodshot_inputs).
example_inputs() {
  if [[ -n "${EXAMPLE_DIR:-}" ]]; then
    EXAMPLE_INPUTS=(--prune "$ROOT/src/examples" "${bloodshot_inputs[@]}" "$EXAMPLE_DIR")
  elif [[ "${EXAMPLE_FILE:-}" == "$ROOT/src/examples/"* ]]; then
    EXAMPLE_INPUTS=(--prune "$ROOT/src/examples" "${bloodshot_inputs[@]}" "$EXAMPLE_FILE")
  elif [[ "${EXAMPLE_FILE:-}" == "$ROOT/src/cli/"* ]]; then
    EXAMPLE_INPUTS=(--prune "$ROOT/src/examples" "${bloodshot_inputs[@]}")
  else
    EXAMPLE_INPUTS=("${bloodshot_inputs[@]}")
  fi
}

# POSIX `-x` is true for searchable directories; only regular files are binaries.
is_exec_file() {
  [[ -f "$1" && -x "$1" ]]
}

is_blood_binary() {
  is_exec_file "$1" && bs_cpu_matches "$1"
}

reject_dir_bin() {
  local bin="$1"
  if [[ -d "$bin" ]]; then
    echo "bloodshot: cannot write binary $bin: path is a directory (move or remove it and retry)" >&2
    return 1
  fi
}

needs_rebuild() {
  local bin="$1"
  shift
  ! is_blood_binary "$bin" || inputs_changed "$bin" "${bloodshot_inputs[@]}" "$@"
}

# A successful compile may still have read an earlier edit. Keep the last
# good binary if a writer raced the build.
publish_build() {
  local built="$1" bin="$2" start="$3"
  shift 3
  if inputs_changed "$start" "$@"; then
    echo "bloodshot: inputs changed while building ${bin##*/}; run the command again" >&2
    return 1
  fi
  reject_dir_bin "$bin" || return 1
  mkdir -p "${bin%/*}"
  bs_publish_binary "$built" "$bin"
}

# Keep ordinary builds and proofs behind the same lock and publication
# step. The optional profiles belong to this request, never to the cache.
compile_step() {
  if [[ "$cmd" != proof ]]; then
    "$BLOOD" "$@"
    return
  fi
  local log="$profiles/$1" rc=0
  "$BLOOD" "$@" --self-profile-json 2>"$log" || rc=$?
  if [[ $rc -ne 0 ]]; then
    cat "$log" >&2
  else
    grep -v '^{"profile":' "$log" >&2 || true
  fi
  return "$rc"
}

# The movie inspector has no renderer dependencies and owns a separate store.
frames_workspace() {
  cd "$ROOT/tools/frames"
  # Blood 0.0.23+ keys each workspace inside BLOOD_CACHE_DIR (outside the checkout).
  unset BLOOD_DB
}

# Delay-load wgpu-native and FFmpeg (plus dynamic zlib if staged) so pure test
# workers and CLI flags like --version/--help run with only System32 on PATH.
# Requires short-format FFmpeg import libs (from windows-setup.ps1 via llvm-dlltool)
# and /DEFAULTLIB:delayimp.lib for std-only packages such as tools/.
win_delayload_env() {
  [[ $WINDOWS == 1 ]] || return 0
  local bin_dir="$ROOT/target/win/bin"
  local -a dlls=()
  local pat f base found_ff=0
  if [[ -f "$bin_dir/wgpu_native.dll" ]]; then
    dlls+=("wgpu_native.dll")
  fi
  for pat in 'avformat-*.dll' 'avcodec-*.dll' 'avutil-*.dll' 'swscale-*.dll' 'swresample-*.dll'; do
    for f in "$bin_dir"/$pat; do
      [[ -f "$f" ]] || continue
      dlls+=("${f##*/}")
      found_ff=1
    done
  done
  if [[ $found_ff -eq 0 && ! -d "$bin_dir" ]]; then
    dlls+=("wgpu_native.dll" "avformat-62.dll" "avcodec-62.dll" "avutil-60.dll" "swscale-9.dll")
  fi
  for base in zlib1.dll zlib.dll; do
    [[ -f "$bin_dir/$base" ]] && dlls+=("$base")
  done
  [[ ${#dlls[@]} -gt 0 ]] || return 0
  local flags="" d
  for d in "${dlls[@]}"; do
    case " ${LINK:-} " in
      *" /DELAYLOAD:$d "*) ;;
      *) flags="${flags:+$flags }/DELAYLOAD:$d" ;;
    esac
  done
  case " ${LINK:-} " in
    *" /DEFAULTLIB:delayimp.lib "*) ;;
    *) flags="${flags:+$flags }/DEFAULTLIB:delayimp.lib" ;;
  esac
  if [[ -n "$flags" ]]; then
    export LINK="${LINK:+$LINK }$flags"
  fi
  # Keep MSYS2 from rewriting /DELAYLOAD: or /DEFAULTLIB: flags as Windows paths.
  local excl="${MSYS2_ENV_CONV_EXCL:-}"
  if [[ "$excl" != "*" ]]; then
    local var
    for var in LINK _LINK_; do
      case ";$excl;" in
        *";$var;"*) ;;
        *) excl="${excl:+$excl;}$var" ;;
      esac
    done
    export MSYS2_ENV_CONV_EXCL="$excl"
  fi
}
compile_example() (
  if [[ "$cmd" != frames ]]; then require_pkg; fi
  cd "$ROOT"
  lock_compiler
  example_inputs
  reject_dir_bin "$EXAMPLE_BIN" || return 1
  # A concurrent cold invocation may have published this binary while we waited.
  if [[ "${1:-}" == cache ]] && is_blood_binary "$EXAMPLE_BIN" && ! inputs_changed "$EXAMPLE_BIN" "${EXAMPLE_INPUTS[@]}"; then return 0; fi
  if [[ "$cmd" != frames ]]; then require_linux_ui_headers || return 1; fi
  # Blood 0.0.23+ `build` syncs authored edits without rewriting sources and keeps
  # incremental build/object caches warm (`--frozen` skips writing receipts and misses
  # every cache; a preceding `load .` uses a separate store).
  # Private to this subshell. Bash 3.2 can unwind locals before EXIT on a failed substitution.
  stage="$(mktemp -d "$ROOT/target/.compile.XXXXXX")"
  trap 'rm -rf "$stage"; release_compiler_lock' EXIT
  : > "$stage/started"
  if [[ $cmd == frames ]]; then frames_workspace; fi
  win_delayload_env
  compile_step build "$EXAMPLE_ENTRY" -o "$stage/$EXAMPLE_NAME"
  # clang and lld-link append .exe on Windows whatever -o says.
  built="$stage/$EXAMPLE_NAME"
  [[ -f "$built" ]] || built="$stage/$EXAMPLE_NAME$BIN_SUFFIX"
  if [[ "$cmd" != frames ]]; then
    rebuild_target="$EXAMPLE_NAME"
    [[ "${EXAMPLE_FILE:-}" == "$ROOT/src/cli/"* ]] && rebuild_target="${EXAMPLE_FILE#"$ROOT"/}"
    reject_linux_ui_stub_bin "$built" "$EXAMPLE_NAME" "./scripts/bloodshot build $rebuild_target" || return 1
  fi
  publish_build "$built" "$EXAMPLE_BIN" "$stage/started" "${EXAMPLE_INPUTS[@]}"
  # Only the lock winner reports a build, and only after atomic publication.
  if [[ "$cmd" == warmup ]]; then echo built >&3; fi
)

build_if_needed() {
  resolve_example "$1"
  require_pkg
  if [[ -n "${2:-}" ]]; then
    EXAMPLE_BIN="$2/${EXAMPLE_NAME}${BIN_SUFFIX}"
  fi
  reject_dir_bin "$EXAMPLE_BIN" || return 1
  example_inputs
  if ! is_blood_binary "$EXAMPLE_BIN" || inputs_changed "$EXAMPLE_BIN" "${EXAMPLE_INPUTS[@]}"; then
    if [[ "${BLOODSHOT_PREBUILT_ONLY:-}" == 1 && ( "$cmd" == _project-render || "$cmd" == track ) ]]; then
      echo "bloodshot: $EXAMPLE_NAME is missing or stale; run ./scripts/bloodshot warmup" >&2
      return 1
    fi
    compile_example cache >&2
  fi
}

# Build a tool in `tools/` (namespace `tools.<name>`) into a cached binary under target/ so
# callers can exec it from their own working directory across sibling files in the same namespace.
build_tool() {
  local name="$1" f
  local bin="$ROOT/target/tool-${name}${BIN_SUFFIX}"
  local -a inputs=("$ROOT/tools/package.blood" "$ROOT/tools/${name}.blood")
  [[ -f "$ROOT/tools/common.blood" ]] && inputs+=("$ROOT/tools/common.blood")
  for f in "$ROOT/tools/${name}_"*.blood; do
    [[ -f "$f" && "$f" != *_tests.blood ]] && inputs+=("$f")
  done
  TOOL_BIN="$bin"
  reject_dir_bin "$bin" || return 1
  if is_blood_binary "$bin" && [[ ! "$ROOT/tools" -nt "$bin" ]] && ! inputs_changed "$bin" "${inputs[@]}"; then
    return 0
  fi
  require_pkg
  (
    cd "$ROOT"
    lock_compiler
    reject_dir_bin "$bin" || exit 1
    if is_blood_binary "$bin" && [[ ! "$ROOT/tools" -nt "$bin" ]] && ! inputs_changed "$bin" "${inputs[@]}"; then
      exit 0
    fi
    stage="$(mktemp -d "$ROOT/target/.compile.XXXXXX")"
    trap 'rm -rf "$stage"; release_compiler_lock' EXIT
    : > "$stage/started"
    "$BLOOD" build "tools.${name}.main" -o "$stage/tool-${name}"
    built="$stage/tool-${name}"
    [[ -f "$built" ]] || built="$stage/tool-${name}${BIN_SUFFIX}"
    publish_build "$built" "$bin" "$stage/started" "${inputs[@]}"
  ) >&2
}

# Detect Windows (MSYS/Cygwin) and load target/win/env.sh while keeping caller
# BLOOD_BIN and BLOOD_STD_STORE overrides.
bs_init_launcher_host() {
  case "${OSTYPE:-$(uname -s 2>/dev/null || echo unknown)}" in
    msys*|cygwin*|win32|MINGW*|MSYS*|CYGWIN*)
      WINDOWS=1
      BIN_SUFFIX=".exe"
      BLOODSHOT_NATIVE_ROOT="${BLOODSHOT_NATIVE_ROOT:-$(cygpath -w "$ROOT" 2>/dev/null || printf '%s' "$ROOT")}"
      export BLOODSHOT_NATIVE_ROOT
      if [[ -f "$ROOT/target/win/env.sh" ]]; then
        local _bs_caller_bin="${BLOOD_BIN:-}" _bs_caller_store="${BLOOD_STD_STORE:-}"
        # shellcheck disable=SC1091
        source "$ROOT/target/win/env.sh"
        if [[ -n "$_bs_caller_bin" ]]; then export BLOOD_BIN="$_bs_caller_bin"; fi
        if [[ -n "$_bs_caller_store" ]]; then export BLOOD_STD_STORE="$_bs_caller_store"; fi
      fi
      ;;
    *) WINDOWS=0; BIN_SUFFIX="" ;;
  esac
}

# Return 0 when a launcher binary is missing, not executable, mismatched for
# BLOOD_CPU (on Windows), or older by mtime than any remaining input path.
bs_launcher_stale() {
  local bin="$1" f
  shift
  is_blood_binary "$bin" || return 0
  for f in "$@"; do
    [[ "$f" -nt "$bin" ]] && return 0
  done
  return 1
}

# Build a launcher binary into target/<name>${BIN_SUFFIX:-} via a private staging
# directory. Runs in a subshell so the EXIT trap cleans up `stage` without
# clobbering caller traps (and avoids Bash 3.2 unwinding locals before EXIT).
# Nested tool workspaces (workdir != ROOT) unset BLOOD_DB; root-workspace builds
# forward BLOOD_DB via --db. Pass a non-empty rebuild_cmd for Linux UI binaries
# to hold the compiler lock and reject the headerless pkg/ui/linux stub.
bs_build_launcher() (
  local tag="$1" name="$2" workdir="$3" entry="$4" rebuild_cmd="${5:-}"
  local bin="$ROOT/target/${name}${BIN_SUFFIX:-}"
  local -a db_args=()
  reject_dir_bin "$bin" || return 1
  mkdir -p "$ROOT/target"
  stage="$(mktemp -d "$ROOT/target/.${tag}-build.XXXXXX")"
  trap 'rm -rf "$stage"' EXIT
  if [[ "$workdir" == "$ROOT" && -n "${BLOOD_DB:-}" ]]; then
    db_args=(--db "$BLOOD_DB")
  fi
  (
    cd "$workdir"
    if [[ "$workdir" != "$ROOT" ]]; then
      unset BLOOD_DB
    elif [[ -n "$rebuild_cmd" && "${OSTYPE:-}" == linux* ]]; then
      lock_compiler
    fi
    "$BLOOD" ${db_args[@]+"${db_args[@]}"} build "$entry" -o "$stage/$name" >&2
  )
  built="$stage/$name"
  [[ -f "$built" ]] || built="$stage/${name}${BIN_SUFFIX:-}"
  if [[ -n "$rebuild_cmd" && "${OSTYPE:-}" == linux* ]]; then
    reject_linux_ui_stub_bin "$built" "$name" "$rebuild_cmd"
  fi
  reject_dir_bin "$bin" || return 1
  bs_publish_binary "$built" "$bin"
)

# The project audio worker is a standalone C filter, not a Blood entry point.
build_varispeed() (
  local src="$ROOT/scripts/project/varispeed.c" bin="$ROOT/target/project_varispeed$BIN_SUFFIX"
  reject_dir_bin "$bin" || return 1
  if is_exec_file "$bin" && ! inputs_changed "$bin" "$src"; then return 0; fi
  if [[ "${BLOODSHOT_PREBUILT_ONLY:-}" == 1 && "$cmd" != warmup ]]; then
    echo "bloodshot: project_varispeed is missing or stale; run ./scripts/bloodshot warmup" >&2
    return 1
  fi
  lock_compiler
  reject_dir_bin "$bin" || return 1
  if is_exec_file "$bin" && ! inputs_changed "$bin" "$src"; then return 0; fi
  local cc
  cc="$(resolve_tool "${CC:-}" clang)"
  if ! is_exec_file "$cc" && ! command -v "$cc" >/dev/null 2>&1; then
    echo "bloodshot: no C compiler for scripts/project/varispeed.c (set CC)" >&2
    exit 1
  fi
  stage="$(mktemp -d "$ROOT/target/.compile.XXXXXX")"
  trap 'rm -rf "$stage"; release_compiler_lock' EXIT
  local -a runtime=(-lm)
  # The MSVC CRT has libm but not the compiler helpers for signed 128-bit clocks.
  if [[ $WINDOWS == 1 ]]; then
    runtime=(--target=x86_64-pc-windows-msvc -fuse-ld=lld -fms-runtime-lib=dll --rtlib=compiler-rt)
  fi
  : > "$stage/started"
  "$cc" -std=c23 -Wall -Wextra -Werror -O3 "$src" "${runtime[@]}" -o "$stage/project_varispeed$BIN_SUFFIX"
  publish_build "$stage/project_varispeed$BIN_SUFFIX" "$bin" "$stage/started" "$src"
  if [[ "$cmd" == warmup ]]; then echo built >&3; fi
)

now_ms() {
  if [[ -n "${EPOCHREALTIME:-}" ]]; then
    local sec="${EPOCHREALTIME%.*}" frac="${EPOCHREALTIME#*.}"
    frac="${frac}000"
    printf '%s\n' "$(( 10#$sec * 1000 + 10#${frac:0:3} ))"
  else
    printf '%s\n' "$(( $(date +%s) * 1000 ))"
  fi
}

json_escape() {
  local s="$1"
  s="${s//\\/\\\\}"
  s="${s//\"/\\\"}"
  printf '%s' "$s"
}

warmup() {
  local host status start end elapsed total=0 json_bins="" sep="" bin_path target_dir
  target_dir="${BLOODSHOT_NATIVE_ROOT:-$ROOT}/target"
  if [[ $WINDOWS == 1 ]]; then target_dir="${BLOODSHOT_NATIVE_ROOT:-$ROOT}\\target"; fi
  start="$(now_ms)"
  for host in project_render track_points project_varispeed; do
    echo "bloodshot warmup: preparing $host" >&2
    # Capture just the publication marker on fd 3. Compiler logs stay on stderr.
    if [[ "$host" == project_varispeed ]]; then
      status="$(set -e; build_varispeed 3>&1)"
    else
      status="$(set -e; build_if_needed "src/cli/$host.blood" 3>&1)"
    fi
    end="$(now_ms)"
    elapsed=$((end - start))
    (( elapsed < 0 )) && elapsed=0
    total=$((total + elapsed))
    status="${status:-reused}"
    echo "bloodshot warmup: $host $status in $elapsed ms" >&2
    if [[ $WINDOWS == 1 ]]; then
      bin_path="$target_dir\\$host$BIN_SUFFIX"
    else
      bin_path="$target_dir/$host$BIN_SUFFIX"
    fi
    json_bins+="${sep}{\"name\":\"$(json_escape "$host")\",\"path\":\"$(json_escape "$bin_path")\",\"status\":\"$(json_escape "$status")\",\"elapsed_ms\":$elapsed}"
    sep=","
    start="$end"
  done
  printf '{"ok":true,"binaries":[%s],"elapsed_ms":%d}\n' "$json_bins" "$total"
}

run_test() {
  ensure_loaded
  if [[ $OSTYPE == linux* ]] && command -v fc-match >/dev/null 2>&1; then
    # Resolve the kerning fixture independently of distro font locations.
    mkdir -p "$ROOT/target"
    font=$(fc-match -f '%{file}' 'DejaVu Sans')
    ln -sfn "$font" "$ROOT/target/linux-face-test.ttf"
  elif [[ $WINDOWS == 1 ]]; then
    mkdir -p "$ROOT/target"
    local win_dir="${WINDIR:-${windir:-C:\\Windows}}"
    local font_src font_dst font_tmp
    font_src="$(cygpath -u "$win_dir")/Fonts/arial.ttf"
    font_dst="$ROOT/target/windows-face-test.ttf"
    # Skip rewriting an unchanged fixture: DirectWrite can briefly keep a
    # prior test process's mapping open, making an in-place cp fail.
    if [[ ! -f "$font_dst" ]] || ! cmp -s "$font_src" "$font_dst"; then
      font_tmp="$font_dst.tmp.$$"
      if ! cp -f "$font_src" "$font_tmp" || ! mv -f "$font_tmp" "$font_dst"; then
        rm -f "$font_tmp"
        return 1
      fi
    fi
    # Cacheable Blood workers inherit only System32 on PATH. They share
    # a PE with effectful tests but never enter the GPU or FFmpeg code.
    win_delayload_env
  fi
  # Flags pass straight through to `blood test`. With no file/name operands, every
  # `.blood` file under src/ and tools/ (excluding nested standalone workspaces)
  # holding a top-level `test "..."` block is discovered and run;
  # `--only PAT` (repeatable) keeps discovered files whose path contains PAT.
  test_flags=()
  test_operands=()
  test_only=()
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --only) test_only+=("${2:?--only needs a path substring}"); shift 2 ;;
      --only=*) test_only+=("${1#--only=}"); shift ;;
      -k|--filter|--tag|--skip-tag|--seed|--seeds|--fuzz|--replay|--trials|--shrink-probes|--engine|--timeout|--slowest|--db|--slot|--color|--format|--self-profile-trace)
        test_flags+=("$1" "${2:?$1 needs a value}"); shift 2 ;;
      -*) test_flags+=("$1"); shift ;;
      *) test_operands+=("$1"); shift ;;
    esac
  done
  if [[ ${#test_operands[@]} -eq 0 ]]; then
    while IFS= read -r test_file; do
      rel="${test_file#"$ROOT"/}"
      if [[ ${#test_only[@]} -gt 0 ]]; then
        keep=0
        for pat in "${test_only[@]}"; do
          [[ "$rel" == *"$pat"* ]] && keep=1
        done
        [[ $keep -eq 1 ]] || continue
      fi
      test_operands+=("$rel")
    done < <({
      find "$ROOT/src" -type f -name '*.blood' -exec grep -l -E '^test "' {} +
      find "$ROOT/tools" -mindepth 1 -type d -exec test -e '{}/workspace.blood' ';' -prune \
        -o -type f -name '*.blood' -exec grep -l -E '^test "' {} +
    } | LC_ALL=C sort)
    if [[ ${#test_operands[@]} -eq 0 ]]; then
      echo "bloodshot test: no src/ or tools/ files with test blocks matched${test_only[*]:+ --only ${test_only[*]}}" >&2
      exit 1
    fi
    echo "bloodshot test: discovered ${#test_operands[@]} test files under src/ and tools/" >&2
  fi
  (cd "$ROOT" && "$BLOOD" test ${test_flags[@]+"${test_flags[@]}"} "${test_operands[@]}")
}
