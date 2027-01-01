# shellcheck shell=bash
# Native C/Obj-C, shader-include, vendored UI header, and C23 harness gates.
# Sourced by scripts/lib/checks.sh.

# src/mac stays in small files: each at most 750 lines, each .m compiled, warnings fatal.
check_objc() {
  local bad=0 stats="" count=0 largest=0 c l tag rest
  stats="$(find "$ROOT/src/mac" -type f \( -name '*.m' -o -name '*.h' \) -print0 \
    | LC_ALL=C sort -z \
    | xargs -0 env LC_ALL=C ROOT_PREFIX="$ROOT/" PKG_FILE="$ROOT/src/package.blood" awk '
      function relpath(p) {
        return (index(p, prefix) == 1) ? substr(p, length(prefix) + 1) : p
      }
      function flush() {
        if (cur == "") return
        if (lines > largest) largest = lines
        if (lines > 750) {
          printf "ERR\tobjc: %s has %d lines (budget 750); split it along a seam, as avwriter_*_mac.m share avwriter_internal.h\n", relpath(cur), lines
          bad = 1
        }
      }
      BEGIN {
        if (ARGC <= 1) exit 0
        prefix = ENVIRON["ROOT_PREFIX"]
        pkg_file = ENVIRON["PKG_FILE"]
        pkg = ""
        while ((getline pline < pkg_file) > 0) pkg = pkg pline "\n"
        close(pkg_file)
        bad = 0; count = 0; largest = 0; cur = ""
        for (i = 1; i < ARGC; i++) {
          f = ARGV[i]
          count++
          if (f ~ /\.m$/) {
            b = f
            sub(/.*\//, "", b)
            if (index(pkg, "\"mac/" b "\"") == 0) {
              printf "ERR\tobjc: %s is not in c_sources in src/package.blood, so it is never compiled\n", relpath(f)
              bad = 1
            }
          }
        }
      }
      FNR == 1 { flush(); cur = FILENAME; lines = 0; is_h = (cur ~ /\.h$/); hdr_exp = 0 }
      {
        lines++
        if (is_h && !hdr_exp && $0 ~ /^BLOODSHOT_EXPORT([^A-Za-z0-9_]|$)/) {
          printf "ERR\tobjc: %s defines BLOODSHOT_EXPORT inside header; promote implementation to a *_mac.m file in c_sources\n", relpath(cur)
          hdr_exp = 1
          bad = 1
        }
      }
      END {
        if (ARGC <= 1) exit 0
        flush()
        printf "STAT\t%d\t%d\n", count, largest
        exit bad
      }
    ')" || bad=1
  while IFS=$'\t' read -r tag rest; do
    case "$tag" in
      ERR) printf '%s\n' "$rest" >&2; bad=1 ;;
      STAT)
        IFS=$'\t' read -r c l <<< "$rest"
        count=$((count + c))
        if (( l > largest )); then largest=$l; fi
        ;;
    esac
  done <<< "$stats"
  if ! grep -q -F '"-Wall", "-Wextra", "-Werror"' "$ROOT/src/package.blood"; then
    echo "objc: c_flags in src/package.blood must keep \"-Wall\", \"-Wextra\", \"-Werror\"" >&2
    bad=1
  fi
  local exp_tmp ext_tmp dupes only_c only_b
  exp_tmp="$(mktemp)"
  ext_tmp="$(mktemp)"
  LC_ALL=C awk '
    function emit(s,   m) {
      if (match(s, /bloodshot_[A-Za-z0-9_]+[[:space:]]*\(/)) {
        m = substr(s, RSTART, RLENGTH)
        sub(/[[:space:]]*\($/, "", m)
        print m
      }
    }
    in_decl {
      buf = buf " " $0
      if (buf ~ /[;({]/) { emit(buf); in_decl = 0; buf = "" }
      next
    }
    /^[[:space:]]*BLOODSHOT_EXPORT([^A-Za-z0-9_]|$)/ {
      buf = $0
      if (buf ~ /[;({]/) { emit(buf); buf = "" } else { in_decl = 1 }
    }
  ' "$ROOT"/src/mac/*.m | LC_ALL=C sort > "$exp_tmp"
  find "$ROOT/src" -type f -name '*.blood' -print0 | LC_ALL=C sort -z | xargs -0 env LC_ALL=C awk '
    FNR == 1 { prev = "" }
    {
      if (index($0, "bloodshot_") > 0 && prev !~ /@target\(os[[:space:]]*[:=][[:space:]]*"(windows|linux)"\)/) {
        line = $0
        while (match(line, /"bloodshot_[A-Za-z0-9_]+"/)) {
          print substr(line, RSTART + 1, RLENGTH - 2)
          line = substr(line, RSTART + RLENGTH)
        }
      }
      prev = $0
    }
  ' | LC_ALL=C sort -u > "$ext_tmp"
  dupes="$(LC_ALL=C uniq -d "$exp_tmp" | tr '\n' ' ')"
  only_c="$(LC_ALL=C comm -23 <(LC_ALL=C sort -u "$exp_tmp") "$ext_tmp" | tr '\n' ' ')"
  only_b="$(LC_ALL=C comm -13 <(LC_ALL=C sort -u "$exp_tmp") "$ext_tmp" | tr '\n' ' ')"
  rm -f "$exp_tmp" "$ext_tmp"
  if [[ -n "$dupes" ]]; then
    echo "objc: duplicate BLOODSHOT_EXPORT: ${dupes% }" >&2
    bad=1
  fi
  if [[ -n "$only_c" ]]; then
    echo "objc: BLOODSHOT_EXPORT without macOS Blood extern: ${only_c% }" >&2
    bad=1
  fi
  if [[ -n "$only_b" ]]; then
    echo "objc: macOS Blood extern without BLOODSHOT_EXPORT: ${only_b% }" >&2
    bad=1
  fi
  [[ $bad -eq 0 ]] || return 1
  echo "objc: $count files, largest $largest lines;" \
    "every .m is compiled with -Wall -Wextra -Werror; BLOODSHOT_EXPORT matches macOS externs 1:1"
}

# Shared Linux/Windows C, src/gpu and top-level src/*.h headers, and non-vendor
# tools/ native files stay small (at most 750 lines each); every non-vendor .c
# under src/linux, src/win, and src/gpu must be listed in c_sources.
check_portable_c() {
  local bad=0 stats="" count=0 largest=0 c l tag rest
  stats="$({
      find "$ROOT/src/linux" "$ROOT/src/win" "$ROOT/src/gpu" -type f \
        -not -path '*/vendor/*' \( -name '*.c' -o -name '*.h' \) -print0
      find "$ROOT/src" -maxdepth 1 -type f -name '*.h' -print0
      if [[ -d "$ROOT/tools" ]]; then
        find "$ROOT/tools" -type f -not -path '*/vendor/*' \
          -not -path '*/target/*' -not -path '*/.blood/*' \
          \( -name '*.m' -o -name '*.c' -o -name '*.h' \) -print0
      fi
    } \
    | LC_ALL=C sort -z \
    | xargs -0 env LC_ALL=C ROOT_PREFIX="$ROOT/" PKG_FILE="$ROOT/src/package.blood" awk '
      function relpath(p) {
        return (index(p, prefix) == 1) ? substr(p, length(prefix) + 1) : p
      }
      function flush() {
        if (cur == "") return
        if (lines > largest) largest = lines
        if (lines > 750) {
          printf "ERR\tc: %s has %d lines (budget 750); split it along a seam\n", relpath(cur), lines
          bad = 1
        }
      }
      BEGIN {
        if (ARGC <= 1) exit 0
        prefix = ENVIRON["ROOT_PREFIX"]
        pkg_file = ENVIRON["PKG_FILE"]
        pkg = ""
        while ((getline pline < pkg_file) > 0) pkg = pkg pline "\n"
        close(pkg_file)
        bad = 0; count = 0; largest = 0; cur = ""
        for (i = 1; i < ARGC; i++) {
          f = ARGV[i]
          count++
          rel = relpath(f)
          if ((index(rel, "src/win/") == 1 || index(rel, "src/linux/") == 1 || index(rel, "src/gpu/") == 1) && rel ~ /\.c$/) {
            crel = substr(rel, 5)
            if (index(pkg, "\"" crel "\"") == 0) {
              printf "ERR\tc: %s is not in c_sources in src/package.blood, so it is never compiled\n", rel
              bad = 1
            }
          }
        }
      }
      FNR == 1 { flush(); cur = FILENAME; lines = 0 }
      { lines++ }
      END {
        if (ARGC <= 1) exit 0
        flush()
        printf "STAT\t%d\t%d\n", count, largest
        exit bad
      }
    ')" || bad=1
  while IFS=$'\t' read -r tag rest; do
    case "$tag" in
      ERR) printf '%s\n' "$rest" >&2; bad=1 ;;
      STAT)
        IFS=$'\t' read -r c l <<< "$rest"
        count=$((count + c))
        if (( l > largest )); then largest=$l; fi
        ;;
    esac
  done <<< "$stats"
  check_portable_c_exports linux || bad=1
  check_portable_c_exports windows || bad=1
  [[ $bad -eq 0 ]] || return 1
  echo "c: $count files under src/{linux,win,gpu}, src/*.h, and tools/, largest $largest lines;" \
    "every src/{linux,win,gpu} .c is in c_sources; bloodshot_* exports match Linux and Windows externs 1:1"
}

# Verify that a portable platform's compiled c_sources (plus transitive local #includes under
# src/{linux,win,mac}/, honoring direct _WIN32 preprocessor guards) define bloodshot_* symbols
# 1:1 against Blood's platform-applicable extern declarations, with no duplicates.
check_portable_c_exports() {
  local plat="$1" is_win=0 bad=0 exp_tmp ext_tmp dupes only_c only_b
  [[ "$plat" == "windows" ]] && is_win=1
  exp_tmp="$(mktemp)"
  ext_tmp="$(mktemp)"
  (cd "$ROOT" && LC_ALL=C awk -v plat="$plat" -v is_win="$is_win" '
    function norm(p,   n, parts, out, k, i, res) {
      n = split(p, parts, "/")
      k = 0
      for (i = 1; i <= n; i++) {
        if (parts[i] == "" || parts[i] == ".") continue
        if (parts[i] == ".." && k > 0 && out[k] != "..") { k--; continue }
        out[++k] = parts[i]
      }
      res = out[1]
      for (i = 2; i <= k; i++) res = res "/" out[i]
      return res
    }
    function dirname(p,   d) {
      d = p; sub(/\/[^\/]*$/, "", d)
      return (d == p) ? "." : d
    }
    function emit_def(s,   m) {
      if (s ~ /^[[:space:]]*(static|extern|typedef)([^A-Za-z0-9_]|$)/) return
      if (match(s, /bloodshot_[A-Za-z0-9_]+[[:space:]]*\(/)) {
        m = substr(s, RSTART, RLENGTH)
        sub(/[[:space:]]*\($/, "", m)
        print m
      }
    }
    function scan_file(path,   line, dir, inc, sp, parent, known, taken, cur_on, in_def, buf, cond, val, in_blk, p, q, rest, prev_static) {
      if (path in visited) return
      visited[path] = 1
      dir = dirname(path)
      sp = 0; cur_on = 1; in_def = 0; buf = ""; in_blk = 0; prev_static = 0
      while ((getline line < path) > 0) {
        sub(/\r$/, "", line)
        if (in_blk) {
          p = index(line, "*/")
          if (p == 0) continue
          line = substr(line, p + 2)
          in_blk = 0
        }
        while ((p = index(line, "/*")) > 0) {
          rest = substr(line, p + 2)
          q = index(rest, "*/")
          if (q > 0) {
            line = substr(line, 1, p - 1) " " substr(rest, q + 2)
          } else {
            line = substr(line, 1, p - 1)
            in_blk = 1
            break
          }
        }
        sub(/\/\/.*/, "", line)
        if (line ~ /^[[:space:]]*#[[:space:]]*(ifdef|ifndef|if)([^A-Za-z0-9_]|$)/) {
          sp++
          parent[sp] = cur_on
          cond = line
          sub(/^[[:space:]]*#[[:space:]]*/, "", cond)
          val = -1
          if (cond ~ /^ifdef[[:space:]]+_WIN32[[:space:]]*$/ || cond ~ /^if[[:space:]]+defined[[:space:]]*\(?[[:space:]]*_WIN32[[:space:]]*\)?[[:space:]]*$/) {
            val = is_win
          } else if (cond ~ /^ifndef[[:space:]]+_WIN32[[:space:]]*$/ || cond ~ /^if[[:space:]]+![[:space:]]*defined[[:space:]]*\(?[[:space:]]*_WIN32[[:space:]]*\)?[[:space:]]*$/) {
            val = 1 - is_win
          }
          known[sp] = (val >= 0) ? 1 : 0
          if (val >= 0) {
            cur_on = (parent[sp] && val) ? 1 : 0
            taken[sp] = val
          } else {
            cur_on = parent[sp]
            taken[sp] = 0
          }
          continue
        }
        if (line ~ /^[[:space:]]*#[[:space:]]*else([^A-Za-z0-9_]|$)/) {
          if (sp > 0 && known[sp]) {
            cur_on = (parent[sp] && !taken[sp]) ? 1 : 0
            taken[sp] = 1
          }
          continue
        }
        if (line ~ /^[[:space:]]*#[[:space:]]*elif([^A-Za-z0-9_]|$)/) {
          if (sp > 0 && known[sp] && taken[sp]) cur_on = 0
          continue
        }
        if (line ~ /^[[:space:]]*#[[:space:]]*endif([^A-Za-z0-9_]|$)/) {
          if (sp > 0) { cur_on = parent[sp]; sp-- }
          continue
        }
        if (!cur_on) continue
        if (line ~ /^[[:space:]]*#[[:space:]]*include[[:space:]]*"[^"]+"/) {
          inc = line
          sub(/.*#[[:space:]]*include[[:space:]]*"/, "", inc)
          sub(/".*/, "", inc)
          if (inc ~ /\.(h|c|m)$/) {
            inc = norm(dir "/" inc)
            if (index(inc, "/vendor/") == 0 && (index(inc, "src/linux/") == 1 || index(inc, "src/win/") == 1 || index(inc, "src/mac/") == 1)) {
              queue[++qn] = inc
            }
          }
          continue
        }
        if (in_def) {
          buf = buf " " line
          if (line ~ /\{/) { emit_def(buf); in_def = 0; buf = "" }
          else if (line ~ /;/) { in_def = 0; buf = "" }
          continue
        }
        if (line ~ /^([A-Za-z_][A-Za-z0-9_ *]*[ *])?bloodshot_[A-Za-z0-9_]+[[:space:]]*\(/) {
          if (line ~ /^(static|extern|typedef|return|if|while|for)([^A-Za-z0-9_]|$)/ || (line ~ /^bloodshot_/ && prev_static)) {
            prev_static = 0
            continue
          }
          prev_static = 0
          if (line ~ /\{/) { emit_def(line) }
          else if (line ~ /;/) { continue }
          else { buf = line; in_def = 1 }
          continue
        }
        if (line !~ /^[[:space:]]*$/) {
          prev_static = (line ~ /^(static|extern|typedef)([^A-Za-z0-9_]|$)/) ? 1 : 0
        }
      }
      close(path)
    }
    $0 ~ "^[[:space:]]*" plat ":[[:space:]]*Link[[:space:]]*\\{" { in_p = 1; next }
    in_p && /c_sources:[[:space:]]*\[/ { in_c = 1 }
    in_p && in_c {
      line = $0
      while (match(line, /"[^"]+\.c"/)) {
        queue[++qn] = "src/" substr(line, RSTART + 1, RLENGTH - 2)
        line = substr(line, RSTART + RLENGTH)
      }
      if ($0 ~ /\]/) { in_c = 0; in_p = 0 }
    }
    END {
      for (qi = 1; qi <= qn; qi++) scan_file(queue[qi])
    }
  ' src/package.blood) | LC_ALL=C sort > "$exp_tmp"
  find "$ROOT/src" -type f -name '*.blood' -print0 | LC_ALL=C sort -z | xargs -0 env LC_ALL=C awk -v plat="$plat" '
    FNR == 1 { pending_target = "" }
    {
      if (match($0, /@target\(os[[:space:]]*[:=][[:space:]]*"[a-z]+"\)/)) {
        t = substr($0, RSTART, RLENGTH)
        match(t, /"[a-z]+"/)
        pending_target = substr(t, RSTART + 1, RLENGTH - 2)
        next
      }
      if (index($0, "\"bloodshot_") > 0) {
        if (pending_target == "" || pending_target == plat) {
          line = $0
          while (match(line, /"bloodshot_[A-Za-z0-9_]+"/)) {
            print substr(line, RSTART + 1, RLENGTH - 2)
            line = substr(line, RSTART + RLENGTH)
          }
        }
        pending_target = ""
      } else if ($0 ~ /\{/ || $0 ~ /;/) {
        pending_target = ""
      }
    }
  ' | LC_ALL=C sort -u > "$ext_tmp"
  dupes="$(LC_ALL=C uniq -d "$exp_tmp" | tr '\n' ' ')"
  only_c="$(LC_ALL=C comm -23 <(LC_ALL=C sort -u "$exp_tmp") "$ext_tmp" | tr '\n' ' ')"
  only_b="$(LC_ALL=C comm -13 <(LC_ALL=C sort -u "$exp_tmp") "$ext_tmp" | tr '\n' ' ')"
  rm -f "$exp_tmp" "$ext_tmp"
  if [[ -n "$dupes" ]]; then
    echo "c ($plat): duplicate bloodshot_* definition: ${dupes% }" >&2
    bad=1
  fi
  if [[ -n "$only_c" ]]; then
    echo "c ($plat): bloodshot_* definition without $plat Blood extern: ${only_c% }" >&2
    bad=1
  fi
  if [[ -n "$only_b" ]]; then
    echo "c ($plat): $plat Blood extern without bloodshot_* definition: ${only_b% }" >&2
    bad=1
  fi
  [[ $bad -eq 0 ]]
}

# Non-vendor shader/include fragments (.metal.inc, .wgsl.inc, .hlsl.inc) stay bounded.
check_shader_incs() {
  local bad=0 stats="" count=0 largest=0 c l tag rest budget=750
  stats="$({
      find "$ROOT/src" -type f -name '*.inc' -not -path '*/vendor/*' -print0
      if [[ -d "$ROOT/tools" ]]; then
        find "$ROOT/tools" -type f -name '*.inc' -not -path '*/vendor/*' \
          -not -path '*/target/*' -not -path '*/.blood/*' -print0
      fi
    } \
    | LC_ALL=C sort -z \
    | xargs -0 env LC_ALL=C ROOT_PREFIX="$ROOT/" INC_BUDGET="$budget" awk '
      function relpath(p) {
        return (index(p, prefix) == 1) ? substr(p, length(prefix) + 1) : p
      }
      function flush() {
        if (cur == "") return
        if (lines > largest) largest = lines
        if (lines > budget) {
          printf "ERR\tinc: %s has %d lines (budget %d); split it along a seam\n", relpath(cur), lines, budget
          bad = 1
        }
      }
      BEGIN {
        if (ARGC <= 1) exit 0
        prefix = ENVIRON["ROOT_PREFIX"]
        budget = ENVIRON["INC_BUDGET"] + 0
        bad = 0; count = ARGC - 1; largest = 0; cur = ""
      }
      FNR == 1 { flush(); cur = FILENAME; lines = 0 }
      { lines++ }
      END {
        if (ARGC <= 1) exit 0
        flush()
        printf "STAT\t%d\t%d\n", count, largest
        exit bad
      }
    ')" || bad=1
  while IFS=$'\t' read -r tag rest; do
    case "$tag" in
      ERR) printf '%s\n' "$rest" >&2; bad=1 ;;
      STAT)
        IFS=$'\t' read -r c l <<< "$rest"
        count=$((count + c))
        if (( l > largest )); then largest=$l; fi
        ;;
    esac
  done <<< "$stats"
  # Reject raw isfinite/isnan/isinf calls in Metal path-tracer shaders (ignoring comments):
  # libraries compiled with options:nil use MTLMathModeFast, which can fold them away.
  local fm_hits=""
  fm_hits="$(env LC_ALL=C ROOT_PREFIX="$ROOT/" awk '
    function relpath(p) {
      return (index(p, prefix) == 1) ? substr(p, length(prefix) + 1) : p
    }
    BEGIN { prefix = ENVIRON["ROOT_PREFIX"] }
    FNR == 1 { in_blk = 0 }
    {
      line = $0
      if (in_blk) {
        p = index(line, "*/")
        if (p == 0) next
        line = substr(line, p + 2)
        in_blk = 0
      }
      while ((p = index(line, "/*")) > 0) {
        sl = index(line, "//")
        if (sl > 0 && sl < p) break
        rest = substr(line, p + 2)
        q = index(rest, "*/")
        if (q > 0) {
          line = substr(line, 1, p - 1) " " substr(rest, q + 2)
        } else {
          line = substr(line, 1, p - 1)
          in_blk = 1
          break
        }
      }
      sub(/\/\/.*/, "", line)
      if (line ~ /(^|[^A-Za-z0-9_])(isfinite|isnan|isinf)[[:space:]]*\(/) {
        printf "%s:%d: %s\n", relpath(FILENAME), FNR, $0
      }
    }
  ' "$ROOT"/src/mac/shaders/pathtrace_*.metal.inc)" || bad=1
  if [[ -n "$fm_hits" ]]; then
    printf '%s\n' "$fm_hits" >&2
    echo "inc: raw isfinite/isnan/isinf in src/mac/shaders/pathtrace_*.metal.inc; use trace_finite/trace_finite3/trace_finite4 from pathtrace_finite.metal.inc" >&2
    bad=1
  fi
  [[ $bad -eq 0 ]] || return 1
  echo "inc: $count non-vendor .inc files under src/ and tools/, largest $largest lines (budget $budget); no raw isfinite/isnan/isinf in pathtrace_*.metal.inc"
}

# Compile and run the standalone C23 regression harnesses for src/linux/stamps.c, routes.h and
# isolation.h without requiring the Blood compiler (so `bloodshot static` stays usable
# in CI jobs without Blood; `bloodshot check` also runs the Blood runner in tools/linux_stamps_routes).
check_linux_stamps_routes_c() (
  if [[ $WINDOWS == 1 ]]; then
    echo "skipped Linux stamps/routes C23 tests (POSIX pthread harness)"
    exit 0
  fi
  if ! command -v clang >/dev/null 2>&1; then
    echo "skipped Linux stamps/routes C23 tests (clang not on PATH)"
    exit 0
  fi
  mkdir -p "$ROOT/target"
  work="$(mktemp -d "$ROOT/target/test-linux-stamps-routes-$$.XXXXXX")"
  trap 'rm -rf "$work"' EXIT
  darwin=()
  if [[ $OSTYPE == darwin* ]]; then
    darwin=(-D_DARWIN_C_SOURCE -include sys/types.h)
  fi
  clang -std=c23 -Wall -Wextra -Werror -Wno-deprecated-builtins \
    ${darwin[@]+"${darwin[@]}"} -I"$ROOT" \
    "$ROOT/tools/linux_stamps_routes/stamps_harness.c" "$ROOT/src/linux/stamps.c" \
    -lm -lpthread -o "$work/stamps_harness"
  clang -std=c23 -Wall -Wextra -Werror -Wno-unused-function \
    -I"$ROOT" "$ROOT/tools/linux_stamps_routes/routes_harness.c" \
    -lm -o "$work/routes_harness"
  "$work/stamps_harness"
  "$work/routes_harness"
  echo "linux stamps/routes C23: 2 harnesses passed"
)

# Vendored pkg/ui headers stay byte-identical to the pinned pkg/ui snapshot when present.
check_vendor_ui() {
  if [[ ! -d "$ROOT/pkg/ui" ]]; then
    echo "vendor ui: skipped (pkg/ui not present)"
    return 0
  fi
  local bad=0 f
  local files=(
    ui_host_table.h
    ui_host_abi.h
    ui_host_abi_gen.h
    mac/ui_abi.h
    mac/ui_types.h
    mac/shaders_msl.h
    mac/ui_types.metal.inc
    mac/shaders.metal.inc
    linux/ui_linux.h
    win/ui_win.h
    win/dwrite_c.h
  )
  for f in "${files[@]}"; do
    if ! cmp -s "$ROOT/pkg/ui/$f" "$ROOT/src/vendor/ui/$f"; then
      echo "vendor ui: src/vendor/ui/$f differs from pkg/ui/$f (or is missing)" >&2
      bad=1
    fi
  done
  [[ $bad -eq 0 ]] || return 1
  echo "vendor ui: ${#files[@]} headers match pkg/ui byte-for-byte"
}
