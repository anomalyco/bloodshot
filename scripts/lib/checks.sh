# shellcheck shell=bash
# Repository gates: layout, file-size budgets, Obj-C/C, hygiene, lint, Python, and batch DAG.
# Sourced by scripts/bloodshot.

# Films live under src/examples/<group>/<film>.blood (single-file) or
# src/examples/<group>/<film>/main.blood plus sibling or nested *.blood helpers
# (multi-file, e.g. src/examples/<group>/<film>/<subdir>/*.blood), under a short
# name no other film has.
check_examples_layout() {
  local bad=0 f g k rel rest sub film known dupes has_rec=0
  while IFS= read -r f; do
    rel="${f#"$ROOT"/src/examples/}"
    if [[ "$rel" == */* ]]; then
      rest="${rel#*/}"
      if [[ "$rest" != */* ]]; then
        continue
      fi
      g="${rel%%/*}"
      film="${rest%%/*}"
      sub="${rest#*/}"
      if [[ ! -f "$ROOT/src/examples/$g/$film/main.blood" ]]; then
        echo "layout: src/examples/$g/$film/ is missing main.blood (required for multi-file films)" >&2
        bad=1
        continue
      fi
      if [[ "$sub" == */main.blood ]]; then
        echo "layout: ${f#"$ROOT"/}: main.blood belongs only at the film root src/examples/$g/$film/main.blood" >&2
        bad=1
        continue
      fi
      continue
    fi
    echo "layout: ${f#"$ROOT"/} must sit in src/examples/<folder>/<film>.blood or src/examples/<folder>/<film>/**/*.blood (folders: ${EXAMPLE_GROUPS[*]})" >&2
    bad=1
  done < <(if [[ -d "$ROOT/src/examples" ]]; then find "$ROOT/src/examples" -type f -name '*.blood' | LC_ALL=C sort; fi)
  for f in "$ROOT"/src/examples/*/; do
    [[ -d "$f" ]] || continue
    g="$(basename "$f")"
    known=0
    for k in "${EXAMPLE_GROUPS[@]}"; do [[ "$k" == "$g" ]] && known=1; done
    if [[ $known -eq 0 ]]; then
      echo "layout: src/examples/$g/ is not in EXAMPLE_GROUPS in scripts/bloodshot (${EXAMPLE_GROUPS[*]})" >&2
      bad=1
    fi
  done
  if grep -q -F '"src/examples/**/*.blood"' "$ROOT/src/package.blood"; then
    has_rec=1
  fi
  if [[ $has_rec -eq 0 ]]; then
    for g in "${EXAMPLE_GROUPS[@]}"; do
      # Blood rejects batch globs that match no files, so without "**" only non-empty groups belong in src/package.blood.
      if compgen -G "$ROOT/src/examples/$g/*.blood" >/dev/null && ! grep -q -F "\"src/examples/$g/*.blood\"" "$ROOT/src/package.blood"; then
        echo "layout: the leaf batch in src/package.blood does not include \"src/examples/$g/*.blood\"" >&2
        bad=1
      fi
      if compgen -G "$ROOT/src/examples/$g/*/*.blood" >/dev/null && ! grep -q -F "\"src/examples/$g/*/*.blood\"" "$ROOT/src/package.blood"; then
        echo "layout: the leaf batch in src/package.blood does not include \"src/examples/$g/*/*.blood\"" >&2
        bad=1
      fi
      if [[ -d "$ROOT/src/examples/$g" ]] && [[ -n "$(find "$ROOT/src/examples/$g" -mindepth 3 -type f -name '*.blood' -print -quit)" ]]; then
        echo "layout: nested film subdirectories under src/examples/$g/ require \"src/examples/**/*.blood\" in src/package.blood" >&2
        bad=1
      fi
    done
  fi
  dupes="$(for g in "${EXAMPLE_GROUPS[@]}"; do group_names "$g"; done | LC_ALL=C sort | uniq -d)"
  if [[ -n "$dupes" ]]; then
    echo "layout: short name in more than one folder: $(echo $dupes)" >&2
    bad=1
  fi
  [[ $bad -eq 0 ]] || return 1
  local summary="" count
  for g in "${EXAMPLE_GROUPS[@]}"; do
    count="$(group_names "$g" | wc -l | tr -d ' ')"
    summary="${summary:+$summary, }$count $g"
  done
  echo "layout: $summary; every short name is unique"
}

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
  [[ $bad -eq 0 ]] || return 1
  echo "inc: $count non-vendor .inc files under src/ and tools/, largest $largest lines (budget $budget)"
}

# Every batch entry in src/package.blood points at a folder the architecture doc names.
check_batch_docs() {
  local out="" bad=0 tag rest
  [[ -s "$ROOT/ARCHITECTURE.md" ]] || { echo "docs: ARCHITECTURE.md is missing or empty" >&2; return 1; }
  out="$(LC_ALL=C awk '
    FNR == NR {
      arch[++na] = $0
      if (index($0, "src/examples/*/") > 0) has_ex_glob = 1
      next
    }
    /batches:[[:space:]]*\[/ { inside = 1 }
    inside {
      line = $0
      while (match(line, /"src\/[^"]+"/)) {
        p = substr(line, RSTART + 1, RLENGTH - 2)
        line = substr(line, RSTART + RLENGTH)
        sub(/\/\*\.blood$/, "", p)
        if (!(p in seen)) {
          seen[p] = 1
          order[++n] = p
        }
      }
      if (/^[[:space:]]*\][[:space:]]*$/) exit
    }
    END {
      bad = 0
      for (i = 1; i <= n; i++) {
        d = order[i]
        if (index(d, "src/examples/") == 1 && has_ex_glob) continue
        found = 0
        for (j = 1; j <= na; j++) {
          if (index(arch[j], d) > 0) { found = 1; break }
        }
        if (!found) {
          printf "ERR\tdocs: batch entry %s in src/package.blood is not named in ARCHITECTURE.md\n", d
          bad = 1
        }
      }
      if (bad) exit 1
      printf "OK\tdocs: %d batch entries in src/package.blood are named in ARCHITECTURE.md\n", n
    }
  ' "$ROOT/ARCHITECTURE.md" "$ROOT/src/package.blood")" || bad=1
  while IFS=$'\t' read -r tag rest; do
    case "$tag" in
      ERR) printf '%s\n' "$rest" >&2; bad=1 ;;
      OK) printf '%s\n' "$rest" ;;
    esac
  done <<< "$out"
  [[ $bad -eq 0 ]] || return 1
}

# Zero-token hygiene guards for bug patterns that must never return.
#  (a) Shifted-IGN banding dither: metal_shared.m documents that bs_ign(x,y) - bs_ign(x+dx,y+dy)
#      collapses to a few values and bands; use bs_tpdf(gid) instead (also guards legacy bm_ign in
#      CUSTOM_MSL_PREAMBLE).
#  (b) Bool-indexed pipeline lookup: a deforming traversal (BsDeform == 2) must index
#      shoot/seedDI by bs_traversal(frame), never by frame->transforms != nil (0/1).
#  (c) Raw waitUntilCompleted: every Metal command-buffer wait in src/mac/ must go through
#      bs_metal_wait in src/mac/metal_shared.m so GPU errors and timeouts are checked.
check_hygiene() {
  local bad=0 hits rc
  local grep_cmd=(grep -rnE)
  if command -v bgrep >/dev/null 2>&1; then
    grep_cmd=(bgrep -n)
  fi
  hits="$(cd "$ROOT" && "${grep_cmd[@]}" 'b[ms]_ign\([^;]*\) *- *b[ms]_ign\(' src/mac src/gpu src/shading 2>&1)" && rc=0 || rc=$?
  if [[ $rc -eq 0 ]]; then
    printf '%s\n' "$hits" >&2
    echo "hygiene: shifted-IGN banding dither (bs_ign(...) - bs_ign(...)); use bs_tpdf instead" >&2
    bad=1
  elif [[ $rc -ne 1 ]]; then
    printf '%s\n' "$hits" >&2
    echo "hygiene: grep failed (exit $rc) while checking shifted-IGN dither" >&2
    bad=1
  fi
  hits="$(cd "$ROOT" && "${grep_cmd[@]}" '\[[A-Za-z0-9_>.* ()-]*transforms != nil\]' src/mac/pathtrace_*.m 2>&1)" && rc=0 || rc=$?
  if [[ $rc -eq 0 ]]; then
    printf '%s\n' "$hits" >&2
    echo "hygiene: bool-indexed pipeline lookup (transforms != nil); index by bs_traversal(frame)" >&2
    bad=1
  elif [[ $rc -ne 1 ]]; then
    printf '%s\n' "$hits" >&2
    echo "hygiene: grep failed (exit $rc) while checking bool-indexed pipeline lookup" >&2
    bad=1
  fi
  hits="$(cd "$ROOT" && "${grep_cmd[@]}" 'waitUntilCompleted' src/mac 2>&1)" && rc=0 || rc=$?
  if [[ $rc -eq 0 ]]; then
    hits="$(printf '%s\n' "$hits" | grep -v '^src/mac/metal_shared\.m:' || true)"
    if [[ -n "$hits" ]]; then
      printf '%s\n' "$hits" >&2
      echo "hygiene: raw waitUntilCompleted outside src/mac/metal_shared.m; call bs_metal_wait instead" >&2
      bad=1
    fi
  elif [[ $rc -ne 1 ]]; then
    printf '%s\n' "$hits" >&2
    echo "hygiene: grep failed (exit $rc) while checking waitUntilCompleted" >&2
    bad=1
  fi
  [[ $bad -eq 0 ]] || return 1
  echo "hygiene: no shifted-IGN dither, bool-indexed traversal pipeline lookup, or raw waitUntilCompleted"
}

# Engine and tools Blood files stay small: < 750 lines outside tests, < 800 in all. Films are exempt.
check_engine_sizes() {
  local size_bad=0
  find "$ROOT/src" "$ROOT/tools" -type f -name '*.blood' \
    -not -path "$ROOT/src/examples/*" -not -path '*/target/*' -not -path '*/.blood/*' -print0 \
    | LC_ALL=C sort -z \
    | xargs -0 env LC_ALL=C ROOT_PREFIX="$ROOT/" awk '
      function flush(   rel) {
        if (cur == "") return
        if (total >= 800 || prod >= 750) {
          rel = (index(cur, prefix) == 1) ? substr(cur, length(prefix) + 1) : cur
          printf "size: %s has %d lines outside its tests, %d in all\n", rel, prod, total
          bad = 1
        }
      }
      BEGIN {
        if (ARGC <= 1) exit 0
        prefix = ENVIRON["ROOT_PREFIX"]
        cur = ""; bad = 0
      }
      FNR == 1 { flush(); cur = FILENAME; total = 0; prod = 0; t = 0 }
      {
        total++
        if ($0 ~ /^test "/) t = 1
        if (!t) prod++
        if (t && $0 ~ /^}/) t = 0
      }
      END {
        if (ARGC <= 1) exit 0
        flush()
        exit bad
      }
    ' >&2 || size_bad=1
  [[ $size_bad -eq 0 ]] || return 1
  echo "size: every engine and tools file is inside its budget"
}

# Compile and run the standalone C23 regression harnesses for src/linux/stamps.c, routes.h and
# isolation.h without requiring Python or the Blood compiler (so `bloodshot static` stays usable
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

# Shared size-budget and hygiene gates for `static` and `check`.
# Pass `step` as the first argument to emit section headers; defaults to a no-op.
check_sizes_and_hygiene() {
  local banner="${1:-:}"
  "$banner" "engine and tools file sizes (< 750 lines outside tests, < 800 in all)"
  check_engine_sizes
  "$banner" "Obj-C file sizes (src/mac, at most 750 lines each)"
  check_objc
  "$banner" "C, Obj-C tool, and shared header sizes and exports (src/{linux,win,gpu}, src/*.h, tools/, at most 750 lines each)"
  check_portable_c
  "$banner" "shader include sizes (non-vendor src/**/*.inc and tools/**/*.inc, at most 750 lines each)"
  check_shader_incs
  "$banner" "vendored pkg/ui headers (byte-identical to pkg/ui when present)"
  check_vendor_ui
  "$banner" "hygiene guards (shifted-IGN dither, bool-indexed pipeline lookup, raw waitUntilCompleted)"
  check_hygiene
  "$banner" "Linux stamps/routes C23 regression tests (stamps.c, routes.h, isolation.h)"
  check_linux_stamps_routes_c
}

# Enforces the lint ratchet: only `unwired_export` up to the cap is allowed, and stray
# compiler output (without a summary line) fails the gate rather than passing silently.
check_lint() {
  local unwired_cap lint_out lint_rules lint_other lint_advice
  local unwired_count empty_catch silent_catch unmarked_copy advice_count lint_stray
  # Ceiling for public library APIs not yet called by a shipped example film.
  unwired_cap=1553
  lint_out="$( (cd "$ROOT" && "$BLOOD" lint src/ tools/) 2>&1 | tr -d '\r' || true)"
  lint_rules="$(printf '%s\n' "$lint_out" | sed -nE \
    -e 's/^(warning|advice|error)\[([a-z0-9_]+)\].*/\2/p' \
    -e 's/^[^ ]+: (warning|advice|error) lint\[([a-z0-9_]+)\].*/\2/p')"
  # Enforce every warning, advice, and error rule; only unwired_export (up to unwired_cap) is allowed.
  lint_other="$(printf '%s\n' "$lint_rules" | grep -v -x -e unwired_export -e '' | sort | uniq -c || true)"
  lint_advice="$(printf '%s\n' "$lint_out" | sed -nE -e 's/^advice\[([a-z0-9_]+)\].*/\1/p' -e 's/^[^ ]+: advice lint\[([a-z0-9_]+)\].*/\1/p')"
  advice_count="$(printf '%s\n' "$lint_advice" | grep -c -v -x '' || true)"
  unwired_count="$(printf '%s\n' "$lint_rules" | grep -c -x unwired_export || true)"
  empty_catch="$(printf '%s\n' "$lint_rules" | grep -c -x empty_catch_swallow || true)"
  silent_catch="$(printf '%s\n' "$lint_rules" | grep -c -x silent_catch || true)"
  unmarked_copy="$(printf '%s\n' "$lint_rules" | grep -c -x unmarked_copy || true)"
  echo "lint: $unwired_count unwired_export (cap $unwired_cap; public library API no film calls yet)," \
    "$empty_catch empty_catch_swallow, $silent_catch silent_catch," \
    "$unmarked_copy unmarked_copy, $advice_count advice"
  if (( unwired_count > unwired_cap )); then
    echo "lint: unwired_export ratchet failed: $unwired_count exceeds cap $unwired_cap; wire or remove public library API" >&2
    return 1
  fi
  if (( empty_catch > 0 || silent_catch > 0 || unmarked_copy > 0 )); then
    printf '%s\n' "$lint_out" | grep -E '\[(empty_catch_swallow|silent_catch|unmarked_copy)\]' >&2
    echo "bloodshot check: forbidden lint finding (empty_catch_swallow/silent_catch/unmarked_copy)" >&2
    return 1
  fi
  # Newer compilers print one `name: warning lint[rule] ...` line per finding and no summary.
  lint_stray="$(printf '%s\n' "$lint_out" | grep -v -E '^$|^normalized: |^[^ ]+: (warning|advice|error) lint\[' || true)"
  if [[ -n "$lint_stray" ]] && ! printf '%s\n' "$lint_out" | grep -q -E '^summary: |no findings|^ok'; then
    printf '%s\n' "$lint_out" | tail -20 >&2
    echo "bloodshot check: lint did not run to a summary" >&2
    return 1
  fi
  if [[ -n "$lint_other" ]]; then
    printf '%s\n' "$lint_out" | grep -E '^(warning|advice|error)\[|: (warning|advice|error) lint\[' | grep -v -F '[unwired_export]' >&2
    printf '%s\n' "$lint_other" >&2
    echo "bloodshot check: lint has warning/advice/error findings other than unwired_export" >&2
    return 1
  fi
  if (( advice_count > 0 )); then
    printf '%s\n' "$lint_out" | grep -E '^advice\[|: advice lint\[' >&2
    echo "bloodshot check: lint has $advice_count advice finding(s); expected 0" >&2
    return 1
  fi
}

# Strict zero-Python gate. Runs as a lone file, so CI needs only the compiler.
check_python() {
  (cd "$ROOT" && "$BLOOD" run tools/python_files.blood)
}

# Pure-Blood lexicon and folder-shape gate (docs/GLOSSARY.md §7.2).
# Runs as a lone file, so CI needs only the compiler.
check_lexicon() {
  (cd "$ROOT" && "$BLOOD" run tools/lexicon.blood -- --check)
}

# Stages each proper batch prefix of src/package.blood in a scratch checkout (the package's
# manifest cut to those batches, plus pkg/) and loads and type-checks it, tests included.
dag_prefixes() {
  local manifest="$ROOT/src/package.blood"
  local stage stage_cache
  stage="$(mktemp -d "${TMPDIR:-/tmp}/bloodshot-dag.XXXXXX")"
  # Blood 0.0.23+ requires BLOOD_CACHE_DIR outside the checkout and mode go-w (mktemp -d is 0700);
  # keeping it in a sibling temp dir ensures rm -rf frees it (no cache auto-eviction yet).
  stage_cache="$(mktemp -d "${TMPDIR:-/tmp}/bloodshot-dag-cache.XXXXXX")"
  local stage_cache_env="$stage_cache"
  if [[ $WINDOWS == 1 ]]; then
    stage_cache_env="$(cygpath -w "$stage_cache")"
  fi
  # pkg/ is synced read-only; make the copy removable.
  trap 'chmod -R u+w "$stage" 2>/dev/null; rm -rf "$stage" "$stage_cache"; trap - RETURN' RETURN
  mkdir -p "$stage/src"
  cp -R "$ROOT/workspace.blood" "$ROOT/tools" "$stage/"
  cp -cR "$ROOT/pkg" "$stage/pkg" 2>/dev/null || cp -R "$ROOT/pkg" "$stage/pkg"

  if grep -E 'Batch[[:space:]]*\{' "$manifest" | grep -q 'exclude:'; then
    echo "dag: a batch in src/package.blood has an exclude list, which the prefix check does not stage" >&2
    return 1
  fi
  local names=() specs=()
  while IFS=$'\t' read -r name spec; do
    names+=("$name"); specs+=("$spec")
  done < <(awk '/Batch[[:space:]]*\{[[:space:]]*name:/ {
      match($0, /name:[[:space:]]*"[^"]+"/)
      nm = substr($0, RSTART, RLENGTH)
      sub(/name:[[:space:]]*"/, "", nm)
      sub(/"$/, "", nm)
      line = $0; sub(/.*include:/, "", line); out = ""
      while (match(line, /"[^"]*"/)) { out = out " " substr(line, RSTART + 1, RLENGTH - 2); line = substr(line, RSTART + RLENGTH) }
      printf "%s\t%s\n", nm, out
    }' "$manifest")

  local n=${#names[@]} k order="" bad=0 log="$stage/dag.log" f spec
  for ((k = 0; k + 1 < n; k++)); do
    order="${order:+$order < }${names[$k]}"
    for spec in ${specs[$k]}; do
      # shellcheck disable=SC2086
      for f in $ROOT/$spec; do
        [[ -f "$f" ]] || continue
        mkdir -p "$stage/$(dirname "${f#"$ROOT"/}")"
        cp "$f" "$stage/${f#"$ROOT"/}"
      done
    done
    awk -v keep=$((k + 1)) \
      '/Batch[[:space:]]*\{[[:space:]]*name:/ { if (++seen > keep) next } { print }' \
      "$manifest" > "$stage/src/package.blood"
    if (cd "$stage" && BLOOD_CACHE_DIR="$stage_cache_env" "$BLOOD" check src/) > "$log" 2>&1; then
      local checked
      checked="$(grep -Eo '[0-9]+ definitions checked' "$log" | tail -1 || true)"
      if [[ -n "$checked" ]]; then
        echo "dag: [$order] compiles alone, tests included ($checked)"
      else
        echo "dag: [$order] compiles alone, tests included"
      fi
    else
      echo "dag: backward edge: [$order] does not compile without a later batch:" >&2
      if ! grep -E '^\[(load|check)\] rejected' "$log" | sort -u | sed 's/^/  /' | grep -q .; then
        tail -n 20 "$log" | sed 's/^/  /' >&2
      else
        grep -E '^\[(load|check)\] rejected' "$log" | sort -u | sed 's/^/  /' >&2
      fi
      bad=1
    fi
  done
  if [[ $bad -ne 0 ]]; then
    echo "dag: FAILED: src/ has backward edges (tests included)" >&2
    return 1
  fi
  echo "dag: 0 backward edges across src/, tests included"
}

run_dag() {
  # The batch DAG in src/package.blood, checked two ways:
  #  1. Production code: every `src/<dir>` edge from `blood map src --deps` must point at the
  #     same or an earlier batch.
  #  2. Everything, tests included: each batch prefix (core; core + scene; ...) is staged alone
  #     in a scratch checkout and must load and type-check there. A definition or a test that
  #     names a later batch cannot compile without it, so a clean run is 0 backward edges
  #     across all of src/.
  ensure_loaded
  (cd "$ROOT" && "$BLOOD" map src --deps --limit 100000 2>&1) | tr -d '\r' | awk '
    FNR == NR && /Batch[[:space:]]*\{[[:space:]]*name:/ {
      match($0, /name:[[:space:]]*"[^"]+"/)
      nm = substr($0, RSTART, RLENGTH)
      sub(/name:[[:space:]]*"/, "", nm)
      sub(/"$/, "", nm)
      r = nb++; bname[r] = nm
      line = $0; sub(/exclude:.*/, "", line)
      while (match(line, /"src[^"]*"/)) {
        p = substr(line, RSTART + 1, RLENGTH - 2); line = substr(line, RSTART + RLENGTH)
        if (p ~ /\/\*\*\/\*\.blood$/) {
          sub(/\*\*\/\*\.blood$/, "", p)
          if (!(p in rec)) rec[p] = r
          continue
        }
        sub(/\/\*\.blood$/, "", p); if (p ~ /\.blood$/) { sub(/\/[^\/]*$/, "", p) }
        if (!(p in rank)) rank[p] = r
      }
      next
    }
    function batch_of(d,   k) {
      if (d in rank) return rank[d]
      for (k in rec) if (index(d, k) == 1) return rec[k]
      return -1
    }
    FNR == NR { next }
    /^src[^ ]* -> src[^ ]* \(/ {
      a = $1; b = $3; edges++
      ra = batch_of(a); rb = batch_of(b)
      if (ra < 0 || rb < 0) { printf "dag: %s is in no batch (%s)\n", (ra >= 0) ? b : a, $0; bad++; next }
      if (ra < rb) { printf "dag: backward edge %s [%s -> %s]\n", $0, bname[ra], bname[rb]; bad++ }
    }
    END {
      order = bname[0]
      for (r = 1; r < nb; r++) order = order " < " bname[r]
      printf "dag: %d batches (%s), %d cross-directory edges, %d backward\n", nb, order, edges, bad
      exit bad > 0
    }' "$ROOT/src/package.blood" -
  dag_prefixes
}
