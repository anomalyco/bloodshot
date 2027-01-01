# shellcheck shell=bash
# Repository gates: layout, file-size budgets, Obj-C/C, hygiene, lint, Python, and batch DAG.
# Sourced by scripts/bloodshot.

# Native C/Obj-C, shader-include, and C23 harness gates live in checks_native.sh.
# Minimal test fixtures that copy only checks.sh (such as layout and wrapper tests)
# skip loading it; calling any native gate without it still fails closed.
if [[ -f "$ROOT/scripts/lib/checks_native.sh" ]]; then
  # shellcheck source=scripts/lib/checks_native.sh
  source "$ROOT/scripts/lib/checks_native.sh"
fi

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

# Shell scripts under scripts/ stay bounded (at most 750 lines each).
check_shell_sizes() {
  local bad=0 stats="" count=0 largest=0 c l tag rest budget=750
  stats="$(find "$ROOT/scripts" -type f -name '*.sh' -print0 \
    | LC_ALL=C sort -z \
    | xargs -0 env LC_ALL=C ROOT_PREFIX="$ROOT/" SH_BUDGET="$budget" awk '
      function relpath(p) {
        return (index(p, prefix) == 1) ? substr(p, length(prefix) + 1) : p
      }
      function flush() {
        if (cur == "") return
        if (lines > largest) largest = lines
        if (lines > budget) {
          printf "ERR\tsh: %s has %d lines (budget %d); split it along a seam\n", relpath(cur), lines, budget
          bad = 1
        }
      }
      BEGIN {
        if (ARGC <= 1) exit 0
        prefix = ENVIRON["ROOT_PREFIX"]
        budget = ENVIRON["SH_BUDGET"] + 0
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
  echo "sh: $count .sh files under scripts/, largest $largest lines (budget $budget)"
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
  "$banner" "shell script sizes (scripts/**/*.sh, at most 750 lines each)"
  check_shell_sizes
  "$banner" "vendored pkg/ui headers (byte-identical to pkg/ui when present)"
  check_vendor_ui
  "$banner" "hygiene guards (shifted-IGN dither, bool-indexed pipeline lookup, raw waitUntilCompleted)"
  check_hygiene
  "$banner" "Linux stamps/routes C23 regression tests (stamps.c, routes.h, isolation.h)"
  check_linux_stamps_routes_c
  "$banner" "Linux CPU fire/plume C23 unit tests (src/linux/trace/fire/*)"
  check_linux_fire_c
}

# Enforces the lint ratchet: only `unwired_export` warnings (up to `unwired_cap`) and
# the temporary per-rule Blood 0.0.29 `lexicon: true` advice ceilings below are allowed
# (keeping blood-lint.json at `"allow": []`). Stray compiler output without a summary
# line, any error, any other warning or advice rule, or unexpected exit status fails.
check_lint() {
  local unwired_cap lint_rc lint_out lint_rules lint_errors lint_warnings lint_other_warn lint_advice
  local unwired_count empty_catch silent_catch unmarked_copy advice_count advice_cap_total lint_stray
  local advice_summary advice_other advice_failed advice_pat entry rule cap cnt
  local advice_caps=(
    "bool_param_flag:22"
    "too_many_params:6"
    "forwarding_twin:15"
    "default_boilerplate:5"
    "shared_core_fan_in:4"
    "trivial_alias:3"
  )
  local advice_skip=(-e '')
  # Ceiling for public library APIs not yet called by a shipped example film.
  unwired_cap=1134
  lint_rc=0
  lint_out="$(cd "$ROOT" && "$BLOOD" lint src/ tools/ 2>&1)" || lint_rc=$?
  lint_out="$(printf '%s' "$lint_out" | tr -d '\r')"
  lint_rules="$(printf '%s\n' "$lint_out" | sed -nE \
    -e 's/^(warning|advice|error)\[([a-z0-9_]+)\].*/\2/p' \
    -e 's/^[^ ]+: (warning|advice|error) lint\[([a-z0-9_]+)\].*/\2/p')"
  lint_errors="$(printf '%s\n' "$lint_out" | sed -nE \
    -e 's/^error\[([a-z0-9_]+)\].*/\1/p' \
    -e 's/^[^ ]+: error lint\[([a-z0-9_]+)\].*/\1/p')"
  lint_warnings="$(printf '%s\n' "$lint_out" | sed -nE \
    -e 's/^warning\[([a-z0-9_]+)\].*/\1/p' \
    -e 's/^[^ ]+: warning lint\[([a-z0-9_]+)\].*/\1/p')"
  lint_other_warn="$(printf '%s\n' "$lint_warnings" | grep -v -x -e unwired_export -e '' | sort | uniq -c || true)"
  lint_advice="$(printf '%s\n' "$lint_out" | sed -nE \
    -e 's/^advice\[([a-z0-9_]+)\].*/\1/p' \
    -e 's/^[^ ]+: advice lint\[([a-z0-9_]+)\].*/\1/p')"
  advice_count="$(printf '%s\n' "$lint_advice" | grep -c -v -x '' || true)"
  unwired_count="$(printf '%s\n' "$lint_warnings" | grep -c -x unwired_export || true)"
  empty_catch="$(printf '%s\n' "$lint_rules" | grep -c -x empty_catch_swallow || true)"
  silent_catch="$(printf '%s\n' "$lint_rules" | grep -c -x silent_catch || true)"
  unmarked_copy="$(printf '%s\n' "$lint_rules" | grep -c -x unmarked_copy || true)"
  advice_cap_total=0
  advice_summary=""
  advice_pat=""
  for entry in ${advice_caps[@]+"${advice_caps[@]}"}; do
    rule="${entry%%:*}"
    cap="${entry#*:}"
    cnt="$(printf '%s\n' "$lint_advice" | grep -c -x "$rule" || true)"
    advice_cap_total=$((advice_cap_total + cap))
    advice_skip+=(-e "$rule")
    if [[ -n "$advice_pat" ]]; then advice_pat="${advice_pat}|"; fi
    advice_pat="${advice_pat}${rule}"
    if [[ -n "$advice_summary" ]]; then advice_summary="$advice_summary, "; fi
    advice_summary="${advice_summary}${rule}=${cnt}/${cap}"
  done
  advice_other="$(printf '%s\n' "$lint_advice" | grep -v -x "${advice_skip[@]}" | sort | uniq -c || true)"
  echo "lint: $unwired_count unwired_export (cap $unwired_cap; public library API no film calls yet)," \
    "$empty_catch empty_catch_swallow, $silent_catch silent_catch," \
    "$unmarked_copy unmarked_copy, $advice_count advice"
  echo "advice: $advice_count/$advice_cap_total (ratcheted: ${advice_summary:-none})"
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
  if [[ -n "$lint_errors" || -n "$lint_other_warn" ]]; then
    printf '%s\n' "$lint_out" | grep -E '^(warning|error)\[|: (warning|error) lint\[' | grep -v -E '^(warning\[unwired_export\]|[^ ]+: warning lint\[unwired_export\])' >&2
    if [[ -n "$lint_errors" ]]; then printf '%s\n' "$lint_errors" | sort | uniq -c >&2; fi
    if [[ -n "$lint_other_warn" ]]; then printf '%s\n' "$lint_other_warn" >&2; fi
    echo "bloodshot check: lint has error or warning findings other than unwired_export" >&2
    return 1
  fi
  advice_failed=0
  for entry in ${advice_caps[@]+"${advice_caps[@]}"}; do
    rule="${entry%%:*}"
    cap="${entry#*:}"
    cnt="$(printf '%s\n' "$lint_advice" | grep -c -x "$rule" || true)"
    if (( cnt > cap )); then
      echo "lint: advice ratchet failed for $rule: $cnt > $cap" >&2
      advice_failed=1
    fi
  done
  if [[ -n "$advice_other" ]]; then
    if [[ -n "$advice_pat" ]]; then
      printf '%s\n' "$lint_out" | grep -E '^advice\[|: advice lint\[' | grep -v -E "^(advice|[^ ]+: advice lint)\\[(${advice_pat})\\]" >&2 || true
    else
      printf '%s\n' "$lint_out" | grep -E '^advice\[|: advice lint\[' >&2 || true
    fi
    printf '%s\n' "$advice_other" >&2
    echo "bloodshot check: lint has unratcheted advice finding(s); expected 0" >&2
    advice_failed=1
  fi
  if (( advice_failed != 0 )); then
    return 1
  fi
  # blood lint exits 0 when clean or advice-only and 1 on warnings (including allowed
  # unwired_export); reject any other non-zero status (such as 2 or a signal) and
  # exit 1 without an allowed unwired_export warning.
  if (( lint_rc != 0 && (lint_rc != 1 || unwired_count == 0) )); then
    printf '%s\n' "$lint_out" | tail -20 >&2
    echo "bloodshot check: blood lint exited $lint_rc" >&2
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

# Pure-Blood Markdown relative-link and anchor gate.
# Runs as a lone file, so CI needs only the compiler.
check_md_links() {
  (cd "$ROOT" && "$BLOOD" run tools/md_links.blood)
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
      for f in "$ROOT"/$spec; do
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
