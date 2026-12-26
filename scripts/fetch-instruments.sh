#!/usr/bin/env bash
# Fetches and verifies external SFZ instrument packs listed in a TSV manifest
# into gitignored assets/instruments/<slug>/. Refuses unpinned (PENDING) entries
# and rejects any archive whose SHA-256 does not match the manifest.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MANIFEST="$ROOT/assets/instruments/manifest.tsv"
DEST="$ROOT/assets/instruments"
MODE="fetch"
PACKS=()

usage() {
  cat <<'USAGE'
Usage: scripts/fetch-instruments.sh [options] [pack...]

Options:
  --manifest PATH   Read pack definitions from PATH (default: assets/instruments/manifest.tsv)
  --dest DIR        Install/check packs under DIR (default: assets/instruments)
  --list            List packs in the manifest and their pin status
  --check           Verify installed packs against pinned SHA-256 checksums
  -h, --help        Show this help message

Manifest format (tab-separated, `#` comments allowed):
  slug	license	sha256	url	notes
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --manifest)
      [[ $# -ge 2 ]] || { echo "fetch-instruments: --manifest requires a path" >&2; exit 2; }
      MANIFEST="$2"
      shift 2
      ;;
    --dest)
      [[ $# -ge 2 ]] || { echo "fetch-instruments: --dest requires a directory" >&2; exit 2; }
      DEST="$2"
      shift 2
      ;;
    --list)
      MODE="list"
      shift
      ;;
    --check)
      MODE="check"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      PACKS+=("$@")
      break
      ;;
    -*)
      echo "fetch-instruments: unknown option '$1'" >&2
      usage >&2
      exit 2
      ;;
    *)
      PACKS+=("$1")
      shift
      ;;
  esac
done

[[ -f "$MANIFEST" ]] || { echo "fetch-instruments: manifest not found: $MANIFEST" >&2; exit 1; }

sha256_file() {
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print tolower($1)}'
  elif command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print tolower($1)}'
  else
    echo "fetch-instruments: neither shasum nor sha256sum is installed" >&2
    exit 1
  fi
}

is_valid_sha256() {
  [[ "$1" =~ ^[0-9a-fA-F]{64}$ ]]
}

is_valid_slug() {
  [[ "$1" =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]
}

# Read manifest rows (skipping blank lines, `#` comments, and the header row).
read_manifest() {
  while IFS=$'\t' read -r slug license sha256 url notes || [[ -n "${slug:-}" ]]; do
    slug="${slug%$'\r'}"
    notes="${notes%$'\r'}"
    [[ -z "$slug" || "$slug" == \#* || "$slug" == "slug" ]] && continue
    printf '%s\t%s\t%s\t%s\t%s\n' "$slug" "${license:-}" "${sha256:-}" "${url:-}" "${notes:-}"
  done < "$MANIFEST"
}

lookup_pack() {
  local want="$1"
  read_manifest | awk -F'\t' -v w="$want" '$1 == w { print; found=1; exit } END { exit !found }'
}

check_archive_member() {
  local name="${1%$'\r'}"
  case "$name" in
    /*|\\*|[A-Za-z]:*)
      echo "fetch-instruments: unsafe archive entry: '$name'" >&2
      return 1
      ;;
  esac
  local part
  local -a parts=()
  IFS='/\' read -r -a parts <<< "$name"
  for part in ${parts[@]+"${parts[@]}"}; do
    if [[ "$part" == ".." ]]; then
      echo "fetch-instruments: archive path escapes destination: '$name'" >&2
      return 1
    fi
  done
  return 0
}

unpack_safe() {
  local archive="$1" out_dir="$2" url="$3"
  local lower_url line mode name win_tar="" tar_bin="" tar_archive="$archive" tar_out="$out_dir"
  lower_url="$(printf '%s' "$url" | tr '[:upper:]' '[:lower:]')"
  mkdir -p "$out_dir"

  case "${OSTYPE:-$(uname -s 2>/dev/null || echo unknown)}" in
    msys*|cygwin*|win32|MINGW*|MSYS*|CYGWIN*)
      local win_dir="${WINDIR:-${windir:-C:\\Windows}}" cand
      cand="$(cygpath -u "$win_dir" 2>/dev/null || printf '%s' "$win_dir")/System32/tar.exe"
      [[ -x "$cand" ]] && win_tar="$cand"
      ;;
  esac

  if command -v unzip >/dev/null 2>&1 && unzip -tqq "$archive" >/dev/null 2>&1; then
    while IFS= read -r line; do
      line="${line%$'\r'}"
      mode="${line:0:1}"
      if [[ "$mode" == "l" ]]; then
        echo "fetch-instruments: refusing symlink in zip: '$line'" >&2
        return 1
      fi
      # Info-ZIP prints '?' when a zip writer omitted the Unix file-type bits (extracted as a file).
      if [[ "$mode" != "-" && "$mode" != "d" && "$mode" != "?" ]]; then
        echo "fetch-instruments: refusing non-regular entry in zip: '$line'" >&2
        return 1
      fi
    done < <(unzip -Z -s "$archive" | sed '1,2d;$d')
    while IFS= read -r name; do
      name="${name%$'\r'}"
      [[ -n "$name" ]] || continue
      check_archive_member "$name" || return 1
    done < <(unzip -Z1 "$archive")
    unzip -qq -o "$archive" -d "$out_dir"
  else
    if tar -tf "$archive" >/dev/null 2>&1; then
      tar_bin="tar"
    elif [[ -n "$win_tar" ]] && "$win_tar" -tf "$(cygpath -w "$archive")" >/dev/null 2>&1; then
      # Git for Windows omits unzip and ships GNU tar (no .zip support); System32/tar.exe is bsdtar.
      tar_bin="$win_tar"
      tar_archive="$(cygpath -w "$archive")"
      tar_out="$(cygpath -w "$out_dir")"
    fi
    if [[ -z "$tar_bin" ]]; then
      echo "fetch-instruments: unsupported archive format for $lower_url" >&2
      return 1
    fi
    while IFS= read -r line; do
      line="${line%$'\r'}"
      mode="${line:0:1}"
      if [[ "$mode" != "-" && "$mode" != "d" ]]; then
        echo "fetch-instruments: refusing non-regular entry in tar: '$line'" >&2
        return 1
      fi
    done < <("$tar_bin" -tvf "$tar_archive")
    while IFS= read -r name; do
      name="${name%$'\r'}"
      [[ -n "$name" ]] || continue
      check_archive_member "$name" || return 1
    done < <("$tar_bin" -tf "$tar_archive")
    "$tar_bin" -xf "$tar_archive" -C "$tar_out"
  fi

  # Defense in depth: reject any symlink or special file that survived extraction.
  local bad_entry
  bad_entry="$(find "$out_dir" ! -type f ! -type d -print -quit)"
  if [[ -n "$bad_entry" ]]; then
    echo "fetch-instruments: refusing non-regular extracted entry: '$bad_entry'" >&2
    return 1
  fi
}

if [[ "$MODE" == "list" ]]; then
  printf '%-16s %-10s %-10s %s\n' "SLUG" "LICENSE" "STATUS" "NOTES"
  while IFS=$'\t' read -r slug license sha256 url notes; do
    status="PENDING"
    if [[ "$sha256" != "PENDING" && "$url" != "PENDING" ]] && is_valid_sha256 "$sha256"; then
      if [[ -f "$DEST/$slug/.sha256" ]] && [[ "$(tr -d '[:space:]' < "$DEST/$slug/.sha256")" == "$(printf '%s' "$sha256" | tr '[:upper:]' '[:lower:]')" ]]; then
        status="installed"
      else
        status="pinned"
      fi
    fi
    printf '%-16s %-10s %-10s %s\n' "$slug" "$license" "$status" "$notes"
  done < <(read_manifest)
  exit 0
fi

if [[ "$MODE" == "check" ]]; then
  rows=()
  if [[ ${#PACKS[@]} -eq 0 ]]; then
    while IFS= read -r line; do
      [[ -n "$line" ]] && rows+=("$line")
    done < <(read_manifest)
  else
    for want in "${PACKS[@]}"; do
      if ! line="$(lookup_pack "$want")"; then
        echo "fetch-instruments: unknown pack '$want'" >&2
        exit 1
      fi
      rows+=("$line")
    done
  fi
  ok=0; pending=0; bad=0
  for row in "${rows[@]}"; do
    IFS=$'\t' read -r slug license sha256 url notes <<< "$row"
    if [[ "$sha256" == "PENDING" || "$url" == "PENDING" ]]; then
      echo "PENDING   $slug (unpinned; update manifest before fetching)"
      pending=$((pending + 1))
      continue
    fi
    if ! is_valid_sha256 "$sha256"; then
      echo "INVALID   $slug (manifest sha256 is not 64 hex chars)" >&2
      bad=$((bad + 1))
      continue
    fi
    want_sha="$(printf '%s' "$sha256" | tr '[:upper:]' '[:lower:]')"
    stamp="$DEST/$slug/.sha256"
    if [[ ! -f "$stamp" ]]; then
      echo "MISSING   $slug (not installed at $DEST/$slug)" >&2
      bad=$((bad + 1))
      continue
    fi
    got_sha="$(tr -d '[:space:]' < "$stamp" | tr '[:upper:]' '[:lower:]')"
    if [[ "$got_sha" != "$want_sha" ]]; then
      echo "MISMATCH  $slug (expected $want_sha, got $got_sha)" >&2
      bad=$((bad + 1))
      continue
    fi
    echo "OK        $slug ($want_sha)"
    ok=$((ok + 1))
  done
  echo "fetch-instruments: check complete ($ok ok, $pending pending, $bad failed)"
  [[ $bad -eq 0 ]]
  exit $?
fi

if [[ ${#PACKS[@]} -eq 0 ]]; then
  echo "fetch-instruments: specify one or more pack slugs, or use --list / --check" >&2
  exit 2
fi

command -v curl >/dev/null 2>&1 || { echo "fetch-instruments: curl is required" >&2; exit 1; }
mkdir -p "$DEST"

for want in "${PACKS[@]}"; do
  if ! row="$(lookup_pack "$want")"; then
    echo "fetch-instruments: unknown pack '$want'" >&2
    exit 1
  fi
  IFS=$'\t' read -r slug license sha256 url notes <<< "$row"
  if ! is_valid_slug "$slug"; then
    echo "fetch-instruments: invalid slug '$slug'" >&2
    exit 1
  fi
  if [[ "$sha256" == "PENDING" || "$url" == "PENDING" ]]; then
    echo "fetch-instruments: refusing to download '$slug': sha256/url is PENDING in $MANIFEST" >&2
    exit 1
  fi
  if ! is_valid_sha256 "$sha256"; then
    echo "fetch-instruments: refusing to download '$slug': sha256 must be 64 hex chars" >&2
    exit 1
  fi
  if [[ "$url" != https://* ]]; then
    echo "fetch-instruments: refusing to download '$slug': url must use https://" >&2
    exit 1
  fi
  want_sha="$(printf '%s' "$sha256" | tr '[:upper:]' '[:lower:]')"
  if [[ -f "$DEST/$slug/.sha256" ]] && [[ "$(tr -d '[:space:]' < "$DEST/$slug/.sha256" | tr '[:upper:]' '[:lower:]')" == "$want_sha" ]]; then
    echo "fetch-instruments: '$slug' already installed and matches $want_sha"
    continue
  fi
  tmp_dir="$(mktemp -d "${TMPDIR:-/tmp}/fetch-instruments.XXXXXX")"
  archive="$tmp_dir/archive"
  stage="$tmp_dir/stage"
  trap 'rm -rf "$tmp_dir"' EXIT
  echo "fetch-instruments: downloading '$slug' ($license)..."
  curl -fsSL --proto '=https' --tlsv1.2 --output "$archive" "$url"
  got_sha="$(sha256_file "$archive")"
  if [[ "$got_sha" != "$want_sha" ]]; then
    echo "fetch-instruments: SHA-256 mismatch for '$slug': expected $want_sha, got $got_sha" >&2
    exit 1
  fi
  unpack_safe "$archive" "$stage" "$url"
  printf '%s\n' "$want_sha" > "$stage/.sha256"
  rm -rf "$DEST/$slug"
  mv "$stage" "$DEST/$slug"
  rm -rf "$tmp_dir"
  trap - EXIT
  echo "fetch-instruments: installed '$slug' -> $DEST/$slug"
done
