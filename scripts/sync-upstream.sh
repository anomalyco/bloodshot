#!/usr/bin/env bash
# Syncs upstream blood pkg/{abi,gpu,ui,audio,color,timeline,noise,math,materials,motion} (16 workspace packages incl. nested ui/* and audio/sfx)
# into gitignored ./pkg (never forked or committed) and installs/builds a matching sealed
# .blood/std-store from blood's std/. Only a blood checkout is needed.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
UPDATE_PIN=0
ALLOW_UNPINNED="${BLOOD_ALLOW_UNPINNED:-0}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --update) UPDATE_PIN=1 ;;
    --allow-unpinned) ALLOW_UNPINNED=1 ;;
    -h|--help)
      echo "usage: $0 [--update | --allow-unpinned]"
      echo "  --update          sync, then write BLOOD_REPO HEAD to scripts/BLOOD_SHA"
      echo "  --allow-unpinned  proceed even when BLOOD_REPO HEAD differs from scripts/BLOOD_SHA"
      exit 0
      ;;
    *)
      echo "sync-upstream: unknown argument '$1'" >&2
      exit 2
      ;;
  esac
  shift
done
BLOOD_RAW="${BLOOD_REPO:-../blood}"
BLOOD_DIR=""
if [[ "$BLOOD_RAW" = /* || "$BLOOD_RAW" = [A-Za-z]:* ]]; then
  BLOOD_CAND="$BLOOD_RAW"
  if [[ "$BLOOD_CAND" = [A-Za-z]:* ]] && command -v cygpath >/dev/null 2>&1; then
    BLOOD_CAND="$(cygpath -u "$BLOOD_CAND")"
  fi
  if [[ -d "$BLOOD_CAND" ]]; then
    BLOOD_DIR="$BLOOD_CAND"
  fi
elif ! BLOOD_DIR="$(cd "$ROOT" && [[ -d "$BLOOD_RAW" ]] && cd -- "$BLOOD_RAW" && pwd)"; then
  BLOOD_DIR=""
fi
if [[ -z "$BLOOD_DIR" ]]; then
  msg="sync-upstream: blood checkout not found at $BLOOD_RAW; set BLOOD_REPO=/path/to/blood"
  if [[ "$UPDATE_PIN" -eq 1 ]]; then
    msg="$msg (--update requires a git checkout)"
  else
    msg="$msg; for pinned packages see docs/setup.md (./scripts/bloodshot setup)"
  fi
  printf '%s\n' "$msg" >&2
  exit 1
fi
PIN_FILE="$ROOT/scripts/BLOOD_SHA"
# shellcheck source=scripts/resolve-blood.sh
source "$ROOT/scripts/resolve-blood.sh"
ACTUAL_SHA=""
if [[ -e "$BLOOD_DIR/.git" ]]; then
  ACTUAL_SHA="$(git -C "$BLOOD_DIR" rev-parse HEAD)"
  EXPECTED_SHA=""
  if [[ -f "$PIN_FILE" ]]; then
    EXPECTED_SHA="$(tr -d '[:space:]' < "$PIN_FILE")"
  fi
  if [[ "$UPDATE_PIN" -eq 1 ]]; then
    :
  elif [[ -z "$EXPECTED_SHA" ]]; then
    echo "sync-upstream: warning: $PIN_FILE is missing; cannot verify upstream blood pin" >&2
  elif [[ "$ALLOW_UNPINNED" == 1 ]]; then
    if [[ "$ACTUAL_SHA" != "$EXPECTED_SHA" ]]; then
      echo "sync-upstream: warning: $BLOOD_DIR is at $ACTUAL_SHA, not pinned $EXPECTED_SHA (continuing with --allow-unpinned)" >&2
    fi
  elif [[ "$ACTUAL_SHA" != "$EXPECTED_SHA" ]]; then
    echo "sync-upstream: $BLOOD_DIR is at $ACTUAL_SHA, but scripts/BLOOD_SHA pins $EXPECTED_SHA" >&2
    echo "  checkout the pinned commit: git -C \"$BLOOD_DIR\" checkout $EXPECTED_SHA" >&2
    echo "  or update the pin after syncing: $0 --update" >&2
    echo "  or iterate locally unpinned: BLOOD_ALLOW_UNPINNED=1 $0" >&2
    exit 1
  fi
elif [[ "$UPDATE_PIN" -eq 1 ]]; then
  echo "sync-upstream: --update needs a git checkout at $BLOOD_DIR (no .git found)" >&2
  exit 1
else
  echo "sync-upstream: $BLOOD_DIR has no .git (unpacked archive); skipping pin check" >&2
fi

TOP_DIRS=(abi gpu ui audio color timeline noise math materials motion)
PACKAGES=(abi gpu ui ui/authority ui/doc ui/handoff ui/render_plan ui/tokens audio audio/sfx color timeline noise math materials motion)

mkdir -p "$ROOT/pkg" "$ROOT/.blood"
chmod -R u+w "$ROOT/pkg" 2>/dev/null || true
rm -rf "$ROOT/pkg"
mkdir -p "$ROOT/pkg"
for d in "${TOP_DIRS[@]}"; do
  mkdir -p "$ROOT/pkg/$d"
  # Only the library batches are copied: each package's own unit suite stays upstream, so
  # `bloodshot check` does not run the package suites a second time.
  cp -R "$BLOOD_DIR/pkg/$d/." "$ROOT/pkg/$d/"
  chmod -R u+w "$ROOT/pkg/$d" 2>/dev/null || true
  find "$ROOT/pkg/$d" -type d -name tests -prune -exec rm -rf {} +
  find "$ROOT/pkg/$d" -type f -name '*_tests.blood' -exec rm -f {} +
done
# Drop unused nested packages so only the 16 workspace members remain.
rm -rf "$ROOT/pkg/abi/export_tests" "$ROOT/pkg/math/tex" \
  "$ROOT/pkg/ui/android" "$ROOT/pkg/ui/app" "$ROOT/pkg/ui/desktop" "$ROOT/pkg/ui/examples" \
  "$ROOT/pkg/ui/inbox" "$ROOT/pkg/ui/ios" "$ROOT/pkg/ui/terminal" "$ROOT/pkg/ui/web"
# Drop the tests batch and test_deps from each package manifest, and strip `*_tests.blood`
# entries from library batch `exclude:` lists.
for p in "${PACKAGES[@]}"; do
  manifest="$ROOT/pkg/$p/package.blood"
  tmp_manifest="$manifest.tmp"
  awk '
    {
      trimmed = $0
      sub(/^[[:space:]]+/, "", trimmed)
      if (index(trimmed, "Batch { name: \"tests\"") == 1) next
      if (index(trimmed, "test_deps:") == 1) next
      line = $0
      gsub(/"[^"]*_tests\.blood",?[[:space:]]*/, "", line)
      gsub(/,[[:space:]]*\]/, "]", line)
      gsub(/,[[:space:]]*exclude:[[:space:]]*\[[[:space:]]*\]/, "", line)
      print line
    }
  ' "$manifest" > "$tmp_manifest"
  mv -f "$tmp_manifest" "$manifest"
done
# Keep package files read-only, but leave directories user-writable so rm -rf and worktree removal succeed.
find "$ROOT/pkg" -type d -exec chmod u+w {} +
case "${OSTYPE:-$(uname -s 2>/dev/null || echo unknown)}" in
  msys*|cygwin*|win32|MINGW*|MSYS*|CYGWIN*) ;;
  *) find "$ROOT/pkg" -type f -exec chmod a-w {} + ;;
esac
rm -rf "$ROOT/.blood/store" "$ROOT/.blood/store-main"
chmod -R u+w "$ROOT/.blood/std-store" 2>/dev/null || true
rm -rf "$ROOT/.blood/std-store"
BLOOD_BIN_DIR="$(dirname "$(bs_resolve_blood_canon "$BLOOD")")"
STD_BUNDLE="$BLOOD_BIN_DIR/std-store"
if [[ ! -d "$STD_BUNDLE" && -d "$BLOOD_BIN_DIR/../share/blood/std-store" ]]; then
  STD_BUNDLE="$BLOOD_BIN_DIR/../share/blood/std-store"
fi
if [[ -d "$STD_BUNDLE" ]]; then
  cp -R "$STD_BUNDLE" "$ROOT/.blood/std-store"
else
  (cd "$BLOOD_DIR" && "$BLOOD" build --std-store "$ROOT/.blood/std-store")
fi
if [[ "$UPDATE_PIN" -eq 1 ]]; then
  printf '%s\n' "$ACTUAL_SHA" > "$PIN_FILE"
  echo "sync-upstream: pinned scripts/BLOOD_SHA to $ACTUAL_SHA"
fi
echo "sync-upstream: synced read-only 16 consolidated pkg/* members and sealed .blood/std-store from $BLOOD_DIR"
