#!/usr/bin/env bash
# Verify that bloodshot can be consumed as a normal root `blood pkg` Git dependency
# from an empty folder outside this repository, with NO `path:` and NO `.Net` capability.
# Usage: bash scripts/check-consumer.sh [--build [out.png]]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/resolve-blood.sh
source "$ROOT/scripts/resolve-blood.sh"

DO_BUILD=0
OUT_PNG=""
if [[ "${1:-}" == "--build" ]]; then
  DO_BUILD=1
  OUT_PNG="${2:-}"
  shift $(( $# >= 2 ? 2 : 1 ))
fi
if [[ $# -ne 0 ]]; then
  echo "usage: $0 [--build [out.png]]" >&2
  exit 2
fi

REV="$(git -C "$ROOT" rev-parse HEAD)"
TMP_BASE="${RUNNER_TEMP:-${TMPDIR:-/tmp}}"
WORK="$(mktemp -d "${TMP_BASE%/}/bloodshot-consumer.XXXXXX")"
CACHE="$(mktemp -d "${TMP_BASE%/}/bloodshot-consumer-cache.XXXXXX")"
chmod 700 "$WORK" "$CACHE"
trap 'rm -rf "$WORK" "$CACHE"' EXIT

cat > "$WORK/package.blood" <<EOF
Package {
    name: "my_film"
    toolchain: "0.0.23"
    entry: "my_film.main"
    caps: [.Fs, .Process, .Clock, .Env, .Stdio, .Scheduler]
    deps: [
        Dep {
            name: "bloodshot"
            source: .Git { url: "file://${ROOT}", rev: "${REV}" }
            caps: [.Fs, .Process, .Clock, .Env, .Stdio, .Scheduler]
            allow_ffi: true
        }
        Dep {
            name: "ui"
            source: .Blood
            allow_ffi: true
            allow_callbacks: ["blood_ui_live_relayout_cb"]
        }
    ]
    grants: [
        Grant { via: ["bloodshot", "audio"], caps: [.Fs] }
        Grant { via: ["bloodshot", "audio.sfx"], caps: [.Fs] }
    ]
}
EOF

sed 's/^namespace bloodshot\.celadon$/namespace my_film/' \
  "$ROOT/examples/flagship/celadon.blood" > "$WORK/my_film.blood"

(
  cd "$WORK"
  export BLOOD_CACHE_DIR="$CACHE"
  export BLOOD_PKG_ALLOW_LOCAL=1
  "$BLOOD" pkg lock
  # Check the consumer target directly; bare `blood check .` also checks fetched
  # non-.Test batches (206 *_tests.blood + 45 inline host-providing tests + 2 benches in src/).
  "$BLOOD" check my_film.blood
  if [[ $DO_BUILD == 1 ]]; then
    "$BLOOD" build my_film.main -o ./my_film
    ./my_film --still cup.png --at f57
    test -s cup.png
    if [[ -n "$OUT_PNG" ]]; then
      cp cup.png "$OUT_PNG"
    fi
  fi
)
echo "consumer: ok (root file:// dep at ${REV:0:9}, no .Net)"
