#!/usr/bin/env bash
# Thin wrapper for tools/install_oidn.blood (kept for scripts/bloodshot and docs/setup.md).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/resolve-blood.sh
source "$ROOT/scripts/resolve-blood.sh"
# `bloodshot setup` sources env.sh before install-toolchain.sh populates .toolchain/.
if [[ -z "${BLOOD_BIN:-}" && "$BLOOD" == "$ROOT/.toolchain/"* && -d "${BLOOD%/*}/std-store" ]]; then
  export BLOOD_STD_STORE="${BLOOD%/*}/std-store"
fi
exec "$BLOOD" run "$ROOT/tools/install_oidn.blood" -- "$@"
