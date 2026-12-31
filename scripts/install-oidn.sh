#!/usr/bin/env bash
# Thin wrapper for tools/install_oidn.blood (kept for scripts/bloodshot and docs/setup.md).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# `bloodshot setup` passes the caller's original BLOOD_STD_STORE (empty when unset)
# so an explicit override always wins while an empty value resolves afresh.
[[ -n "${BLOOD_STD_STORE:-}" ]] || unset BLOOD_STD_STORE
# shellcheck source=scripts/resolve-blood.sh
source "$ROOT/scripts/resolve-blood.sh"
exec "$BLOOD" run "$ROOT/tools/install_oidn.blood" -- "$@"
