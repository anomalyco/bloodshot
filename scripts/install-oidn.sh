#!/usr/bin/env bash
# Thin wrapper for tools/install_oidn.blood (kept for scripts/bloodshot and docs/setup.md).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
_bs_in_store="${BLOOD_STD_STORE:-}"
# shellcheck source=scripts/resolve-blood.sh
source "$ROOT/scripts/resolve-blood.sh"
# `bloodshot setup` sources env.sh before install-toolchain.sh populates .toolchain/,
# exporting either a missing $ROOT/.blood/std-store fallback or a pre-existing global
# compiler's std-store. Re-pin only those inherited automatic values; preserve any
# explicit caller-provided BLOOD_STD_STORE even when BLOOD_BIN is unset.
if [[ -z "${BLOOD_BIN:-}" && "$BLOOD" == "$ROOT/.toolchain/"* && -d "${BLOOD%/*}/std-store" && -n "$_bs_in_store" ]]; then
  _bs_repin=0
  if [[ "$_bs_in_store" == "$ROOT/.blood/std-store" && ! -d "$_bs_in_store" ]]; then
    _bs_repin=1
  elif [[ -n "${BLOODSHOT_WRAPPER:-}" ]]; then
    _bs_auto_store="$(unset BLOOD_STD_STORE ROOT; bs_resolve_blood ""; printf '%s' "${BLOOD_STD_STORE:-}")"
    if [[ -n "$_bs_auto_store" && "$_bs_in_store" == "$_bs_auto_store" ]]; then
      _bs_repin=1
    fi
  fi
  if [[ $_bs_repin -eq 1 ]]; then
    export BLOOD_STD_STORE="${BLOOD%/*}/std-store"
  fi
fi
exec "$BLOOD" run "$ROOT/tools/install_oidn.blood" -- "$@"
