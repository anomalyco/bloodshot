# shellcheck shell=bash
# Shared helpers for the Bloodshot release scripts. Sourced, never executed.
set -euo pipefail

die() {
  echo "::error::$*" >&2
  exit 1
}

sha256() {
  if command -v sha256sum > /dev/null; then sha256sum "$@"; else shasum -a 256 "$@"; fi
}

posix() {
  if command -v cygpath > /dev/null; then cygpath -u "$1"; else printf '%s' "$1"; fi
}

require_version() {
  local value=${1:-}
  [[ "$value" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || die "Expected a numeric X.Y.Z version, got '$value'."
}

require_sha256() {
  local label=$1 value=${2:-}
  [[ "$value" =~ ^[0-9a-f]{64}$ ]] || die "Expected a 64-character lowercase hex SHA-256 for $label."
}

verify_manifest_target() {
  local manifest=$1 version=$2 target=$3 expected_sha=$4
  local expected_path="/release/bloodshot/files/${expected_sha}/bloodshot-${version}-${target}.tar.gz"
  jq -e --arg t "$target" '.release.targets[$t] | type == "object"' "$manifest" >/dev/null ||
    die "Bloodshot $version has no $target target."
  jq -e --arg t "$target" --arg expected "$expected_sha" \
    '.release.targets[$t].sha256 == $expected' "$manifest" >/dev/null ||
    die "Stable manifest $target digest does not match $expected_sha."
  jq -e --arg t "$target" --arg expected "$expected_path" \
    '.release.targets[$t].url == $expected' "$manifest" >/dev/null ||
    die "Stable manifest $target URL does not match $expected_path."
}
