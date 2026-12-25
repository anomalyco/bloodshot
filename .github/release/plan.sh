#!/usr/bin/env bash
. "$(dirname "$0")/lib.sh"

[[ "${GITHUB_REF:-}" == "refs/heads/dev" ]] ||
  die "Release workflow must run from refs/heads/dev (got ${GITHUB_REF:-unset})."

if [[ "${GITHUB_EVENT_NAME:-}" == "workflow_dispatch" ]]; then
  channel="${INPUT_CHANNEL:-check}"
else
  channel="dev"
fi

case "$channel" in
  check|dev)
    [[ "${GITHUB_RUN_NUMBER:-}" =~ ^[1-9][0-9]*$ ]] || die "Invalid GITHUB_RUN_NUMBER"
    version="0.0.0-dev-$GITHUB_RUN_NUMBER"
    ;;
  stable)
    tags=$(git tag --list 'v*' --sort=-version:refname)
    last=$(awk '/^v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$/ {print; exit}' <<<"$tags")
    if [[ -z "$last" ]]; then
      version="0.1.0"
    else
      IFS=. read -r major minor patch <<<"${last#v}"
      case "${INPUT_BUMP:-patch}" in
        patch) version="$major.$minor.$((patch + 1))" ;;
        minor) version="$major.$((minor + 1)).0" ;;
        major) version="$((major + 1)).0.0" ;;
        *) die "Invalid bump: ${INPUT_BUMP:-}" ;;
      esac
    fi
    [[ -s "changelog/$version.md" ]] || die "Write changelog/$version.md before releasing stable $version."
    ;;
  *)
    die "Invalid release channel: $channel"
    ;;
esac

ready=true
if [[ ! -f scripts/package-cli.sh ]]; then
  ready=false
  echo "::notice::scripts/package-cli.sh does not exist yet; skipping release until the standalone CLI binary is wired up."
  if [[ "${GITHUB_EVENT_NAME:-}" == "workflow_dispatch" ]]; then
    die "Add scripts/package-cli.sh before dispatching a release."
  fi
fi

{
  echo "version=$version"
  echo "channel=$channel"
  echo "ready=$ready"
} | tee -a "${GITHUB_OUTPUT:-/dev/null}"
