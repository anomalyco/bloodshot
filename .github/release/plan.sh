#!/usr/bin/env bash
# plan.sh: resolves the release version, channel, tag and notes URL from the
# event and ref alone, writing them to $GITHUB_OUTPUT.
#
#   dev    push to dev (or dispatch): 0.0.0-dev-<run> on the dev channel
#   check  dispatch from dev: build, sign and verify, publish nowhere; its tag
#          job pushes and deletes a throwaway v0.0.0-test-<run> tag
#   stable dispatch from dev with bump patch|minor|major: the next vX.Y.Z tag
#          on the stable channel; tags are created only after publishing.
#
# Environment: EVENT, REF_NAME, CHANNEL, BUMP, SHA, GITHUB_SHA, GH_TOKEN.
. "$(dirname "$0")/lib.sh"

[ -n "${SHA:-}" ] && [ "$SHA" = "${GITHUB_SHA:-}" ] || die "The checked-out commit $SHA is not this run's commit ${GITHUB_SHA:-}."

case "$CHANNEL" in
  stable)
    if [ "$EVENT" != workflow_dispatch ] || [ "$REF_NAME" != dev ]; then
      die "Stable releases are dispatched from dev."
    fi
    tags=$(git tag --list 'v*' --sort=-version:refname)
    last=$(awk '/^v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$/ {print; exit}' <<<"$tags")
    if [ -z "$last" ]; then
      version="0.1.0"
    else
      IFS=. read -r major minor patch <<<"${last#v}"
      case "${BUMP:-patch}" in
        patch) version="$major.$minor.$((patch + 1))" ;;
        minor) version="$major.$((minor + 1)).0" ;;
        major) version="$((major + 1)).0.0" ;;
        *) die "Invalid bump: ${BUMP:-}" ;;
      esac
    fi
    tag="v$version"
    if [ -n "$(git tag --list "$tag")" ]; then
      die "$tag already exists; raise the bump or release from a commit without that tag."
    fi
    mode=$(git ls-tree --format='%(objectmode) %(objecttype)' "$SHA" -- "changelog/$version.md")
    [ "$mode" = "100644 blob" ] || die "Add release notes at changelog/$version.md (a regular file) before releasing $version."
    release_channel=stable release_version=$version
    notes="https://github.com/$GITHUB_REPOSITORY/releases/tag/$tag"
    ;;
  dev | check)
    [ "$REF_NAME" = dev ] || die "The $CHANNEL channel runs from dev, not $REF_NAME."
    [[ "${GITHUB_RUN_NUMBER:-}" =~ ^[1-9][0-9]*$ ]] || die "Invalid GITHUB_RUN_NUMBER"
    release_channel=dev release_version="0.0.0-dev-$GITHUB_RUN_NUMBER"
    version=$release_version
    tag=""
    notes="https://github.com/$GITHUB_REPOSITORY/commit/$SHA"
    if [ "$CHANNEL" = check ]; then
      tag="v0.0.0-test-$GITHUB_RUN_NUMBER"
    fi
    ;;
  *)
    die "Invalid release channel: $CHANNEL"
    ;;
esac

{
  echo "version=$version"
  echo "channel=$CHANNEL"
  echo "service=https://anoma.ly/release"
  echo "tag=$tag"
  echo "notes-url=$notes"
  echo "release-channel=$release_channel"
  echo "release-version=$release_version"
} | tee -a "${GITHUB_OUTPUT:-/dev/null}"
echo "Releasing Bloodshot $release_version ($release_channel) from $SHA." >> "${GITHUB_STEP_SUMMARY:-/dev/null}"
