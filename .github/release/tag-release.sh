#!/usr/bin/env bash
# tag-release.sh: pushes lightweight tag BLOODSHOT_RELEASE_TAG at SHA using the
# checkout's GITHUB_TOKEN. Runs after publish succeeds. A rerun accepts an
# existing tag pointing at SHA. A check run (BLOODSHOT_RELEASE_TAG_TEST=1)
# pushes a throwaway tag and deletes it again.
. "$(dirname "$0")/lib.sh"

tag=${BLOODSHOT_RELEASE_TAG:-}
[[ "$tag" =~ ^v[0-9]+\.[0-9]+\.[0-9]+(-test-[0-9]+)?$ ]] || die "Unexpected tag '$tag'."
[ "$(git rev-parse HEAD)" = "${SHA:?}" ] || die "The checkout is not the released commit $SHA."
git() { command git -c core.hooksPath=/dev/null "$@"; }

existing=$(git ls-remote origin "refs/tags/$tag" | cut -f1)
if [ -n "$existing" ]; then
  [ "$existing" = "$SHA" ] || die "Tag $tag already names $existing, not $SHA."
  echo "Tag $tag already names $SHA."
else
  git push -q origin "$SHA:refs/tags/$tag"
  [ "$(git ls-remote origin "refs/tags/$tag" | cut -f1)" = "$SHA" ] || die "Tag $tag did not land."
  echo "Tagged $SHA as $tag."
fi
if [ "${BLOODSHOT_RELEASE_TAG_TEST:-}" = 1 ]; then
  git push -q origin ":refs/tags/$tag"
  [ -z "$(git ls-remote origin "refs/tags/$tag")" ] || die "Could not delete the test tag $tag."
  echo "Deleted the test tag $tag."
fi
