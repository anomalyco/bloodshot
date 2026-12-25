#!/bin/bash
# publish-github-release.sh <dist>: uploads a stable release's files to its
# GitHub release byte for byte and makes it Latest. Runs after tag-release.sh.
#
# Environment: BLOODSHOT_VERSION, BLOODSHOT_RELEASE_COMMIT,
# BLOODSHOT_RELEASE_TAG, BLOODSHOT_RELEASE_SOURCE, GH_TOKEN.
set -euo pipefail

repo=${BLOODSHOT_RELEASE_REPO:-anomalyco/bloodshot}
[ $# -eq 1 ] || { echo "Usage: $0 <dist>" >&2; exit 1; }
dist=$1
version=${BLOODSHOT_VERSION:?Set BLOODSHOT_VERSION}
commit=${BLOODSHOT_RELEASE_COMMIT:?Set BLOODSHOT_RELEASE_COMMIT}
tag=${BLOODSHOT_RELEASE_TAG:?Set BLOODSHOT_RELEASE_TAG}
source=${BLOODSHOT_RELEASE_SOURCE:?Set BLOODSHOT_RELEASE_SOURCE}
printf '%s\n' "$version" | grep -Eq '^[0-9]+\.[0-9]+\.[0-9]+$' || {
  echo "Only a stable X.Y.Z release goes to GitHub, not $version." >&2
  exit 1
}
[ "$tag" = "v$version" ] || { echo "The release tag is $tag, not v$version." >&2; exit 1; }

temporary=$(mktemp -d)
trap 'rm -rf "$temporary"' EXIT HUP INT TERM

assets=$(cd "$dist" && find . -maxdepth 1 -type f \( -name 'bloodshot-*.tar.gz' -o -name 'bloodshot-*.sig' -o -name 'bloodshot-*.sha256' -o -name 'install.sh' \) -printf '%f\n' | sort)
[ -n "$assets" ] || { echo "No release files in $dist." >&2; exit 1; }

mode=$(git -C "$source" ls-tree --format='%(objectmode) %(objecttype)' "$commit" -- "changelog/$version.md")
[ "$mode" = "100644 blob" ] || { echo "Add release notes at changelog/$version.md (a regular file)." >&2; exit 1; }
notes="$temporary/notes.md"
git -C "$source" cat-file blob "$commit:changelog/$version.md" > "$notes"
tagged=$(gh api "repos/$repo/git/ref/tags/$tag" --jq .object.sha)
if [ "$tagged" != "$commit" ]; then
  echo "Tag $tag names $tagged, not $commit." >&2
  exit 1
fi
if ! gh release view "$tag" -R "$repo" --json name >/dev/null 2>&1; then
  gh release create "$tag" -R "$repo" --verify-tag --title "Bloodshot $version" \
    --notes-file "$notes" --latest=true
fi
gh release view "$tag" -R "$repo" --json assets > "$temporary/release.json"
mkdir -p "$temporary/mirror"
for name in $assets; do
  if ! jq -e --arg name "$name" '.assets | any(.name == $name)' "$temporary/release.json" >/dev/null; then
    gh release upload "$tag" "$dist/$name" -R "$repo"
  fi
  gh release download "$tag" -R "$repo" --pattern "$name" --dir "$temporary/mirror" --clobber
  cmp -s "$dist/$name" "$temporary/mirror/$name" || {
    echo "GitHub's $name differs from the release bytes." >&2
    exit 1
  }
  rm -f "$temporary/mirror/$name"
done
echo "https://github.com/$repo/releases/tag/$tag"
