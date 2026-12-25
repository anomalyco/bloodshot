#!/usr/bin/env bash
# stage-npm.sh <version> <out-dir>: downloads the published stable release's
# macOS arm64 and Linux x64 tarballs from the Release service, verifies each
# digest and size against the stable manifest, extracts the bloodshot binary,
# and packs the npm tarballs with package-npm.sh. No secrets.
. "$(dirname "$0")/lib.sh"

version=${1:?Usage: stage-npm.sh <version> <out-dir>}
out=$(posix "${2:?Usage: stage-npm.sh <version> <out-dir>}")
release=${RELEASE:-https://anoma.ly/release}
release=${release%/}
[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || die "npm publishes stable versions only, got $version"

temporary=$(mktemp -d)
trap 'rm -rf "$temporary"' EXIT HUP INT TERM
manifest="$temporary/stable.json"
curl -fsS --retry 3 --max-time 60 "$release/bloodshot/cli/stable.json" -o "$manifest" \
  || die "Could not download the stable release manifest."
[ "$(jq -r '"\(.schema) \(.app) \(.artifact) \(.channel)"' "$manifest")" = "1 bloodshot cli stable" ] \
  || die "The release manifest is not Bloodshot cli stable."
got=$(jq -er .release.version "$manifest")
[ "$got" = "$version" ] || die "Stable manifest serves $got, not $version."
host=${release%/release}
target_field() {
  jq -er --arg target "$1" --arg field "$2" '.release.targets[$target][$field]' "$manifest"
}

mkdir -p "$temporary/bins" "$out"
for mapping in "macos-arm64=darwin-arm64" "linux-x64=linux-x64"; do
  target=${mapping%%=*}
  platform=${mapping#*=}
  jq -e --arg target "$target" '.release.targets[$target]' "$manifest" > /dev/null \
    || die "Bloodshot $version has no $target target."
  path=$(target_field "$target" url)
  sha=$(target_field "$target" sha256)
  size=$(target_field "$target" size)
  [[ "$path" =~ ^/release/bloodshot/files/[0-9a-f]{64}/[A-Za-z0-9._-]+$ ]] \
    || die "Unexpected $target URL $path."
  [[ "$sha" =~ ^[0-9a-f]{64}$ ]] || die "Invalid $target sha256."
  [[ "$size" =~ ^[1-9][0-9]*$ ]] || die "Invalid $target size."

  archive="$temporary/bloodshot-$version-$target.tar.gz"
  curl -fsSL --retry 3 --max-time 300 "$host$path" -o "$archive" \
    || die "Could not download Bloodshot $version $target."
  [ "$(wc -c < "$archive" | tr -d ' ')" = "$size" ] \
    || die "$target archive size does not match the manifest."
  [ "$(sha256 "$archive" | cut -c1-64)" = "$sha" ] \
    || die "$target archive SHA-256 does not match the manifest."

  extract="$temporary/extract-$platform"
  mkdir -p "$extract"
  tar -xzf "$archive" -C "$extract" bloodshot || die "$target archive lacks bloodshot."
  [ -f "$extract/bloodshot" ] && [ ! -L "$extract/bloodshot" ] \
    || die "$target bloodshot is not a regular file."
  cp "$extract/bloodshot" "$temporary/bins/$platform"
  chmod 755 "$temporary/bins/$platform"
done

bash "$(dirname "$0")/package-npm.sh" "$version" "$temporary/bins" "$out"
