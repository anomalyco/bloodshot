#!/usr/bin/env bash
# Publishes Bloodshot to the Anomaly release service through the pinned shared
# client (https://anoma.ly/release/client.sh). Runs only in Release workflow
# jobs with id-token: write and the release environment.
#
#   release-service.sh publish <dist> <notes-url>
#   release-service.sh distribution <kind> <version>
#
# RELEASE is https://anoma.ly/release; BLOODSHOT_VERSION is the version;
# BLOODSHOT_RELEASE_CHANNEL is the release channel (default stable).
set -euo pipefail
. "$(dirname "$0")/lib.sh"

: "${RELEASE:?Set RELEASE to the release service origin}"
: "${BLOODSHOT_VERSION:?Set BLOODSHOT_VERSION}"
channel=${BLOODSHOT_RELEASE_CHANNEL:-stable}
case "$RELEASE" in
  https://anoma.ly/release) ;;
  *) die "RELEASE must be https://anoma.ly/release." ;;
esac

temporary=$(mktemp -d)
trap 'rm -rf "$temporary"' EXIT HUP INT TERM
client="$temporary/client.sh"
curl -fsS --retry 3 --max-time 60 "$RELEASE/client.sh" -o "$client"
echo '1bd87dd8ee6249d7d2ace5c407edd79b9e5d667814eae4b508d5b28c355c630c  '"$client" | sha256sum -c - >/dev/null
client_run() { RELEASE=$RELEASE bash "$client" "$@"; }

distributions='[
  {"kind": "aur", "package": "bloodshot-bin", "command": "yay -Syu bloodshot-bin"},
  {"kind": "brew", "formula": "anomalyco/tap/bloodshot", "command": "brew upgrade anomalyco/tap/bloodshot"},
  {"kind": "npm", "package": "@anomaly/bloodshot", "command": "npm install -g @anomaly/bloodshot@latest"}
]'

publish() {
  dist=$1
  notes_url=$2
  version=$BLOODSHOT_VERSION
  set --
  for entry in \
    "macos-arm64=bloodshot-$version-macos-arm64.tar.gz=bloodshot-$version-macos-arm64.tar.gz" \
    "linux-x64=bloodshot-$version-linux-x64.tar.gz=bloodshot-$version-linux-x64.tar.gz" \
    "linux-x64-sig=bloodshot-$version-linux-x64.tar.gz.sig=bloodshot-$version-linux-x64.tar.gz.sig" \
    "install=install.sh=install.sh"
  do
    target=${entry%%=*}
    rest=${entry#*=}
    local_name=${rest%%=*}
    name=${rest#*=}
    [ -f "$dist/$local_name" ] || die "Missing release file $dist/$local_name for target $target."
    set -- "$@" --target "$target=$dist/$local_name=$name"
  done
  jq -n --arg channel "$channel" --arg version "$version" --arg notes_url "$notes_url" \
    --argjson distributions "$distributions" \
    '{channel: $channel, version: $version, notes_url: $notes_url,
      distributions: ([{kind: "direct"}] + $distributions)}' > "$temporary/release.json"
  client_run publish --app bloodshot --artifact cli --release "$temporary/release.json" \
    --out "$dist/manifest.json" --verify-downloads "$@"
}

distribution() {
  entry=$(printf '%s' "$distributions" | jq -ec --arg kind "$1" --arg version "$2" \
    'map(select(.kind == $kind))[0] // error("unknown distribution \($kind)") | . + {version: $version}')
  client_run distribution --app bloodshot --artifact cli --channel "$channel" --entry "$entry"
}

case "${1:-}" in
  publish)
    [ $# -eq 3 ] || die "Usage: $0 publish <dist> <notes-url>"
    publish "$2" "$3"
    ;;
  distribution)
    [ $# -eq 3 ] || die "Usage: $0 distribution <kind> <version>"
    distribution "$2" "$3"
    ;;
  *)
    die "Usage: $0 publish <dist> <notes-url> | distribution <kind> <version>"
    ;;
esac
