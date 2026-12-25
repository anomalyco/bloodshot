#!/usr/bin/env bash
. "$(dirname "$0")/lib.sh"

: "${BLOODSHOT_CHANNEL:?}" "${BLOODSHOT_VERSION:?}" "${MACOS_TARBALL:?}"

client="$RUNNER_TEMP/client.sh"
curl -fsS --retry 3 --max-time 60 https://anoma.ly/release/client.sh -o "$client"
echo "1bd87dd8ee6249d7d2ace5c407edd79b9e5d667814eae4b508d5b28c355c630c  $client" | sha256sum -c -

notes_url="https://github.com/${GITHUB_REPOSITORY}/commit/${GITHUB_SHA}"
jq -n \
  --arg channel "$BLOODSHOT_CHANNEL" \
  --arg version "$BLOODSHOT_VERSION" \
  --arg notes_url "$notes_url" \
  '{channel:$channel, version:$version, notes_url:$notes_url, distributions:[{kind:"direct"}]}' \
  > "$RUNNER_TEMP/release.json"

bash "$client" publish \
  --app bloodshot \
  --artifact cli \
  --release "$RUNNER_TEMP/release.json" \
  --target "macos-arm64=$MACOS_TARBALL" \
  --verify-downloads
