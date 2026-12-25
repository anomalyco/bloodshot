#!/usr/bin/env bash
. "$(dirname "$0")/lib.sh"

bin=${1:?}
out_dir=${2:?}
: "${BLOODSHOT_VERSION:?}" "${BLOODSHOT_KEYCHAIN:?}" "${BLOODSHOT_SIGNING_IDENTITY:?}" "${BLOODSHOT_NOTARY_KEY:?}" "${BLOODSHOT_NOTARY_KEY_ID:?}" "${BLOODSHOT_NOTARY_ISSUER:?}"

update_req="$(< "$(dirname "$0")/update-requirement.txt")"
[[ -n "$update_req" ]] || die "update-requirement.txt is empty."
/usr/bin/csreq -r "=$update_req" -t >/dev/null

stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT
cp "$bin" "$stage/bloodshot"
chmod 755 "$stage/bloodshot"

codesign --force --sign "$BLOODSHOT_SIGNING_IDENTITY" --keychain "$BLOODSHOT_KEYCHAIN" \
  --identifier ly.anoma.bloodshot --options runtime --timestamp "$stage/bloodshot"
codesign --verify --strict "$stage/bloodshot"

ditto -c -k --keepParent "$stage/bloodshot" "$stage/bloodshot.zip"
xcrun notarytool submit "$stage/bloodshot.zip" --wait \
  --key "$BLOODSHOT_NOTARY_KEY" --key-id "$BLOODSHOT_NOTARY_KEY_ID" --issuer "$BLOODSHOT_NOTARY_ISSUER" \
  --output-format json | jq -e '.status == "Accepted"'

codesign --verify --strict --check-notarization -R="$update_req" "$stage/bloodshot"

mkdir -p "$out_dir"
tarball="$out_dir/bloodshot-${BLOODSHOT_VERSION}-macos-arm64.tar.gz"
tar -C "$stage" -czf "$tarball" bloodshot
(cd "$out_dir" && shasum -a 256 "$(basename "$tarball")" > "$(basename "$tarball").sha256")
