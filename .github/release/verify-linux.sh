#!/usr/bin/env bash
# verify-linux.sh <out-dir>: checks the signed Linux tarball, its SHA-256 and
# ed25519 signature, and that the archive contains exactly the expected files.
. "$(dirname "$0")/lib.sh"

dir=$(posix "${1:?Usage: $0 <out-dir>}")
release=$(cd "$(dirname "$0")" && pwd)
: "${BLOODSHOT_VERSION:?Set BLOODSHOT_VERSION}"
tarball="$dir/bloodshot-$BLOODSHOT_VERSION-linux-x64.tar.gz"
sig="$tarball.sig"
[ -f "$tarball" ] || die "Missing $tarball"
[ -f "$sig" ] || die "Missing $sig"
(cd "$dir" && sha256 -c "$(basename "$tarball").sha256")
[ "$(wc -c < "$sig" | tr -d ' ')" = 64 ] || die "Linux signature is not 64 bytes."
sha=$(sha256 "$tarball" | cut -c1-64)
temporary=$(mktemp -d)
trap 'rm -rf "$temporary"' EXIT
printf 'anomaly.bloodshot.linux-artifact.v1\n%s\n' "$sha" > "$temporary/message"
openssl pkeyutl -verify -rawin -pubin -inkey "$release/linux-signing.pub" \
  -in "$temporary/message" -sigfile "$sig" >/dev/null || die "Linux tarball signature did not verify."
list="$temporary/list"
tar -tzf "$tarball" > "$list"
grep -qx 'bloodshot' "$list" || die "Linux tarball lacks the bloodshot binary."
grep -qx 'LICENSE' "$list" || die "Linux tarball lacks LICENSE."
if grep -Ev '^(bloodshot|LICENSE|THIRD-PARTY-NOTICES\.md)$' "$list" | grep -q .; then
  die "Linux tarball contains unexpected files."
fi
tar -xzf "$tarball" -C "$temporary" bloodshot
[ -f "$temporary/bloodshot" ] && [ ! -L "$temporary/bloodshot" ] || die "Extracted bloodshot is not a regular file."
[ -x "$temporary/bloodshot" ] || die "Extracted bloodshot is not executable."
echo "Verified Linux tarball $sha."
