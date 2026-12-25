#!/usr/bin/env bash
# sign-linux.sh <tarball> <out-dir>: signs a Linux release tarball with
# Anomaly's Bloodshot ed25519 release key (BLOODSHOT_RELEASE_SIGNING_KEY) and
# writes <out-dir>/<name>.sig (64 raw bytes). The signed message is
#   "anomaly.bloodshot.linux-artifact.v1\n<sha256 of the tarball>\n"
# Verified against linux-signing.pub before publishing.
. "$(dirname "$0")/lib.sh"

tarball=$(posix "${1:?Usage: $0 <tarball> <out-dir>}")
out_dir=${2:?Usage: $0 <tarball> <out-dir>}
release=$(cd "$(dirname "$0")" && pwd)
: "${BLOODSHOT_RELEASE_SIGNING_KEY:?Set BLOODSHOT_RELEASE_SIGNING_KEY}"
: "${BLOODSHOT_VERSION:?Set BLOODSHOT_VERSION}"
[ -f "$tarball" ] || die "Missing Linux tarball $tarball"
expected="bloodshot-$BLOODSHOT_VERSION-linux-x64.tar.gz"
[ "$(basename "$tarball")" = "$expected" ] || die "Expected $expected, got $(basename "$tarball")."

temporary=$(mktemp -d)
trap 'rm -rf "$temporary"' EXIT
(umask 077 && printf '%s\n' "$BLOODSHOT_RELEASE_SIGNING_KEY" > "$temporary/key.pem")
sha=$(sha256 "$tarball" | cut -c1-64)
printf 'anomaly.bloodshot.linux-artifact.v1\n%s\n' "$sha" > "$temporary/message"
mkdir -p "$out_dir"
cp "$tarball" "$out_dir/$expected"
openssl pkeyutl -sign -rawin -inkey "$temporary/key.pem" -in "$temporary/message" -out "$out_dir/$expected.sig" ||
  die "Could not sign $expected."
[ "$(wc -c < "$out_dir/$expected.sig" | tr -d ' ')" = 64 ] || die "The signature of $expected is not 64 bytes."
openssl pkeyutl -verify -rawin -pubin -inkey "$release/linux-signing.pub" \
  -in "$temporary/message" -sigfile "$out_dir/$expected.sig" >/dev/null ||
  die "BLOODSHOT_RELEASE_SIGNING_KEY does not match linux-signing.pub."
(cd "$out_dir" && sha256 "$expected" > "$expected.sha256")
echo "Signed $expected ($sha)."
