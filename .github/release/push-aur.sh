#!/usr/bin/env bash
# push-aur.sh <dir> | check: pushes the staged bloodshot-bin package
# (PKGBUILD and .SRCINFO staged in a job without secrets) to the AUR with
# AUR_SSH_KEY, or with check confirms the AUR accepts the key.
# shellcheck source=.github/release/lib.sh
. "$(dirname "$0")/lib.sh"

package=bloodshot-bin
files=(PKGBUILD .SRCINFO)
: "${AUR_SSH_KEY:?Set AUR_SSH_KEY to the AUR SSH private key}"
temporary=$(mktemp -d)
trap 'rm -rf "$temporary"' EXIT
(umask 077 && printf '%s\n' "$AUR_SSH_KEY" > "$temporary/key")
echo 'aur.archlinux.org ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIEuBKrPzbawxA/k2g6NcyV5jmqwJ2s+zpgZGZ7tpLIcN' > "$temporary/known_hosts"
export GIT_SSH_COMMAND="ssh -i $temporary/key -o IdentitiesOnly=yes -o UserKnownHostsFile=$temporary/known_hosts -o StrictHostKeyChecking=yes"

if [ "${1:-}" = check ]; then
  $GIT_SSH_COMMAND aur@aur.archlinux.org list-repos
  exit 0
fi
dir=$(posix "${1:?Usage: push-aur.sh <dir> | check}")
expected_version=${EXPECTED_VERSION:?Set EXPECTED_VERSION to the release version}
expected_sha=${EXPECTED_LINUX_SHA:?Set EXPECTED_LINUX_SHA to the signed Linux tarball SHA-256}
require_version "$expected_version"
require_sha256 EXPECTED_LINUX_SHA "$expected_sha"
[ -d "$dir" ] && [ ! -L "$dir" ] || die "The staged package directory must be a regular directory."
for file in "${files[@]}"; do
  [ -f "$dir/$file" ] && [ ! -L "$dir/$file" ] || die "The staged package lacks regular file $file."
done
[ "$(find "$dir" -mindepth 1 | wc -l | tr -d ' ')" = "${#files[@]}" ] || die "The staged package has unexpected entries."
version=$(sed -n 's/^pkgver=//p' "$dir/PKGBUILD")
[ "$version" = "$expected_version" ] || die "PKGBUILD version '$version' does not match expected $expected_version."
expected_url="https://anoma.ly/release/bloodshot/files/${expected_sha}/bloodshot-${expected_version}-linux-x64.tar.gz"
paste <(sed -n 's/^\tsource_[a-z0-9_]* = [^:]*::\(.*\)$/\1/p' "$dir/.SRCINFO") \
  <(sed -n 's/^\tsha256sums_[a-z0-9_]* = //p' "$dir/.SRCINFO") > "$temporary/sources"
[ "$(wc -l < "$temporary/sources")" -eq 1 ] || die "Expected one architecture source in .SRCINFO."
checked=0
while IFS=$'\t' read -r url sum; do
  [ "$url" = "$expected_url" ] || die "Unexpected source $url."
  [ "$sum" = "$expected_sha" ] || die "Source digest $sum does not match expected $expected_sha."
  [ "$(curl -fsSL --retry 3 "$url" | sha256 - | cut -c1-64)" = "$sum" ] || die "$url does not serve $sum."
  checked=$((checked + 1))
done < "$temporary/sources"
[ "$checked" -eq 1 ] || die "Expected one architecture source."
git clone -q "ssh://aur@aur.archlinux.org/$package.git" "$temporary/aur"
for file in "${files[@]}"; do cp "$dir/$file" "$temporary/aur/$file"; done
cd "$temporary/aur"
git add "${files[@]}"
if git diff --cached --quiet; then
  echo "The AUR already has $package $version." >&2
  exit 0
fi
git -c user.name='Bloodshot release' -c user.email='bloodshot@anoma.ly' commit -qm "Update to $version"
git push -q origin HEAD:master
echo "https://aur.archlinux.org/packages/$package"
