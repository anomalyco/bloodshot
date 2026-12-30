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
for file in "${files[@]}"; do [ -f "$dir/$file" ] || die "The staged package lacks $file."; done
[ "$(find "$dir" -type f | wc -l | tr -d ' ')" = "${#files[@]}" ] || die "The staged package has unexpected files."
version=$(sed -n 's/^pkgver=//p' "$dir/PKGBUILD")
paste <(sed -n 's/^\tsource_[a-z0-9_]* = [^:]*::\(.*\)$/\1/p' "$dir/.SRCINFO") \
  <(sed -n 's/^\tsha256sums_[a-z0-9_]* = //p' "$dir/.SRCINFO") > "$temporary/sources"
[ "$(wc -l < "$temporary/sources")" -eq 1 ] || die "Expected one architecture source in .SRCINFO."
checked=0
while IFS=$'\t' read -r url sum; do
  [[ "$url" =~ ^https://anoma\.ly/release/bloodshot/files/[0-9a-f]{64}/bloodshot-[0-9]+\.[0-9]+\.[0-9]+-linux-x64\.tar\.gz$ ]] ||
    die "Unexpected source $url."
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
