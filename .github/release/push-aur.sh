#!/usr/bin/env bash
# push-aur.sh <dir> | check: pushes the staged bloodshot-bin package
# (PKGBUILD and .SRCINFO staged in a job without secrets) to the AUR with
# AUR_SSH_KEY, or with check confirms the AUR accepts the key.
. "$(dirname "$0")/lib.sh"

package=bloodshot-bin
files=(PKGBUILD .SRCINFO)
ffurl="https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/autobuild-2026-11-30-12-45/ffmpeg-n8.1.3-1018-g945159fc5b-linux64-gpl-shared-8.1.tar.xz"
ffsha="e74164b65c9ea1487ace76af2c1ff7b3b1476bd4d62bd584b0fd986e0a8f3222"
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
[ "$(wc -l < "$temporary/sources")" -eq 2 ] || die "Expected two architecture sources in .SRCINFO."
checked=0
while IFS=$'\t' read -r url sum; do
  if [ "$url" = "$ffurl" ]; then
    [ "$sum" = "$ffsha" ] || die "Unexpected FFmpeg source checksum."
  else
    [[ "$url" =~ ^https://anoma\.ly/release/bloodshot/files/[0-9a-f]{64}/bloodshot-[0-9]+\.[0-9]+\.[0-9]+-linux-x64\.tar\.gz$ ]] ||
      die "Unexpected source $url."
    [ "$(curl -fsSL --retry 3 "$url" | sha256 - | cut -c1-64)" = "$sum" ] || die "$url does not serve $sum."
  fi
  checked=$((checked + 1))
done < "$temporary/sources"
[ "$checked" -eq 2 ] || die "Expected two architecture sources."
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
