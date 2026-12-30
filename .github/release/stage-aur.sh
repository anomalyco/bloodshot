#!/usr/bin/env bash
# stage-aur.sh <version> <out-dir>: renders bloodshot-bin's PKGBUILD and
# .SRCINFO from the published stable manifest, installing the release tarball's
# bundled FFmpeg 8 shared libraries via DT_RUNPATH (no LD_LIBRARY_PATH wrapper).
# shellcheck source=.github/release/lib.sh
. "$(dirname "$0")/lib.sh"

version=${1:?Usage: $0 <version> <out-dir>}
out=${2:?Usage: $0 <version> <out-dir>}
release=${RELEASE:-https://anoma.ly/release}
temporary=$(mktemp -d)
trap 'rm -rf "$temporary"' EXIT
manifest="$temporary/manifest.json"
curl -fsS --retry 3 --max-time 60 "$release/bloodshot/cli/stable.json" -o "$manifest"
got=$(jq -er .release.version "$manifest")
[ "$got" = "$version" ] || die "Stable manifest serves $got, not $version."
jq -e '.release.targets["linux-x64"]' "$manifest" >/dev/null || die "Bloodshot $version has no linux-x64 target."
url="https://anoma.ly$(jq -er '.release.targets["linux-x64"].url' "$manifest")"
sha=$(jq -er '.release.targets["linux-x64"].sha256' "$manifest")

mkdir -p "$out"
cat > "$out/PKGBUILD" <<EOF
# Maintainer: Anomaly <releases@anoma.ly>
pkgname=bloodshot-bin
pkgver=$version
pkgrel=1
pkgdesc="Code-first GPU motion graphics and film studio"
arch=('x86_64')
url="https://github.com/anomalyco/bloodshot"
license=('MIT' 'LGPL-3.0-or-later')
provides=('bloodshot')
conflicts=('bloodshot')
depends=('cairo' 'fontconfig' 'freetype2' 'fribidi' 'glu' 'harfbuzz' 'libexif' 'libgcc' 'libpng' 'libxcb' 'libxkbcommon' 'wayland' 'zlib')
options=('!debug' '!strip')
source_x86_64=("bloodshot-$version-linux-x64.tar.gz::$url")
sha256sums_x86_64=('$sha')

package() {
  install -Dm755 "\$srcdir/bloodshot" "\$pkgdir/usr/lib/bloodshot/bloodshot"
  for lib in libavcodec.so.62 libavformat.so.62 libavutil.so.60 libswresample.so.6 libswscale.so.9; do
    install -Dm755 "\$srcdir/lib/\$lib" "\$pkgdir/usr/lib/bloodshot/lib/\$lib"
  done
  install -d "\$pkgdir/usr/bin"
  ln -s /usr/lib/bloodshot/bloodshot "\$pkgdir/usr/bin/bloodshot"
  for doc in LICENSE THIRD-PARTY-NOTICES.md FFmpeg-LICENSE.txt; do
    if [ -f "\$srcdir/\$doc" ]; then
      install -Dm644 "\$srcdir/\$doc" "\$pkgdir/usr/share/licenses/\$pkgname/\$doc"
    fi
  done
}
EOF
(cd "$out" && makepkg --printsrcinfo > .SRCINFO)
