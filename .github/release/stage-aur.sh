#!/usr/bin/env bash
# stage-aur.sh <version> <out-dir>: renders bloodshot-bin's PKGBUILD and
# .SRCINFO from the published stable manifest, installing the release tarball's
# bundled FFmpeg 8 shared libraries via DT_RUNPATH (no LD_LIBRARY_PATH wrapper).
# shellcheck source=.github/release/lib.sh
. "$(dirname "$0")/lib.sh"

version=${1:?Usage: $0 <version> <out-dir>}
out=${2:?Usage: $0 <version> <out-dir>}
sha=${EXPECTED_LINUX_SHA:?Set EXPECTED_LINUX_SHA to the signed Linux tarball SHA-256}
require_version "$version"
require_sha256 EXPECTED_LINUX_SHA "$sha"
release=${RELEASE:-https://anoma.ly/release}
temporary=$(mktemp -d)
trap 'rm -rf "$temporary"' EXIT
manifest="$temporary/manifest.json"
curl -fsS --retry 3 --max-time 60 "$release/bloodshot/cli/stable.json" -o "$manifest"
jq -e --arg v "$version" '.release.version == $v' "$manifest" >/dev/null || {
  got=$(jq -r '.release.version // empty' "$manifest")
  die "Stable manifest serves ${got:-unknown}, not $version."
}
verify_manifest_target "$manifest" "$version" linux-x64 "$sha"
url="https://anoma.ly/release/bloodshot/files/${sha}/bloodshot-${version}-linux-x64.tar.gz"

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
cat > "$out/.SRCINFO" <<EOF
pkgbase = bloodshot-bin
	pkgdesc = Code-first GPU motion graphics and film studio
	pkgver = $version
	pkgrel = 1
	url = https://github.com/anomalyco/bloodshot
	arch = x86_64
	license = MIT
	license = LGPL-3.0-or-later
	depends = cairo
	depends = fontconfig
	depends = freetype2
	depends = fribidi
	depends = glu
	depends = harfbuzz
	depends = libexif
	depends = libgcc
	depends = libpng
	depends = libxcb
	depends = libxkbcommon
	depends = wayland
	depends = zlib
	provides = bloodshot
	conflicts = bloodshot
	options = !debug
	options = !strip
	source_x86_64 = bloodshot-$version-linux-x64.tar.gz::$url
	sha256sums_x86_64 = $sha

pkgname = bloodshot-bin
EOF
