#!/usr/bin/env bash
# verify-linux.sh <out-dir>: checks the signed Linux tarball, its SHA-256 and
# ed25519 signature, that the archive contains strictly the expected regular
# files, and that bundled FFmpeg libraries resolve via relative DT_RUNPATH.
# shellcheck source=.github/release/lib.sh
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

ffmpeg_libs=(
  libavcodec.so.62
  libavformat.so.62
  libavutil.so.60
  libswresample.so.6
  libswscale.so.9
)
expected=(
  bloodshot
  "${ffmpeg_libs[@]/#/lib/}"
  LICENSE
  THIRD-PARTY-NOTICES.md
  FFmpeg-LICENSE.txt
)

list="$temporary/list"
tar -tzf "$tarball" > "$list"
printf '%s\n' "${expected[@]}" | LC_ALL=C sort > "$temporary/expected"
LC_ALL=C sort "$list" > "$temporary/actual"
cmp -s "$temporary/expected" "$temporary/actual" || die "Linux tarball entries do not match the expected allowlist."

tar -tvzf "$tarball" > "$temporary/verbose"
if grep -qEv '^-' "$temporary/verbose"; then
  die "Linux tarball contains non-regular entries (symlinks, links, or directories)."
fi

extract="$temporary/extract"
mkdir -p "$extract"
tar --no-same-owner --no-same-permissions -xzf "$tarball" -C "$extract"
[ -d "$extract/lib" ] && [ ! -L "$extract/lib" ] || die "Extracted lib is not a regular directory."
for entry in "${expected[@]}"; do
  [ -f "$extract/$entry" ] && [ ! -L "$extract/$entry" ] || die "Extracted $entry is not a regular file."
done
[ -x "$extract/bloodshot" ] || die "Extracted bloodshot is not executable."
for lib in "${ffmpeg_libs[@]}"; do
  [ -x "$extract/lib/$lib" ] || die "Extracted lib/$lib is not executable."
done

check_runpath() {
  local elf=$1 want=$2 dyn runpath
  dyn=$(readelf -d "$elf") || die "Could not inspect dynamic section of $elf."
  if grep -q '(RPATH)' <<< "$dyn"; then
    die "$elf has DT_RPATH instead of DT_RUNPATH."
  fi
  runpath=$(printf '%s\n' "$dyn" | sed -n 's/.*(RUNPATH).*Library runpath: \[\(.*\)\]/\1/p')
  case "$runpath" in
    */usr/local/lib*) die "$elf retains /usr/local/lib in DT_RUNPATH ($runpath)." ;;
  esac
  [ "$runpath" = "$want" ] || die "$elf has DT_RUNPATH '$runpath', expected '$want'."
}

# shellcheck disable=SC2016
check_runpath "$extract/bloodshot" '$ORIGIN/lib:$ORIGIN/../lib/bloodshot'
bin_dyn=$(readelf -d "$extract/bloodshot") || die "Could not inspect dynamic section of bloodshot."
if grep -q '(NEEDED).*\[libwgpu_native\.so' <<< "$bin_dyn"; then
  die "bloodshot dynamically links libwgpu_native.so instead of static libwgpu_native.a."
fi
if grep -qE '\(NEEDED\).*\[lib(GLU|exif)\.so' <<< "$bin_dyn"; then
  die "bloodshot dynamically links libGLU or libexif, which many machines don't have."
fi
for lib in "${ffmpeg_libs[@]}"; do
  # shellcheck disable=SC2016
  check_runpath "$extract/lib/$lib" '$ORIGIN'
done

extract_real=$(cd "$extract" && pwd -P)
ldd_out=$(env -u LD_LIBRARY_PATH ldd "$extract_real/bloodshot") || die "ldd failed on extracted bloodshot."
for lib in "${ffmpeg_libs[@]}"; do
  resolved=$(printf '%s\n' "$ldd_out" | awk -v lib="$lib" '$1 == lib && $2 == "=>" { print $3 }')
  [ "$resolved" = "$extract_real/lib/$lib" ] ||
    die "$lib resolved to '${resolved:-missing}', expected '$extract_real/lib/$lib'."
done

echo "Verified Linux tarball $sha."
