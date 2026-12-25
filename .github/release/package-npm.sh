#!/usr/bin/env bash
# package-npm.sh <version> <binary-dir> <out-dir>: packs the platform packages
# (@anomaly/bloodshot-linux-x64 and @anomaly/bloodshot-darwin-arm64) and the
# @anomaly/bloodshot wrapper as .tgz files from release binaries named
# linux-x64 and darwin-arm64 in <binary-dir>. Stable versions only; no install
# scripts.
. "$(dirname "$0")/lib.sh"

version=${1:?Usage: package-npm.sh <version> <binary-dir> <out-dir>}
bins=$(posix "${2:?Usage: package-npm.sh <version> <binary-dir> <out-dir>}")
out=$(posix "${3:?Usage: package-npm.sh <version> <binary-dir> <out-dir>}")
root=$(CDPATH='' cd -P "$(dirname "$0")/../.." && pwd)
[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || die "npm publishes stable versions only, got $version"

for source in LICENSE README.md THIRD-PARTY-NOTICES.md scripts/npm-bin.sh; do
  [ -f "$root/$source" ] || die "Missing $root/$source"
done
for platform in linux-x64 darwin-arm64; do
  [ -f "$bins/$platform" ] && [ ! -L "$bins/$platform" ] || die "Missing binary $bins/$platform"
done

check_binary() {
  local file=$1 platform=$2 magic machine
  magic=$(od -An -tx1 -N4 "$file" 2>/dev/null | tr -d ' \t\r\n' || true)
  case "$platform" in
    linux-x64)
      machine=$(od -An -tx1 -j18 -N2 "$file" 2>/dev/null | tr -d ' \t\r\n' || true)
      [ "$magic" = 7f454c46 ] && [ "$machine" = 3e00 ] || die "$file is not an x86_64 ELF binary"
      ;;
    darwin-arm64)
      machine=$(od -An -tx1 -j4 -N4 "$file" 2>/dev/null | tr -d ' \t\r\n' || true)
      [ "$magic" = cffaedfe ] && [ "$machine" = 0c000001 ] || die "$file is not an arm64 Mach-O binary"
      ;;
  esac
}
check_binary "$bins/linux-x64" linux-x64
check_binary "$bins/darwin-arm64" darwin-arm64

mkdir -p "$out"
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT HUP INT TERM

pack_platform() {
  local platform=$1 os=$2 cpu=$3 folder="$stage/$1"
  mkdir -p "$folder"
  jq -n --arg name "@anomaly/bloodshot-$platform" --arg version "$version" \
    --arg description "Bloodshot CLI for $platform" --arg os "$os" --arg cpu "$cpu" '
    {name: $name, version: $version, description: $description, license: "MIT",
     repository: {type: "git", url: "git+https://github.com/anomalyco/bloodshot.git"},
     os: [$os], cpu: [$cpu], publishConfig: {access: "public"}}
  ' > "$folder/package.json"
  cp "$bins/$platform" "$folder/bloodshot"
  chmod 755 "$folder/bloodshot"
  cp "$root/LICENSE" "$folder/LICENSE"
  cp "$root/THIRD-PARTY-NOTICES.md" "$folder/THIRD-PARTY-NOTICES.md"
  (cd "$folder" && npm pack --quiet --ignore-scripts --pack-destination "$out" > /dev/null)
}
pack_platform linux-x64 linux x64
pack_platform darwin-arm64 darwin arm64

wrapper="$stage/bloodshot"
mkdir -p "$wrapper/bin"
jq -n --arg version "$version" --arg linux "@anomaly/bloodshot-linux-x64" \
  --arg darwin "@anomaly/bloodshot-darwin-arm64" '
  {name: "@anomaly/bloodshot", version: $version,
   description: "Code-first GPU motion graphics and film studio", license: "MIT",
   repository: {type: "git", url: "git+https://github.com/anomalyco/bloodshot.git"},
   bin: {bloodshot: "bin/bloodshot"},
   optionalDependencies: {($linux): $version, ($darwin): $version},
   publishConfig: {access: "public"}}
' > "$wrapper/package.json"
cp "$root/scripts/npm-bin.sh" "$wrapper/bin/bloodshot"
chmod 755 "$wrapper/bin/bloodshot"
cp "$root/LICENSE" "$wrapper/LICENSE"
cp "$root/README.md" "$wrapper/README.md"
(cd "$wrapper" && npm pack --quiet --ignore-scripts --pack-destination "$out" > /dev/null)

for expected in "anomaly-bloodshot-$version.tgz" \
  "anomaly-bloodshot-linux-x64-$version.tgz" \
  "anomaly-bloodshot-darwin-arm64-$version.tgz"; do
  [ -f "$out/$expected" ] || die "npm pack did not produce $expected"
done
