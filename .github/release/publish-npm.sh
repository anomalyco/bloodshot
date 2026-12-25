#!/usr/bin/env bash
# publish-npm.sh <npm-stage dir>: validates the 3 npm tarballs, then publishes
# @anomaly/bloodshot-linux-x64 and @anomaly/bloodshot-darwin-arm64 before the
# @anomaly/bloodshot wrapper via npm OIDC trusted publishing (--provenance).
# Package names, version, contents, publishConfig, optionalDependencies, and
# absence of install scripts are verified directly from each tarball.
. "$(dirname "$0")/lib.sh"

npm_dir=$(posix "${1:?Usage: publish-npm.sh <dir>}")
npm_dir=$(CDPATH='' cd "$npm_dir" && pwd)
: "${BLOODSHOT_VERSION:?Set BLOODSHOT_VERSION}"
[[ "$BLOODSHOT_VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] \
  || die "npm publishes stable versions only, got $BLOODSHOT_VERSION"

platform_names=(
  "@anomaly/bloodshot-linux-x64"
  "@anomaly/bloodshot-darwin-arm64"
)
wrapper_name="@anomaly/bloodshot"
expected=("${platform_names[@]}" "$wrapper_name")

shopt -s nullglob
files=("$npm_dir"/*.tgz)
[ "${#files[@]}" -eq "${#expected[@]}" ] \
  || die "Expected ${#expected[@]} tarballs in $npm_dir, found ${#files[@]}"

list=$(mktemp)
work_root=$(mktemp -d)
trap 'rm -rf "$list" "$work_root"' EXIT
work_root=$(CDPATH='' cd "$work_root" && pwd)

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

for file in "${files[@]}"; do
  name=$(tar -xzOf "$file" package/package.json | jq -r .name)
  printf '%s\n' "${expected[@]}" | grep -qxF -- "$name" || die "Unexpected package $name in $file"
  if cut -f1 "$list" | grep -qxF -- "$name"; then die "Duplicate package $name"; fi

  upto=$(tar -tzf "$file" | grep -v '^package/' || true)
  [ -z "$upto" ] || die "$name tarball contains entries outside package/"
  work=$(mktemp -d "$work_root/package.XXXXXX")
  tar -xzf "$file" -C "$work"
  meta="$work/package/package.json"
  [ -f "$meta" ] && [ ! -L "$meta" ] || die "$name tarball lacks package/package.json"
  entries=$(tar -tzf "$file" | sed -n 's#^package/##p' | grep -v '^$' | grep -v '/$' | sort)
  jq -e --arg name "$name" --arg version "$BLOODSHOT_VERSION" '
    .name == $name and .version == $version and .license == "MIT"
    and .repository == {type: "git", url: "git+https://github.com/anomalyco/bloodshot.git"}
    and .publishConfig == {access: "public"}
    and ((.scripts // {}) | keys | length) == 0
  ' "$meta" > /dev/null || die "$name has unexpected package.json metadata"

  case "$name" in
    @anomaly/bloodshot-linux-x64)
      platform=linux-x64
      jq -e '.os == ["linux"] and .cpu == ["x64"]
        and .bin == null and .optionalDependencies == null and .dependencies == null' \
        "$meta" > /dev/null || die "$name has unexpected platform metadata"
      [ "$entries" = "$(printf '%s\n' LICENSE THIRD-PARTY-NOTICES.md bloodshot package.json | sort)" ] \
        || die "$name tarball has unexpected contents"
      [ -f "$work/package/bloodshot" ] && [ ! -L "$work/package/bloodshot" ] \
        && [ -x "$work/package/bloodshot" ] || die "$name tarball lacks an executable bloodshot"
      check_binary "$work/package/bloodshot" "$platform"
      ;;
    @anomaly/bloodshot-darwin-arm64)
      platform=darwin-arm64
      jq -e '.os == ["darwin"] and .cpu == ["arm64"]
        and .bin == null and .optionalDependencies == null and .dependencies == null' \
        "$meta" > /dev/null || die "$name has unexpected platform metadata"
      [ "$entries" = "$(printf '%s\n' LICENSE THIRD-PARTY-NOTICES.md bloodshot package.json | sort)" ] \
        || die "$name tarball has unexpected contents"
      [ -f "$work/package/bloodshot" ] && [ ! -L "$work/package/bloodshot" ] \
        && [ -x "$work/package/bloodshot" ] || die "$name tarball lacks an executable bloodshot"
      check_binary "$work/package/bloodshot" "$platform"
      ;;
    @anomaly/bloodshot)
      jq -e --arg version "$BLOODSHOT_VERSION" '
        .bin == {bloodshot: "bin/bloodshot"}
        and .optionalDependencies == {
          "@anomaly/bloodshot-linux-x64": $version,
          "@anomaly/bloodshot-darwin-arm64": $version
        }
        and .dependencies == null and .os == null and .cpu == null
      ' "$meta" > /dev/null || die "$name has unexpected wrapper metadata"
      [ "$entries" = "$(printf '%s\n' LICENSE README.md bin/bloodshot package.json | sort)" ] \
        || die "$name tarball has unexpected contents"
      [ -f "$work/package/bin/bloodshot" ] && [ ! -L "$work/package/bin/bloodshot" ] \
        && [ -x "$work/package/bin/bloodshot" ] || die "$name tarball lacks an executable bin/bloodshot"
      [ "$(head -n1 "$work/package/bin/bloodshot")" = '#!/bin/sh' ] \
        || die "$name bin/bloodshot is not a /bin/sh script"
      ;;
  esac
  printf '%s\t%s\n' "$name" "$file" >> "$list"
done
for name in "${expected[@]}"; do
  cut -f1 "$list" | grep -qxF -- "$name" || die "Missing package $name"
done

# Clean directory and config so nothing from an artifact can redirect the registry.
runner_temp=${RUNNER_TEMP:-$(mktemp -d)}
printf 'registry=https://registry.npmjs.org/\n' > "$runner_temp/npmrc"
export NPM_CONFIG_USERCONFIG="$runner_temp/npmrc"
flags=(--access public --ignore-scripts --provenance)

publish_one() {
  local name=$1 file=$2 work local_integrity remote_integrity attempt
  work=$(mktemp -d)
  local_integrity="sha512-$(openssl dgst -sha512 -binary "$file" | base64 | tr -d '\r\n')"
  (
    trap 'rm -rf "$work"' EXIT
    cd "$work"
    for attempt in 1 2 3; do
      if npm view --prefer-online "$name@$BLOODSHOT_VERSION" version > /dev/null 2>&1; then
        remote_integrity=$(npm view --prefer-online "$name@$BLOODSHOT_VERSION" dist.integrity 2>/dev/null | tr -d ' \t\r\n')
        [ "$remote_integrity" = "$local_integrity" ] ||
          die "$name@$BLOODSHOT_VERSION already published with mismatched integrity (remote=${remote_integrity:-missing}, local=$local_integrity)"
        echo "already published $name@$BLOODSHOT_VERSION (integrity verified)"
        exit 0
      fi
      if npm publish "$file" --cache "$work/cache" "${flags[@]}"; then
        exit 0
      fi
      [ "$attempt" -lt 3 ] || exit 1
      echo "::warning::npm publish attempt $attempt failed for $name@$BLOODSHOT_VERSION; retrying" >&2
      sleep $((attempt * 5))
    done
  )
}

for name in "${platform_names[@]}"; do
  file=$(awk -F'\t' -v n="$name" '$1 == n { print $2 }' "$list")
  publish_one "$name" "$file"
done

# Wait for every platform package to resolve on the registry before publishing
# @anomaly/bloodshot so installs never race an unindexed optionalDependency.
for name in "${platform_names[@]}"; do
  for attempt in $(seq 1 60); do
    if [ "$(npm view --prefer-online "$name@$BLOODSHOT_VERSION" version 2>/dev/null | tr -d ' \t\r\n')" = "$BLOODSHOT_VERSION" ]; then
      break
    fi
    [ "$attempt" -lt 60 ] || die "$name@$BLOODSHOT_VERSION did not appear in the npm registry"
    echo "waiting for $name@$BLOODSHOT_VERSION on npm..."
    sleep 10
  done
done

wrapper_file=$(awk -F'\t' -v n="$wrapper_name" '$1 == n { print $2 }' "$list")
publish_one "$wrapper_name" "$wrapper_file"
