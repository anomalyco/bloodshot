#!/bin/sh
# Installs Bloodshot from the Anomaly release service.
#   curl -fsSL https://anoma.ly/release/bloodshot/cli/stable/install | sh
# Supports Linux x86_64 and macOS arm64. BLOODSHOT_INSTALL_CHANNEL=dev selects
# the dev channel; BLOODSHOT_INSTALL_DIR overrides ~/.local/bin.
set -eu

# Anomaly's Bloodshot ed25519 Linux release key (SPKI DER, base64). Every Linux
# tarball carries its signature as the release's linux-x64-sig target, over
# "anomaly.bloodshot.linux-artifact.v1\n<sha256>\n".
signing_key=MCowBQYDK2VwAyEADoTMBoPWXhP5a4iUct2A9AMmT5CtHwMiD+sE/iui2Wg=
update_requirement='anchor apple generic and identifier "ly.anoma.bloodshot" and certificate leaf[subject.OU] = "5NZ4Q7NXJ4" and certificate leaf[field.1.2.840.113635.100.6.1.13] exists'
origin=${BLOODSHOT_RELEASE_BASE_URL:-https://anoma.ly/release}
origin=${origin%/}
channel=${BLOODSHOT_INSTALL_CHANNEL:-}
case "$channel" in
  '' | stable | dev) ;;
  *)
    echo "BLOODSHOT_INSTALL_CHANNEL must be stable or dev." >&2
    exit 1
    ;;
esac
install_dir=${BLOODSHOT_INSTALL_DIR:-"$HOME/.local/bin"}
data_home=${XDG_DATA_HOME:-$HOME/.local/share}
support_dir=$data_home/bloodshot
receipt=$support_dir/install.json

fail() {
  echo "$1" >&2
  exit 1
}

require() {
  if ! command -v "$1" >/dev/null 2>&1; then
    fail "Bloodshot installation requires $1."
  fi
}

fetch() {
  limit=$1 seconds=$2 url=$3 file=$4
  shift 4
  rm -f "$temporary/fetch-failed"
  {
    curl --location --proto '=https' --proto-redir '=https' \
      --silent --show-error --connect-timeout 10 --max-time "$seconds" \
      --max-filesize "$limit" "$@" "$url" || : > "$temporary/fetch-failed"
  } | head -c "$((limit + 1))" > "$file"
  if [ -e "$temporary/fetch-failed" ]; then
    rm -f "$temporary/fetch-failed"
    return 1
  fi
}

download() {
  fetch "$@" --fail
}

sha_of() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{ print $1 }'
  else
    shasum -a 256 "$1" | awk '{ print $1 }'
  fi
}

safe_user_directory() {
  path=$1
  if [ -L "$path" ]; then
    fail "Refusing directory symlink: $path"
  fi
  mkdir -p "$path"
  if [ "$(stat -c %u "$path" 2>/dev/null || stat -f %u "$path")" != "$(id -u)" ]; then
    fail "Bloodshot requires a user-owned directory: $path"
  fi
  if find "$path" -maxdepth 0 -perm /022 -print -quit 2>/dev/null | grep -q .; then
    fail "Bloodshot refuses a group- or world-writable directory: $path"
  fi
}

if [ "$(id -u)" -eq 0 ]; then
  fail "Install Bloodshot as your user, not root."
fi

case "${1:-install}" in
  install) ;;
  uninstall)
    if [ -f "$receipt" ]; then
      root=$(jq -r '.root // empty' "$receipt" 2>/dev/null || true)
      if [ -n "$root" ] && [ "$root" = "$(CDPATH='' cd -- "$install_dir" 2>/dev/null && pwd -P)" ]; then
        rm -f "$install_dir/bloodshot"
      fi
      rm -f "$receipt"
      rmdir "$support_dir" 2>/dev/null || true
      echo "Removed Bloodshot."
    else
      echo "No Bloodshot install receipt found at $receipt." >&2
    fi
    exit 0
    ;;
  *)
    fail "Usage: $0 [install|uninstall]"
    ;;
esac

case "$(uname -s) $(uname -m)" in
  "Linux x86_64") os=linux target=linux-x64 ;;
  "Darwin arm64") os=macos target=macos-arm64 ;;
  *)
    fail "Bloodshot supports Linux x86_64 and macOS arm64."
    ;;
esac

umask 022
for command in curl jq tar; do require "$command"; done
if [ "$os" = linux ]; then require openssl; else require codesign; fi
if [ -z "$channel" ]; then channel=stable; fi

temporary=$(mktemp -d)
cleanup() {
  rm -rf "$temporary"
  if [ -n "${install_stage:-}" ]; then rm -rf "$install_stage"; fi
}
trap cleanup EXIT HUP INT TERM

manifest="$temporary/manifest.json"
manifest_url="$origin/bloodshot/cli/$channel.json"
download 1048576 60 "$manifest_url" "$manifest" || fail "Could not download $manifest_url."
test "$(jq -r '"\(.schema) \(.app) \(.artifact) \(.channel)"' "$manifest")" = "1 bloodshot cli $channel" \
  || fail "$manifest_url is not the Bloodshot cli $channel manifest."
version=$(jq -er .release.version "$manifest")
url_path=$(jq -er --arg target "$target" '.release.targets[$target].url' "$manifest") \
  || fail "Bloodshot $version has no $target build."
bytes=$(jq -er --arg target "$target" '.release.targets[$target].size' "$manifest")
sha256=$(jq -er --arg target "$target" '.release.targets[$target].sha256' "$manifest")
printf '%s\n' "$bytes" | grep -Eq '^[1-9][0-9]*$' || fail "Release has an invalid size."
printf '%s\n' "$sha256" | grep -Eq '^[0-9a-f]{64}$' || fail "Release has an invalid checksum."
test "$bytes" -le 536870912 || fail "Release exceeds the 512 MiB limit."
printf '%s\n' "$url_path" | grep -Eq '^/release/bloodshot/files/[0-9a-f]{64}/[A-Za-z0-9._-]+$' \
  || fail "Release names an unexpected file URL."
host=${origin%/release}
archive="$temporary/bloodshot-$version-$target.tar.gz"
download "$bytes" 300 "$host$url_path" "$archive" || fail "Could not download Bloodshot $version."
test "$(wc -c < "$archive" | tr -d ' ')" = "$bytes" || fail "Downloaded archive size does not match the manifest."
test "$(sha_of "$archive")" = "$sha256" || fail "Downloaded archive checksum does not match the manifest."

if [ "$os" = linux ]; then
  sig_path=$(jq -er --arg target "$target-sig" '.release.targets[$target].url' "$manifest") \
    || fail "Bloodshot $version has no $target-sig target."
  sig_bytes=$(jq -er --arg target "$target-sig" '.release.targets[$target].size' "$manifest")
  sig_sha=$(jq -er --arg target "$target-sig" '.release.targets[$target].sha256' "$manifest")
  test "$sig_bytes" = 64 || fail "Linux release has an invalid signature size."
  printf '%s\n' "$sig_path" | grep -Eq '^/release/bloodshot/files/[0-9a-f]{64}/[A-Za-z0-9._-]+$' \
    || fail "Linux release names an unexpected signature URL."
  sig="$temporary/bloodshot.sig"
  download 64 60 "$host$sig_path" "$sig" || fail "Could not download Bloodshot $version signature."
  test "$(wc -c < "$sig" | tr -d ' ')" = 64 || fail "Downloaded signature is not 64 bytes."
  test "$(sha_of "$sig")" = "$sig_sha" || fail "Downloaded signature checksum does not match."
  printf -- '-----BEGIN PUBLIC KEY-----\n%s\n-----END PUBLIC KEY-----\n' "$signing_key" > "$temporary/signing.pem"
  printf 'anomaly.bloodshot.linux-artifact.v1\n%s\n' "$sha256" > "$temporary/signed"
  openssl pkeyutl -verify -rawin -pubin -inkey "$temporary/signing.pem" \
    -in "$temporary/signed" -sigfile "$sig" >/dev/null 2>&1 \
    || fail "Linux release signature does not verify; refusing to install it."
fi

mkdir -p "$temporary/extract"
tar --no-same-owner --no-same-permissions -xzf "$archive" -C "$temporary/extract" -- bloodshot \
  || fail "Could not extract Bloodshot $version."
staged="$temporary/extract/bloodshot"
[ -f "$staged" ] && [ ! -L "$staged" ] || fail "Extracted bloodshot is not a regular file."
if [ "$os" = macos ]; then
  codesign --verify --strict --check-notarization -R="$update_requirement" "$staged" \
    || fail "macOS code signature did not verify; refusing to install it."
fi

safe_user_directory "$install_dir"
install_root=$(CDPATH='' cd -- "$install_dir" && pwd -P)
install_stage=$(mktemp -d "$install_root/.bloodshot-install.XXXXXX")
cp "$staged" "$install_stage/bloodshot"
chmod 755 "$install_stage/bloodshot"
mv -f "$install_stage/bloodshot" "$install_root/bloodshot"
rm -rf "$install_stage"
install_stage=

safe_user_directory "$support_dir"
jq -n --arg channel "$channel" --arg root "$install_root" \
  '{app: "bloodshot", artifact: "cli", channel: $channel, method: "direct", root: $root}' \
  > "$temporary/install.json"
mv -f "$temporary/install.json" "$support_dir/install.json"
echo "Installed bloodshot $version to $install_root/bloodshot"
