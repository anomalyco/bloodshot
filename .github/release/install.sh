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
linux_libs='libavcodec.so.62 libavformat.so.62 libavutil.so.60 libswresample.so.6 libswscale.so.9'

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

stat_field() {
  gnu_fmt=$1 bsd_fmt=$2 target_path=$3
  stat -c "$gnu_fmt" -- "$target_path" 2>/dev/null || stat -f "$bsd_fmt" -- "$target_path" 2>/dev/null
}

# Allow a group-writable directory only when its group is a verified User
# Private Group (e.g. Ubuntu's default 0775 ~/.local/bin under umask 0002).
# Fail closed on missing tools, un-enumerated entries, or any ambiguity.
is_user_private_group() {
  dir_path=$1
  uid=$2
  gid=$(id -g) || return 1
  user=$(id -un) || return 1
  dir_gid=$(stat_field %g %g "$dir_path") || return 1
  dir_group=$(stat_field %G %Sg "$dir_path") || return 1
  case "$dir_gid" in '' | *[!0-9]*) return 1 ;; esac
  if [ "$dir_gid" -eq 0 ] || [ "$dir_gid" != "$gid" ]; then return 1; fi
  if [ -z "$user" ] || [ "$dir_group" != "$user" ]; then return 1; fi
  case "$user" in *\\* | *:* | *,*) return 1 ;; esac
  if [ "$dir_gid" != "$uid" ]; then
    [ -r /etc/group ] || return 1
    awk -F: -v user="$user" -v gid="$dir_gid" '
      $1 == user && $3 == gid { found = 1 }
      END { exit !found }
    ' /etc/group || return 1
  fi
  command -v getent >/dev/null 2>&1 || return 1
  group_entry=$(getent group "$dir_gid" 2>/dev/null) || return 1
  printf '%s\n' "$group_entry" | awk -F: -v user="$user" -v gid="$dir_gid" '
    {
      lines++
      if (NF != 4 || $1 != user || $3 != gid) bad = 1
      if ($4 != "") {
        n = split($4, members, ",")
        for (i = 1; i <= n; i++) if (members[i] != user) bad = 1
      }
    }
    END { exit (lines != 1 || bad) }
  ' || return 1
  passwd_entries=$(getent passwd 2>/dev/null) || return 1
  printf '%s\n' "$passwd_entries" | awk -F: -v user="$user" -v gid="$dir_gid" '
    NF >= 4 && $4 == gid && $1 != user { bad = 1 }
    NF >= 4 && $1 == user && $4 == gid { self = 1 }
    END { exit (bad || !self) }
  ' || return 1
}

check_user_directory() {
  path=$1
  hint=${2:-}
  or_hint=
  if [ -n "$hint" ]; then or_hint=" or set $hint"; fi
  if [ -L "$path" ]; then
    fail "Refusing directory symlink: $path"
  fi
  if [ ! -d "$path" ]; then
    fail "Bloodshot requires a directory: $path"
  fi
  dir_uid=$(stat_field %u %u "$path") || fail "Could not inspect directory owner: $path"
  uid=$(id -u) || fail "Could not determine current user ID."
  case "$dir_uid" in '' | *[!0-9]*) fail "Could not inspect directory owner: $path" ;; esac
  if [ "$dir_uid" != "$uid" ]; then
    fail "Bloodshot requires a user-owned directory: $path"
  fi
  raw_mode=$(stat_field %a %Lp "$path") || fail "Could not inspect directory permissions: $path"
  case "$raw_mode" in '' | *[!0-7]*) fail "Could not inspect directory permissions: $path" ;; esac
  while [ "${#raw_mode}" -gt 3 ]; do raw_mode=${raw_mode#?}; done
  mode=$((0$raw_mode))
  if [ "$((mode & 0002))" -ne 0 ]; then
    fail "Bloodshot refuses a world-writable directory: $path (run: chmod o-w \"$path\"$or_hint)"
  fi
  if [ "$((mode & 0020))" -ne 0 ] && ! is_user_private_group "$path" "$uid"; then
    fail "Bloodshot refuses a group-writable directory: $path (run: chmod g-w \"$path\"$or_hint)"
  fi
}

safe_user_directory() {
  path=$1
  hint=${2:-}
  if [ -L "$path" ]; then
    fail "Refusing directory symlink: $path"
  fi
  mkdir -p "$path"
  check_user_directory "$path" "$hint"
}

# Place bundled Linux shared libraries in ../lib/bloodshot when installing into
# a bin/ directory whose parent is owned by the current user (keeping
# ~/.local/bin clean), otherwise in <install_root>/lib. Both match the binary's
# DT_RUNPATH ($ORIGIN/lib:$ORIGIN/../lib/bloodshot).
resolve_lib_dir() {
  root_dir=$1
  case "$root_dir" in
    */bin)
      parent_dir=${root_dir%/bin}
      if [ -n "$parent_dir" ] && [ -d "$parent_dir" ] && [ ! -L "$parent_dir" ]; then
        parent_uid=$(stat_field %u %u "$parent_dir" 2>/dev/null || true)
        cur_uid=$(id -u 2>/dev/null || true)
        if [ -n "$parent_uid" ] && [ "$parent_uid" = "$cur_uid" ]; then
          printf '%s/lib/bloodshot\n' "$parent_dir"
          return 0
        fi
      fi
      ;;
  esac
  printf '%s/lib\n' "$root_dir"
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
        rm -f "$root/bloodshot"
        if [ "$(uname -s)" = Linux ]; then
          lib_dir=$(resolve_lib_dir "$root")
          if [ -d "$lib_dir" ] && [ ! -L "$lib_dir" ]; then
            for lib in $linux_libs; do
              rm -f "$lib_dir/$lib"
            done
            rmdir "$lib_dir" 2>/dev/null || true
          fi
        fi
      fi
      rm -f "$support_dir/FFmpeg-LICENSE.txt" "$receipt"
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

if [ -e "$install_dir" ] || [ -L "$install_dir" ]; then
  check_user_directory "$install_dir" "BLOODSHOT_INSTALL_DIR"
fi
if [ -e "$support_dir" ] || [ -L "$support_dir" ]; then
  check_user_directory "$support_dir" "XDG_DATA_HOME"
fi

temporary=$(mktemp -d)
cleanup() {
  rm -rf "$temporary"
  if [ -n "${install_stage:-}" ]; then rm -rf "$install_stage"; fi
  if [ -n "${lib_stage:-}" ]; then rm -rf "$lib_stage"; fi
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
if [ "$os" = linux ]; then
  set -- bloodshot FFmpeg-LICENSE.txt
  for lib in $linux_libs; do
    set -- "$@" "lib/$lib"
  done
  tar --no-same-owner --no-same-permissions -xzf "$archive" -C "$temporary/extract" -- "$@" \
    || fail "Could not extract Bloodshot $version."
  [ -d "$temporary/extract/lib" ] && [ ! -L "$temporary/extract/lib" ] \
    || fail "Extracted lib is not a regular directory."
  for lib in $linux_libs; do
    [ -f "$temporary/extract/lib/$lib" ] && [ ! -L "$temporary/extract/lib/$lib" ] \
      || fail "Extracted lib/$lib is not a regular file."
  done
  [ -f "$temporary/extract/FFmpeg-LICENSE.txt" ] && [ ! -L "$temporary/extract/FFmpeg-LICENSE.txt" ] \
    || fail "Extracted FFmpeg-LICENSE.txt is not a regular file."
else
  tar --no-same-owner --no-same-permissions -xzf "$archive" -C "$temporary/extract" -- bloodshot \
    || fail "Could not extract Bloodshot $version."
fi
staged="$temporary/extract/bloodshot"
[ -f "$staged" ] && [ ! -L "$staged" ] || fail "Extracted bloodshot is not a regular file."
if [ "$os" = macos ]; then
  codesign --verify --strict --check-notarization -R="$update_requirement" "$staged" \
    || fail "macOS code signature did not verify; refusing to install it."
fi

safe_user_directory "$install_dir" "BLOODSHOT_INSTALL_DIR"
install_root=$(CDPATH='' cd -- "$install_dir" && pwd -P)
if [ "$os" = linux ]; then
  lib_dir=$(resolve_lib_dir "$install_root")
  case "$lib_dir" in
    */lib/bloodshot)
      safe_user_directory "${lib_dir%/lib/bloodshot}/lib" "BLOODSHOT_INSTALL_DIR"
      ;;
  esac
  safe_user_directory "$lib_dir" "BLOODSHOT_INSTALL_DIR"
  lib_stage=$(mktemp -d "$lib_dir/.bloodshot-install.XXXXXX")
  for lib in $linux_libs; do
    cp "$temporary/extract/lib/$lib" "$lib_stage/$lib"
    chmod 755 "$lib_stage/$lib"
  done
  for lib in $linux_libs; do
    mv -f "$lib_stage/$lib" "$lib_dir/$lib"
  done
  rm -rf "$lib_stage"
  lib_stage=
fi
install_stage=$(mktemp -d "$install_root/.bloodshot-install.XXXXXX")
cp "$staged" "$install_stage/bloodshot"
chmod 755 "$install_stage/bloodshot"
mv -f "$install_stage/bloodshot" "$install_root/bloodshot"
rm -rf "$install_stage"
install_stage=

safe_user_directory "$support_dir" "XDG_DATA_HOME"
if [ "$os" = linux ]; then
  cp "$temporary/extract/FFmpeg-LICENSE.txt" "$temporary/FFmpeg-LICENSE.txt"
  chmod 644 "$temporary/FFmpeg-LICENSE.txt"
  mv -f "$temporary/FFmpeg-LICENSE.txt" "$support_dir/FFmpeg-LICENSE.txt"
fi
jq -n --arg channel "$channel" --arg root "$install_root" \
  '{app: "bloodshot", artifact: "cli", channel: $channel, method: "direct", root: $root}' \
  > "$temporary/install.json"
mv -f "$temporary/install.json" "$support_dir/install.json"
echo "Installed bloodshot $version to $install_root/bloodshot"
