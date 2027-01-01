#!/usr/bin/env bash
# push-homebrew.sh <formula> <version>: pushes the rendered formula (checked
# with brew in a job without secrets) to anomalyco/homebrew-tap as bloodshot.rb
# with HOMEBREW_TAP_DEPLOY_KEY. A formula that already matches is a no-op.
# shellcheck source=.github/release/lib.sh
. "$(dirname "$0")/lib.sh"

formula=$(posix "${1:?Usage: $0 <formula> <version>}")
version=${2:?Usage: $0 <formula> <version>}
require_version "$version"
[ -f "$formula" ] && [ ! -L "$formula" ] || die "The formula $formula must be a regular file."
grep -Fxq "  version \"$version\"" "$formula" || die "The formula is not version $version."
: "${HOMEBREW_TAP_DEPLOY_KEY:?Set HOMEBREW_TAP_DEPLOY_KEY to the tap deploy key}"
temporary=$(mktemp -d)
trap 'rm -rf "$temporary"' EXIT
(umask 077 && printf '%s\n' "$HOMEBREW_TAP_DEPLOY_KEY" > "$temporary/key")
echo 'github.com ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOMqqnkVzrm0SdG6UOoqKLsabgH5C9okWi0dh2l9GKJl' > "$temporary/known_hosts"
export GIT_SSH_COMMAND="ssh -i $temporary/key -o IdentitiesOnly=yes -o UserKnownHostsFile=$temporary/known_hosts -o StrictHostKeyChecking=yes"
git clone -q --depth 1 git@github.com:anomalyco/homebrew-tap.git "$temporary/tap"
cp "$formula" "$temporary/tap/bloodshot.rb"
cd "$temporary/tap"
git add bloodshot.rb
if git diff --cached --quiet; then
  echo "anomalyco/tap/bloodshot already serves $version." >&2
  exit 0
fi
git -c user.name='Bloodshot release' -c user.email='bloodshot@anoma.ly' commit -qm "bloodshot $version"
export GIT_COMMITTER_NAME='Bloodshot release' GIT_COMMITTER_EMAIL='bloodshot@anoma.ly'
for attempt in 1 2 3 4 5; do
  git push -q origin HEAD && break
  [ "$attempt" -lt 5 ] || die "Could not push to anomalyco/homebrew-tap."
  git pull -q --rebase --depth 50 origin HEAD
done
echo "https://github.com/anomalyco/homebrew-tap/blob/$(git rev-parse HEAD)/bloodshot.rb"
