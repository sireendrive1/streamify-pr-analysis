#!/usr/bin/env bash
# One-shot remote bootstrap for the analyzer repo.
#
# Usage (token supplied ONLY via environment, never a file or CLI arg):
#   GH_TOKEN=<fresh-fine-grained-token-for-the-bot-account> scripts/bootstrap-remote.sh [repo-name]
#
# What it does:
#   1. Resolves the token owner's login via GET /user.
#   2. Creates the public repo under that owner if it does not exist yet.
#   3. Sets this repo's `origin` to a credential-free HTTPS URL.
#   4. Pushes `main`, authenticating through a THROWAWAY gh config dir
#      (mktemp, removed on exit) — the token is never written to this
#      repo's .git/config, your global git/gh config is never touched,
#      and the token never becomes part of any remote URL.
set -euo pipefail

: "${GH_TOKEN:?GH_TOKEN must be set in the environment (fresh token only — never reuse a token that was pasted in chat)}"
REPO_NAME="${1:-streamify-pr-analysis}"

api() { # api METHOD PATH [JSON]
  local method="$1" path="$2" data="${3:-}"
  if [ -n "$data" ]; then
    curl -fsS -X "$method" \
      -H "Authorization: Bearer $GH_TOKEN" -H "Accept: application/vnd.github+json" \
      -H "Content-Type: application/json" -d "$data" \
      "https://api.github.com$path"
  else
    curl -fsS -X "$method" \
      -H "Authorization: Bearer $GH_TOKEN" -H "Accept: application/vnd.github+json" \
      "https://api.github.com$path"
  fi
}

OWNER="$(api GET /user | python3 -c 'import json,sys; print(json.load(sys.stdin)["login"])')"
echo "token owner: $OWNER"

if ! api GET "/repos/$OWNER/$REPO_NAME" >/dev/null 2>&1; then
  echo "creating public repo $OWNER/$REPO_NAME"
  api POST /user/repos "{\"name\":\"$REPO_NAME\",\"private\":false,\"description\":\"Dedicated PR analysis service for meraxes89/streamify-apk (RFC-011)\"}" >/dev/null
fi

git remote remove origin 2>/dev/null || true
git remote add origin "https://github.com/$OWNER/$REPO_NAME.git"

TMP_GH="$(mktemp -d)"
trap 'rm -rf "$TMP_GH"' EXIT
printf '%s' "$GH_TOKEN" | env -u GH_TOKEN GH_CONFIG_DIR="$TMP_GH" gh auth login --hostname github.com --git-protocol https --with-token
env -u GH_TOKEN GH_CONFIG_DIR="$TMP_GH" git push -u origin main
echo "pushed to https://github.com/$OWNER/$REPO_NAME"
