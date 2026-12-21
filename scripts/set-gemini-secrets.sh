#!/usr/bin/env bash
# Push Gemini keys + project IDs from ./.gemini-keys.env (repo root,
# gitignored) into the analyzer repo's Actions secrets via gh. Values travel
# on stdin, never argv.
#
# Auth: run with a per-command sireendrive1 token so neither the global
# meraxes89 gh login nor ~/.gitconfig is touched, e.g.:
#   GH_TOKEN=<sireendrive1 PAT> ./scripts/set-gemini-secrets.sh
set -euo pipefail

REPO="${GEMINI_SECRET_REPO:-sireendrive1/streamify-pr-analysis}"
KEYS_FILE="${1:-.gemini-keys.env}"

if [ ! -f "$KEYS_FILE" ]; then
  echo "error: $KEYS_FILE not found (run from repo root)" >&2
  exit 1
fi
if [ -z "${GH_TOKEN:-}" ] && [ -z "${GITHUB_TOKEN:-}" ]; then
  echo "note: no GH_TOKEN in env; gh will use its stored login." >&2
fi

# Parse NAME=value lines without sourcing (never execute the keys file).
declare -A VALS=()
while IFS='=' read -r name value || [ -n "${name:-}" ]; do
  case "$name" in
    GEMINI_API_KEY|GEMINI_API_KEY_[1-6]|GEMINI_PROJECT_ID_[1-6])
      value="${value#"${value%%[![:space:]]*}"}"
      value="${value%"${value##*[![:space:]]}"}"
      value="${value%\"}"; value="${value#\"}"
      value="${value%\'}"; value="${value#\'}"
      VALS["$name"]="$value"
      ;;
  esac
done < "$KEYS_FILE"

set_secret() {
  local secret_name="$1" value="$2"
  printf '%s' "$value" | gh secret set "$secret_name" --repo "$REPO" >/dev/null
  echo "set $secret_name (repo $REPO)"
}

slot1="${VALS[GEMINI_API_KEY_1]:-${VALS[GEMINI_API_KEY]:-}}"
if [ -n "$slot1" ]; then set_secret GEMINI_API_KEY_1 "$slot1"; else echo "skip slot 1 key (empty)"; fi
for n in 1 2 3 4 5 6; do
  p="${VALS[GEMINI_PROJECT_ID_$n]:-}"
  if [ -n "$p" ]; then set_secret "GEMINI_PROJECT_ID_$n" "$p"; else echo "skip project $n (empty)"; fi
  if [ "$n" -gt 1 ]; then
    v="${VALS[GEMINI_API_KEY_$n]:-}"
    if [ -n "$v" ]; then set_secret "GEMINI_API_KEY_$n" "$v"; else echo "skip slot $n key (empty)"; fi
  fi
done
echo "done. Verify in GitHub UI: Settings -> Secrets and variables -> Actions."
