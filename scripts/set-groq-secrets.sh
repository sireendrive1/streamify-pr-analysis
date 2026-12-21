#!/usr/bin/env bash
# Push the Groq keys from ./.groq-keys.env (repo root, gitignored) into the
# analyzer repo's Actions secrets via gh. Values travel on stdin, never argv.
#
# Auth: run with a per-command sireendrive1 token so neither the global
# meraxes89 gh login nor ~/.gitconfig is touched, e.g.:
#   GH_TOKEN=<sireendrive1 PAT> ./scripts/set-groq-secrets.sh
# Requires: gh on PATH, admin rights on the target repo.
set -euo pipefail

REPO="${GROQ_SECRET_REPO:-sireendrive1/streamify-pr-analysis}"
KEYS_FILE="${1:-.groq-keys.env}"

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
    GROQ_API_KEY|GROQ_API_KEY_[1-6])
      # trim surrounding whitespace/quotes
      value="${value#"${value%%[![:space:]]*}"}"
      value="${value%"${value##*[![:space:]]}"}"
      value="${value%\"}"; value="${value#\"}"
      value="${value%\'}"; value="${value#\'}"
      VALS["$name"]="$value"
      ;;
  esac
done < "$KEYS_FILE"

# Slot 1 lands in the legacy GROQ_API_KEY secret; slots come from
# GROQ_API_KEY_N when set, else slot 1 falls back to GROQ_API_KEY.
set_secret() {
  local secret_name="$1" value="$2"
  printf '%s' "$value" | gh secret set "$secret_name" --repo "$REPO" >/dev/null
  echo "set $secret_name (repo $REPO)"
}

slot1="${VALS[GROQ_API_KEY_1]:-${VALS[GROQ_API_KEY]:-}}"
if [ -n "$slot1" ]; then set_secret GROQ_API_KEY "$slot1"; else echo "skip slot 1 (empty)"; fi
for n in 2 3 4 5 6; do
  v="${VALS[GROQ_API_KEY_$n]:-}"
  if [ -n "$v" ]; then set_secret "GROQ_API_KEY_$n" "$v"; else echo "skip slot $n (empty)"; fi
done
echo "done. Verify in GitHub UI: Settings -> Secrets and variables -> Actions."
