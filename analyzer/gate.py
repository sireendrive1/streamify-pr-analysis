"""Production gate: circuit breaker + cache presence (RFC-011 § Trigger policy).

Runs BEFORE inference with the analyzer repo's own GITHUB_TOKEN
(actions: read). Aborts to the deterministic fallback comment when run
volume exceeds caps or caches are cold — the abuse/DoS backstop.
"""
from __future__ import annotations

import argparse
import json
import os
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

HOURLY_LIMIT = 12
DAILY_LIMIT = 60


def parse_ts(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def count_recent(created_ats: list[str], now: datetime) -> tuple[int, int]:
    times = [parse_ts(c) for c in created_ats]
    last_hour = sum(1 for t in times if now - timedelta(hours=1) <= t <= now)
    last_day = sum(1 for t in times if now - timedelta(hours=24) <= t <= now)
    return last_hour, last_day


def decide(created_ats: list[str], cache_ok: bool, now: datetime | None = None) -> tuple[bool, str]:
    """Returns (enabled, fallback_status)."""
    now = now or datetime.now(timezone.utc)
    last_hour, last_day = count_recent(created_ats, now)
    if last_hour > HOURLY_LIMIT or last_day > DAILY_LIMIT:
        return False, "CIRCUIT_BREAKER"
    if not cache_ok:
        return False, "CACHE_MISS"
    return True, ""


def fetch_run_timestamps(repo: str, token: str) -> list[str]:
    req = urllib.request.Request(
        f"https://api.github.com/repos/{repo}/actions/runs?per_page=100",
        headers={"Accept": "application/vnd.github+json",
                 "Authorization": f"Bearer {token}", "X-GitHub-Api-Version": "2026-03-10"})
    with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310 - fixed api.github.com host
        data = json.loads(resp.read())
    return [r["created_at"] for r in data.get("workflow_runs", []) if r.get("created_at")]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Circuit-breaker + cache gate for production analysis.")
    ap.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""))
    ap.add_argument("--model-file", required=True)
    ap.add_argument("--llama-cli", default=".cache-llama/llama-cli")
    ap.add_argument("--token-env", default="GH_TOKEN")
    args = ap.parse_args(argv)
    token = os.environ.get(args.token_env, "")
    stamps = fetch_run_timestamps(args.repo, token) if token and args.repo else []
    cache_ok = Path(args.model_file).is_file() and os.access(args.llama_cli, os.X_OK)
    enabled, status = decide(stamps, cache_ok)
    print(f"enabled={enabled} fallback_status={status}")
    out_path = os.environ.get("GITHUB_OUTPUT")
    if out_path:
        with open(out_path, "a", encoding="utf-8") as fh:
            fh.write(f"enabled={str(enabled).lower()}\nfallback_status={status}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
