"""Sticky-comment upsert for the production workflow (RFC-011 § Output).

Trust rules: a sticky comment is only ours if BOTH the marker matches AND
the author is the reviewer bot login (a PR author pasting the marker must
never hijack the sticky slot). Stale-head and closed-PR rechecks happen
here, immediately before posting. The token is read from an env var named
on the CLI and used only for GitHub API calls in this process.
"""
from __future__ import annotations

import argparse
import json
import os
import urllib.request
from pathlib import Path

from .render import MARKER, render_comment


def find_sticky(comments: list[dict], bot_login: str) -> dict | None:
    for c in comments:
        if (c.get("user") or {}).get("login") == bot_login and MARKER in (c.get("body") or ""):
            return c
    return None


def sha_in_body(body: str | None, head_sha: str) -> bool:
    return bool(head_sha) and f"<!-- sha:{head_sha} -->" in (body or "")


class GithubApi:
    def __init__(self, token: str, timeout: int = 30):
        self.token = token
        self.timeout = timeout

    def request(self, method: str, path: str, payload: dict | None = None):
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(
            f"https://api.github.com{path}", data=data, method=method,
            headers={"Accept": "application/vnd.github+json",
                     "Authorization": f"Bearer {self.token}",
                     "X-GitHub-Api-Version": "2026-03-10",
                     "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:  # noqa: S310 - fixed api.github.com host
            raw = resp.read()
            return json.loads(raw) if raw else {}

    def get_pr(self, repo: str, number: int) -> dict:
        return self.request("GET", f"/repos/{repo}/pulls/{number}")

    def list_comments(self, repo: str, number: int) -> list[dict]:
        out: list[dict] = []
        page = 1
        while True:
            batch = self.request("GET", f"/repos/{repo}/issues/{number}/comments?per_page=100&page={page}")
            if not batch:
                return out
            out.extend(batch)
            page += 1

    def create_comment(self, repo: str, number: int, body: str) -> dict:
        return self.request("POST", f"/repos/{repo}/issues/{number}/comments", {"body": body})

    def update_comment(self, repo: str, comment_id: int, body: str) -> dict:
        return self.request("PATCH", f"/repos/{repo}/issues/comments/{comment_id}", {"body": body})


def check_duplicate(api, repo: str, number: int, bot_login: str, head_sha: str) -> bool:
    """True when the sticky comment already analyzes this exact head SHA.

    Runs BEFORE inference (RFC-011 failure matrix: early exit in Stage 0),
    so duplicate dispatches cost seconds instead of minutes.
    """
    existing = find_sticky(api.list_comments(repo, number), bot_login)
    return sha_in_body((existing or {}).get("body"), head_sha)


def upsert_sticky(api, repo: str, number: int, body: str, bot_login: str,
                  head_sha: str, force: bool = False) -> str:
    """Returns one of: skipped-closed, skipped-stale, skipped-duplicate, created, updated."""
    pr = api.get_pr(repo, number)
    if pr.get("state") != "open":
        return "skipped-closed"
    if head_sha and (pr.get("head") or {}).get("sha") != head_sha:
        return "skipped-stale"
    existing = find_sticky(api.list_comments(repo, number), bot_login)
    if existing and not force and sha_in_body(existing.get("body"), head_sha):
        return "skipped-duplicate"
    if existing:
        api.update_comment(repo, existing["id"], body)
        return "updated"
    api.create_comment(repo, number, body)
    return "created"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Upsert the sticky AI review comment.")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--pr", type=int, required=True)
    ap.add_argument("--head-sha", default="")
    ap.add_argument("--bot-login", required=True, help="Reviewer App bot login, e.g. streamify-reviewer[bot]")
    ap.add_argument("--comment-file", default="", help="Rendered comment markdown (spike preview).")
    ap.add_argument("--fallback-status", default="", help="If set and no comment file, post fallback comment.")
    ap.add_argument("--token-env", default="GH_TOKEN")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--check-only", action="store_true",
                    help="Only report whether this head SHA is already analyzed (pre-inference dedupe).")
    args = ap.parse_args(argv)
    token = os.environ.get(args.token_env, "")
    if not token:
        raise SystemExit(f"{args.token_env} is not set")
    if args.check_only:
        dup = check_duplicate(GithubApi(token), args.repo, args.pr, args.bot_login, args.head_sha)
        print("skipped-duplicate" if dup else "not-duplicate")
        out_path = os.environ.get("GITHUB_OUTPUT")
        if out_path:
            with open(out_path, "a", encoding="utf-8") as fh:
                fh.write(f"duplicate={str(dup).lower()}\n")
        return 0
    if args.comment_file and Path(args.comment_file).exists():
        body = Path(args.comment_file).read_text(encoding="utf-8")
    elif args.fallback_status:
        body = render_comment({}, model_label="analyzer", head_sha=args.head_sha,
                              fallback_status=args.fallback_status)
    else:
        raise SystemExit("no comment file and no fallback status")
    result = upsert_sticky(GithubApi(token), args.repo, args.pr, body,
                           args.bot_login, args.head_sha, force=args.force)
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
