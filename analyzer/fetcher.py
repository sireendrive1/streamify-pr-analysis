"""Read-only GitHub API fetching + unified-diff parsing.

Nothing here executes PR code or checks out a head tree. Files come from
the REST API (`pulls/{n}/files` patches + `contents` at a ref) — pure data.
A token is read from the environment by the caller when available; this
module never persists credentials.
"""
from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass, field

HUNK_RE = re.compile(r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@(.*)$")


@dataclass
class DiffLine:
    new_line: int | None  # None for deleted lines (old-file numbering only)
    old_line: int | None
    kind: str  # ' ', '+', '-'
    text: str


@dataclass
class ChangedFile:
    path: str
    status: str = "modified"
    additions: int = 0
    deletions: int = 0
    patch: str | None = None
    lines: list[DiffLine] = field(default_factory=list)

    @property
    def churn(self) -> int:
        return self.additions + self.deletions

    @property
    def visible_lines(self) -> dict[int, str]:
        """new-file line number -> text, for context/add lines only."""
        return {ln.new_line: ln.text for ln in self.lines if ln.new_line is not None}


def parse_patch(patch: str | None) -> list[DiffLine]:
    """Parse a unified-diff patch body into DiffLine records."""
    if not patch:
        return []
    out: list[DiffLine] = []
    old_no = new_no = 0
    for raw in patch.splitlines():
        m = HUNK_RE.match(raw)
        if m:
            old_no, new_no = int(m.group(1)), int(m.group(2))
            continue
        if raw.startswith("\\"):
            continue
        if raw.startswith("+++") or raw.startswith("---"):
            continue
        prefix, text = (raw[:1], raw[1:]) if raw else (" ", "")
        if prefix == "+":
            out.append(DiffLine(new_no, None, "+", text))
            new_no += 1
        elif prefix == "-":
            out.append(DiffLine(None, old_no, "-", text))
            old_no += 1
        elif prefix == " ":
            out.append(DiffLine(new_no, old_no, " ", text))
            old_no += 1
            new_no += 1
    return out


class GithubClient:
    """Minimal read-only REST client (stdlib urllib only)."""

    def __init__(self, repo: str, token: str | None = None, timeout: int = 30):
        self.repo = repo
        self.token = token
        self.timeout = timeout

    def _request(self, path: str, accept: str | None = None) -> bytes:
        req = urllib.request.Request(
            f"https://api.github.com/repos/{self.repo}{path}",
            headers={
                "Accept": accept or "application/vnd.github+json",
                "X-GitHub-Api-Version": "2026-03-10",
                **({"Authorization": f"Bearer {self.token}"} if self.token else {}),
            },
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:  # noqa: S310 - fixed api.github.com host
            return resp.read()

    def get_json(self, path: str):
        return json.loads(self._request(path).decode("utf-8"))

    def get_pull(self, number: int) -> dict:
        return self.get_json(f"/pulls/{number}")

    def get_repo(self) -> dict:
        """Repo metadata for the client's repo (visibility gate input)."""
        return self.get_json("")

    def get_pull_files(self, number: int) -> list[ChangedFile]:
        files: list[ChangedFile] = []
        page = 1
        while True:
            batch = self.get_json(f"/pulls/{number}/files?per_page=100&page={page}")
            if not batch:
                break
            for item in batch:
                cf = ChangedFile(
                    path=item["filename"],
                    status=item.get("status", "modified"),
                    additions=item.get("additions", 0),
                    deletions=item.get("deletions", 0),
                    patch=item.get("patch"),
                )
                cf.lines = parse_patch(cf.patch)
                files.append(cf)
            page += 1
        return files

    def get_file_at_ref(self, path: str, ref: str) -> str | None:
        """Fetch raw file text at ref (data only). None on any failure."""
        quoted = urllib.parse.quote(path, safe="/")
        try:
            raw = self._request(f"/contents/{quoted}?ref={urllib.parse.quote(ref)}",
                                  accept="application/vnd.github.raw+json")
            return raw.decode("utf-8", errors="replace")
        except Exception:
            return None
