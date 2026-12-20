"""Phase 0.1 CLI: fetch a PR (read-only) and build its Review Packet.

Writes packet.json + packet.md. No model call, no comment posting yet —
that arrives in Phase 0.2 behind the benchmark gate (RFC-011 § Rollout).
Supports --fixture offline.json for tests and spike replays without network.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .fetcher import ChangedFile, GithubClient, parse_patch
from .packet import PacketConfig, build_packet


def _files_from_fixture(data: dict) -> tuple[str, str | None, list[ChangedFile], dict, dict]:
    pr = data.get("pr", {})
    files = []
    for item in data.get("files", []):
        cf = ChangedFile(
            path=item["path"], status=item.get("status", "modified"),
            additions=item.get("additions", 0), deletions=item.get("deletions", 0),
            patch=item.get("patch"),
        )
        cf.lines = parse_patch(cf.patch)
        files.append(cf)
    return pr.get("title", ""), pr.get("body"), files, data.get("signals", {}), data.get("system_docs", {})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build a Review Packet for a PR (read-only).")
    ap.add_argument("--repo", default="meraxes89/streamify-apk")
    ap.add_argument("--pr", type=int, default=0)
    ap.add_argument("--fixture", default="", help="Offline fixture JSON instead of API fetch.")
    ap.add_argument("--out-dir", default="out")
    ap.add_argument("--max-base-files", type=int, default=8, help="Changed files whose base version to fetch for context.")
    ap.add_argument("--budget-tokens", type=int, default=5000, help="Review Packet token budget (spike A/B axis).")
    args = ap.parse_args(argv)

    base_contents: dict[str, str] = {}
    if args.fixture:
        data = json.loads(Path(args.fixture).read_text(encoding="utf-8"))
        title, body, files, signals, system_docs = _files_from_fixture(data)
        base_contents = data.get("base_contents", {})
    elif args.pr:
        token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or None
        client = GithubClient(args.repo, token=token)
        pr = client.get_pull(args.pr)
        files = client.get_pull_files(args.pr)
        base_sha = (pr.get("base") or {}).get("sha", "")
        for cf in files[: args.max_base_files]:
            content = client.get_file_at_ref(cf.path, base_sha) if base_sha else None
            if content:
                base_contents[cf.path] = content
        title, body = pr.get("title", ""), pr.get("body")
        signals = {
            "files_changed": len(files),
            "additions": sum(f.additions for f in files),
            "deletions": sum(f.deletions for f in files),
            "files": [f.path for f in files],
        }
        system_docs = {}
    else:
        ap.error("--pr or --fixture is required")

    packet = build_packet(
        title=title, body=body, files=files, signals=signals,
        system_docs=system_docs, base_contents=base_contents,
        config=PacketConfig(budget_tokens=args.budget_tokens),
    )
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "packet.md").write_text(packet.prompt_text, encoding="utf-8")
    (out / "packet.json").write_text(json.dumps({
        "valid_lines": packet.valid_lines,
        "shown_lines": {p: {str(k): v for k, v in lines.items()} for p, lines in packet.shown_lines.items()},
        "elided_files": packet.elided_files,
        "elided_line_count": packet.elided_line_count,
        "total_files": packet.total_files,
        "budget_tokens": packet.est_tokens,
        "nonce": packet.nonce,
    }, indent=2), encoding="utf-8")
    print(f"wrote {out}/packet.md + packet.json ({packet.est_tokens} est. tokens, "
          f"{len(packet.shown_lines)} files packed, {len(packet.elided_files)} elided)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
