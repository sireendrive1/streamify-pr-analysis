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

from .context import build_pr_contract_header
from .fetcher import ChangedFile, GithubClient, parse_patch
from .packet import DEFAULT_MAX_SHARDS, PacketConfig, budget_for_tier, build_packet, build_shard_plan, classify_pr
from .static_checks import run_static_checks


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
    ap.add_argument("--budget-tokens", type=int, default=0, help="Review Packet token budget (0 = derive from --cpu-tier or default 5000).")
    ap.add_argument("--cpu-tier", default="", help="Optional runner CPU tier (zen5|std) for hardware-weighted sizing.")
    ap.add_argument("--plan-only", action="store_true", help="Only compute and write shard-plan.json (no packet build).")
    ap.add_argument("--max-shards", type=int, default=DEFAULT_MAX_SHARDS, help="Maximum parallel shards for XL PRs.")
    ap.add_argument("--shard-plan", default="", help="Path to shard-plan.json for disjoint multi-shard packing.")
    ap.add_argument("--shard-index", type=int, default=0, help="0-based index of this shard.")
    ap.add_argument("--context-mode", choices=("sharded", "full"), default="sharded",
                    help="full = one whole-PR packet for the Gemini lane (no sharding).")
    ap.add_argument("--per-file-lines", type=int, default=0, help="Per-file line cap (0 = mode default).")
    ap.add_argument("--max-head-files", type=int, default=40, help="Full mode: changed files whose head content to fetch.")
    args = ap.parse_args(argv)

    base_contents: dict[str, str] = {}
    head_contents: dict[str, str] = {}
    pr_meta: dict = {"labels": [], "draft": False, "author_login": "", "author_is_bot": False}
    repo_visibility = "public"
    if args.fixture:
        data = json.loads(Path(args.fixture).read_text(encoding="utf-8"))
        title, body, files, signals, system_docs = _files_from_fixture(data)
        base_contents = data.get("base_contents", {})
        head_contents = data.get("head_contents", {})
        _pr = data.get("pr", {})
        _author = _pr.get("user") if isinstance(_pr.get("user"), dict) else {}
        pr_meta = {
            "labels": _pr.get("labels") or [],
            "draft": bool(_pr.get("draft")),
            "author_login": _author.get("login", ""),
            "author_is_bot": _author.get("type") == "Bot",
        }
    elif args.pr:
        token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or None
        client = GithubClient(args.repo, token=token)
        pr = client.get_pull(args.pr)
        files = client.get_pull_files(args.pr)
        base_sha = (pr.get("base") or {}).get("sha", "")
        head_sha = (pr.get("head") or {}).get("sha", "")
        _author = pr.get("user") if isinstance(pr.get("user"), dict) else {}
        pr_meta = {
            "labels": pr.get("labels") or [],
            "draft": bool(pr.get("draft")),
            "author_login": _author.get("login", ""),
            "author_is_bot": _author.get("type") == "Bot",
        }
        try:
            _repo = client.get_repo()
            repo_visibility = str(_repo.get("visibility") or ("private" if _repo.get("private") else "public"))
        except Exception:
            repo_visibility = "unknown"
        for cf in files[: args.max_base_files]:
            content = client.get_file_at_ref(cf.path, base_sha) if base_sha else None
            if content:
                base_contents[cf.path] = content
        system_docs = {}
        if args.context_mode == "full":
            for cf in files[: args.max_head_files]:
                content = client.get_file_at_ref(cf.path, head_sha) if head_sha else None
                if content:
                    head_contents[cf.path] = content
            systems_md = client.get_file_at_ref("docs/SYSTEMS.md", base_sha) if base_sha else None
            if systems_md:
                system_docs = {"SYSTEMS.md": systems_md}
        elif args.plan_only and head_sha:
            for cf in files[: args.max_base_files]:
                content = client.get_file_at_ref(cf.path, head_sha)
                if content:
                    head_contents[cf.path] = content
        title, body = pr.get("title", ""), pr.get("body")
        signals = {
            "files_changed": len(files),
            "additions": sum(f.additions for f in files),
            "deletions": sum(f.deletions for f in files),
            "files": [f.path for f in files],
            "labels": [x.get("name", "") if isinstance(x, dict) else str(x) for x in pr_meta["labels"]],
            "draft": pr_meta["draft"],
        }
    else:
        ap.error("--pr or --fixture is required")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if args.plan_only:
        plan = build_shard_plan(
            files, max_shards=args.max_shards,
            title=title, head_contents=head_contents or base_contents,
        )
        classification = classify_pr(files, pr_meta)
        plan["pr_class"] = classification["pr_class"]
        plan["gemini_thinking"] = classification["thinking"]
        plan["gemini_budget_tokens"] = classification["budget_tokens"]
        plan["repo_visibility"] = repo_visibility
        (out / "shard-plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
        gh_out = os.environ.get("GITHUB_OUTPUT")
        if gh_out:
            with open(gh_out, "a", encoding="utf-8") as fh:
                fh.write(f"shard_count={plan['shard_count']}\n")
                fh.write(f"total_files={plan['total_files']}\n")
                fh.write(f"viable_tokens_est={plan['viable_tokens_est']}\n")
                fh.write(f"static_findings_count={len(plan.get('static_findings') or [])}\n")
                fh.write(f"pr_class={plan['pr_class']}\n")
                fh.write(f"gemini_thinking={plan['gemini_thinking']}\n")
                fh.write(f"gemini_budget_tokens={plan['gemini_budget_tokens']}\n")
                fh.write(f"repo_visibility={plan['repo_visibility']}\n")
        print(f"wrote {out}/shard-plan.json (shard_count={plan['shard_count']}, "
              f"max_shards={plan['max_shards']}, viable_tok~={plan['viable_tokens_est']}, "
              f"total_files={plan['total_files']}, dropped={len(plan['dropped_files'])}, "
              f"static={len(plan.get('static_findings') or [])})")
        return 0

    total_files_override = len(files)
    shard_count = 1
    pr_contract_header = ""
    if args.shard_plan:
        plan = json.loads(Path(args.shard_plan).read_text(encoding="utf-8"))
        assignments = plan.get("assignments") or []
        shard_count = max(1, len(assignments))
        total_files_override = int(plan.get("total_files") or len(files))
        pr_contract_header = str(plan.get("pr_contract_header") or "")
        if args.shard_index >= len(assignments):
            raise SystemExit(f"shard_index {args.shard_index} out of range (shard_count={shard_count})")
        assigned = set(assignments[args.shard_index])
        files = [f for f in files if f.path in assigned]

    classification = classify_pr(files, pr_meta)
    if args.budget_tokens:
        effective_budget = args.budget_tokens
    elif args.context_mode == "full":
        effective_budget = classification["budget_tokens"]
    else:
        effective_budget = budget_for_tier(args.cpu_tier) if args.cpu_tier else 5000
    per_file_lines = args.per_file_lines or (4000 if args.context_mode == "full" else 160)
    contents_for_context = head_contents or base_contents
    if args.context_mode == "full" and not pr_contract_header:
        pr_contract_header = build_pr_contract_header(title, files, head_contents=contents_for_context)
        static = run_static_checks(files, head_contents=contents_for_context)
        if static:
            pr_contract_header += "\n[static checks]\n" + "\n".join(
                f"- {s['path']}:{s['line']}: {s['issue']}" for s in static[:20]
            )
    packet = build_packet(
        title=title, body=body, files=files, signals=signals,
        system_docs=system_docs, base_contents=contents_for_context,
        pr_contract_header=pr_contract_header,
        config=PacketConfig(budget_tokens=effective_budget, per_file_line_cap=per_file_lines),
    )
    (out / "packet.md").write_text(packet.prompt_text, encoding="utf-8")
    (out / "packet.json").write_text(json.dumps({
        "valid_lines": packet.valid_lines,
        "shown_lines": {p: {str(k): v for k, v in lines.items()} for p, lines in packet.shown_lines.items()},
        "elided_files": packet.elided_files,
        "elided_line_count": packet.elided_line_count,
        "total_files": total_files_override,
        "shard_index": args.shard_index,
        "shard_count": shard_count,
        "budget_tokens": packet.est_tokens,
        "nonce": packet.nonce,
    }, indent=2), encoding="utf-8")
    print(f"wrote {out}/packet.md + packet.json (shard {args.shard_index + 1}/{shard_count}, "
          f"{packet.est_tokens} est. tokens, {len(packet.shown_lines)} files packed, "
          f"{len(packet.elided_files)} elided)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
