"""Markdown sanitizer + sticky-comment renderer (RFC-011 output contract)."""
from __future__ import annotations

import re

MARKER = "<!-- streamify-ai-pr-review:v1 -->"
MAX_COMMENT_CHARS = 60_000


def sanitize_text(text: object) -> str:
    """Strip HTML/images/URLs and neutralize @mentions in model-supplied text."""
    s = str(text or "")
    s = re.sub(r"<!--.*?-->", "", s, flags=re.S)
    s = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", s)  # markdown images (tracking pixels)
    s = re.sub(r"<[^>]+>", "", s)  # raw HTML
    s = re.sub(r"https?://\S+", "", s)  # external links
    s = re.sub(r"(?<![\w])@([A-Za-z0-9_-]+)", lambda m: "@\u200b" + m.group(1), s)  # defang mentions
    s = re.sub(r"\n{3,}", "\n\n", s).strip()
    return s


def render_comment(result: dict, *, dropped_count: int = 0,
                   model_label: str = "unknown", head_sha: str = "",
                   fallback_status: str | None = None,
                   elided_files: list[str] | None = None,
                   total_files: int = 0,
                   reviewed_files: int = 0,
                   prompt_tokens: int = 0,
                   audit: dict | None = None) -> str:
    lines = [MARKER, f"<!-- sha:{head_sha} -->", "### AI PR Review (advisory)", ""]
    if fallback_status:
        lines.append(f"AI analysis unavailable: `{fallback_status}`. Deterministic digest below applies.")
        lines.append("")
        return "\n".join(lines)[:MAX_COMMENT_CHARS]
    lines.append(f"**Risk:** `{sanitize_text(result.get('risk', '?'))}` — {sanitize_text(result.get('risk_rationale', ''))}")
    lines.append("")
    summary = sanitize_text(result.get("summary", ""))
    if summary:
        lines.append(summary)
        lines.append("")
    findings = result.get("findings") or []
    if findings:
        lines.append("#### Findings")
        for f in findings:
            bug_class = f.get("bug_class") or f.get("category")
            lines.append(
                f"- **[{sanitize_text(f.get('severity'))}/{sanitize_text(bug_class)}]** "
                f"`{f.get('path')}:{f.get('line')}` — {sanitize_text(f.get('issue'))} "
                f"_{sanitize_text(f.get('suggestion'))}_"
            )
        lines.append("")
    else:
        lines.append("No high-confidence defects found.")
        lines.append("")
    elided = elided_files or []
    if elided:
        tot = total_files or (reviewed_files + len(elided))
        tok_part = f", {prompt_tokens} tok" if prompt_tokens else ""
        lines.append(
            f"**Coverage:** reviewed `{reviewed_files}/{tot}` files (high-risk hunks{tok_part}); "
            f"`{len(elided)}` elided."
        )
        lines.append(f"<details><summary>Unreviewed / elided files ({len(elided)})</summary>")
        lines.append("")
        for p in elided[:80]:
            lines.append(f"- `{sanitize_text(p)}`")
        if len(elided) > 80:
            lines.append(f"- _…and {len(elided) - 80} more_")
        lines.append("")
        lines.append("</details>")
        lines.append("")
    if audit:
        lines.append("<details><summary>Audit</summary>")
        lines.append("")
        cov_total = audit.get("total_files", total_files)
        cov_rev = audit.get("reviewed_files", reviewed_files)
        if cov_total:
            lines.append(f"- **Files covered:** `{cov_rev}/{cov_total}`")
        if "candidates_screened" in audit and "candidates_kept" in audit:
            lines.append(
                f"- **Candidates:** `{audit['candidates_screened']}` screened -> `{audit['candidates_kept']}` kept"
            )
        latencies = audit.get("latencies") or {}
        if latencies:
            parts = [f"{sanitize_text(k)} `{v}s`" for k, v in latencies.items() if v is not None]
            if parts:
                lines.append("- **Stage latency:** " + ", ".join(parts))
        rejected = audit.get("rejected") or []
        if rejected:
            lines.append(f"- **Rejected ({len(rejected)}):**")
            for r in rejected[:20]:
                loc = f"{r.get('path', '')}:{r.get('line', '')}" if r.get("path") else "candidate"
                lines.append(f"  - `{sanitize_text(loc)}` — `{sanitize_text(r.get('reason', ''))}`")
        lines.append("")
        lines.append("</details>")
        lines.append("")
    lines.append(
        f"_Model `{model_label}` · head `{head_sha[:12]}`"
        + (f" · {dropped_count} ungrounded finding(s) dropped" if dropped_count else "")
        + " · advisory only, not a merge gate. React 👍/👎 if useful._"
    )
    body = "\n".join(lines)
    if len(body) > MAX_COMMENT_CHARS:
        body = body[:MAX_COMMENT_CHARS] + "\n…[truncated]"
    return body
