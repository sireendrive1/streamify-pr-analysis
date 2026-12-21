"""Fan-in merger for multi-shard PR analysis (v1.3.0).

Reads every shard-result.json downloaded from winning AVX-512 shards,
deduplicates findings by (path, line, category), sorts by severity,
computes true union coverage across all shards, and renders ONE sticky
comment markdown file ready for analyzer.comment.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .render import render_comment

SEVERITY_ORDER = {"blocker": 0, "major": 1}
RISK_ORDER = {"low": 0, "medium": 1, "high": 2}
MAX_FALLBACK_FACT_BULLETS = 5


def _dedupe_preserve(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        s = str(item or "").strip()
        if not s:
            continue
        key = s.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(s)
    return out


def merge_shard_records(records: list[dict], *, head_sha: str = "",
                        planned_shards: int = 0,
                        total_files: int = 0,
                        dropped_files: list[str] | None = None,
                        fallback_status: str = "",
                        reduced_summary: str = "",
                        verified_findings: list[dict] | None = None,
                        critic_rejected: list[dict] | None = None,
                        stage_latencies: dict | None = None) -> tuple[dict, str]:
    """Merge 0..N shard records into one (merged_record, comment_markdown)."""
    if fallback_status and not records:
        comment = render_comment({}, model_label="analyzer", head_sha=head_sha,
                                 fallback_status=fallback_status)
        return {"status": f"FALLBACK:{fallback_status}", "accepted": 0, "dropped": 0,
                "shards_completed": 0, "shards_planned": planned_shards}, comment

    if not records:
        fb = fallback_status or "NO_SHARD_RESULTS"
        comment = render_comment({}, model_label="analyzer", head_sha=head_sha,
                                 fallback_status=fb)
        return {"status": f"FALLBACK:{fb}", "accepted": 0, "dropped": 0,
                "shards_completed": 0, "shards_planned": planned_shards}, comment

    ok_records = [r for r in records if r.get("status") == "OK"]
    if not ok_records:
        statuses = sorted({str(r.get("status") or "UNKNOWN") for r in records})
        fb = statuses[0].removeprefix("FALLBACK:")
        comment = render_comment({}, model_label="analyzer", head_sha=head_sha,
                                 fallback_status=fb)
        return {"status": f"FALLBACK:{fb}", "accepted": 0, "dropped": 0,
                "shards_completed": len(records), "shards_planned": planned_shards}, comment

    best_risk = max(
        (str((r.get("result") or {}).get("risk") or "low") for r in ok_records),
        key=lambda rk: RISK_ORDER.get(rk, -1),
    )
    risk_rationale = next(
        (str((r.get("result") or {}).get("risk_rationale") or "")
         for r in ok_records
         if (r.get("result") or {}).get("risk") == best_risk and (r.get("result") or {}).get("risk_rationale")),
        "",
    )
    sorted_ok = sorted(ok_records, key=lambda x: int(x.get("shard_index", 0)))
    file_facts: list[str] = []
    for r in sorted_ok:
        raw_facts = r.get("file_facts") or (r.get("result") or {}).get("file_facts") or []
        file_facts.extend(str(x).strip() for x in raw_facts if str(x).strip())
    file_facts = _dedupe_preserve(file_facts)

    if reduced_summary.strip():
        merged_summary = reduced_summary.strip()
    elif file_facts:
        bullets = [f"- {fact}" for fact in file_facts[:MAX_FALLBACK_FACT_BULLETS]]
        extra = len(file_facts) - MAX_FALLBACK_FACT_BULLETS
        if extra > 0:
            bullets.append(f"- _…and {extra} more file change(s)_")
        merged_summary = "\n".join(bullets)
    else:
        summaries = _dedupe_preserve([
            str((r.get("result") or {}).get("summary") or "").strip()
            for r in sorted_ok
        ])
        merged_summary = "\n".join(f"- {s}" for s in summaries[:MAX_FALLBACK_FACT_BULLETS])

    seen_keys: set[tuple] = set()
    merged_findings: list[dict] = []
    for r in sorted_ok:
        for f in (r.get("accepted_findings") or []):
            bug_class = str(f.get("bug_class") or f.get("category") or "")
            key = (str(f.get("path") or ""), int(f.get("line") or 0), bug_class)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            merged_findings.append(f)

    if verified_findings is not None:
        merged_findings = list(verified_findings)
    merged_findings.sort(
        key=lambda f: (SEVERITY_ORDER.get(str(f.get("severity") or ""), 9),
                       str(f.get("path") or ""),
                       int(f.get("line") or 0))
    )

    reviewed_set: set[str] = set()
    elided_set: set[str] = set(dropped_files or [])
    total_prompt_tok = 0
    total_dropped_ungrounded = 0
    for r in ok_records:
        reviewed_set.update(r.get("reviewed_files") or [])
        elided_set.update(r.get("elided_files") or [])
        total_prompt_tok += int(r.get("prompt_tokens_est") or 0)
        total_dropped_ungrounded += int(r.get("dropped") or 0)
    # Files assigned to failed shards must still be accounted for as elided so
    # reviewed + elided always equals total_files (PR #717 bug: Shard 1 crashed
    # and its 2 code files vanished from the coverage disclosure).
    failed_records = [r for r in records if r.get("status") != "OK"]
    for r in failed_records:
        elided_set.update(r.get("reviewed_files") or [])
        elided_set.update(r.get("elided_files") or [])
    elided_set -= reviewed_set
    computed_total = total_files or max(
        [int(r.get("total_files") or 0) for r in records] + [len(reviewed_set) + len(elided_set)]
    )

    shard_count_actual = max(planned_shards, len(records))
    first_model = str(ok_records[0].get("model_label") or "")
    if not first_model:
        quant = ok_records[0].get("quant", "Q4_K_M")
        first_model = f"Qwen3.5-4B ({quant})"
    if shard_count_actual > 1:
        fail_note = f", {len(failed_records)} failed" if failed_records else ""
        model_label = f"{first_model} · {len(ok_records)}/{shard_count_actual} shards{fail_note}"
    else:
        model_label = first_model

    latencies: dict = {}
    map_elapsed = [float(r.get("elapsed_s") or 0.0) for r in ok_records if r.get("elapsed_s") is not None]
    if map_elapsed:
        latencies["map"] = round(max(map_elapsed), 1)
    if stage_latencies:
        latencies.update(stage_latencies)
    dropped_reasons: list[dict] = []
    for r in sorted_ok:
        dropped_reasons.extend(r.get("dropped_reasons") or [])
    if critic_rejected:
        dropped_reasons.extend(critic_rejected)
    candidates_screened = len(merged_findings) + total_dropped_ungrounded + len(critic_rejected or [])
    audit = {
        "total_files": computed_total,
        "reviewed_files": len(reviewed_set),
        "candidates_screened": candidates_screened,
        "candidates_kept": len(merged_findings),
        "latencies": latencies,
        "rejected": dropped_reasons,
    }

    merged_result = {
        "summary": merged_summary,
        "risk": best_risk,
        "risk_rationale": risk_rationale,
        "findings": merged_findings,
    }
    comment = render_comment(
        merged_result,
        dropped_count=total_dropped_ungrounded,
        model_label=model_label,
        head_sha=head_sha,
        elided_files=sorted(elided_set),
        total_files=computed_total,
        reviewed_files=len(reviewed_set),
        prompt_tokens=total_prompt_tok,
        audit=audit,
    )
    record = {
        "status": "OK",
        "risk": best_risk,
        "accepted": len(merged_findings),
        "dropped": total_dropped_ungrounded,
        "file_facts": file_facts,
        "reviewed_files": sorted(reviewed_set),
        "elided_files": sorted(elided_set),
        "total_files": computed_total,
        "prompt_tokens_est": total_prompt_tok,
        "shards_completed": len(ok_records),
        "shards_planned": shard_count_actual,
        "audit": audit,
        "findings": merged_findings,
    }
    return record, comment


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Merge shard-result.json artifacts into one sticky comment.")
    ap.add_argument("--input-dir", required=True, help="Directory searched recursively for spike-result.json.")
    ap.add_argument("--plan-json", default="", help="Optional shard-plan.json for total_files/dropped_files.")
    ap.add_argument("--critic-json", default="", help="Optional critic-result.json from Stage 2/3.")
    ap.add_argument("--out-dir", default="merged")
    ap.add_argument("--head-sha", default="")
    ap.add_argument("--fallback-status", default="")
    args = ap.parse_args(argv)

    records: list[dict] = []
    for path in sorted(Path(args.input_dir).rglob("spike-result.json")):
        records.append(json.loads(path.read_text(encoding="utf-8")))

    planned_shards = 0
    total_files = 0
    dropped_files: list[str] = []
    if args.plan_json and Path(args.plan_json).exists():
        plan = json.loads(Path(args.plan_json).read_text(encoding="utf-8"))
        planned_shards = int(plan.get("shard_count") or 0)
        total_files = int(plan.get("total_files") or 0)
        dropped_files = list(plan.get("dropped_files") or [])

    reduced_summary = ""
    verified_findings: list[dict] | None = None
    critic_rejected: list[dict] | None = None
    stage_latencies: dict | None = None
    if args.critic_json and Path(args.critic_json).exists():
        critic = json.loads(Path(args.critic_json).read_text(encoding="utf-8"))
        if critic.get("status") == "OK":
            reduced_summary = str(critic.get("reduced_summary") or "")
            verified_findings = list(critic.get("kept_findings") or [])
            critic_rejected = list(critic.get("rejected") or [])
            stage_latencies = dict(critic.get("latencies") or {})

    merged, comment = merge_shard_records(
        records,
        head_sha=args.head_sha,
        planned_shards=planned_shards,
        total_files=total_files,
        dropped_files=dropped_files,
        fallback_status=args.fallback_status,
        reduced_summary=reduced_summary,
        verified_findings=verified_findings,
        critic_rejected=critic_rejected,
        stage_latencies=stage_latencies,
    )
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "merged-result.json").write_text(json.dumps(merged, indent=2), encoding="utf-8")
    (out / "comment-preview.md").write_text(comment, encoding="utf-8")
    print(f"[merge] status={merged['status']} shards={merged['shards_completed']}/{merged['shards_planned']} "
          f"accepted={merged['accepted']} dropped={merged['dropped']} "
          f"reviewed={len(merged.get('reviewed_files') or [])}/{merged.get('total_files', 0)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
