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

SEVERITY_ORDER = {"blocker": 0, "major": 1, "minor": 2}
RISK_ORDER = {"low": 0, "medium": 1, "high": 2}


def merge_shard_records(records: list[dict], *, head_sha: str = "",
                        planned_shards: int = 0,
                        total_files: int = 0,
                        dropped_files: list[str] | None = None,
                        fallback_status: str = "") -> tuple[dict, str]:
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
    summaries = [
        str((r.get("result") or {}).get("summary") or "").strip()
        for r in sorted(ok_records, key=lambda x: int(x.get("shard_index", 0)))
        if str((r.get("result") or {}).get("summary") or "").strip()
    ]
    if len(summaries) == 1:
        merged_summary = summaries[0]
    else:
        merged_summary = " ".join(f"[Shard {i + 1}] {s}" for i, s in enumerate(summaries))

    seen_keys: set[tuple] = set()
    merged_findings: list[dict] = []
    for r in sorted(ok_records, key=lambda x: int(x.get("shard_index", 0))):
        for f in (r.get("accepted_findings") or []):
            key = (str(f.get("path") or ""), int(f.get("line") or 0), str(f.get("category") or ""))
            if key in seen_keys:
                continue
            seen_keys.add(key)
            merged_findings.append(f)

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
    )
    record = {
        "status": "OK",
        "risk": best_risk,
        "accepted": len(merged_findings),
        "dropped": total_dropped_ungrounded,
        "reviewed_files": sorted(reviewed_set),
        "elided_files": sorted(elided_set),
        "total_files": computed_total,
        "prompt_tokens_est": total_prompt_tok,
        "shards_completed": len(ok_records),
        "shards_planned": shard_count_actual,
        "findings": merged_findings,
    }
    return record, comment


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Merge shard-result.json artifacts into one sticky comment.")
    ap.add_argument("--input-dir", required=True, help="Directory searched recursively for spike-result.json.")
    ap.add_argument("--plan-json", default="", help="Optional shard-plan.json for total_files/dropped_files.")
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

    merged, comment = merge_shard_records(
        records,
        head_sha=args.head_sha,
        planned_shards=planned_shards,
        total_files=total_files,
        dropped_files=dropped_files,
        fallback_status=args.fallback_status,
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
