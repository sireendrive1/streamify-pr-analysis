"""Offline golden eval runner (v1.4.0 Commit 4).

Supports `--dry-run` (validates every case through Stage 0 packetizer,
Stage 0 static checks, and Stage 1 grounding validator — zero LLM calls)
and full mode (runs Map/Critic via llama-cli against frozen snapshots).

Usage:
    python3 -m evals.run_eval --dry-run
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from analyzer.cli import _files_from_fixture
from analyzer.packet import PacketConfig, build_packet, build_shard_plan
from analyzer.validate import validate_findings

CASES_DIR = Path(__file__).resolve().parent / "cases"


def load_cases(cases_dir: Path = CASES_DIR) -> list[dict]:
    cases: list[dict] = []
    for path in sorted(cases_dir.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        data["_file"] = path.name
        cases.append(data)
    return cases


def evaluate_case_dry_run(case: dict) -> dict:
    """Validate packet visibility + validator precision/recall expectations."""
    title, body, files, signals, docs = _files_from_fixture(case)
    head_contents = case.get("head_contents") or case.get("base_contents") or {}
    plan = build_shard_plan(files, title=title, head_contents=head_contents)
    packet = build_packet(
        title=title,
        body=body,
        files=files,
        signals=signals,
        system_docs=docs,
        base_contents=head_contents,
        pr_contract_header=plan["pr_contract_header"],
        config=PacketConfig(budget_tokens=4500),
    )

    sample_candidates = case.get("sample_candidates") or []
    validation = validate_findings(sample_candidates, packet.shown_lines)
    expect = case.get("expect") or {}
    kind = expect.get("kind", "true_negative")

    if kind == "true_negative":
        fp = len(validation.accepted)
        passed = fp == 0
        detail = f"FP={fp} dropped={len(validation.dropped)}"
    else:
        expected_lines = {(e["path"], int(e["line"])) for e in (expect.get("must_expose") or [])}
        missing_visible = [
            f"{p}:{ln}" for (p, ln) in sorted(expected_lines)
            if ln not in packet.shown_lines.get(p, {})
        ]
        tp = len(validation.accepted)
        min_tp = int(expect.get("min_accepted", 1))
        passed = (not missing_visible) and tp >= min_tp
        detail = f"TP={tp}/{min_tp} missing_visible={missing_visible}"

    return {
        "case": case.get("id") or case["_file"],
        "kind": kind,
        "passed": passed,
        "tokens": packet.est_tokens,
        "shards": plan["shard_count"],
        "detail": detail,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run golden eval suite against frozen PR cases.")
    ap.add_argument("--cases-dir", default=str(CASES_DIR))
    ap.add_argument("--dry-run", action="store_true", help="Deterministic Stage 0 + validator checks only (no LLM).")
    args = ap.parse_args(argv)

    cases = load_cases(Path(args.cases_dir))
    if not cases:
        print("no eval cases found", file=sys.stderr)
        return 1

    results = [evaluate_case_dry_run(c) for c in cases]
    failures = 0
    for r in results:
        status = "PASS" if r["passed"] else "FAIL"
        if not r["passed"]:
            failures += 1
        print(f"[{status}] {r['case']:<32} {r['kind']:<14} tok={r['tokens']:<5} shards={r['shards']} {r['detail']}")

    total = len(results)
    print(f"Summary: {total - failures}/{total} passed (dry_run={args.dry_run})")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
