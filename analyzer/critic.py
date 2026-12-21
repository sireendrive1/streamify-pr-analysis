"""Stage 2 (Adversarial Critic) & Stage 3 (Reduce) runner (v1.4.0 Commit 3).

Reads shard-result artifacts, hydrates +/-25 lines + referenced symbol defs
for up to MAX_CANDIDATES surviving candidates, prosecutes each candidate under
a presumption-of-innocence prompt with thinking enabled, then calls the same
model once more to synthesize a single 3-bullet architectural summary.

Inference runs under a scrubbed env (no GH_TOKEN) via analyzer.spike helpers.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .context import hydrate_candidate_context
from .packet import est_tokens
from .spike import (
    _run_with_sigint_grace,
    build_command,
    clean_env,
    compute_ctx,
    extract_json,
)

MAX_CANDIDATES = 8
CRITIC_N_PREDICT = 450
CRITIC_THINKING_BUDGET = 250
CRITIC_TIMEOUT_S = 120
REDUCE_N_PREDICT = 220
REDUCE_TIMEOUT_S = 60

VALID_REASONS = {
    "FACTUAL_ERROR",
    "FIX_REGRESSION",
    "WRONG_LINE",
    "STYLE_NIT",
    "UNPROVEN_CONTRADICTION",
}
SEVERITY_ORDER = {"blocker": 0, "major": 1}

REDUCE_JSON_SCHEMA: dict = {
    "type": "object",
    "additionalProperties": False,
    "required": ["bullets"],
    "properties": {
        "bullets": {
            "type": "array",
            "items": {"type": "string"},
        }
    },
}


def collect_candidates(records: list[dict], *, max_candidates: int = MAX_CANDIDATES) -> list[dict]:
    """Deduplicate and prioritize Stage 1 surviving candidates for Stage 2."""
    seen: set[tuple] = set()
    out: list[dict] = []
    for r in sorted(records, key=lambda x: int(x.get("shard_index", 0))):
        if r.get("status") != "OK":
            continue
        for f in (r.get("accepted_findings") or []):
            bug_class = str(f.get("bug_class") or f.get("category") or "")
            key = (str(f.get("path") or ""), int(f.get("line") or 0), bug_class)
            if key in seen:
                continue
            seen.add(key)
            out.append(f)
    out.sort(
        key=lambda f: (
            SEVERITY_ORDER.get(str(f.get("severity") or ""), 9),
            str(f.get("path") or ""),
            int(f.get("line") or 0),
        )
    )
    return out[:max_candidates]


def collect_file_facts(records: list[dict]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for r in sorted(records, key=lambda x: int(x.get("shard_index", 0))):
        if r.get("status") != "OK":
            continue
        for item in (r.get("file_facts") or (r.get("result") or {}).get("file_facts") or []):
            s = str(item or "").strip()
            if not s or s.lower() in seen:
                continue
            seen.add(s.lower())
            out.append(s)
    return out


def _build_critic_prompt(system_text: str, candidate: dict, hydrated_context: str) -> str:
    payload = json.dumps({
        "severity": candidate.get("severity"),
        "bug_class": candidate.get("bug_class") or candidate.get("category"),
        "path": candidate.get("path"),
        "line": candidate.get("line"),
        "evidence_quote": candidate.get("evidence_quote"),
        "trigger_sequence": candidate.get("trigger_sequence"),
        "fix_safety_check": candidate.get("fix_safety_check"),
        "issue": candidate.get("issue"),
        "suggestion": candidate.get("suggestion"),
    }, indent=2)
    return (
        f"{system_text.strip()}\n\n"
        f"## Candidate claim\n```json\n{payload}\n```\n\n"
        f"## Hydrated repository context\n{hydrated_context}\n"
    )


def verify_candidates(
    candidates: list[dict],
    *,
    llama_cli: str,
    model: str,
    system_prompt: Path,
    head_contents: dict[str, str],
    work_dir: Path,
    stream: bool = False,
    timeout_s: int = CRITIC_TIMEOUT_S,
) -> tuple[list[dict], list[dict], float]:
    """Run adversarial verification over candidates. Returns (kept, rejected, elapsed_s)."""
    work_dir.mkdir(parents=True, exist_ok=True)
    system_text = system_prompt.read_text(encoding="utf-8")
    kept: list[dict] = []
    rejected: list[dict] = []
    started = time.monotonic()

    for idx, cand in enumerate(candidates):
        path = str(cand.get("path") or "")
        line = int(cand.get("line") or 0)
        hydrated = hydrate_candidate_context(path, line, head_contents=head_contents)
        prompt_text = _build_critic_prompt(system_text, cand, hydrated)
        prompt_file = work_dir / f"critic-{idx}.txt"
        prompt_file.write_text(prompt_text, encoding="utf-8")
        ctx = compute_ctx(est_tokens(prompt_text), CRITIC_N_PREDICT)
        cmd = build_command(
            llama_cli, model, str(prompt_file),
            n_predict=CRITIC_N_PREDICT,
            reasoning_budget=CRITIC_THINKING_BUDGET,
            thinking=True,
            ctx=ctx,
        )
        if stream:
            print(f"[critic] verifying {idx + 1}/{len(candidates)} {path}:{line} ctx={ctx}", flush=True)
        rc, stdout_text, _stderr_text, timed_out = _run_with_sigint_grace(
            cmd, clean_env(llama_cli), timeout_s, stream=stream
        )
        if timed_out or rc != 0:
            rejected.append({
                "path": path,
                "line": line,
                "reason": "CRITIC_TIMEOUT" if timed_out else f"CRITIC_EXIT_{rc}",
                "rationale": "Verification did not complete; dropping under presumption of innocence.",
            })
            continue
        try:
            verdict_obj = extract_json(stdout_text)
        except Exception:
            rejected.append({
                "path": path,
                "line": line,
                "reason": "CRITIC_BAD_JSON",
                "rationale": "Critic output was not valid JSON.",
            })
            continue

        verdict = str(verdict_obj.get("verdict") or "").strip().upper()
        confidence = str(verdict_obj.get("confidence") or "").strip().lower()
        reason_code = str(verdict_obj.get("reason_code") or "UNPROVEN_CONTRADICTION").strip().upper()
        rationale = str(verdict_obj.get("rationale") or "").strip()

        if verdict == "KEEP" and confidence in ("high", "medium"):
            kept.append({**cand, "critic_confidence": confidence, "critic_rationale": rationale})
        else:
            if reason_code not in VALID_REASONS:
                reason_code = "LOW_CONFIDENCE" if verdict == "KEEP" else "UNPROVEN_CONTRADICTION"
            rejected.append({
                "path": path,
                "line": line,
                "reason": reason_code,
                "rationale": rationale,
            })

    return kept, rejected, round(time.monotonic() - started, 1)


def _deterministic_reduce_fallback(file_facts: list[str]) -> str:
    if not file_facts:
        return ""
    bullets = [f"- {fact}" for fact in file_facts[:3]]
    extra = len(file_facts) - 3
    if extra > 0:
        bullets.append(f"- _…and {extra} more file change(s)_")
    return "\n".join(bullets)


def reduce_summary(
    file_facts: list[str],
    verified_findings: list[dict],
    *,
    llama_cli: str,
    model: str,
    system_prompt: Path,
    work_dir: Path,
    stream: bool = False,
    timeout_s: int = REDUCE_TIMEOUT_S,
) -> tuple[str, float]:
    """Synthesize one 3-bullet summary, falling back deterministically on error."""
    if not file_facts and not verified_findings:
        return "", 0.0
    work_dir.mkdir(parents=True, exist_ok=True)
    system_text = system_prompt.read_text(encoding="utf-8")
    compact_findings = [
        {
            "severity": f.get("severity"),
            "bug_class": f.get("bug_class") or f.get("category"),
            "path": f.get("path"),
            "line": f.get("line"),
            "issue": f.get("issue"),
        }
        for f in verified_findings
    ]
    prompt_text = (
        f"{system_text.strip()}\n\n"
        f"## File facts ({len(file_facts)})\n"
        + "\n".join(f"- {ff}" for ff in file_facts[:30])
        + "\n\n## Verified findings\n"
        + json.dumps(compact_findings, indent=2)
        + "\n"
    )
    prompt_file = work_dir / "reduce-prompt.txt"
    prompt_file.write_text(prompt_text, encoding="utf-8")
    schema_file = work_dir / "reduce-schema.json"
    schema_file.write_text(json.dumps(REDUCE_JSON_SCHEMA, indent=2), encoding="utf-8")
    ctx = compute_ctx(est_tokens(prompt_text), REDUCE_N_PREDICT)
    cmd = build_command(
        llama_cli, model, str(prompt_file),
        n_predict=REDUCE_N_PREDICT,
        thinking=False,
        json_schema_file=str(schema_file),
        ctx=ctx,
    )
    started = time.monotonic()
    rc, stdout_text, _stderr_text, timed_out = _run_with_sigint_grace(
        cmd, clean_env(llama_cli), timeout_s, stream=stream
    )
    elapsed = round(time.monotonic() - started, 1)
    if timed_out or rc != 0:
        return _deterministic_reduce_fallback(file_facts), elapsed
    try:
        obj = extract_json(stdout_text)
        bullets = [
            b for raw_b in (obj.get("bullets") or [])
            if (b := str(raw_b).strip().lstrip("- ").strip()) and b not in ("...", "…")
        ]
        if not bullets:
            return _deterministic_reduce_fallback(file_facts), elapsed
        return "\n".join(f"- {b}" for b in bullets[:3]), elapsed
    except Exception:
        return _deterministic_reduce_fallback(file_facts), elapsed


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage 2 Adversarial Critic & Stage 3 Reduce runner.")
    ap.add_argument("--input-dir", required=True, help="Directory searched recursively for spike-result.json.")
    ap.add_argument("--llama-cli", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--critic-prompt", default="prompts/critic-system.md")
    ap.add_argument("--reduce-prompt", default="prompts/reduce-system.md")
    ap.add_argument("--head-contents-json", default="", help="Optional path -> source JSON for candidate hydration.")
    ap.add_argument("--out-dir", default="critic-out")
    ap.add_argument("--max-candidates", type=int, default=MAX_CANDIDATES)
    ap.add_argument("--stream", action="store_true")
    args = ap.parse_args(argv)

    records: list[dict] = []
    for path in sorted(Path(args.input_dir).rglob("spike-result.json")):
        records.append(json.loads(path.read_text(encoding="utf-8")))

    head_contents: dict[str, str] = {}
    if args.head_contents_json and Path(args.head_contents_json).exists():
        head_contents = json.loads(Path(args.head_contents_json).read_text(encoding="utf-8"))

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    candidates = collect_candidates(records, max_candidates=args.max_candidates)
    file_facts = collect_file_facts(records)

    kept, rejected, critic_s = verify_candidates(
        candidates,
        llama_cli=args.llama_cli,
        model=args.model,
        system_prompt=Path(args.critic_prompt),
        head_contents=head_contents,
        work_dir=out / "work",
        stream=args.stream,
    )
    reduced_summary, reduce_s = reduce_summary(
        file_facts,
        kept,
        llama_cli=args.llama_cli,
        model=args.model,
        system_prompt=Path(args.reduce_prompt),
        work_dir=out / "work",
        stream=args.stream,
    )
    payload = {
        "status": "OK",
        "model_label": Path(args.model).name,
        "screened": len(candidates),
        "kept_findings": kept,
        "rejected": rejected,
        "reduced_summary": reduced_summary,
        "latencies": {"critic": critic_s, "reduce": reduce_s},
    }
    (out / "critic-result.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"[critic] screened={len(candidates)} kept={len(kept)} rejected={len(rejected)} "
        f"critic_s={critic_s} reduce_s={reduce_s}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
