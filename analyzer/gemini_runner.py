"""Gemini full-context lane: 1 top-model review + 1 Lite adjudication per PR.

Security posture: the diff is untrusted input. Tier-4 PR metadata sits
inside a per-run nonce fence and the system prompt declares every marked
region DATA ONLY; output is schema-constrained JSON, then grounded by
analyzer.validate (path/line/evidence_quote against citable hunks only)
before anything is rendered. Model output is data -- it never reaches a
shell, a workflow expression, or merge logic beyond the validated fields.

Quota shape (strictly free tier): the primary call goes to
gemini-3.8-flash (20 RPD/project) across a 6-project pool; if every project
is daily-exhausted the same full packet goes to gemini-3.5-flash-lite
(500 RPD/project). Critic+reduce are ONE Lite adjudication call over all
grounded candidates. Total: 2 calls per PR. On any lane-fatal failure this
exits 0 with ok=false so the workflow falls back to the Groq pool, then
AVX-512 local -- artifacts are merge-compatible throughout.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import time
from pathlib import Path

from .critic import (
    MAX_CANDIDATES,
    VALID_REASONS,
    _deterministic_reduce_fallback,
    collect_candidates,
    collect_file_facts,
)
from .gemini_pool import GeminiError, collect_gemini_keys, pt_date_str
from .packet import est_tokens
from .render import render_comment
from .spike import REVIEW_JSON_SCHEMA, extract_json, normalize_risk
from .validate import validate_findings

PROMPT_VERSION = "gemini-v1"
DEFAULT_PRIMARY_MODEL = "gemini-3.8-flash"
DEFAULT_LITE_MODEL = "gemini-3.5-flash-lite"
DEFAULT_TIMEOUT_S = 60
DEFAULT_DEADLINE_S = 150.0
DEFAULT_PRIMARY_DEADLINE_S = 15.0
TRIVIAL_TOKEN_THRESHOLD = 20_000


def _strip_additional_properties(schema: object) -> object:
    if isinstance(schema, dict):
        return {k: _strip_additional_properties(v) for k, v in schema.items()
                if k != "additionalProperties"}
    if isinstance(schema, list):
        return [_strip_additional_properties(v) for v in schema]
    return schema


REVIEW_SCHEMA_GEMINI = _strip_additional_properties(copy.deepcopy(REVIEW_JSON_SCHEMA))

ADJUDICATION_SCHEMA: dict = {
    "type": "object",
    "required": ["verdicts", "bullets"],
    "properties": {
        "verdicts": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["path", "line", "verdict", "reason_code", "rationale"],
                "properties": {
                    "path": {"type": "string"},
                    "line": {"type": "integer"},
                    "verdict": {"type": "string", "enum": ["KEEP", "REJECT"]},
                    "reason_code": {
                        "type": "string",
                        "enum": ["NONE", "LOW_CONFIDENCE", *sorted(VALID_REASONS)],
                    },
                    "rationale": {"type": "string"},
                },
            },
        },
        "bullets": {"type": "array", "items": {"type": "string"}},
    },
}

_NONCE_RE = re.compile(r"untrusted_pr_context_[0-9a-f]+")


def compute_packet_hash(
    packet_text: str,
    *,
    model: str,
    thinking_level: str,
    prompt_version: str = PROMPT_VERSION,
    budget_tokens: int = 0,
) -> str:
    """Content hash for the result cache (nonce-normalized, model-bound)."""
    normalized = _NONCE_RE.sub("untrusted_pr_context_NONCE", packet_text)
    material = "\n".join([
        normalized,
        f"model={model}",
        f"prompt={prompt_version}",
        f"thinking={thinking_level.lower()}",
        f"budget={budget_tokens}",
    ])
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _parse_json_text(text: str) -> dict:
    stripped = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        obj = json.loads(stripped)
    except json.JSONDecodeError:
        obj = extract_json(text)
    if not isinstance(obj, dict):
        raise ValueError("model output is not a JSON object")
    return obj


def run_gemini_pipeline(
    *,
    pool,
    packets_dir: Path,
    out_dir: Path,
    primary_model: str = DEFAULT_PRIMARY_MODEL,
    lite_model: str = DEFAULT_LITE_MODEL,
    thinking_level: str = "medium",
    adjudication_thinking: str = "low",
    pr_number: int = 0,
    head_sha: str = "",
    review_prompt_path: Path = Path("prompts/review-system.md"),
    critic_prompt_path: Path = Path("prompts/critic-system.md"),
    reduce_prompt_path: Path = Path("prompts/reduce-system.md"),
    max_candidates: int = MAX_CANDIDATES,
    stream: bool = False,
) -> dict:
    """Full-context review -> validate -> one Lite adjudication -> artifacts."""
    packet_dirs = sorted(
        p.parent for p in packets_dir.rglob("packet.json")
        if (p.parent / "packet.md").exists()
    )
    if not packet_dirs:
        raise GeminiError("NO_PACKETS", f"No packet.json+packet.md found under {packets_dir}")

    review_system = review_prompt_path.read_text(encoding="utf-8")
    critic_system = critic_prompt_path.read_text(encoding="utf-8")
    reduce_system = reduce_prompt_path.read_text(encoding="utf-8")
    pt_date = pt_date_str()

    shard_results_root = out_dir / "shard-results"
    critic_out_root = out_dir / "critic-out"
    shard_results_root.mkdir(parents=True, exist_ok=True)
    critic_out_root.mkdir(parents=True, exist_ok=True)

    telemetry: list[dict] = []
    validation_totals = {"raw": 0, "accepted": 0, "dropped": 0}
    shard_records: list[dict] = []
    packet_hashes: list[str] = []
    primary_models_used: list[str] = []

    def _write_telemetry(status: str, fallback_reason: str = "") -> None:
        payload = {
            "status": status,
            "fallback_reason": fallback_reason or None,
            "calls": telemetry,
            "pool": pool.stats(),
            "packet_hashes": packet_hashes,
            "prompt_version": PROMPT_VERSION,
            "primary_models_used": primary_models_used,
            "validation": dict(validation_totals),
        }
        (out_dir / "telemetry.json").write_text(
            json.dumps(payload, indent=2),
            encoding="utf-8",
        )

    def _gen(*, stage: str, model: str, system: str, user: str, thinking: str,
             schema: dict, seed: str, max_output_tokens: int = 8192,
             fail_fast: bool = False,
             per_call_deadline_s: float | None = None) -> tuple[str, dict, int]:
        started = time.monotonic()
        try:
            text, usage, slot = pool.generate(
                model=model,
                system_prompt=system,
                user_prompt=user,
                thinking_level=thinking,
                max_output_tokens=max_output_tokens,
                response_schema=schema,
                rotation_seed=seed,
                fail_fast=fail_fast,
                per_call_deadline_s=per_call_deadline_s,
            )
        except GeminiError as exc:
            telemetry.append({
                "stage": stage, "model": model, "slot": None,
                "error": exc.reason, "daily": exc.daily, "per_minute": exc.per_minute,
                "latency_s": round(time.monotonic() - started, 2),
            })
            _write_telemetry("FALLBACK", exc.reason)
            raise
        telemetry.append({
            "stage": stage, "model": model, "slot": slot + 1,
            "thinking": thinking, "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "thoughts_tokens": usage.get("thoughts_tokens", 0),
            "latency_s": round(time.monotonic() - started, 2),
        })
        return text, usage, slot

    def _seed(shard_index: int) -> str:
        return f"{pt_date}:{pr_number}:{shard_index}"

    primary_s = 0.0
    all_trivial = True
    shown_union: dict[str, dict[int, str]] = {}

    for pdir in packet_dirs:
        packet_md = (pdir / "packet.md").read_text(encoding="utf-8")
        packet = json.loads((pdir / "packet.json").read_text(encoding="utf-8"))
        shown = {p: {int(k): v for k, v in lines.items()}
                 for p, lines in packet["shown_lines"].items()}
        for path, lines in shown.items():
            shown_union.setdefault(path, {}).update(lines)
        elided_files = list(packet.get("elided_files") or [])
        total_files = int(packet.get("total_files") or (len(shown) + len(elided_files)))
        shard_index = int(packet.get("shard_index") or 0)
        packet_est = int(packet.get("budget_tokens") or est_tokens(packet_md))
        all_trivial = all_trivial and packet_est <= TRIVIAL_TOKEN_THRESHOLD

        if stream:
            print(
                f"[gemini] review shard={shard_index} files={len(shown)}/{total_files} "
                f"tok~={packet_est} model={primary_model} thinking={thinking_level}",
                flush=True,
            )

        started = time.monotonic()
        used_model = primary_model
        try:
            content, usage, slot = _gen(
                stage="primary", model=primary_model, system=review_system,
                user=packet_md, thinking=thinking_level,
                schema=REVIEW_SCHEMA_GEMINI, seed=_seed(shard_index),
                fail_fast=True, per_call_deadline_s=DEFAULT_PRIMARY_DEADLINE_S,
            )
        except GeminiError as exc:
            # Daily-exhausted / 503-overloaded / deadline on the top model
            # (per-call deadline window) -> Lite primary gets its own window.
            if stream:
                print(
                    f"[gemini] primary model={primary_model} failed "
                    f"({exc.reason}: {str(exc)[:200]}) — falling back to {lite_model}",
                    flush=True,
                )
            used_model = lite_model
            content, usage, slot = _gen(
                stage="primary-lite-fallback", model=lite_model, system=review_system,
                user=packet_md, thinking="low",
                schema=REVIEW_SCHEMA_GEMINI, seed=_seed(shard_index),
            )
        try:
            result = _parse_json_text(content)
        except Exception:
            if used_model == primary_model:
                # Schema/parse failure: one Lite retry, then lane fallback.
                if stream:
                    print(
                        f"[gemini] primary model={primary_model} returned unparseable JSON "
                        f"snippet={content[:200]!r} — retrying on {lite_model}",
                        flush=True,
                    )
                used_model = lite_model
                content, usage, slot = _gen(
                    stage="primary-lite-retry", model=lite_model, system=review_system,
                    user=packet_md, thinking="low",
                    schema=REVIEW_SCHEMA_GEMINI, seed=_seed(shard_index),
                )
                try:
                    result = _parse_json_text(content)
                except Exception as exc2:
                    _write_telemetry("FALLBACK", "GEMINI_BAD_JSON")
                    raise GeminiError(
                        "GEMINI_BAD_JSON",
                        f"shard {shard_index}: {exc2}; snippet={content[:200]!r}",
                    ) from exc2
            else:
                _write_telemetry("FALLBACK", "GEMINI_BAD_JSON")
                raise GeminiError(
                    "GEMINI_BAD_JSON",
                    f"shard {shard_index}: unparseable primary output; snippet={content[:200]!r}",
                )
        primary_s += time.monotonic() - started

        result["risk"] = normalize_risk(result.get("risk"))
        if result.get("risk") not in ("low", "medium", "high"):
            _write_telemetry("FALLBACK", "GEMINI_BAD_RISK")
            raise GeminiError("GEMINI_BAD_RISK", str(result.get("risk")))

        packet_hashes.append(compute_packet_hash(
            packet_md, model=used_model, thinking_level=thinking_level,
            budget_tokens=packet_est,
        ))
        primary_models_used.append(used_model)

        raw_candidates = result.get("candidates") if "candidates" in result else result.get("findings")
        raw_count = len(raw_candidates) if isinstance(raw_candidates, list) else 0
        file_facts = [str(x).strip() for x in (result.get("file_facts") or []) if str(x).strip()]
        validation = validate_findings(raw_candidates, shown)
        validation_totals["raw"] += raw_count
        validation_totals["accepted"] += len(validation.accepted)
        validation_totals["dropped"] += len(validation.dropped)
        if stream:
            print(
                f"[gemini] validate shard={shard_index} model={used_model} "
                f"raw={raw_count} accepted={len(validation.accepted)} "
                f"dropped={len(validation.dropped)} trivial={all_trivial}",
                flush=True,
            )
            if validation.dropped:
                reasons = ", ".join(
                    str(d.get("reason") or "?") for d in validation.dropped[:5]
                )
                print(f"[gemini] dropped reasons: {reasons}", flush=True)
        model_label = f"Gemini ({used_model})"
        summary_text = result.get("summary") or "\n".join(f"- {ff}" for ff in file_facts[:5])
        comment = render_comment(
            {**result, "summary": summary_text, "findings": validation.accepted},
            dropped_count=len(validation.dropped),
            model_label=model_label,
            head_sha=head_sha,
            fallback_status=None,
            elided_files=elided_files,
            total_files=total_files,
            reviewed_files=len(shown),
            prompt_tokens=int(usage.get("prompt_tokens") or packet_est),
        )
        record = {
            "status": "OK",
            "elapsed_s": 0.0,
            "timings": {"usage": usage},
            "runner": "gemini",
            "quant": "cloud",
            "model_label": model_label,
            "shard_index": shard_index,
            "shard_count": 1,
            "reviewed_files": sorted(shown.keys()),
            "elided_files": elided_files,
            "total_files": total_files,
            "file_facts": file_facts,
            "accepted_findings": validation.accepted,
            "dropped_reasons": [
                {
                    "path": (d["finding"] or {}).get("path", "") if isinstance(d.get("finding"), dict) else "",
                    "line": (d["finding"] or {}).get("line", 0) if isinstance(d.get("finding"), dict) else 0,
                    "reason": d.get("reason", ""),
                }
                for d in validation.dropped
            ],
            "prompt_tokens_est": int(usage.get("prompt_tokens") or packet_est),
            "thinking": thinking_level,
            "ctx": 0,
            "gemini_slot": slot + 1,
            "packet_hash": packet_hashes[-1],
            "prompt_version": PROMPT_VERSION,
            "accepted": len(validation.accepted),
            "dropped": len(validation.dropped),
            "stderr_tail": "",
            "result": result,
            "comment": comment,
        }
        shard_records.append(record)
        shard_dir = shard_results_root / f"shard-{shard_index}"
        shard_dir.mkdir(parents=True, exist_ok=True)
        (shard_dir / "spike-result.json").write_text(json.dumps(record, indent=2), encoding="utf-8")

    candidates = collect_candidates(shard_records, max_candidates=max_candidates)
    file_facts_all = collect_file_facts(shard_records)
    grounded_total = sum(len(r.get("accepted_findings") or []) for r in shard_records)

    # ok gate: zero grounded candidates on a non-trivial diff is not trustworthy.
    if grounded_total == 0 and not all_trivial:
        _write_telemetry("FALLBACK", "GEMINI_NO_GROUNDED")
        raise GeminiError(
            "GEMINI_NO_GROUNDED",
            "no candidate survived grounding on a non-trivial diff; falling through",
        )

    # One Lite adjudication over all grounded candidates.
    adjudication_s = 0.0
    kept: list[dict] = []
    rejected: list[dict] = []
    reduced_summary = ""
    if candidates:
        hunk_sections: list[str] = []
        for cand in candidates:
            path = str(cand.get("path") or "")
            lines = shown_union.get(path, {})
            body = "\n".join(f"L{no:04d} {lines[no]}" for no in sorted(lines)[:120])
            hunk_sections.append(f"FILE: {path}\n{body}")
        adj_user = (
            "## Candidates\n"
            + json.dumps(candidates, indent=2)
            + "\n\n## Citable hunks\n"
            + "\n\n".join(hunk_sections)
            + "\n"
        )
        adj_system = critic_system.strip() + "\n\n" + reduce_system.strip()
        started = time.monotonic()
        try:
            content, _usage, _slot = _gen(
                stage="adjudication", model=lite_model, system=adj_system,
                user=adj_user, thinking=adjudication_thinking,
                schema=ADJUDICATION_SCHEMA, seed=_seed(0),
            )
            obj = _parse_json_text(content)
            verdicts: dict[tuple[str, int], dict] = {}
            for v in obj.get("verdicts") or []:
                if isinstance(v, dict):
                    verdicts[(str(v.get("path") or ""), int(v.get("line") or 0))] = v
            for cand in candidates:
                path = str(cand.get("path") or "")
                line = int(cand.get("line") or 0)
                verdict = verdicts.get((path, line))
                if verdict is not None and str(verdict.get("verdict") or "").strip().upper() == "KEEP":
                    kept.append({
                        **cand,
                        "critic_confidence": str(verdict.get("confidence") or "").strip().lower(),
                        "critic_rationale": str(verdict.get("rationale") or "").strip(),
                    })
                else:
                    reason_code = str(
                        (verdict or {}).get("reason_code") or "UNPROVEN_CONTRADICTION"
                    ).strip().upper()
                    if reason_code not in VALID_REASONS and reason_code != "LOW_CONFIDENCE":
                        reason_code = "UNPROVEN_CONTRADICTION"
                    rejected.append({
                        "path": path,
                        "line": line,
                        "reason": reason_code,
                        "rationale": str((verdict or {}).get("rationale") or "No adjudication verdict."),
                    })
            bullets = [
                b for raw_b in (obj.get("bullets") or [])
                if (b := str(raw_b).strip().lstrip("- ").strip()) and b not in ("...", "…")
            ]
            reduced_summary = (
                "\n".join(f"- {b}" for b in bullets[:3])
                if bullets else _deterministic_reduce_fallback(file_facts_all)
            )
        except Exception:
            # Adjudication is best-effort: never discard grounded top-model work.
            kept = list(candidates)
            rejected = []
            reduced_summary = _deterministic_reduce_fallback(file_facts_all)
        adjudication_s = round(time.monotonic() - started, 1)
    else:
        reduced_summary = _deterministic_reduce_fallback(file_facts_all)

    critic_payload = {
        "status": "OK",
        "model_label": f"Gemini ({lite_model} adjudication)",
        "screened": len(candidates),
        "kept_findings": kept,
        "rejected": rejected,
        "reduced_summary": reduced_summary,
        "latencies": {"primary": round(primary_s, 1), "adjudication": adjudication_s},
        "runner": "gemini",
        "primary_models_used": primary_models_used,
        "packet_hashes": packet_hashes,
        "prompt_version": PROMPT_VERSION,
        "gemini_keys_used": pool.keys_used(),
        "gemini_keys_total": pool.size,
        "gemini_pool": pool.stats(),
    }
    (critic_out_root / "critic-result.json").write_text(
        json.dumps(critic_payload, indent=2), encoding="utf-8"
    )
    _write_telemetry("OK")

    return {
        "status": "OK",
        "shards": len(shard_records),
        "screened": len(candidates),
        "kept": len(kept),
        "rejected": len(rejected),
        "primary_s": round(primary_s, 1),
        "adjudication_s": adjudication_s,
        "primary_model": primary_model,
        "lite_model": lite_model,
        "primary_models_used": primary_models_used,
        "packet_hashes": packet_hashes,
        "prompt_version": PROMPT_VERSION,
        "gemini_keys_used": pool.keys_used(),
        "gemini_keys_total": pool.size,
        "gemini_pool": pool.stats(),
    }


def _write_gh_output(ok: bool, reason: str, primary_model: str = "", lite_model: str = "",
                     packet_hashes: list[str] | None = None) -> None:
    gh_out = os.environ.get("GITHUB_OUTPUT")
    if not gh_out:
        return
    with open(gh_out, "a", encoding="utf-8") as fh:
        fh.write(f"ok={'true' if ok else 'false'}\n")
        fh.write(f"reason={reason}\n")
        if primary_model:
            fh.write(f"primary_model={primary_model}\n")
        if lite_model:
            fh.write(f"lite_model={lite_model}\n")
        if packet_hashes:
            fh.write(f"packet_hash={packet_hashes[0]}\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Gemini full-context PR analyzer (falls back on error).")
    ap.add_argument("--packets-dir", default="")
    ap.add_argument("--out-dir", default="gemini-out")
    ap.add_argument("--primary-model", default=os.environ.get("GEMINI_PRIMARY_MODEL") or DEFAULT_PRIMARY_MODEL)
    ap.add_argument("--lite-model", default=os.environ.get("GEMINI_FALLBACK_MODEL") or DEFAULT_LITE_MODEL)
    ap.add_argument("--thinking-level", default=os.environ.get("GEMINI_THINKING_LEVEL") or "medium")
    ap.add_argument("--adjudication-thinking", default="low")
    ap.add_argument("--review-prompt", default="prompts/review-system.md")
    ap.add_argument("--critic-prompt", default="prompts/critic-system.md")
    ap.add_argument("--reduce-prompt", default="prompts/reduce-system.md")
    ap.add_argument("--head-sha", default="")
    ap.add_argument("--pr-number", type=int, default=0)
    ap.add_argument("--timeout-seconds", type=int, default=DEFAULT_TIMEOUT_S)
    ap.add_argument("--deadline-seconds", type=float, default=DEFAULT_DEADLINE_S)
    ap.add_argument("--stream", action="store_true")
    ap.add_argument("--hash-packet", default="", help="Print cache hash for a packet.md and exit.")
    ap.add_argument("--hash-model", default="")
    ap.add_argument("--hash-thinking", default="")
    ap.add_argument("--hash-budget", type=int, default=0)
    args = ap.parse_args(argv)

    if args.hash_packet:
        digest = compute_packet_hash(
            Path(args.hash_packet).read_text(encoding="utf-8"),
            model=args.hash_model or args.primary_model,
            thinking_level=args.hash_thinking or args.thinking_level,
            budget_tokens=args.hash_budget,
        )
        print(digest)
        gh_out = os.environ.get("GITHUB_OUTPUT")
        if gh_out:
            with open(gh_out, "a", encoding="utf-8") as fh:
                fh.write(f"packet_hash={digest}\n")
        return 0

    if not args.packets_dir:
        ap.error("--packets-dir is required (unless --hash-packet is used)")

    key_slots = collect_gemini_keys()
    if not key_slots:
        print("[gemini] no GEMINI_API_KEY(S) set — falling back.", flush=True)
        _write_gh_output(False, "NO_GEMINI_KEY", args.primary_model, args.lite_model)
        return 0

    from .gemini_pool import GeminiClient, GeminiPool

    try:
        clients = [
            GeminiClient(key, timeout_s=args.timeout_seconds, stream=args.stream)
            for key, _project in key_slots
        ]
        pool = GeminiPool(
            clients,
            project_ids=[project for _key, project in key_slots],
            deadline_s=args.deadline_seconds,
        )
        if args.stream:
            print(f"[gemini] pool: {pool.size} project(s), deadline {args.deadline_seconds:.0f}s", flush=True)
        summary = run_gemini_pipeline(
            pool=pool,
            packets_dir=Path(args.packets_dir),
            out_dir=Path(args.out_dir),
            primary_model=args.primary_model,
            lite_model=args.lite_model,
            thinking_level=args.thinking_level,
            adjudication_thinking=args.adjudication_thinking,
            pr_number=args.pr_number,
            head_sha=args.head_sha,
            review_prompt_path=Path(args.review_prompt),
            critic_prompt_path=Path(args.critic_prompt),
            reduce_prompt_path=Path(args.reduce_prompt),
            stream=args.stream,
        )
        print(
            f"[gemini] OK shards={summary['shards']} screened={summary['screened']} "
            f"kept={summary['kept']} rejected={summary['rejected']} "
            f"primary_s={summary['primary_s']} adjudication_s={summary['adjudication_s']} "
            f"keys_used={summary['gemini_keys_used']}/{summary['gemini_keys_total']} "
            f"models={','.join(summary['primary_models_used'])}",
            flush=True,
        )
        _write_gh_output(
            True, "OK", args.primary_model, args.lite_model,
            packet_hashes=summary["packet_hashes"],
        )
        return 0
    except GeminiError as exc:
        print(f"[gemini] FALLBACK {exc.reason}: {exc.detail} — handing off.", flush=True)
        _write_gh_output(False, exc.reason, args.primary_model, args.lite_model)
        return 0
    except Exception as exc:
        print(f"[gemini] FALLBACK GEMINI_UNEXPECTED: {exc} — handing off.", flush=True)
        _write_gh_output(False, "GEMINI_UNEXPECTED", args.primary_model, args.lite_model)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
