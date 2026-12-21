"""Phase-0/1 inference runner: packet + system prompt -> llama-cli -> validated result.

Inference runs with a scrubbed environment (PATH only — no tokens, RFC-011
§ Cache) and a two-stage timeout (SIGINT flush, then SIGKILL grace). Output
is parsed, grounded by validate.py, rendered with coverage disclosure, and
logged as one metrics CSV row per run.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from .packet import est_tokens
from .render import render_comment
from .validate import validate_findings

INFERENCE_TIMEOUT_S = 260
SIGKILL_GRACE_S = 15
THINKING_THRESHOLD_TOKENS = 3500
DEFAULT_N_PREDICT = 750
DEFAULT_THINKING_BUDGET = 180

REVIEW_JSON_SCHEMA: dict = {
    "type": "object",
    "additionalProperties": False,
    "required": ["file_facts", "risk", "risk_rationale", "candidates"],
    "properties": {
        "file_facts": {"type": "array", "items": {"type": "string"}},
        "risk": {"type": "string", "enum": ["low", "medium", "high"]},
        "risk_rationale": {"type": "string"},
        "candidates": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "severity", "bug_class", "path", "line",
                    "evidence_quote", "trigger_sequence",
                    "fix_safety_check", "issue", "suggestion",
                ],
                "properties": {
                    "severity": {"type": "string", "enum": ["blocker", "major"]},
                    "bug_class": {
                        "type": "string",
                        "enum": [
                            "race_condition", "lifecycle_leak", "null_crash",
                            "state_corruption", "contract_mismatch",
                            "resource_leak", "security",
                        ],
                    },
                    "path": {"type": "string"},
                    "line": {"type": "integer"},
                    "evidence_quote": {"type": "string"},
                    "trigger_sequence": {"type": "string"},
                    "fix_safety_check": {"type": "string"},
                    "issue": {"type": "string"},
                    "suggestion": {"type": "string"},
                },
            },
        },
    },
}


def compute_ctx(prompt_tokens: int, n_predict: int) -> int:
    raw = max(2048, prompt_tokens + n_predict + 256)
    return min(16384, math.ceil(raw / 256) * 256)


def choose_mode(prompt_tokens: int, *, thinking_override: bool | None = None,
                reasoning_budget: int | None = None) -> tuple[bool, int]:
    """Return (thinking_enabled, reasoning_budget) for the given prompt size."""
    if thinking_override is not None:
        enabled = thinking_override
    else:
        enabled = prompt_tokens <= THINKING_THRESHOLD_TOKENS
    if not enabled:
        return False, 0
    return True, (DEFAULT_THINKING_BUDGET if reasoning_budget is None else reasoning_budget)


def clean_env(llama_cli: str = "") -> dict[str, str]:
    """Scrubbed env: PATH only, plus LD_LIBRARY_PATH=<llama dir>.

    The build-tree binary's RUNPATH points at the original absolute build
    path (gone in spike jobs), so the loader needs the cache dir explicitly.
    A filesystem path is not a secret; no tokens ever enter this env.
    """
    env = {"PATH": "/usr/bin:/bin"}
    if llama_cli:
        env["LD_LIBRARY_PATH"] = str(Path(llama_cli).resolve().parent)
    return env


def build_command(llama_cli: str, model: str, prompt_file: str, *,
                  n_predict: int = DEFAULT_N_PREDICT,
                  reasoning_budget: int = DEFAULT_THINKING_BUDGET,
                  thinking: bool = True,
                  json_schema_file: str | None = None,
                  threads: int = 4,
                  ctx: int = 6144) -> list[str]:
    cmd = [
        llama_cli, "-m", model, "-f", prompt_file,
        "--no-mmproj",
        "-n", str(n_predict),
        "-t", str(threads), "-c", str(ctx),
        "--flash-attn", "on", "-ctk", "q8_0", "-ctv", "q8_0",
        "--batch-size", "1024", "--ubatch-size", "256",
        "--poll", "0",
        "--top-k", "20", "--min-p", "0.0",
        "--repeat-penalty", "1.0", "--presence-penalty", "0.5",
    ]
    if thinking:
        cmd += ["--reasoning-budget", str(reasoning_budget), "--temp", "0.6", "--top-p", "0.95"]
    else:
        cmd += ["--chat-template-kwargs", '{"enable_thinking":false}', "--temp", "0.3", "--top-p", "0.8"]
        if json_schema_file:
            cmd += ["--json-schema-file", json_schema_file]
    return cmd


RISK_ALIASES = {"none": "low", "no risk": "low", "low-risk": "low", "minimal": "low"}


def normalize_risk(value: object) -> str:
    s = str(value or "").strip().lower()
    return RISK_ALIASES.get(s, s)


_BAD_TRAILING_BS_RE = re.compile(r'(\\+)"(?=\s*,\s*"[A-Za-z0-9_]+"\s*:|\s*[}\]])')


def _repair_trailing_backslash_quotes(text: str) -> str:
    """Fix LLM shell-line quotes ending in odd `\\"` before a JSON delimiter.

    PR #719 regression: model copied a shell continuation line ending in `\\`
    as `"evidence_quote":"... \\","issue":`, swallowing the closing quote.
    Only invoked when strict json.JSONDecoder fails.
    """
    return _BAD_TRAILING_BS_RE.sub(
        lambda m: (m.group(1) + "\\" if len(m.group(1)) % 2 == 1 else m.group(1)) + '"',
        text,
    )


def _scan_json_object(text: str) -> dict | None:
    """Return the LAST schema-matching JSON object (skips echoed prompt examples)."""
    decoder = json.JSONDecoder()
    last_schema: dict | None = None
    fallback: dict | None = None
    idx = text.find("{")
    while idx >= 0:
        try:
            obj, end_off = decoder.raw_decode(text[idx:])
        except json.JSONDecodeError:
            idx = text.find("{", idx + 1)
            continue
        if isinstance(obj, dict):
            if any(k in obj for k in ("candidates", "file_facts", "summary", "findings", "bullets", "verdict")):
                last_schema = obj
            fallback = obj
        idx = text.find("{", idx + max(1, end_off))
    return last_schema if last_schema is not None else fallback


def extract_json(text: str) -> dict:
    """Extract the model's JSON object from llama-cli interactive output.

    v1.2.0's llama-cli wraps generation in a banner, an echoed prompt,
    `[Start thinking]…[End thinking]` blocks, and a timings footer —
    none of which are JSON. Strategy: drop thinking blocks (both tag
    styles), then raw_decode candidate objects and prefer one that
    actually looks like our schema.
    """
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"\[Start thinking\].*?\[End thinking\]", "", text, flags=re.S)
    obj = _scan_json_object(text)
    if obj is not None:
        return obj
    repaired = _repair_trailing_backslash_quotes(text)
    if repaired != text:
        obj = _scan_json_object(repaired)
        if obj is not None:
            return obj
    raise ValueError("no JSON object in model output")


TIMING_RE = re.compile(r"([0-9.]+)\s*ms\s*/\s*(\d+)\s*tokens\s*\(([0-9.]+)\s*tokens per second\)")


def parse_timings(stderr: str) -> dict:
    out: dict = {}
    # llama-cli interactive footer (goes to stdout in v1.2.0):
    # "[ Prompt: 33.0 t/s | Generation: 11.5 t/s ]"
    m = re.search(r"\[\s*Prompt:\s*([0-9.]+)\s*t/s\s*\|\s*Generation:\s*([0-9.]+)\s*t/s\s*\]", stderr)
    if m:
        out["prefill"] = {"tps": float(m.group(1))}
        out["decode"] = {"tps": float(m.group(2))}
    for line in stderr.splitlines():
        m = TIMING_RE.search(line)
        if not m:
            continue
        if "prompt eval" in line:
            key = "prefill"
        elif "eval time" in line:
            key = "decode"
        else:
            continue
        out[key] = {"ms": float(m.group(1)), "tokens": int(m.group(2)), "tps": float(m.group(3))}
    return out


def _run_with_sigint_grace(cmd: list[str], env: dict[str, str], timeout_s: int,
                           grace_s: int = SIGKILL_GRACE_S,
                           stream: bool = False) -> tuple[int | None, str, str, bool]:
    """Run cmd with SIGINT first so llama.cpp flushes timings before SIGKILL.

    When stream=True, chunks from stdout/stderr are echoed live (flushed) so
    GitHub Actions shows prompt processing, thinking, generation, and timings
    in real time while still capturing the full buffers for validation.
    """
    stdbuf = shutil.which("stdbuf")
    launch_cmd = [stdbuf, "-o0", "-e0", *cmd] if (stream and stdbuf) else cmd
    proc = subprocess.Popen(
        launch_cmd, env=env,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        bufsize=0,
    )
    out_chunks: list[str] = []
    err_chunks: list[str] = []

    def _pump(pipe, chunks: list[str], sink) -> None:
        try:
            while True:
                data = pipe.read(4096)
                if not data:
                    break
                text = data.decode("utf-8", "replace")
                chunks.append(text)
                if stream:
                    sink.write(text)
                    sink.flush()
        finally:
            pipe.close()

    t_out = threading.Thread(target=_pump, args=(proc.stdout, out_chunks, sys.stdout), daemon=True)
    t_err = threading.Thread(target=_pump, args=(proc.stderr, err_chunks, sys.stderr), daemon=True)
    t_out.start()
    t_err.start()

    timed_out = False
    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        if stream:
            print(f"\n[spike] timeout reached ({timeout_s}s) — sending SIGINT for flush", flush=True)
        try:
            proc.send_signal(signal.SIGINT)
            proc.wait(timeout=grace_s)
        except subprocess.TimeoutExpired:
            if stream:
                print(f"\n[spike] grace period expired ({grace_s}s) — sending SIGKILL", flush=True)
            proc.kill()
            proc.wait()
    t_out.join(timeout=2)
    t_err.join(timeout=2)
    return proc.returncode, "".join(out_chunks), "".join(err_chunks), timed_out


def run_spike(*, llama_cli: str, model: str, packet_md: Path, packet_json: Path,
              system_prompt: Path, out_dir: Path, runner_label: str, quant: str,
              head_sha: str = "", n_predict: int = DEFAULT_N_PREDICT,
              reasoning_budget: int | None = None,
              timeout_s: int = INFERENCE_TIMEOUT_S,
              stream: bool = False) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    prompt_text = system_prompt.read_text(encoding="utf-8") + "\n\n" + packet_md.read_text(encoding="utf-8")
    prompt_file = out_dir / "prompt.txt"
    prompt_file.write_text(prompt_text, encoding="utf-8")
    packet = json.loads(packet_json.read_text(encoding="utf-8"))
    shown = {p: {int(k): v for k, v in lines.items()} for p, lines in packet["shown_lines"].items()}
    elided_files = list(packet.get("elided_files") or [])
    total_files = int(packet.get("total_files") or (len(shown) + len(elided_files)))
    shard_index = int(packet.get("shard_index") or 0)
    shard_count = int(packet.get("shard_count") or 1)

    prompt_tokens = est_tokens(prompt_text)
    thinking, r_budget = choose_mode(prompt_tokens, reasoning_budget=reasoning_budget)
    ctx = compute_ctx(prompt_tokens, n_predict)
    schema_file: str | None = None
    if not thinking:
        schema_path = out_dir / "review-schema.json"
        schema_path.write_text(json.dumps(REVIEW_JSON_SCHEMA, indent=2), encoding="utf-8")
        schema_file = str(schema_path)

    cmd = build_command(llama_cli, model, str(prompt_file),
                        n_predict=n_predict, reasoning_budget=r_budget,
                        thinking=thinking, json_schema_file=schema_file, ctx=ctx)
    if stream:
        print(
            f"[spike] files={len(shown)}/{total_files} elided={len(elided_files)} "
            f"prompt_bytes={len(prompt_text)} tok~={prompt_tokens} "
            f"thinking={thinking} reasoning_budget={r_budget} "
            f"n_predict={n_predict} ctx={ctx} timeout={timeout_s}s+{SIGKILL_GRACE_S}s\n"
            f"[spike] cmd={' '.join(cmd)}",
            flush=True,
        )
    started = time.monotonic()
    status = "OK"
    result: dict = {"summary": "", "risk": "unknown", "risk_rationale": "", "findings": []}
    returncode, stdout_text, stderr_text, timed_out = _run_with_sigint_grace(
        cmd, clean_env(llama_cli), timeout_s, stream=stream)
    timings = parse_timings(stdout_text + "\n" + stderr_text)
    if timed_out:
        status = "FALLBACK:INFERENCE_TIMEOUT"
    elif returncode != 0:
        status = f"FALLBACK:LLAMA_EXIT_{returncode}"
    else:
        try:
            result = extract_json(stdout_text)
            result["risk"] = normalize_risk(result.get("risk"))
            if result.get("risk") not in ("low", "medium", "high"):
                status = "FALLBACK:BAD_RISK"
        except Exception:
            status = "FALLBACK:BAD_JSON"
    (out_dir / "llama-stderr.txt").write_text(stderr_text[-20000:], encoding="utf-8")
    (out_dir / "llama-stdout.txt").write_text(stdout_text[-20000:], encoding="utf-8")
    elapsed = time.monotonic() - started

    raw_candidates = result.get("candidates") if "candidates" in result else result.get("findings")
    file_facts = [str(x).strip() for x in (result.get("file_facts") or []) if str(x).strip()]
    validation = validate_findings(raw_candidates, shown)
    model_label = f"{Path(model).name} ({quant})"
    summary_text = result.get("summary") or "\n".join(f"- {ff}" for ff in file_facts[:5])
    comment = render_comment(
        {**result, "summary": summary_text, "findings": validation.accepted},
        dropped_count=len(validation.dropped),
        model_label=model_label,
        head_sha=head_sha,
        fallback_status=None if status == "OK" else status,
        elided_files=elided_files,
        total_files=total_files,
        reviewed_files=len(shown),
        prompt_tokens=prompt_tokens,
    )
    record = {
        "status": status, "elapsed_s": round(elapsed, 1), "timings": timings,
        "runner": runner_label, "quant": quant, "model_label": model_label,
        "shard_index": shard_index, "shard_count": shard_count,
        "reviewed_files": sorted(shown.keys()),
        "elided_files": elided_files,
        "total_files": total_files,
        "file_facts": file_facts,
        "accepted_findings": validation.accepted,
        "dropped_reasons": [
            {"path": (d["finding"] or {}).get("path", "") if isinstance(d.get("finding"), dict) else "",
             "line": (d["finding"] or {}).get("line", 0) if isinstance(d.get("finding"), dict) else 0,
             "reason": d.get("reason", "")}
            for d in validation.dropped
        ],
        "prompt_tokens_est": prompt_tokens, "thinking": thinking, "ctx": ctx,
        "accepted": len(validation.accepted), "dropped": len(validation.dropped),
        "stderr_tail": stderr_text[-2000:],
        "result": result, "comment": comment,
    }
    (out_dir / "spike-result.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    (out_dir / "comment-preview.md").write_text(comment, encoding="utf-8")
    csv_path = out_dir / "metrics.csv"
    write_header = not csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if write_header:
            w.writerow(["runner", "quant", "status", "elapsed_s", "accepted", "dropped",
                        "prefill_tps", "decode_tps", "prompt_tokens_est", "thinking", "ctx"])
        w.writerow([runner_label, quant, status, record["elapsed_s"],
                    record["accepted"], record["dropped"],
                    timings.get("prefill", {}).get("tps", ""),
                    timings.get("decode", {}).get("tps", ""),
                    prompt_tokens, thinking, ctx])
    return record


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run one PR analysis inference (artifact only, no commenting).")
    ap.add_argument("--llama-cli", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--packet-md", default="out/packet.md")
    ap.add_argument("--packet-json", default="out/packet.json")
    ap.add_argument("--system-prompt", default="prompts/review-system.md")
    ap.add_argument("--out-dir", default="spike-out")
    ap.add_argument("--runner-label", default="unknown")
    ap.add_argument("--quant", default="Q4_K_M")
    ap.add_argument("--head-sha", default="")
    ap.add_argument("--n-predict", type=int, default=DEFAULT_N_PREDICT)
    ap.add_argument("--reasoning-budget", type=int, default=None)
    ap.add_argument("--timeout-seconds", type=int, default=INFERENCE_TIMEOUT_S)
    ap.add_argument("--stream", action="store_true",
                    help="Echo llama-cli stdout/stderr live (unbuffered) to the runner log.")
    args = ap.parse_args(argv)
    record = run_spike(
        llama_cli=args.llama_cli, model=args.model,
        packet_md=Path(args.packet_md), packet_json=Path(args.packet_json),
        system_prompt=Path(args.system_prompt), out_dir=Path(args.out_dir),
        runner_label=args.runner_label, quant=args.quant, head_sha=args.head_sha,
        n_predict=args.n_predict, reasoning_budget=args.reasoning_budget,
        timeout_s=args.timeout_seconds, stream=args.stream)
    print(f"[spike] {record['status']} elapsed={record['elapsed_s']}s "
          f"prefill_tps={record['timings'].get('prefill', {}).get('tps', '')} "
          f"decode_tps={record['timings'].get('decode', {}).get('tps', '')} "
          f"accepted={record['accepted']} dropped={record['dropped']} "
          f"tok~={record['prompt_tokens_est']} thinking={record['thinking']} ctx={record['ctx']}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
