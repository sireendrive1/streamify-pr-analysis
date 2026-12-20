"""Phase-0 spike runner: packet + system prompt -> llama-cli -> validated result.

Inference runs with a scrubbed environment (PATH only — no tokens, RFC-011
§ Cache) and a hard 190 s wrapper timeout. Output is parsed, grounded by
validate.py, rendered, and logged as one metrics CSV row per run.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import time
from pathlib import Path

from .render import render_comment
from .validate import validate_findings

INFERENCE_TIMEOUT_S = 190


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
                  n_predict: int = 1050, reasoning_budget: int = 400,
                  threads: int = 4, ctx: int = 16384) -> list[str]:
    return [
        llama_cli, "-m", model, "-f", prompt_file,
        "--no-mmproj",
        "-n", str(n_predict),
        "--reasoning-budget", str(reasoning_budget),
        "-t", str(threads), "-c", str(ctx),
        "--flash-attn", "on", "-ctk", "q8_0", "-ctv", "q8_0",
        "--batch-size", "512", "--ubatch-size", "512",
        "--temp", "0.2",
    ]


RISK_ALIASES = {"none": "low", "no risk": "low", "low-risk": "low", "minimal": "low"}


def normalize_risk(value: object) -> str:
    s = str(value or "").strip().lower()
    return RISK_ALIASES.get(s, s)


def extract_json(text: str) -> dict:
    """Extract the model's JSON object from llama-cli interactive output.

    v1.2.0's llama-cli wraps generation in a banner, an echoed prompt,
    `[Start thinking]…[End thinking]` blocks, and a timings footer —
    none of which are JSON. Strategy: drop thinking blocks (both tag
    styles), then raw_decode candidate objects and prefer one that
    actually looks like our schema (has summary/findings keys).
    """
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"\[Start thinking\].*?\[End thinking\]", "", text, flags=re.S)
    decoder = json.JSONDecoder()
    fallback: dict | None = None
    idx = text.find("{")
    while idx >= 0:
        try:
            obj, _ = decoder.raw_decode(text[idx:])
        except json.JSONDecodeError:
            idx = text.find("{", idx + 1)
            continue
        if isinstance(obj, dict):
            if "summary" in obj or "findings" in obj:
                return obj
            fallback = fallback or obj
        idx = text.find("{", idx + 1)
    if fallback is not None:
        return fallback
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


def run_spike(*, llama_cli: str, model: str, packet_md: Path, packet_json: Path,
              system_prompt: Path, out_dir: Path, runner_label: str, quant: str,
              head_sha: str = "", n_predict: int = 1050, reasoning_budget: int = 400,
              timeout_s: int = INFERENCE_TIMEOUT_S) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    prompt_file = out_dir / "prompt.txt"
    prompt_file.write_text(
        system_prompt.read_text(encoding="utf-8") + "\n\n" + packet_md.read_text(encoding="utf-8"),
        encoding="utf-8")
    packet = json.loads(packet_json.read_text(encoding="utf-8"))
    shown = {p: {int(k): v for k, v in lines.items()} for p, lines in packet["shown_lines"].items()}

    cmd = build_command(llama_cli, model, str(prompt_file),
                        n_predict=n_predict, reasoning_budget=reasoning_budget)
    started = time.monotonic()
    stderr_text = ""
    stdout_text = ""
    status = "OK"
    result: dict = {"summary": "", "risk": "unknown", "risk_rationale": "", "findings": []}
    timings: dict = {}
    try:
        proc = subprocess.run(cmd, env=clean_env(llama_cli), capture_output=True, text=True,
                              timeout=timeout_s)
        stderr_text = proc.stderr or ""
        stdout_text = proc.stdout or ""
        timings = parse_timings(stdout_text + "\n" + stderr_text)
        if proc.returncode != 0:
            status = f"FALLBACK:LLAMA_EXIT_{proc.returncode}"
        else:
            try:
                result = extract_json(stdout_text)
                result["risk"] = normalize_risk(result.get("risk"))
                if result.get("risk") not in ("low", "medium", "high"):
                    status = "FALLBACK:BAD_RISK"
            except Exception:
                status = "FALLBACK:BAD_JSON"
    except subprocess.TimeoutExpired as exc:
        # Preserve partial output — this is the diagnostic evidence for
        # prefill-vs-decode timeouts (spike 50651394322 lost it entirely).
        status = "FALLBACK:INFERENCE_TIMEOUT"
        stderr_text = exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        stdout_text = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        timings = parse_timings(stdout_text + "\n" + stderr_text)
    (out_dir / "llama-stderr.txt").write_text(stderr_text[-20000:], encoding="utf-8")
    (out_dir / "llama-stdout.txt").write_text(stdout_text[-20000:], encoding="utf-8")
    elapsed = time.monotonic() - started

    validation = validate_findings(result.get("findings"), shown)
    comment = render_comment(
        {**result, "findings": validation.accepted},
        dropped_count=len(validation.dropped),
        model_label=f"{Path(model).name} ({quant})",
        head_sha=head_sha,
        fallback_status=None if status == "OK" else status,
    )
    record = {
        "status": status, "elapsed_s": round(elapsed, 1), "timings": timings,
        "runner": runner_label, "quant": quant,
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
                        "prefill_tps", "decode_tps"])
        w.writerow([runner_label, quant, status, record["elapsed_s"],
                    record["accepted"], record["dropped"],
                    timings.get("prefill", {}).get("tps", ""), timings.get("decode", {}).get("tps", "")])
    return record


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run one Phase-0 spike inference (artifact only, no commenting).")
    ap.add_argument("--llama-cli", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--packet-md", default="out/packet.md")
    ap.add_argument("--packet-json", default="out/packet.json")
    ap.add_argument("--system-prompt", default="prompts/review-system.md")
    ap.add_argument("--out-dir", default="spike-out")
    ap.add_argument("--runner-label", default="unknown")
    ap.add_argument("--quant", default="Q4_K_M")
    ap.add_argument("--head-sha", default="")
    ap.add_argument("--n-predict", type=int, default=1050)
    ap.add_argument("--reasoning-budget", type=int, default=400)
    ap.add_argument("--timeout-seconds", type=int, default=INFERENCE_TIMEOUT_S)
    args = ap.parse_args(argv)
    record = run_spike(
        llama_cli=args.llama_cli, model=args.model,
        packet_md=Path(args.packet_md), packet_json=Path(args.packet_json),
        system_prompt=Path(args.system_prompt), out_dir=Path(args.out_dir),
        runner_label=args.runner_label, quant=args.quant, head_sha=args.head_sha,
        n_predict=args.n_predict, reasoning_budget=args.reasoning_budget,
        timeout_s=args.timeout_seconds)
    print(f"{record['status']} elapsed={record['elapsed_s']}s accepted={record['accepted']} dropped={record['dropped']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
