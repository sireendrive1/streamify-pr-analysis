"""Single-account Groq fast-lane runner for v1.4.0 PR analysis.

Executes Stage 1 (Map), Stage 2 (Adversarial Critic), and Stage 3 (Reduce)
against Groq's OpenAI-compatible Chat Completions endpoint using pure stdlib
HTTP. Emits the exact same artifact schemas as analyzer.spike and
analyzer.critic so analyzer.merge requires zero changes.

Uses a single GROQ_API_KEY from the environment (no multi-account rotation).
On missing key, HTTP 429, timeout, auth failure, or invalid Map JSON, exits 0
with ok=false in $GITHUB_OUTPUT so the workflow falls back automatically to
the local AVX-512 Zen 5 pipeline.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

from .context import hydrate_candidate_context
from .critic import (
    MAX_CANDIDATES,
    VALID_REASONS,
    _build_critic_prompt,
    _deterministic_reduce_fallback,
    collect_candidates,
    collect_file_facts,
)
from .packet import est_tokens
from .render import render_comment
from .spike import extract_json, normalize_risk
from .validate import validate_findings

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MAP_MODEL = "qwen/qwen3.8-27b"
DEFAULT_CRITIC_MODEL = "openai/gpt-oss-120b"
DEFAULT_TIMEOUT_S = 60
MAX_RETRY_WAIT_S = 15.0
MIN_REQUEST_GAP_S = 1.0
DEFAULT_MAP_MAX_TOKENS = 1200
DEFAULT_CRITIC_MAX_TOKENS = 700
DEFAULT_REDUCE_MAX_TOKENS = 300


class GroqFallbackError(RuntimeError):
    """Signals that Groq cannot complete this run and AVX-512 should take over."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail


def _parse_reset_seconds(value: str | None) -> float:
    if not value:
        return 0.0
    s = value.strip().lower()
    total = 0.0
    for amount, unit in re.findall(r"([0-9]+(?:\.[0-9]+)?)(ms|s|m|h)", s):
        val = float(amount)
        if unit == "ms":
            total += val / 1000.0
        elif unit == "s":
            total += val
        elif unit == "m":
            total += val * 60.0
        elif unit == "h":
            total += val * 3600.0
    if total == 0.0:
        try:
            total = float(s)
        except ValueError:
            total = 0.0
    return total


def _default_transport(
    url: str,
    headers: dict[str, str],
    body: bytes,
    timeout_s: int,
) -> tuple[int, dict[str, str], str]:
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status, resp_headers, resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        resp_headers = {k.lower(): v for k, v in (exc.headers.items() if exc.headers else [])}
        payload = exc.read().decode("utf-8", "replace") if exc.fp else ""
        return exc.code, resp_headers, payload
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise GroqFallbackError("GROQ_NETWORK_ERROR", str(exc)) from exc


class GroqClient:
    """Minimal rate-limit-aware Groq Chat Completions client (single key)."""

    def __init__(
        self,
        api_key: str,
        *,
        api_url: str = GROQ_API_URL,
        timeout_s: int = DEFAULT_TIMEOUT_S,
        transport: Callable[[str, dict[str, str], bytes, int], tuple[int, dict[str, str], str]] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
        stream: bool = False,
    ) -> None:
        if not api_key.strip():
            raise GroqFallbackError("NO_GROQ_KEY", "GROQ_API_KEY is empty")
        self.api_key = api_key.strip()
        self.api_url = api_url
        self.timeout_s = timeout_s
        self._transport = transport or _default_transport
        self._sleep = sleep_fn
        self._clock = clock_fn
        self._stream = stream
        self._last_call_ts = 0.0
        self._remaining_requests: int | None = None
        self._remaining_tokens: int | None = None
        self._reset_requests_s = 0.0
        self._reset_tokens_s = 0.0

    def _pace_before_call(self, est_total_tokens: int) -> None:
        now = self._clock()
        if self._last_call_ts > 0:
            elapsed = now - self._last_call_ts
            if elapsed < MIN_REQUEST_GAP_S:
                self._sleep(MIN_REQUEST_GAP_S - elapsed)

        wait_s = 0.0
        if self._remaining_requests is not None and self._remaining_requests <= 1:
            wait_s = max(wait_s, self._reset_requests_s)
        if self._remaining_tokens is not None and self._remaining_tokens < est_total_tokens:
            wait_s = max(wait_s, self._reset_tokens_s)

        if wait_s > MAX_RETRY_WAIT_S:
            raise GroqFallbackError(
                "GROQ_RATE_LIMIT",
                f"remaining_req={self._remaining_requests} remaining_tok={self._remaining_tokens} "
                f"reset_s={wait_s:.1f}s > {MAX_RETRY_WAIT_S}s",
            )
        if wait_s > 0:
            if self._stream:
                print(f"[groq] pacing {wait_s:.1f}s before next request", flush=True)
            self._sleep(wait_s)

    def _update_rate_limits(self, headers: dict[str, str]) -> None:
        req_rem = headers.get("x-ratelimit-remaining-requests")
        tok_rem = headers.get("x-ratelimit-remaining-tokens")
        if req_rem is not None:
            try:
                self._remaining_requests = int(req_rem)
            except ValueError:
                pass
        if tok_rem is not None:
            try:
                self._remaining_tokens = int(tok_rem)
            except ValueError:
                pass
        self._reset_requests_s = _parse_reset_seconds(headers.get("x-ratelimit-reset-requests"))
        self._reset_tokens_s = _parse_reset_seconds(headers.get("x-ratelimit-reset-tokens"))

    def chat_json(
        self,
        *,
        model: str,
        user_prompt: str,
        system_prompt: str = "",
        max_tokens: int = DEFAULT_MAP_MAX_TOKENS,
        temperature: float = 0.2,
    ) -> tuple[str, dict]:
        """Send one JSON-mode chat completion request. Returns (content_text, usage)."""
        messages: list[dict[str, str]] = []
        if system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt.strip()})
        messages.append({"role": "user", "content": user_prompt})

        est_total = est_tokens(system_prompt + user_prompt) + max_tokens
        body = json.dumps({
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        }).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "User-Agent": "streamify-pr-analysis/1.4",
        }

        for attempt in range(2):
            self._pace_before_call(est_total)
            self._last_call_ts = self._clock()
            status, resp_headers, raw = self._transport(self.api_url, headers, body, self.timeout_s)
            self._update_rate_limits(resp_headers)

            if status == 429:
                snippet = raw[:240].replace("\n", " ")
                retry_after = _parse_reset_seconds(resp_headers.get("retry-after")) or self._reset_tokens_s
                if self._stream:
                    print(
                        f"[groq] HTTP 429 retry_after={retry_after:.2f}s "
                        f"rem_req={self._remaining_requests} rem_tok={self._remaining_tokens} "
                        f"body={snippet}",
                        flush=True,
                    )
                if attempt == 0 and 0 < retry_after <= MAX_RETRY_WAIT_S and "tokens per day" not in snippet.lower() and "requests per day" not in snippet.lower():
                    if self._stream:
                        print(f"[groq] retrying once after {max(1.0, retry_after):.1f}s", flush=True)
                    self._sleep(max(1.0, retry_after))
                    continue
                raise GroqFallbackError("GROQ_RATE_LIMIT", f"HTTP 429 (retry_after={retry_after:.2f}s): {snippet}")

            if status in (401, 403):
                raise GroqFallbackError("GROQ_AUTH_ERROR", f"HTTP {status}")
            if status >= 400:
                snippet = raw[:200].replace("\n", " ")
                raise GroqFallbackError(f"GROQ_HTTP_{status}", snippet)

            try:
                data = json.loads(raw)
                content = str(data["choices"][0]["message"]["content"] or "")
                usage = dict(data.get("usage") or {})
            except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
                raise GroqFallbackError("GROQ_BAD_RESPONSE", str(exc)) from exc

            if self._stream:
                print(
                    f"[groq] model={model} prompt_tok={usage.get('prompt_tokens', '')} "
                    f"compl_tok={usage.get('completion_tokens', '')} "
                    f"rem_req={self._remaining_requests} rem_tok={self._remaining_tokens}",
                    flush=True,
                )
            return content, usage

        raise GroqFallbackError("GROQ_RATE_LIMIT", "retries exhausted")


def run_groq_pipeline(
    *,
    client: GroqClient,
    packets_dir: Path,
    out_dir: Path,
    map_model: str = DEFAULT_MAP_MODEL,
    critic_model: str = DEFAULT_CRITIC_MODEL,
    review_prompt_path: Path = Path("prompts/review-system.md"),
    critic_prompt_path: Path = Path("prompts/critic-system.md"),
    reduce_prompt_path: Path = Path("prompts/reduce-system.md"),
    head_contents: dict[str, str] | None = None,
    head_sha: str = "",
    max_candidates: int = MAX_CANDIDATES,
    stream: bool = False,
) -> dict:
    """Run Map -> Critic -> Reduce on Groq and emit merge-compatible artifacts."""
    packet_dirs = sorted(
        p.parent for p in packets_dir.rglob("packet.json")
        if (p.parent / "packet.md").exists()
    )
    if not packet_dirs:
        raise GroqFallbackError("NO_PACKETS", f"No packet.json+packet.md found under {packets_dir}")

    review_system = review_prompt_path.read_text(encoding="utf-8")
    critic_system = critic_prompt_path.read_text(encoding="utf-8")
    reduce_system = reduce_prompt_path.read_text(encoding="utf-8")
    heads = head_contents or {}

    shard_results_root = out_dir / "shard-results"
    critic_out_root = out_dir / "critic-out"
    shard_results_root.mkdir(parents=True, exist_ok=True)
    critic_out_root.mkdir(parents=True, exist_ok=True)

    # Stage 1: Map each shard sequentially (pacing under 8K TPM / 10 RPM)
    shard_records: list[dict] = []
    for pdir in packet_dirs:
        packet_md = (pdir / "packet.md").read_text(encoding="utf-8")
        packet = json.loads((pdir / "packet.json").read_text(encoding="utf-8"))
        shown = {p: {int(k): v for k, v in lines.items()} for p, lines in packet["shown_lines"].items()}
        elided_files = list(packet.get("elided_files") or [])
        total_files = int(packet.get("total_files") or (len(shown) + len(elided_files)))
        shard_index = int(packet.get("shard_index") or 0)
        shard_count = int(packet.get("shard_count") or len(packet_dirs))
        prompt_tokens_est = est_tokens(review_system + "\n\n" + packet_md)

        if stream:
            print(
                f"[groq] Map shard {shard_index + 1}/{shard_count} "
                f"files={len(shown)}/{total_files} tok~={prompt_tokens_est} model={map_model}",
                flush=True,
            )
        started = time.monotonic()
        content, usage = client.chat_json(
            model=map_model,
            system_prompt=review_system,
            user_prompt=packet_md,
            max_tokens=DEFAULT_MAP_MAX_TOKENS,
            temperature=0.2,
        )
        elapsed = round(time.monotonic() - started, 1)

        try:
            result = extract_json(content)
            result["risk"] = normalize_risk(result.get("risk"))
            if result.get("risk") not in ("low", "medium", "high"):
                raise GroqFallbackError("GROQ_BAD_RISK", str(result.get("risk")))
        except GroqFallbackError:
            raise
        except Exception as exc:
            raise GroqFallbackError("GROQ_BAD_JSON", f"shard {shard_index}: {exc}") from exc

        raw_candidates = result.get("candidates") if "candidates" in result else result.get("findings")
        file_facts = [str(x).strip() for x in (result.get("file_facts") or []) if str(x).strip()]
        validation = validate_findings(raw_candidates, shown)
        model_label = f"Groq ({map_model} + {critic_model})"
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
            prompt_tokens=int(usage.get("prompt_tokens") or prompt_tokens_est),
        )
        record = {
            "status": "OK",
            "elapsed_s": elapsed,
            "timings": {"usage": usage},
            "runner": "groq",
            "quant": "cloud",
            "model_label": model_label,
            "shard_index": shard_index,
            "shard_count": shard_count,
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
            "prompt_tokens_est": int(usage.get("prompt_tokens") or prompt_tokens_est),
            "thinking": False,
            "ctx": 0,
            "accepted": len(validation.accepted),
            "dropped": len(validation.dropped),
            "stderr_tail": "",
            "result": result,
            "comment": comment,
        }
        shard_dir = shard_results_root / f"shard-{shard_index}"
        shard_dir.mkdir(parents=True, exist_ok=True)
        (shard_dir / "spike-result.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        shard_records.append(record)

    # Stage 2: Adversarial Critic on critic_model (different family from Map)
    candidates = collect_candidates(shard_records, max_candidates=max_candidates)
    file_facts = collect_file_facts(shard_records)
    kept: list[dict] = []
    rejected: list[dict] = []
    critic_started = time.monotonic()

    for idx, cand in enumerate(candidates):
        path = str(cand.get("path") or "")
        line = int(cand.get("line") or 0)
        hydrated = hydrate_candidate_context(path, line, head_contents=heads)
        prompt_text = _build_critic_prompt(critic_system, cand, hydrated)
        if stream:
            print(f"[groq] Critic {idx + 1}/{len(candidates)} {path}:{line} model={critic_model}", flush=True)
        content, _usage = client.chat_json(
            model=critic_model,
            user_prompt=prompt_text,
            max_tokens=DEFAULT_CRITIC_MAX_TOKENS,
            temperature=0.1,
        )
        try:
            verdict_obj = extract_json(content)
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
    critic_s = round(time.monotonic() - critic_started, 1)

    # Stage 3: Reduce to 3 crisp bullets
    reduce_s = 0.0
    reduced_summary = ""
    if file_facts or kept:
        compact_findings = [
            {
                "severity": f.get("severity"),
                "bug_class": f.get("bug_class") or f.get("category"),
                "path": f.get("path"),
                "line": f.get("line"),
                "issue": f.get("issue"),
            }
            for f in kept
        ]
        reduce_prompt = (
            f"{reduce_system.strip()}\n\n"
            f"## File facts ({len(file_facts)})\n"
            + "\n".join(f"- {ff}" for ff in file_facts[:30])
            + "\n\n## Verified findings\n"
            + json.dumps(compact_findings, indent=2)
            + "\n"
        )
        r_started = time.monotonic()
        try:
            content, _usage = client.chat_json(
                model=map_model,
                user_prompt=reduce_prompt,
                max_tokens=DEFAULT_REDUCE_MAX_TOKENS,
                temperature=0.2,
            )
            obj = extract_json(content)
            bullets = [
                b for raw_b in (obj.get("bullets") or [])
                if (b := str(raw_b).strip().lstrip("- ").strip()) and b not in ("...", "…")
            ]
            reduced_summary = "\n".join(f"- {b}" for b in bullets[:3]) if bullets else _deterministic_reduce_fallback(file_facts)
        except GroqFallbackError:
            reduced_summary = _deterministic_reduce_fallback(file_facts)
        except Exception:
            reduced_summary = _deterministic_reduce_fallback(file_facts)
        reduce_s = round(time.monotonic() - r_started, 1)

    critic_payload = {
        "status": "OK",
        "model_label": f"Groq ({critic_model})",
        "screened": len(candidates),
        "kept_findings": kept,
        "rejected": rejected,
        "reduced_summary": reduced_summary,
        "latencies": {"critic": critic_s, "reduce": reduce_s},
    }
    (critic_out_root / "critic-result.json").write_text(json.dumps(critic_payload, indent=2), encoding="utf-8")

    return {
        "status": "OK",
        "shards": len(shard_records),
        "screened": len(candidates),
        "kept": len(kept),
        "rejected": len(rejected),
        "critic_s": critic_s,
        "reduce_s": reduce_s,
        "map_model": map_model,
        "critic_model": critic_model,
    }


def _write_gh_output(ok: bool, reason: str, map_model: str = "", critic_model: str = "") -> None:
    gh_out = os.environ.get("GITHUB_OUTPUT")
    if not gh_out:
        return
    with open(gh_out, "a", encoding="utf-8") as fh:
        fh.write(f"ok={'true' if ok else 'false'}\n")
        fh.write(f"reason={reason}\n")
        if map_model:
            fh.write(f"map_model={map_model}\n")
        if critic_model:
            fh.write(f"critic_model={critic_model}\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Groq fast-lane PR analyzer (falls back to AVX-512 on error).")
    ap.add_argument("--packets-dir", required=True, help="Directory searched recursively for packet.json + packet.md.")
    ap.add_argument("--out-dir", default="groq-out")
    ap.add_argument("--map-model", default=os.environ.get("GROQ_MAP_MODEL") or DEFAULT_MAP_MODEL)
    ap.add_argument("--critic-model", default=os.environ.get("GROQ_CRITIC_MODEL") or DEFAULT_CRITIC_MODEL)
    ap.add_argument("--review-prompt", default="prompts/review-system.md")
    ap.add_argument("--critic-prompt", default="prompts/critic-system.md")
    ap.add_argument("--reduce-prompt", default="prompts/reduce-system.md")
    ap.add_argument("--head-contents-json", default="")
    ap.add_argument("--head-sha", default="")
    ap.add_argument("--max-candidates", type=int, default=MAX_CANDIDATES)
    ap.add_argument("--timeout-seconds", type=int, default=DEFAULT_TIMEOUT_S)
    ap.add_argument("--stream", action="store_true")
    args = ap.parse_args(argv)

    api_key = os.environ.get("GROQ_API_KEY") or ""
    if not api_key.strip():
        print("[groq] GROQ_API_KEY not set — falling back to AVX-512.", flush=True)
        _write_gh_output(False, "NO_GROQ_KEY", args.map_model, args.critic_model)
        return 0

    head_contents: dict[str, str] = {}
    if args.head_contents_json and Path(args.head_contents_json).exists():
        head_contents = json.loads(Path(args.head_contents_json).read_text(encoding="utf-8"))

    try:
        client = GroqClient(api_key, timeout_s=args.timeout_seconds, stream=args.stream)
        summary = run_groq_pipeline(
            client=client,
            packets_dir=Path(args.packets_dir),
            out_dir=Path(args.out_dir),
            map_model=args.map_model,
            critic_model=args.critic_model,
            review_prompt_path=Path(args.review_prompt),
            critic_prompt_path=Path(args.critic_prompt),
            reduce_prompt_path=Path(args.reduce_prompt),
            head_contents=head_contents,
            head_sha=args.head_sha,
            max_candidates=args.max_candidates,
            stream=args.stream,
        )
        print(
            f"[groq] OK shards={summary['shards']} screened={summary['screened']} "
            f"kept={summary['kept']} rejected={summary['rejected']} "
            f"critic_s={summary['critic_s']} reduce_s={summary['reduce_s']}",
            flush=True,
        )
        _write_gh_output(True, "OK", args.map_model, args.critic_model)
        return 0
    except GroqFallbackError as exc:
        print(f"[groq] FALLBACK {exc.reason}: {exc.detail} — handing off to AVX-512.", flush=True)
        _write_gh_output(False, exc.reason, args.map_model, args.critic_model)
        return 0
    except Exception as exc:
        print(f"[groq] FALLBACK GROQ_UNEXPECTED: {exc} — handing off to AVX-512.", flush=True)
        _write_gh_output(False, "GROQ_UNEXPECTED", args.map_model, args.critic_model)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
