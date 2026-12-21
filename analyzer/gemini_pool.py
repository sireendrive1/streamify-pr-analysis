"""Multi-project Gemini pool: streaming client + work-stealing key rotation.

Free-tier Gemini limits are per *project* (not per key): 3.8 Flash 20 RPD /
5 RPM / 250K TPM, Flash-Lite 500 RPD / 10-15 RPM / 250K TPM (shown in AI
Studio; RPD resets midnight Pacific). One key per project, six projects,
forms the pool. Each slot carries a declared project_id (asserted distinct
at startup -- six keys in one project would share a single quota).

Calls use streamGenerateContent (SSE) with the x-goog-api-key header --
keys never appear in URLs. 429s are classified from error.details
(quotaId / RetryInfo): per-day disables the slot until Pacific midnight,
per-minute cools it down, and the task reroutes to another project.
One in-flight call per slot doubles as the per-project TPM semaphore: a
single 160K-token packet is ~170K TPM against the 250K/min/project cap.

Strictly free-tier: GEMINI_PAID exists in the workflow gate only; nothing
here assumes billing. With every key exhausted the pool raises GeminiError
so the workflow falls back to the Groq pool, then AVX-512 local.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
MAX_GEMINI_KEY_SLOTS = 6
# Conservative per-model RPM self-limits (server 429s remain truth).
_DEFAULT_RPM_LIMIT = 4
_RPM_LIMITS = {
    "gemini-3.8-flash": 4,
    "gemini-3.5-flash-lite": 8,
}


class GeminiError(RuntimeError):
    """Gemini call failure with pool-routing attributes (mirror of groq)."""

    def __init__(
        self,
        reason: str,
        detail: str = "",
        *,
        retryable: bool = False,
        daily: bool = False,
        per_minute: bool = False,
        cooldown_s: float = 0.0,
        auth: bool = False,
        model_missing: bool = False,
    ) -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail
        self.retryable = retryable
        self.daily = daily
        self.per_minute = per_minute
        self.cooldown_s = cooldown_s
        self.auth = auth
        self.model_missing = model_missing


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """n-th weekday (Mon=0..Sun=6) of a month -- DST rule helper, no tzdata."""
    first = date(year, month, 1)
    delta = (weekday - first.weekday()) % 7
    return first + timedelta(days=delta + 7 * (n - 1))


def _pacific_offset(dt_utc: datetime) -> timedelta:
    """US Pacific UTC offset (PDT -7h / PST -8h) for an aware UTC datetime.

    DST runs from the second Sunday of March 10:00 UTC to the first Sunday
    of November 09:00 UTC. Implemented arithmetically because zoneinfo
    tzdata is not available in every runtime (e.g. Termux).
    """
    dt_utc = dt_utc.astimezone(timezone.utc)
    start = datetime(dt_utc.year, 3, _nth_weekday(dt_utc.year, 3, 6, 2).day, 10, tzinfo=timezone.utc)
    end = datetime(dt_utc.year, 11, _nth_weekday(dt_utc.year, 11, 6, 1).day, 9, tzinfo=timezone.utc)
    return timedelta(hours=-7) if start <= dt_utc < end else timedelta(hours=-8)


def _to_pt_naive(dt_utc: datetime) -> datetime:
    dt_utc = dt_utc.astimezone(timezone.utc)
    return (dt_utc + _pacific_offset(dt_utc)).replace(tzinfo=None)


def _pt_local_to_utc(local_naive: datetime) -> datetime:
    utc = (local_naive + timedelta(hours=8)).replace(tzinfo=timezone.utc)
    for _ in range(3):
        utc = (local_naive - _pacific_offset(utc)).replace(tzinfo=timezone.utc)
    return utc


def pt_date_str(now_utc: datetime | None = None) -> str:
    """Pacific-time date stamp for quota windows / rotation seeds."""
    now_utc = now_utc or datetime.now(timezone.utc)
    return _to_pt_naive(now_utc).strftime("%Y-%m-%d")


def seconds_until_pt_midnight(now_utc: datetime | None = None) -> float:
    """Seconds until next Pacific midnight (DST-aware)."""
    now_utc = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    local = _to_pt_naive(now_utc)
    next_date = local.date() + timedelta(days=1)
    next_midnight_local = datetime(next_date.year, next_date.month, next_date.day)
    return max(0.0, (_pt_local_to_utc(next_midnight_local) - now_utc).total_seconds())


def rotation_index(seed: str, n: int) -> int:
    """Deterministic slot start index (never Python's salted hash())."""
    if n <= 0:
        raise ValueError("n must be positive")
    return int(hashlib.sha256(seed.encode("utf-8")).hexdigest(), 16) % n


def _parse_retry_delay(value: object) -> float:
    """Parse a protobuf Duration string ('42s', '42.500s') to seconds."""
    if not isinstance(value, str):
        return 0.0
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)s", value.strip())
    return float(m.group(1)) if m else 0.0


def _classify_error(status: int, body_text: str) -> dict:
    """Extract quota classification from a Gemini error body."""
    out = {"message": "", "quota_id": "", "retry_delay_s": 0.0,
           "daily": False, "per_minute": False, "model_missing": False}
    try:
        err = (json.loads(body_text) or {}).get("error", {}) or {}
    except (json.JSONDecodeError, AttributeError):
        err = {}
    out["message"] = str(err.get("message") or "")[:300]
    for detail in err.get("details", []) or []:
        if not isinstance(detail, dict):
            continue
        dtype = str(detail.get("@type") or "")
        if dtype.endswith("RetryInfo"):
            out["retry_delay_s"] = _parse_retry_delay(detail.get("retryDelay"))
        for viol in detail.get("violations", []) or []:
            if isinstance(viol, dict) and viol.get("quotaId"):
                out["quota_id"] = str(viol["quotaId"])
    qid = out["quota_id"].lower()
    out["daily"] = "perday" in qid or "per_day" in qid or "per day" in out["message"].lower()
    out["per_minute"] = "perminute" in qid or "per_minute" in qid
    low = out["message"].lower()
    out["model_missing"] = status == 404 or (
        "model" in low and ("not found" in low or "not supported" in low or "does not exist" in low)
    )
    return out


def parse_sse_lines(lines: Iterable[bytes]) -> tuple[str, dict]:
    """Join non-thought text parts from streamGenerateContent SSE chunks."""
    texts: list[str] = []
    usage: dict = {}
    for raw in lines:
        line = raw.decode("utf-8", "replace").strip() if isinstance(raw, (bytes, bytearray)) else str(raw).strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            chunk = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if isinstance(chunk.get("usageMetadata"), dict):
            usage = chunk["usageMetadata"]
        for cand in chunk.get("candidates", []) or []:
            for part in ((cand.get("content") or {}).get("parts", []) or []):
                if isinstance(part, dict) and part.get("thought"):
                    continue
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    texts.append(part["text"])
    normalised = {
        "prompt_tokens": int(usage.get("promptTokenCount") or 0),
        "completion_tokens": int(usage.get("candidatesTokenCount") or 0),
        "thoughts_tokens": int(usage.get("thoughtsTokenCount") or 0),
        "total_tokens": int(usage.get("totalTokenCount") or 0),
    }
    return "".join(texts), normalised


class GeminiClient:
    """Single-key streaming Gemini client (stdlib urllib)."""

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = DEFAULT_BASE_URL,
        timeout_s: int = 180,
        stream_fn: Callable[[str, dict[str, str], bytes, int], tuple[int, dict[str, str], list[bytes]]] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
        stream: bool = False,
    ) -> None:
        if not api_key.strip():
            raise GeminiError("NO_GEMINI_KEY", "Gemini API key is empty")
        self.api_key = api_key.strip()
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self._stream_fn = stream_fn
        self._sleep = sleep_fn
        self._clock = clock_fn
        self._stream = stream
        self._call_times: dict[str, deque[float]] = {}
        self.first_token_s: float | None = None

    def _pace(self, model: str) -> None:
        limit = _RPM_LIMITS.get(model, _DEFAULT_RPM_LIMIT)
        dq = self._call_times.setdefault(model, deque())
        while True:
            now = self._clock()
            while dq and (now - dq[0]) >= 60.0:
                dq.popleft()
            if len(dq) < limit:
                dq.append(now)
                return
            wait = dq[0] + 60.0 - now
            if wait <= 0:
                continue
            if self._stream:
                print(f"[gemini] pacing {wait:.1f}s (per-minute self-limit {limit})", flush=True)
            self._sleep(wait)

    def _default_stream(self, url: str, headers: dict[str, str], body: bytes, timeout_s: int | None = None) -> tuple[int, dict[str, str], list[bytes]]:
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s or self.timeout_s) as resp:
                resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                lines: list[bytes] = []
                started = self._clock()
                for raw in resp:
                    if raw.strip() and self.first_token_s is None:
                        self.first_token_s = self._clock() - started
                    lines.append(raw)
                return resp.status, resp_headers, lines
        except urllib.error.HTTPError as exc:
            resp_headers = {k.lower(): v for k, v in (exc.headers.items() if exc.headers else [])}
            payload = exc.read() if exc.fp else b""
            return exc.code, resp_headers, [payload] if payload else []
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise GeminiError("GEMINI_NETWORK_ERROR", str(exc), retryable=True) from exc

    def generate(
        self,
        *,
        model: str,
        system_prompt: str = "",
        user_prompt: str,
        thinking_level: str | None = None,
        temperature: float = 0.2,
        max_output_tokens: int = 8192,
        response_schema: dict | None = None,
        timeout_s: int | None = None,
    ) -> tuple[str, dict]:
        """One streaming generateContent call. Returns (text, usage)."""
        self.first_token_s = None
        gen_cfg: dict = {"temperature": temperature, "maxOutputTokens": max_output_tokens}
        if response_schema is not None:
            gen_cfg["responseMimeType"] = "application/json"
            gen_cfg["responseJsonSchema"] = response_schema
        if thinking_level:
            gen_cfg["thinkingConfig"] = {
                "thinkingLevel": thinking_level.upper(),
                "includeThoughts": False,
            }
        payload: dict = {
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": gen_cfg,
        }
        if system_prompt.strip():
            payload["systemInstruction"] = {"parts": [{"text": system_prompt.strip()}]}
        body = json.dumps(payload).encode("utf-8")
        url = f"{self.base_url}/models/{model}:streamGenerateContent?alt=sse"
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
            "User-Agent": "streamify-pr-analysis/1.4",
        }
        self._pace(model)
        effective_timeout = timeout_s or self.timeout_s
        if self._stream_fn is not None:
            status, _hdrs, lines = self._stream_fn(url, headers, body, effective_timeout)
        else:
            status, _hdrs, lines = self._default_stream(url, headers, body, effective_timeout)

        if status >= 400:
            info = _classify_error(status, b"".join(lines).decode("utf-8", "replace"))
            if status == 429:
                cooldown = info["retry_delay_s"] or (60.0 if info["per_minute"] else 10.0)
                raise GeminiError(
                    "GEMINI_RATE_LIMIT",
                    f"HTTP 429 quota={info['quota_id'] or '?'}: {info['message'][:160]}",
                    retryable=True,
                    daily=info["daily"],
                    per_minute=info["per_minute"],
                    cooldown_s=cooldown,
                )
            if status in (401, 403):
                raise GeminiError("GEMINI_AUTH_ERROR", f"HTTP {status}: {info['message'][:160]}", auth=True)
            raise GeminiError(
                f"GEMINI_HTTP_{status}",
                info["message"][:200] or f"HTTP {status}",
                retryable=status >= 500,
                cooldown_s=15.0 if status == 503 else 0.0,
                model_missing=info["model_missing"],
            )
        text, usage = parse_sse_lines(lines)
        if self._stream:
            print(
                f"[gemini] model={model} prompt_tok={usage.get('prompt_tokens')} "
                f"compl_tok={usage.get('completion_tokens')} thought_tok={usage.get('thoughts_tokens')} "
                f"first_tok_s={self.first_token_s}",
                flush=True,
            )
        return text, usage


def collect_gemini_keys(env: Mapping[str, str] | None = None) -> list[tuple[str, str]]:
    """Ordered (key, project_id) slots from env; empty slots skipped.

    Keys: GEMINI_API_KEY (slot 1 legacy) or GEMINI_API_KEY_1..6.
    Project IDs: GEMINI_PROJECT_ID_1..5, else GEMINI_PROJECT_IDS (csv),
    else a synthetic per-slot label (distinctness trivially holds).
    """
    import os

    env = os.environ if env is None else env
    csv_ids = [p.strip() for p in (env.get("GEMINI_PROJECT_IDS") or "").split(",")]
    out: list[tuple[str, str]] = []
    seen_keys: set[str] = set()
    for i in range(1, MAX_GEMINI_KEY_SLOTS + 1):
        key = (env.get(f"GEMINI_API_KEY_{i}") or "").strip()
        if i == 1 and not key:
            key = (env.get("GEMINI_API_KEY") or "").strip()
        if not key or key in seen_keys:
            continue
        seen_keys.add(key)
        project = (env.get(f"GEMINI_PROJECT_ID_{i}") or "").strip()
        if not project and i - 1 < len(csv_ids) and csv_ids[i - 1]:
            project = csv_ids[i - 1]
        out.append((key, project or f"slot-{i}"))
    return out


@dataclass
class _Slot:
    index: int
    client: GeminiClient
    project_id: str
    lock: threading.Lock = field(default_factory=threading.Lock)
    disabled: bool = False  # auth-dead for this run
    disable_reason: str = ""
    exhausted_until_by_model: dict[str, float] = field(default_factory=dict)  # epoch s (daily quota is per model)
    disabled_models: set[str] = field(default_factory=set)
    cooldown_until: float = 0.0  # monotonic seconds (per-minute 429)
    requests_ok: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    thoughts_tokens: int = 0
    rate_limit_events: int = 0
    daily_events: int = 0
    auth_failures: int = 0
    network_failures: int = 0


class GeminiPool:
    """Thread-safe pool across per-project Gemini keys (semaphore 1/slot)."""

    def __init__(
        self,
        clients: list[GeminiClient],
        project_ids: list[str] | None = None,
        *,
        deadline_s: float = 150.0,
        clock_fn=time.monotonic,
        wall_fn=time.time,
        sleep_fn=time.sleep,
        max_cooldown_s: float = 300.0,
    ) -> None:
        if not clients:
            raise GeminiError("NO_GEMINI_KEY", "GeminiPool requires at least one client")
        projects = list(project_ids or [])
        while len(projects) < len(clients):
            projects.append(f"slot-{len(projects) + 1}")
        declared = [p for p in projects[: len(clients)] if p and not p.startswith("slot-")]
        if len(declared) != len(set(declared)):
            raise GeminiError(
                "GEMINI_DUPLICATE_PROJECT",
                "declared project_ids must be distinct (one quota per project)",
            )
        self._slots = [
            _Slot(index=i, client=c, project_id=projects[i]) for i, c in enumerate(clients)
        ]
        self._deadline_s = deadline_s
        self._clock = clock_fn
        self._wall = wall_fn
        self._sleep = sleep_fn
        self._max_cooldown_s = max_cooldown_s

    @property
    def size(self) -> int:
        return len(self._slots)

    def _deadline_exceeded(self, started: float) -> bool:
        return (self._clock() - started) > self._deadline_s

    def _usable(self, slot: _Slot, model: str, exclude: set[int]) -> bool:
        if slot.disabled or model in slot.disabled_models or slot.index in exclude:
            return False
        if self._wall() < slot.exhausted_until_by_model.get(model, 0.0):
            return False
        return self._clock() >= slot.cooldown_until

    def _future_usable(self, model: str) -> bool:
        now_wall = self._wall()
        return any(
            not s.disabled
            and model not in s.disabled_models
            and (s.exhausted_until_by_model.get(model, 0.0) <= now_wall
                 or (now_wall + self._deadline_s) >= s.exhausted_until_by_model.get(model, 0.0))
            for s in self._slots
        )

    def _acquire(self, model: str, exclude: set[int], seed: str, attempt: int,
                 last_exc: GeminiError | None, started: float,
                 *, fail_fast: bool = False, deadline_s: float | None = None) -> _Slot:
        start = rotation_index(f"{seed}:{attempt}", len(self._slots)) if seed else 0
        order = [self._slots[(start + k) % len(self._slots)] for k in range(len(self._slots))]
        eff_deadline = self._deadline_s if deadline_s is None else min(self._deadline_s, deadline_s)
        while True:
            if (self._clock() - started) > eff_deadline:
                raise GeminiError("GEMINI_DEADLINE", f"pool deadline {eff_deadline:.0f}s exceeded")
            for slot in order:
                if self._usable(slot, model, exclude) and slot.lock.acquire(blocking=False):
                    return slot
            if not self._future_usable(model):
                if last_exc is not None:
                    raise last_exc
                raise GeminiError("GEMINI_DAILY_EXHAUSTED", "no usable Gemini keys remain", daily=True)
            if exclude and all(
                s.index in exclude or s.disabled or model in s.disabled_models
                or self._wall() < s.exhausted_until_by_model.get(model, 0.0)
                for s in self._slots
            ) and last_exc is not None:
                if fail_fast:
                    raise last_exc
                if last_exc.retryable and not last_exc.daily:
                    exclude.clear()
            self._sleep(0.05)

    def _on_error(self, slot: _Slot, model: str, exc: GeminiError) -> None:
        if exc.reason == "GEMINI_RATE_LIMIT":
            slot.rate_limit_events += 1
            if exc.daily:
                slot.daily_events += 1
        if exc.reason == "GEMINI_AUTH_ERROR":
            slot.auth_failures += 1
        if exc.reason == "GEMINI_NETWORK_ERROR":
            slot.network_failures += 1

        if exc.auth:
            slot.disabled = True
            slot.disable_reason = f"auth ({exc.reason})"
        elif exc.daily:
            slot.exhausted_until_by_model[model] = self._wall() + seconds_until_pt_midnight(
                datetime.fromtimestamp(self._wall(), tz=timezone.utc)
            )
            slot.disable_reason = "daily quota exhausted (PT midnight reset)"
        elif exc.model_missing:
            slot.disabled_models.add(model)
        elif exc.per_minute or exc.reason == "GEMINI_RATE_LIMIT":
            wait = min(max(exc.cooldown_s or 60.0, 1.0), self._max_cooldown_s)
            slot.cooldown_until = self._clock() + wait
        elif exc.cooldown_s:
            slot.cooldown_until = self._clock() + min(max(exc.cooldown_s, 1.0), self._max_cooldown_s)
        elif exc.retryable:
            slot.cooldown_until = self._clock() + 2.0

    def generate(
        self,
        *,
        model: str,
        system_prompt: str = "",
        user_prompt: str,
        thinking_level: str | None = None,
        temperature: float = 0.2,
        max_output_tokens: int = 8192,
        response_schema: dict | None = None,
        rotation_seed: str = "",
        fail_fast: bool = False,
        per_call_deadline_s: float | None = None,
    ) -> tuple[str, dict, int]:
        """One Gemini call with cross-project rerouting. (text, usage, slot)."""
        exclude: set[int] = set()
        last_exc: GeminiError | None = None
        max_attempts = len(self._slots) if fail_fast else max(4, 2 * len(self._slots))
        eff_deadline = (
            self._deadline_s
            if per_call_deadline_s is None
            else min(self._deadline_s, per_call_deadline_s)
        )
        started = self._clock()
        for attempt in range(max_attempts):
            slot = self._acquire(
                model, exclude, rotation_seed, attempt, last_exc, started,
                fail_fast=fail_fast, deadline_s=eff_deadline,
            )
            remaining = eff_deadline - (self._clock() - started)
            if remaining <= 5:
                slot.lock.release()
                raise GeminiError("GEMINI_DEADLINE", f"pool deadline {eff_deadline:.0f}s exceeded")
            try:
                text, usage = slot.client.generate(
                    model=model,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    thinking_level=thinking_level,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                    response_schema=response_schema,
                    timeout_s=max(5, min(slot.client.timeout_s, int(remaining))),
                )
            except GeminiError as exc:
                self._on_error(slot, model, exc)
                slot.lock.release()
                last_exc = exc
                if exc.auth or exc.daily or exc.model_missing or exc.retryable:
                    exclude.add(slot.index)
                    continue
                raise
            slot.requests_ok += 1
            slot.prompt_tokens += int(usage.get("prompt_tokens") or 0)
            slot.completion_tokens += int(usage.get("completion_tokens") or 0)
            slot.thoughts_tokens += int(usage.get("thoughts_tokens") or 0)
            slot.lock.release()
            return text, usage, slot.index
        if last_exc is not None:
            raise last_exc
        raise GeminiError("GEMINI_RATE_LIMIT", "pool attempts exhausted", retryable=True)

    def stats(self) -> list[dict]:
        return [
            {
                "slot": s.index + 1,
                "project_id": s.project_id,
                "requests_ok": s.requests_ok,
                "prompt_tokens": s.prompt_tokens,
                "completion_tokens": s.completion_tokens,
                "thoughts_tokens": s.thoughts_tokens,
                "rate_limit_events": s.rate_limit_events,
                "daily_events": s.daily_events,
                "auth_failures": s.auth_failures,
                "network_failures": s.network_failures,
                "disabled": s.disabled,
                "disable_reason": s.disable_reason,
                "daily_exhausted": any(
                    until > self._wall() for until in s.exhausted_until_by_model.values()
                ),
                "daily_exhausted_models": sorted(
                    m for m, until in s.exhausted_until_by_model.items() if until > self._wall()
                ),
                "disabled_models": sorted(s.disabled_models),
            }
            for s in self._slots
        ]

    def keys_used(self) -> int:
        return sum(1 for s in self._slots if s.requests_ok > 0)
