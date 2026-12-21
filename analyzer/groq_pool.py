"""Multi-key Groq orchestrator: a work-stealing pool over GroqClient slots.

One GroqClient per API key, each confined to a single in-flight call by a
per-slot lock (client rate-limit state is not thread-safe). Callers submit
stateless chat tasks; the pool picks the ready slot with the most remaining
token budget, and on failure either reroutes the task to another key
(rate-limit cooldown, dead key, daily quota exhausted) or -- when every key
is exhausted -- raises the last GroqFallbackError so the workflow falls back
to the local AVX-512 lane exactly as the single-key runner did.

With one key the pool degenerates to the old sequential behavior.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

from .groq_runner import GroqClient, GroqFallbackError


@dataclass
class _Slot:
    index: int  # 0-based; slot numbers in logs/artifacts are index+1
    client: GroqClient
    lock: threading.Lock = field(default_factory=threading.Lock)
    disabled: bool = False
    disable_reason: str = ""
    disabled_models: set[str] = field(default_factory=set)
    cooldown_until: float = 0.0  # monotonic seconds
    requests_ok: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    rate_limit_events: int = 0
    auth_failures: int = 0
    network_failures: int = 0


class KeyPool:
    """Thread-safe pool of GroqClients (one per API key)."""

    def __init__(
        self,
        clients: list[GroqClient],
        *,
        deadline_s: float = 150.0,
        clock_fn=time.monotonic,
        sleep_fn=time.sleep,
        max_cooldown_s: float = 300.0,
    ) -> None:
        if not clients:
            raise GroqFallbackError("NO_GROQ_KEY", "KeyPool requires at least one client")
        self._slots = [_Slot(index=i, client=c) for i, c in enumerate(clients)]
        self._deadline_s = deadline_s
        self._started = clock_fn()
        self._clock = clock_fn
        self._sleep = sleep_fn
        self._max_cooldown_s = max_cooldown_s

    @property
    def size(self) -> int:
        return len(self._slots)

    def _deadline_exceeded(self) -> bool:
        return (self._clock() - self._started) > self._deadline_s

    def _slot_usable(self, slot: _Slot, model: str, exclude: set[int]) -> bool:
        if slot.disabled or model in slot.disabled_models or slot.index in exclude:
            return False
        return self._clock() >= slot.cooldown_until

    def _try_acquire(self, model: str, exclude: set[int]) -> _Slot | None:
        """Grab the free usable slot with the most remaining tokens, if any."""
        candidates = [s for s in self._slots if self._slot_usable(s, model, exclude)]

        def rank(s: _Slot) -> tuple[float, int]:
            snap = s.client.rate_snapshot()
            remaining = snap.get("remaining_tokens")
            # Unknown budget ranks highest (optimistic); ties -> lowest index.
            return (-(remaining if remaining is not None else float("inf")), s.index)

        for slot in sorted(candidates, key=rank):
            if slot.lock.acquire(blocking=False):
                return slot
        return None

    def _any_future_slot(self, model: str) -> bool:
        """True if some non-disabled slot could serve `model` after waiting."""
        return any(
            not s.disabled and model not in s.disabled_models for s in self._slots
        )

    def _acquire(self, model: str, exclude: set[int], last_exc: GroqFallbackError | None) -> _Slot:
        while True:
            if self._deadline_exceeded():
                raise GroqFallbackError(
                    "GROQ_DEADLINE",
                    f"pool deadline {self._deadline_s:.0f}s exceeded",
                    retryable=False,
                )
            slot = self._try_acquire(model, exclude)
            if slot is not None:
                return slot
            if not self._any_future_slot(model):
                if last_exc is not None:
                    raise last_exc
                raise GroqFallbackError(
                    "GROQ_RATE_LIMIT", "no usable Groq keys remain", retryable=False
                )
            # All remaining slots are busy or cooling down. If every usable
            # slot was already tried for this task, forget the exclusions and
            # retry from the top (bounded by the pool deadline + attempt cap).
            if all(
                s.index in exclude or s.disabled or model in s.disabled_models
                for s in self._slots
            ) and last_exc is not None and last_exc.retryable:
                exclude.clear()
            self._sleep(0.05)

    def _on_error(self, slot: _Slot, model: str, exc: GroqFallbackError) -> None:
        if exc.reason == "GROQ_RATE_LIMIT":
            slot.rate_limit_events += 1
        if exc.reason == "GROQ_AUTH_ERROR":
            slot.auth_failures += 1
        if exc.reason == "GROQ_NETWORK_ERROR":
            slot.network_failures += 1

        if exc.auth:
            slot.disabled = True
            slot.disable_reason = f"auth ({exc.reason})"
        elif exc.daily:
            slot.disabled = True
            slot.disable_reason = "daily quota exhausted"
        elif exc.model_missing:
            slot.disabled_models.add(model)
        elif exc.reason == "GROQ_RATE_LIMIT":
            wait = exc.retry_after_s or slot.client.rate_snapshot().get("reset_tokens_s") or 5.0
            slot.cooldown_until = self._clock() + min(max(wait, 0.5), self._max_cooldown_s)
        elif exc.retryable:
            slot.cooldown_until = self._clock() + 2.0

    def chat_json(
        self,
        *,
        model: str,
        user_prompt: str,
        system_prompt: str = "",
        max_tokens: int = 1200,
        temperature: float = 0.2,
    ) -> tuple[str, dict, int]:
        """Run one chat completion, rerouting across keys on failure.

        Returns (content, usage, slot_index). Raises GroqFallbackError when
        no key can serve the call (all disabled / deadline / non-retryable).
        """
        exclude: set[int] = set()
        last_exc: GroqFallbackError | None = None
        max_attempts = max(4, 2 * len(self._slots))
        for _attempt in range(max_attempts):
            slot = self._acquire(model, exclude, last_exc)
            try:
                content, usage = slot.client.chat_json(
                    model=model,
                    user_prompt=user_prompt,
                    system_prompt=system_prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
            except GroqFallbackError as exc:
                self._on_error(slot, model, exc)
                slot.lock.release()
                last_exc = exc
                if exc.auth or exc.daily or exc.model_missing:
                    exclude.add(slot.index)
                    continue
                if exc.retryable:
                    exclude.add(slot.index)
                    continue
                # Non-retryable, non-key-specific failure (e.g. HTTP 400):
                # another key would fail identically -- surface it now.
                raise
            slot.requests_ok += 1
            slot.prompt_tokens += int(usage.get("prompt_tokens") or 0)
            slot.completion_tokens += int(usage.get("completion_tokens") or 0)
            slot.lock.release()
            return content, usage, slot.index
        if last_exc is not None:
            raise last_exc
        raise GroqFallbackError("GROQ_RATE_LIMIT", "pool attempts exhausted", retryable=False)

    def stats(self) -> list[dict]:
        out: list[dict] = []
        for s in self._slots:
            snap = s.client.rate_snapshot()
            out.append({
                "slot": s.index + 1,
                "requests_ok": s.requests_ok,
                "prompt_tokens": s.prompt_tokens,
                "completion_tokens": s.completion_tokens,
                "rate_limit_events": s.rate_limit_events,
                "auth_failures": s.auth_failures,
                "network_failures": s.network_failures,
                "disabled": s.disabled,
                "disable_reason": s.disable_reason,
                "disabled_models": sorted(s.disabled_models),
                "limit_requests": snap.get("limit_requests"),
                "limit_tokens": snap.get("limit_tokens"),
                "remaining_tokens": snap.get("remaining_tokens"),
            })
        return out

    def keys_used(self) -> int:
        return sum(1 for s in self._slots if s.requests_ok > 0)
