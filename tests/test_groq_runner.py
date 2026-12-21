"""Unit tests for the single-account Groq fast-lane runner."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analyzer.groq_runner import (
    DEFAULT_CRITIC_MODEL,
    DEFAULT_MAP_MODEL,
    GroqClient,
    GroqFallbackError,
    _parse_reset_seconds,
    run_groq_pipeline,
)
from analyzer.merge import merge_shard_records


def _write_packet(root: Path, shard_index: int = 0, shard_count: int = 1) -> None:
    pdir = root / f"shard-{shard_index}"
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "packet.md").write_text(
        "<changed_hunks>\n```kotlin\n+ active = next\n```\n</changed_hunks>\n",
        encoding="utf-8",
    )
    (pdir / "packet.json").write_text(
        json.dumps({
            "valid_lines": {"core/Player.kt": [12]},
            "shown_lines": {"core/Player.kt": {"12": "active = next"}},
            "elided_files": [],
            "elided_line_count": 0,
            "total_files": 1,
            "shard_index": shard_index,
            "shard_count": shard_count,
            "budget_tokens": 200,
            "nonce": "abc",
        }),
        encoding="utf-8",
    )


def _ok_resp(content: str, prompt_tok: int = 120, compl_tok: int = 40,
             rem_req: str = "98", rem_tok: str = "7500") -> tuple[int, dict[str, str], str]:
    body = json.dumps({
        "choices": [{"message": {"content": content}}],
        "usage": {"prompt_tokens": prompt_tok, "completion_tokens": compl_tok},
    })
    headers = {
        "x-ratelimit-remaining-requests": rem_req,
        "x-ratelimit-remaining-tokens": rem_tok,
        "x-ratelimit-reset-requests": "1s",
        "x-ratelimit-reset-tokens": "1s",
    }
    return 200, headers, body


class TestGroqRunner(unittest.TestCase):
    def test_parse_reset_seconds(self):
        self.assertAlmostEqual(_parse_reset_seconds("250ms"), 0.25)
        self.assertAlmostEqual(_parse_reset_seconds("1m30s"), 90.0)
        self.assertAlmostEqual(_parse_reset_seconds("12.5"), 12.5)
        self.assertEqual(_parse_reset_seconds(None), 0.0)

    def test_happy_path_map_critic_reduce_merges_cleanly(self):
        calls: list[dict] = []

        def transport(url: str, headers: dict[str, str], body: bytes, timeout: int):
            payload = json.loads(body.decode("utf-8"))
            calls.append(payload)
            if len(calls) == 1:
                # Stage 1 Map
                return _ok_resp(json.dumps({
                    "file_facts": ["core/Player.kt: updates active state"],
                    "risk": "high",
                    "risk_rationale": "Shared mutable write",
                    "candidates": [{
                        "severity": "blocker",
                        "bug_class": "race_condition",
                        "path": "core/Player.kt",
                        "line": 12,
                        "evidence_quote": "active = next",
                        "trigger_sequence": "T1 writes -> T2 reads stale -> crash",
                        "fix_safety_check": "Guard with private final lock",
                        "issue": "Unsynchronized write to active",
                        "suggestion": "Synchronize assignment",
                    }],
                }))
            if len(calls) == 2:
                # Stage 2 Critic
                return _ok_resp(json.dumps({
                    "verdict": "REJECT",
                    "confidence": "high",
                    "reason_code": "FACTUAL_ERROR",
                    "rationale": "Single-threaded dispatcher guarantees confinement.",
                }))
            # Stage 3 Reduce
            return _ok_resp(json.dumps({
                "bullets": [
                    "Updates active player state assignment.",
                    "Critic rejected 1 false-positive race report.",
                    "No high-confidence defects remain.",
                ]
            }))

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_packet(root / "packets")
            client = GroqClient("gsk_test_key", transport=transport, sleep_fn=lambda _s: None)
            repo_prompts = Path(__file__).resolve().parent.parent / "prompts"
            summary = run_groq_pipeline(
                client=client,
                packets_dir=root / "packets",
                out_dir=root / "out",
                review_prompt_path=repo_prompts / "review-system.md",
                critic_prompt_path=repo_prompts / "critic-system.md",
                reduce_prompt_path=repo_prompts / "reduce-system.md",
                head_contents={"core/Player.kt": "active = next"},
                head_sha="deadbeef",
            )
            self.assertEqual(summary["status"], "OK")
            self.assertEqual(summary["screened"], 1)
            self.assertEqual(summary["kept"], 0)
            self.assertEqual(summary["rejected"], 1)
            self.assertEqual(calls[0]["model"], DEFAULT_MAP_MODEL)
            self.assertEqual(calls[1]["model"], DEFAULT_CRITIC_MODEL)
            self.assertEqual(calls[2]["model"], DEFAULT_MAP_MODEL)

            shard_rec = json.loads((root / "out" / "shard-results" / "shard-0" / "spike-result.json").read_text())
            critic_rec = json.loads((root / "out" / "critic-out" / "critic-result.json").read_text())
            merged, comment = merge_shard_records(
                [shard_rec],
                head_sha="deadbeef",
                reduced_summary=critic_rec["reduced_summary"],
                verified_findings=critic_rec["kept_findings"],
                critic_rejected=critic_rec["rejected"],
                stage_latencies=critic_rec["latencies"],
            )
            self.assertEqual(merged["accepted"], 0)
            self.assertIn("Groq", comment)
            self.assertIn("No high-confidence defects found.", comment)
            self.assertIn("FACTUAL_ERROR", comment)

    def test_429_long_retry_fails_fast_for_avx512_fallback(self):
        def transport(url, headers, body, timeout):
            return 429, {"retry-after": "60"}, '{"error":"rate_limit"}'

        client = GroqClient("gsk_test_key", transport=transport, sleep_fn=lambda _s: None)
        with self.assertRaises(GroqFallbackError) as ctx:
            client.chat_json(model=DEFAULT_MAP_MODEL, user_prompt="hello")
        self.assertEqual(ctx.exception.reason, "GROQ_RATE_LIMIT")

    def test_429_short_retry_succeeds_on_second_attempt(self):
        attempts = {"n": 0}
        slept: list[float] = []

        def transport(url, headers, body, timeout):
            attempts["n"] += 1
            if attempts["n"] == 1:
                return 429, {"retry-after": "2"}, '{"error":"rate_limit"}'
            return _ok_resp('{"bullets":["ok"]}')

        client = GroqClient("gsk_test_key", transport=transport, sleep_fn=slept.append)
        content, _usage = client.chat_json(model=DEFAULT_MAP_MODEL, user_prompt="hello")
        self.assertEqual(attempts["n"], 2)
        self.assertIn("ok", content)
        self.assertTrue(any(s >= 2.0 for s in slept))

    def test_missing_key_raises_fallback_error(self):
        with self.assertRaises(GroqFallbackError) as ctx:
            GroqClient("")
        self.assertEqual(ctx.exception.reason, "NO_GROQ_KEY")

    def test_bad_map_json_triggers_fallback(self):
        def transport(url, headers, body, timeout):
            return _ok_resp("definitely not json")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_packet(root / "packets")
            client = GroqClient("gsk_test_key", transport=transport, sleep_fn=lambda _s: None)
            repo_prompts = Path(__file__).resolve().parent.parent / "prompts"
            with self.assertRaises(GroqFallbackError) as ctx:
                run_groq_pipeline(
                    client=client,
                    packets_dir=root / "packets",
                    out_dir=root / "out",
                    review_prompt_path=repo_prompts / "review-system.md",
                    critic_prompt_path=repo_prompts / "critic-system.md",
                    reduce_prompt_path=repo_prompts / "reduce-system.md",
                )
            self.assertEqual(ctx.exception.reason, "GROQ_BAD_JSON")


if __name__ == "__main__":
    unittest.main()
