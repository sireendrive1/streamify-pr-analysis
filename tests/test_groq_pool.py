"""Unit tests for the multi-key Groq orchestrator (analyzer.groq_pool)."""
from __future__ import annotations

import concurrent.futures
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analyzer.groq_pool import KeyPool
from analyzer.groq_runner import (
    DEFAULT_CRITIC_MODEL,
    DEFAULT_MAP_MODEL,
    GroqClient,
    GroqFallbackError,
    collect_api_keys,
    run_groq_pipeline,
)
from analyzer.merge import merge_shard_records


def _ok_resp(content: str, prompt_tok: int = 120, compl_tok: int = 40) -> tuple[int, dict[str, str], str]:
    body = json.dumps({
        "choices": [{"message": {"content": content}}],
        "usage": {"prompt_tokens": prompt_tok, "completion_tokens": compl_tok},
    })
    headers = {
        "x-ratelimit-remaining-requests": "98",
        "x-ratelimit-remaining-tokens": "7500",
        "x-ratelimit-limit-requests": "100",
        "x-ratelimit-limit-tokens": "8000",
        "x-ratelimit-reset-requests": "1s",
        "x-ratelimit-reset-tokens": "1s",
    }
    return 200, headers, body


def _client(transport, key: str = "gsk_test") -> GroqClient:
    return GroqClient(key, transport=transport, sleep_fn=lambda _s: None)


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


class TestCollectApiKeys(unittest.TestCase):
    def test_slot_order_dedupe_and_legacy(self):
        env = {
            "GROQ_API_KEY": "k1",
            "GROQ_API_KEY_1": "k1",
            "GROQ_API_KEY_2": "k2",
            "GROQ_API_KEY_3": "",
            "GROQ_API_KEY_4": " k4 ",
        }
        self.assertEqual(collect_api_keys(env), ["k1", "k2", "k4"])

    def test_numbered_slots_only_and_empty(self):
        self.assertEqual(
            collect_api_keys({"GROQ_API_KEY_2": "b", "GROQ_API_KEY_1": "a"}), ["a", "b"]
        )
        self.assertEqual(collect_api_keys({}), [])


class TestKeyPool(unittest.TestCase):
    def test_parallel_calls_use_both_keys(self):
        barrier = threading.Barrier(2, timeout=5)

        def transport(url, headers, body, timeout):
            barrier.wait()  # only passes if both calls are in flight together
            return _ok_resp('{"ok": true}')

        pool = KeyPool([_client(transport, "k1"), _client(transport, "k2")])
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            futs = [
                ex.submit(pool.chat_json, model=DEFAULT_MAP_MODEL, user_prompt=f"p{i}")
                for i in range(2)
            ]
            results = [f.result(timeout=10) for f in futs]
        self.assertEqual({slot for _c, _u, slot in results}, {0, 1})
        self.assertEqual(pool.keys_used(), 2)

    def test_daily_quota_disables_key_and_reroutes(self):
        calls_a = {"n": 0}

        def transport_a(url, headers, body, timeout):
            calls_a["n"] += 1
            return 429, {}, '{"error":{"message":"Rate limit reached: tokens per day (TPD) exceeded"}}'

        def transport_b(url, headers, body, timeout):
            return _ok_resp('{"ok": true}')

        pool = KeyPool([_client(transport_a, "ka"), _client(transport_b, "kb")])
        content, _usage, slot = pool.chat_json(model=DEFAULT_MAP_MODEL, user_prompt="x")
        self.assertIn("ok", content)
        self.assertEqual(slot, 1)
        stats = pool.stats()
        self.assertTrue(stats[0]["disabled"])
        self.assertIn("daily", stats[0]["disable_reason"])
        # Second call must not touch the daily-dead key again.
        pool.chat_json(model=DEFAULT_MAP_MODEL, user_prompt="y")
        self.assertEqual(calls_a["n"], 1)

    def test_auth_failure_disables_key(self):
        def transport_a(url, headers, body, timeout):
            return 401, {}, '{"error":{"message":"invalid api key"}}'

        def transport_b(url, headers, body, timeout):
            return _ok_resp('{"ok": true}')

        pool = KeyPool([_client(transport_a, "ka"), _client(transport_b, "kb")])
        _content, _usage, slot = pool.chat_json(model=DEFAULT_MAP_MODEL, user_prompt="x")
        self.assertEqual(slot, 1)
        stats = pool.stats()
        self.assertTrue(stats[0]["disabled"])
        self.assertEqual(stats[0]["auth_failures"], 1)

    def test_model_missing_disables_pair_not_key(self):
        def transport_a(url, headers, body, timeout):
            return 404, {}, '{"error":{"code":"model_not_found","message":"model does not exist"}}'

        def transport_b(url, headers, body, timeout):
            return _ok_resp('{"verdict": "REJECT"}')

        pool = KeyPool([_client(transport_a, "ka"), _client(transport_b, "kb")])
        _content, _usage, slot = pool.chat_json(model=DEFAULT_CRITIC_MODEL, user_prompt="x")
        self.assertEqual(slot, 1)
        stats = pool.stats()
        self.assertFalse(stats[0]["disabled"])
        self.assertEqual(stats[0]["disabled_models"], [DEFAULT_CRITIC_MODEL])

    def test_all_keys_long_429_hits_deadline(self):
        def transport(url, headers, body, timeout):
            return 429, {"retry-after": "60"}, '{"error":"rate_limit"}'

        pool = KeyPool(
            [_client(transport, "ka"), _client(transport, "kb")], deadline_s=2.0
        )
        with self.assertRaises(GroqFallbackError) as ctx:
            pool.chat_json(model=DEFAULT_MAP_MODEL, user_prompt="x")
        self.assertEqual(ctx.exception.reason, "GROQ_DEADLINE")

    def test_zero_deadline_fails_fast(self):
        pool = KeyPool([_client(lambda *a: _ok_resp("{}"))], deadline_s=0.0)
        with self.assertRaises(GroqFallbackError) as ctx:
            pool.chat_json(model=DEFAULT_MAP_MODEL, user_prompt="x")
        self.assertEqual(ctx.exception.reason, "GROQ_DEADLINE")

    def test_empty_pool_rejected(self):
        with self.assertRaises(GroqFallbackError) as ctx:
            KeyPool([])
        self.assertEqual(ctx.exception.reason, "NO_GROQ_KEY")


class TestPipelineMultiKey(unittest.TestCase):
    def test_two_shards_mapped_in_parallel_across_keys(self):
        barrier = threading.Barrier(2, timeout=5)

        def transport(url, headers, body, timeout):
            payload = json.loads(body.decode("utf-8"))
            user = payload["messages"][-1]["content"]
            if "Synthesize one concise" in user:  # Reduce stage
                return _ok_resp(json.dumps({"bullets": ["Updates active assignment."]}))
            barrier.wait()  # both Map calls must overlap
            return _ok_resp(json.dumps({
                "file_facts": ["core/Player.kt: updates active state"],
                "risk": "low",
                "risk_rationale": "Trivial assignment",
                "candidates": [],
            }))

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_packet(root / "packets", shard_index=0, shard_count=2)
            _write_packet(root / "packets", shard_index=1, shard_count=2)
            pool = KeyPool([_client(transport, "ka"), _client(transport, "kb")])
            repo_prompts = Path(__file__).resolve().parent.parent / "prompts"
            summary = run_groq_pipeline(
                pool=pool,
                packets_dir=root / "packets",
                out_dir=root / "out",
                review_prompt_path=repo_prompts / "review-system.md",
                critic_prompt_path=repo_prompts / "critic-system.md",
                reduce_prompt_path=repo_prompts / "reduce-system.md",
                head_contents={"core/Player.kt": "active = next"},
                head_sha="deadbeef",
            )
            self.assertEqual(summary["status"], "OK")
            self.assertEqual(summary["shards"], 2)
            self.assertEqual(summary["groq_keys_total"], 2)
            self.assertEqual(summary["groq_keys_used"], 2)

            records = [
                json.loads(
                    (root / "out" / "shard-results" / f"shard-{i}" / "spike-result.json").read_text()
                )
                for i in range(2)
            ]
            self.assertEqual({r["groq_slot"] for r in records}, {1, 2})
            merged, comment = merge_shard_records(records, head_sha="deadbeef")
            self.assertEqual(merged["status"], "OK")
            self.assertIn("Groq", comment)


if __name__ == "__main__":
    unittest.main()
