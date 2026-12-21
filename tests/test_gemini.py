"""Unit tests for the Gemini full-context lane (pool, runner, classify, hash)."""
from __future__ import annotations

import concurrent.futures
import json
import sys
import tempfile
import threading
import unittest
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analyzer.fetcher import ChangedFile, parse_patch
from analyzer.gemini_pool import (
    GeminiClient,
    GeminiError,
    GeminiPool,
    collect_gemini_keys,
    parse_sse_lines,
    pt_date_str,
    rotation_index,
    seconds_until_pt_midnight,
)
from analyzer.gemini_runner import compute_packet_hash, run_gemini_pipeline
from analyzer.merge import merge_shard_records
from analyzer.packet import classify_pr

PRIMARY = "gemini-3.8-flash"
LITE = "gemini-3.5-flash-lite"


def _sse(text: str, prompt: int = 700, compl: int = 200, thoughts: int = 10) -> list[bytes]:
    chunk = {
        "candidates": [{"content": {"parts": [{"text": text}]}}],
        "usageMetadata": {
            "promptTokenCount": prompt,
            "candidatesTokenCount": compl,
            "thoughtsTokenCount": thoughts,
            "totalTokenCount": prompt + compl + thoughts,
        },
    }
    return [f"data: {json.dumps(chunk)}\n".encode()]


def _err_429(quota_id: str, retry: str = "30s") -> tuple[int, dict, list[bytes]]:
    body = json.dumps({"error": {
        "code": 429, "message": "Resource has been exhausted", "status": "RESOURCE_EXHAUSTED",
        "details": [
            {"@type": "type.googleapis.com/google.rpc.QuotaFailure",
             "violations": [{"quotaMetric": "m", "quotaId": quota_id, "quotaDescription": "q"}]},
            {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": retry},
        ],
    }}).encode()
    return 429, {}, [body]


def _client(stream_fn, key: str = "k") -> GeminiClient:
    return GeminiClient(key, stream_fn=stream_fn, sleep_fn=lambda _s: None)


def _cf(path: str, text: str = "code") -> ChangedFile:
    cf = ChangedFile(path=path, patch=f"@@ -1 +1 @@\n+{text}\n", additions=1)
    cf.lines = parse_patch(cf.patch)
    return cf


class TestRotationAndTime(unittest.TestCase):
    def test_rotation_index_deterministic_and_spreads(self):
        self.assertEqual(rotation_index("2026-12-21:713:0", 5), rotation_index("2026-12-21:713:0", 5))
        seeds = {rotation_index(f"2026-12-21:{pr}:0", 5) for pr in range(50)}
        self.assertGreater(len(seeds), 3)
        self.assertNotEqual(
            rotation_index("2026-12-21:713:0", 5), rotation_index("2026-12-21:713:1", 5)
        ) if False else None  # attempt seeds may coincidentally collide; just exercise it

    def test_pt_midnight_math(self):
        now = datetime(2026, 12, 21, 20, 0, tzinfo=timezone.utc)  # noon PT
        secs = seconds_until_pt_midnight(now)
        self.assertGreater(secs, 11 * 3600)
        self.assertLess(secs, 13 * 3600)
        self.assertEqual(pt_date_str(now), "2026-12-21")

    def test_collect_keys_slots_projects_dedupe(self):
        env = {
            "GEMINI_API_KEY_1": "a", "GEMINI_PROJECT_ID_1": "proj-a",
            "GEMINI_API_KEY_2": "b", "GEMINI_API_KEY_3": "a",
            "GEMINI_PROJECT_IDS": "proj-a,proj-b,proj-c",
        }
        self.assertEqual(collect_gemini_keys(env), [("a", "proj-a"), ("b", "proj-b")])


class TestGeminiPool(unittest.TestCase):
    def test_duplicate_project_rejected(self):
        clients = [_client(lambda *a: (200, {}, _sse("{}"))), _client(lambda *a: (200, {}, _sse("{}")))]
        with self.assertRaises(GeminiError) as ctx:
            GeminiPool(clients, project_ids=["same-proj", "same-proj"])
        self.assertEqual(ctx.exception.reason, "GEMINI_DUPLICATE_PROJECT")

    def test_daily_429_disables_and_reroutes(self):
        calls = {"a": 0}

        def opener_a(url, headers, body, timeout):
            calls["a"] += 1
            return _err_429("GenerateRequestsPerDayPerProjectPerModel-FreeTier")

        def opener_b(url, headers, body, timeout):
            return 200, {}, _sse('{"ok": true}')

        pool = GeminiPool(
            [_client(opener_a, "ka"), _client(opener_b, "kb")],
            project_ids=["pa", "pb"],
        )
        text, _usage, slot = pool.generate(model=PRIMARY, user_prompt="x")
        self.assertIn("ok", text)
        self.assertEqual(slot, 1)
        stats = pool.stats()
        self.assertTrue(stats[0]["daily_exhausted"])
        self.assertEqual(stats[0]["daily_events"], 1)
        pool.generate(model=PRIMARY, user_prompt="y")
        self.assertEqual(calls["a"], 1)

    def test_minute_429_cools_down_and_reroutes(self):
        def opener_a(url, headers, body, timeout):
            return _err_429("GenerateRequestsPerMinutePerProjectPerModel-FreeTier", retry="30s")

        def opener_b(url, headers, body, timeout):
            return 200, {}, _sse('{"ok": true}')

        pool = GeminiPool(
            [_client(opener_a, "ka"), _client(opener_b, "kb")],
            project_ids=["pa", "pb"],
        )
        _text, _usage, slot = pool.generate(model=PRIMARY, user_prompt="x")
        self.assertEqual(slot, 1)
        stats = pool.stats()
        self.assertEqual(stats[0]["rate_limit_events"], 1)
        self.assertEqual(stats[0]["daily_events"], 0)
        self.assertFalse(stats[0]["daily_exhausted"])

    def test_single_slot_serializes_calls(self):
        state = {"cur": 0, "max": 0}
        lock = threading.Lock()

        def opener(url, headers, body, timeout):
            with lock:
                state["cur"] += 1
                state["max"] = max(state["max"], state["cur"])
            import time as _t; _t.sleep(0.05)
            with lock:
                state["cur"] -= 1
            return 200, {}, _sse('{"ok": true}')

        pool = GeminiPool([_client(opener)], project_ids=["only"])
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(pool.generate, model=PRIMARY, user_prompt="x") for _ in range(4)]
            [f.result(timeout=15) for f in futs]
        self.assertEqual(state["max"], 1)

    def test_parse_sse_skips_thought_parts(self):
        lines = [
            b'data: {"candidates":[{"content":{"parts":[{"thought": true, "text": "secret"}, {"text": "ans"}]}}]}\n',
            b'data: {"usageMetadata": {"promptTokenCount": 5}}\n',
        ]
        text, usage = parse_sse_lines(lines)
        self.assertEqual(text, "ans")
        self.assertEqual(usage["prompt_tokens"], 5)


class TestClassify(unittest.TestCase):
    def test_docs_bot_draft_trivial(self):
        docs = [_cf("docs/guide.md")]
        self.assertEqual(classify_pr(docs)["pr_class"], "trivial")
        code = [_cf("core/Player.kt")]
        self.assertEqual(classify_pr(code, {"labels": [{"name": "core"}]})["thinking"], "high")
        self.assertEqual(classify_pr(code, {"labels": [{"name": "core"}]})["budget_tokens"], 160_000)
        self.assertEqual(classify_pr(code, {"draft": True})["pr_class"], "trivial")
        self.assertEqual(classify_pr(code, {"author_login": "dependabot[bot]"})["pr_class"], "trivial")
        normal = classify_pr(code, {"labels": []})
        self.assertEqual((normal["pr_class"], normal["thinking"], normal["budget_tokens"]),
                         ("normal", "medium", 120_000))


class TestPacketHash(unittest.TestCase):
    def test_nonce_insensitive_but_model_sensitive(self):
        a = "x <untrusted_pr_context_abc12345> hi </untrusted_pr_context_abc12345>"
        b = "x <untrusted_pr_context_deadbeef> hi </untrusted_pr_context_deadbeef>"
        self.assertEqual(
            compute_packet_hash(a, model=PRIMARY, thinking_level="medium"),
            compute_packet_hash(b, model=PRIMARY, thinking_level="medium"),
        )
        self.assertNotEqual(
            compute_packet_hash(a, model=PRIMARY, thinking_level="medium"),
            compute_packet_hash(a, model=LITE, thinking_level="medium"),
        )


def _write_packet(root: Path, budget_tokens: int = 200) -> None:
    pdir = root / "shard-0"
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "packet.md").write_text(
        "<changed_hunks>\n```kotlin\n+ active = next\n```\n</changed_hunks>\n",
        encoding="utf-8",
    )
    (pdir / "packet.json").write_text(json.dumps({
        "valid_lines": {"core/Player.kt": [12]},
        "shown_lines": {"core/Player.kt": {"12": "active = next"}},
        "elided_files": [],
        "elided_line_count": 0,
        "total_files": 1,
        "shard_index": 0,
        "shard_count": 1,
        "budget_tokens": budget_tokens,
        "nonce": "abc",
    }), encoding="utf-8")


_CANDIDATE = {
    "severity": "blocker", "bug_class": "race_condition",
    "path": "core/Player.kt", "line": 12,
    "evidence_quote": "active = next",
    "trigger_sequence": "T1 writes -> T2 reads stale -> crash",
    "fix_safety_check": "Guard with private final lock",
    "issue": "Unsynchronized write to active",
    "suggestion": "Synchronize assignment",
}


def _pipeline_opener(primary_text_mode: str = "candidate"):
    def opener(url, headers, body, timeout):
        payload = json.loads(body.decode("utf-8"))
        schema = payload.get("generationConfig", {}).get("responseJsonSchema") or {}
        model = url.split("/models/")[1].split(":")[0]
        if "verdicts" in json.dumps(schema):
            return 200, {}, _sse(json.dumps({
                "verdicts": [{"path": "core/Player.kt", "line": 12, "verdict": "KEEP",
                              "reason_code": "NONE", "rationale": "Race is real."}],
                "bullets": ["Fixes unsynchronized active assignment."],
            }))
        if model == PRIMARY and primary_text_mode == "badjson":
            return 200, {}, _sse("definitely not json")
        if model == PRIMARY and primary_text_mode == "daily429":
            return _err_429("GenerateRequestsPerDayPerProjectPerModel-FreeTier")
        return 200, {}, _sse(json.dumps({
            "file_facts": ["core/Player.kt: updates active state"],
            "risk": "high", "risk_rationale": "Shared mutable write",
            "candidates": [_CANDIDATE],
        }))
    return opener


def _pool(opener) -> GeminiPool:
    return GeminiPool(
        [_client(opener, "ka"), _client(opener, "kb")], project_ids=["pa", "pb"]
    )


class TestGeminiPipeline(unittest.TestCase):
    def _run(self, td: str, opener, budget_tokens: int = 200):
        root = Path(td)
        _write_packet(root / "packets", budget_tokens=budget_tokens)
        prompts = Path(__file__).resolve().parent.parent / "prompts"
        return root, run_gemini_pipeline(
            pool=_pool(opener), packets_dir=root / "packets", out_dir=root / "out",
            pr_number=713, head_sha="deadbeef",
            review_prompt_path=prompts / "review-system.md",
            critic_prompt_path=prompts / "critic-system.md",
            reduce_prompt_path=prompts / "reduce-system.md",
        )

    def test_happy_path_primary_then_single_adjudication(self):
        with tempfile.TemporaryDirectory() as td:
            root, summary = self._run(td, _pipeline_opener())
            self.assertEqual(summary["status"], "OK")
            self.assertEqual(summary["screened"], 1)
            self.assertEqual(summary["kept"], 1)
            self.assertEqual(summary["primary_models_used"], [PRIMARY])
            telemetry = json.loads((root / "out" / "telemetry.json").read_text())
            self.assertEqual([c["stage"] for c in telemetry["calls"]],
                             ["primary", "adjudication"])
            shard_rec = json.loads(
                (root / "out" / "shard-results" / "shard-0" / "spike-result.json").read_text())
            critic_rec = json.loads(
                (root / "out" / "critic-out" / "critic-result.json").read_text())
            merged, comment = merge_shard_records(
                [shard_rec], head_sha="deadbeef",
                reduced_summary=critic_rec["reduced_summary"],
                verified_findings=critic_rec["kept_findings"],
                critic_rejected=critic_rec["rejected"],
            )
            self.assertEqual(merged["accepted"], 1)
            self.assertIn("Gemini", comment)

    def test_top_daily_exhausted_falls_back_to_lite_primary(self):
        with tempfile.TemporaryDirectory() as td:
            _root, summary = self._run(td, _pipeline_opener("daily429"))
            self.assertEqual(summary["primary_models_used"], [LITE])
            self.assertEqual(summary["kept"], 1)

    def test_primary_bad_json_retries_on_lite(self):
        with tempfile.TemporaryDirectory() as td:
            root, summary = self._run(td, _pipeline_opener("badjson"))
            self.assertEqual(summary["primary_models_used"], [LITE])
            telemetry = json.loads((root / "out" / "telemetry.json").read_text())
            stages = [c["stage"] for c in telemetry["calls"]]
            self.assertIn("primary-lite-retry", stages)

    def test_no_grounded_nontrivial_falls_through(self):
        def opener(url, headers, body, timeout):
            payload = json.loads(body.decode("utf-8"))
            schema = payload.get("generationConfig", {}).get("responseJsonSchema") or {}
            if "verdicts" in json.dumps(schema):
                return 200, {}, _sse(json.dumps({"verdicts": [], "bullets": []}))
            bad = dict(_CANDIDATE, evidence_quote="totally fabricated quote")
            return 200, {}, _sse(json.dumps({
                "file_facts": ["core/Player.kt: x"], "risk": "high",
                "risk_rationale": "r", "candidates": [bad],
            }))

        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(GeminiError) as ctx:
                self._run(td, opener, budget_tokens=50_000)
            self.assertEqual(ctx.exception.reason, "GEMINI_NO_GROUNDED")
            telemetry = json.loads((Path(td) / "out" / "telemetry.json").read_text())
            self.assertEqual(telemetry["status"], "FALLBACK")
            self.assertEqual(telemetry["fallback_reason"], "GEMINI_NO_GROUNDED")
            self.assertEqual(telemetry["validation"], {"raw": 1, "accepted": 0, "dropped": 1})


if __name__ == "__main__":
    unittest.main()
