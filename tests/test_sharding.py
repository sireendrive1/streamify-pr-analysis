"""Unit tests for v1.3.0 multi-shard planning, zero-overlap partitioning, and merging."""
from __future__ import annotations

import unittest

from analyzer.fetcher import ChangedFile, parse_patch
from analyzer.merge import merge_shard_records
from analyzer.packet import (
    DEFAULT_MAX_SHARDS,
    build_shard_plan,
    choose_shard_count,
    partition_files,
)


def _make_file(path: str, n_lines: int, line_len: int = 72) -> ChangedFile:
    body = "\n".join(f"+val field_{i} = \"{'x' * line_len}\"" for i in range(n_lines))
    patch = f"@@ -0,0 +1,{n_lines} @@\n{body}"
    cf = ChangedFile(path=path, status="added", additions=n_lines, deletions=0, patch=patch)
    cf.lines = parse_patch(patch)
    return cf


class TestSharding(unittest.TestCase):
    def test_small_pr_uses_single_shard(self):
        files = [_make_file("app/Small.kt", 10), _make_file("app/Other.kt", 8)]
        self.assertEqual(choose_shard_count(files), 1)
        bins = partition_files(files, 1)
        self.assertEqual(len(bins), 1)
        self.assertEqual(set(bins[0]), {"app/Small.kt", "app/Other.kt"})

    def test_large_35_file_pr_caps_at_max_6_with_zero_overlap(self):
        files = [_make_file(f"mod{i % 7}/File{i}.kt", 140, line_len=80) for i in range(35)]
        files.append(_make_file("assets/logo.png", 10))
        plan = build_shard_plan(files, max_shards=DEFAULT_MAX_SHARDS)
        self.assertEqual(plan["max_shards"], 6)
        self.assertEqual(plan["shard_count"], 6)
        self.assertEqual(plan["dropped_files"], ["assets/logo.png"])
        self.assertEqual(plan["total_files"], 36)

        seen: list[str] = []
        for b in plan["assignments"]:
            seen.extend(b)
        self.assertEqual(len(seen), len(set(seen)), "files must never overlap across shards")
        self.assertEqual(set(seen), {f"mod{i % 7}/File{i}.kt" for i in range(35)})

    def test_directory_grouping_keeps_small_siblings_together(self):
        files = [
            _make_file("core/audio/A.kt", 30),
            _make_file("core/audio/B.kt", 30),
            _make_file("core/net/C.kt", 30),
            _make_file("core/net/D.kt", 30),
        ]
        bins = partition_files(files, 2)
        self.assertEqual(len(bins), 2)
        audio_bin = [b for b in bins if "core/audio/A.kt" in b][0]
        self.assertIn("core/audio/B.kt", audio_bin)

    def test_merge_dedupes_sorts_severity_and_unions_coverage(self):
        records = [
            {
                "status": "OK",
                "shard_index": 1,
                "shard_count": 2,
                "quant": "Q4_K_M",
                "model_label": "Qwen3.5-4B (Q4_K_M)",
                "reviewed_files": ["b/B.kt", "c/C.kt"],
                "elided_files": ["d/D.kt"],
                "total_files": 5,
                "prompt_tokens_est": 3900,
                "dropped": 1,
                "file_facts": ["b/B.kt: updates mutex guard", "c/C.kt: adds cache helper"],
                "result": {"risk": "high", "risk_rationale": "Race in B.kt"},
                "accepted_findings": [
                    {"severity": "major", "bug_class": "null_crash", "path": "c/C.kt", "line": 12,
                     "issue": "Null deref", "suggestion": "Guard null"},
                    {"severity": "blocker", "bug_class": "race_condition", "path": "b/B.kt", "line": 44,
                     "issue": "Data race", "suggestion": "Add mutex"},
                ],
            },
            {
                "status": "OK",
                "shard_index": 0,
                "shard_count": 2,
                "quant": "Q4_K_M",
                "model_label": "Qwen3.5-4B (Q4_K_M)",
                "reviewed_files": ["a/A.kt"],
                "elided_files": [],
                "total_files": 5,
                "prompt_tokens_est": 4100,
                "dropped": 0,
                "file_facts": ["a/A.kt: registers listener", "b/B.kt: updates mutex guard"],
                "result": {"risk": "low", "risk_rationale": "Clean"},
                "accepted_findings": [
                    {"severity": "blocker", "bug_class": "race_condition", "path": "b/B.kt", "line": 44,
                     "issue": "Duplicate race", "suggestion": "Add mutex"},
                    {"severity": "major", "bug_class": "lifecycle_leak", "path": "a/A.kt", "line": 7,
                     "issue": "Leak", "suggestion": "Cancel scope"},
                ],
            },
        ]
        merged, comment = merge_shard_records(
            records, head_sha="abcdef1234567890", planned_shards=2,
            total_files=5, dropped_files=["assets/icon.png"],
        )
        self.assertEqual(merged["status"], "OK")
        self.assertEqual(merged["risk"], "high")
        self.assertEqual(merged["accepted"], 3)
        self.assertEqual(merged["dropped"], 1)
        self.assertEqual([f["severity"] for f in merged["findings"]], ["blocker", "major", "major"])
        self.assertEqual(merged["reviewed_files"], ["a/A.kt", "b/B.kt", "c/C.kt"])
        self.assertEqual(merged["elided_files"], ["assets/icon.png", "d/D.kt"])
        self.assertEqual(merged["prompt_tokens_est"], 8000)
        self.assertNotIn("[Shard 1]", comment)
        self.assertNotIn("[Shard 2]", comment)
        self.assertEqual(comment.count("b/B.kt: updates mutex guard"), 1)
        self.assertIn("2/2 shards", comment)
        self.assertIn("reviewed `3/5` files", comment)
        self.assertIn("assets/icon.png", comment)
        self.assertIn("<details><summary>Audit</summary>", comment)

    def test_merge_fallback_when_no_shards(self):
        merged, comment = merge_shard_records([], head_sha="abc", fallback_status="NO_AVX512_RUNNER")
        self.assertEqual(merged["status"], "FALLBACK:NO_AVX512_RUNNER")
        self.assertIn("NO_AVX512_RUNNER", comment)

    def test_failed_shard_files_counted_as_elided(self):
        records = [
            {
                "status": "OK", "shard_index": 0, "shard_count": 2,
                "quant": "Q4_K_M", "model_label": "Qwen3.5-4B (Q4_K_M)",
                "reviewed_files": ["docs/S01.md"], "elided_files": [],
                "total_files": 4, "prompt_tokens_est": 3000, "dropped": 0,
                "result": {"summary": "Doc ok.", "risk": "low", "risk_rationale": "Doc only"},
                "accepted_findings": [],
            },
            {
                "status": "FALLBACK:LLAMA_EXIT_-4", "shard_index": 1, "shard_count": 2,
                "quant": "Q4_K_M", "model_label": "Qwen3.5-4B (Q4_K_M)",
                "reviewed_files": ["app/Player.kt", "app/PlayerTest.kt"], "elided_files": [],
                "total_files": 4, "prompt_tokens_est": 4200, "dropped": 0,
                "result": {"summary": "", "risk": "unknown", "risk_rationale": ""},
                "accepted_findings": [],
            },
        ]
        merged, comment = merge_shard_records(
            records, head_sha="abc123", planned_shards=2,
            total_files=4, dropped_files=["CHANGELOG.md"],
        )
        self.assertEqual(merged["reviewed_files"], ["docs/S01.md"])
        self.assertEqual(merged["elided_files"], ["CHANGELOG.md", "app/Player.kt", "app/PlayerTest.kt"])
        self.assertIn("1/2 shards, 1 failed", comment)
        self.assertIn("reviewed `1/4` files", comment)

    def test_large_doc_does_not_trigger_extra_shard(self):
        files = [
            _make_file("docs/systems/S01-android-shell.md", 150, line_len=80),
            _make_file("app/Player.kt", 20, line_len=40),
        ]
        self.assertEqual(choose_shard_count(files), 1)


if __name__ == "__main__":
    unittest.main()
