"""Unit tests for v1.4.0 Commit 3: Adversarial Critic & Stage 3 Reduce."""
from __future__ import annotations

import json
import stat
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analyzer.critic import (
    collect_candidates,
    collect_file_facts,
    reduce_summary,
    verify_candidates,
)
from analyzer.merge import merge_shard_records


def _fake_llama(root: Path, script_body: str, name: str = "llama-cli") -> str:
    p = root / name
    p.write_text(f"#!/bin/sh\n{script_body}\n", encoding="utf-8")
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return str(p)


class TestCritic(unittest.TestCase):
    def test_collect_candidates_dedupes_and_prioritizes_blocker(self):
        records = [
            {
                "status": "OK", "shard_index": 0,
                "file_facts": ["a.kt: added guard", "b.kt: updated registry"],
                "accepted_findings": [
                    {"severity": "major", "bug_class": "null_crash", "path": "a.kt", "line": 10},
                    {"severity": "blocker", "bug_class": "race_condition", "path": "b.kt", "line": 20},
                ],
            },
            {
                "status": "OK", "shard_index": 1,
                "file_facts": ["a.kt: added guard", "c.kt: cleaned imports"],
                "accepted_findings": [
                    {"severity": "blocker", "bug_class": "race_condition", "path": "b.kt", "line": 20},
                ],
            },
        ]
        cands = collect_candidates(records)
        self.assertEqual(len(cands), 2)
        self.assertEqual(cands[0]["severity"], "blocker")
        self.assertEqual(
            collect_file_facts(records),
            ["a.kt: added guard", "b.kt: updated registry", "c.kt: cleaned imports"],
        )

    def test_verify_candidates_rejects_pr718_style_false_positive_and_keeps_real(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            prompt = Path(__file__).resolve().parent.parent / "prompts" / "critic-system.md"
            fake = _fake_llama(
                root,
                'if grep -q "PlatformBackHandler" "$4"; then\n'
                '  printf \'%s\' \'{"verdict":"REJECT","confidence":"high","reason_code":"FACTUAL_ERROR","rationale":"Strong reference with === identity guard."}\'\n'
                'else\n'
                '  printf \'%s\' \'{"verdict":"KEEP","confidence":"high","reason_code":"NONE","rationale":"Unsynchronized shared mutation confirmed."}\'\n'
                'fi',
            )
            candidates = [
                {
                    "severity": "major", "bug_class": "lifecycle_leak",
                    "path": "jvm/PlatformBackHandler.jvm.kt", "line": 62,
                    "evidence_quote": "registry.unregister(this)",
                    "trigger_sequence": "Dispose -> weak ref cleared -> leak",
                    "fix_safety_check": "Set current = null",
                    "issue": "Claims weak reference leak",
                    "suggestion": "Set current = null unconditionally",
                },
                {
                    "severity": "blocker", "bug_class": "race_condition",
                    "path": "core/Player.kt", "line": 12,
                    "evidence_quote": "active = next",
                    "trigger_sequence": "T1 -> T2 -> corrupt state",
                    "fix_safety_check": "Guard with private final lock",
                    "issue": "Unsynchronized write",
                    "suggestion": "Synchronize write",
                },
            ]
            kept, rejected, elapsed = verify_candidates(
                candidates,
                llama_cli=fake,
                model="m.gguf",
                system_prompt=prompt,
                head_contents={
                    "jvm/PlatformBackHandler.jvm.kt": "registry.unregister(this)",
                    "core/Player.kt": "active = next",
                },
                work_dir=root / "work",
            )
            self.assertGreaterEqual(elapsed, 0.0)
            self.assertEqual(len(kept), 1)
            self.assertEqual(kept[0]["path"], "core/Player.kt")
            self.assertEqual(kept[0]["critic_confidence"], "high")
            self.assertEqual(len(rejected), 1)
            self.assertEqual(rejected[0]["reason"], "FACTUAL_ERROR")

    def test_reduce_summary_uses_llm_bullets_and_falls_back_on_bad_json(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            prompt = Path(__file__).resolve().parent.parent / "prompts" / "reduce-system.md"
            ok_llama = _fake_llama(
                root,
                'printf \'%s\' \'> echoed prompt\\n{"bullets":["...","...","..."]}\\n\\n'
                '{"bullets":["Introduces Z-order back priority.","Wires Android and JVM bridges.","No defects verified."]}\'',
                name="llama-ok",
            )
            summary, _ = reduce_summary(
                ["a.kt: coordinator", "b.kt: bridge"],
                [],
                llama_cli=ok_llama,
                model="m.gguf",
                system_prompt=prompt,
                work_dir=root / "w1",
            )
            self.assertIn("- Introduces Z-order back priority.", summary)
            self.assertNotIn("- ...", summary)
            self.assertEqual(len(summary.splitlines()), 3)

            placeholder_llama = _fake_llama(
                root,
                'printf \'%s\' \'{"bullets":["...","...","..."]}\'',
                name="llama-placeholder",
            )
            fb_ph, _ = reduce_summary(
                ["a.kt: coordinator", "b.kt: bridge"],
                [],
                llama_cli=placeholder_llama,
                model="m.gguf",
                system_prompt=prompt,
                work_dir=root / "w3",
            )
            self.assertIn("- a.kt: coordinator", fb_ph)

            bad_llama = _fake_llama(root, "printf 'not json at all'", name="llama-bad")
            fb, _ = reduce_summary(
                ["a.kt: coordinator", "b.kt: bridge"],
                [],
                llama_cli=bad_llama,
                model="m.gguf",
                system_prompt=prompt,
                work_dir=root / "w2",
            )
            self.assertIn("- a.kt: coordinator", fb)

    def test_merge_integrates_critic_override_and_audit(self):
        records = [
            {
                "status": "OK", "shard_index": 0, "shard_count": 1,
                "elapsed_s": 70.0,
                "reviewed_files": ["a.kt"], "elided_files": [], "total_files": 1,
                "prompt_tokens_est": 2500, "dropped": 0,
                "file_facts": ["a.kt: adds handler"],
                "accepted_findings": [
                    {"severity": "major", "bug_class": "lifecycle_leak", "path": "a.kt", "line": 10,
                     "issue": "False positive", "suggestion": "None"},
                ],
            }
        ]
        merged, comment = merge_shard_records(
            records,
            head_sha="abc12345",
            reduced_summary="- Adds clean back handler.",
            verified_findings=[],
            critic_rejected=[{"path": "a.kt", "line": 10, "reason": "FACTUAL_ERROR"}],
            stage_latencies={"critic": 14.2, "reduce": 6.5},
        )
        self.assertEqual(merged["accepted"], 0)
        self.assertIn("- Adds clean back handler.", comment)
        self.assertIn("No high-confidence defects found.", comment)
        self.assertIn("FACTUAL_ERROR", comment)
        self.assertIn("critic `14.2s`", comment)
        self.assertIn("reduce `6.5s`", comment)


if __name__ == "__main__":
    unittest.main()
