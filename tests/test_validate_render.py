import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analyzer.render import render_comment, sanitize_text
from analyzer.validate import (
    is_comment_or_import_only,
    normalize_category,
    normalize_severity,
    quote_overlap,
    validate_findings,
)

SHOWN = {
    "core/player/Player.kt": {
        41: "fun acquire(c: Conn) {",
        42: "synchronized(lock) {",
        43: "active = c",
    },
    "composeApp/src/commonMain/kotlin/ui/PredictiveBack.kt": {
        15: "val LocalFallbackBackHandler = compositionLocalOf<(() -> Unit)?> { null }",
        18: "// Keep handler registration order synchronized with coordinator",
        19: "// Do not call popBackStack directly from leaf screens",
    },
}


def finding(**kw):
    base = {
        "severity": "major",
        "bug_class": "race_condition",
        "path": "core/player/Player.kt",
        "line": 42,
        "evidence_quote": "synchronized(lock)",
        "trigger_sequence": "Thread A calls acquire -> Thread B replaces lock -> Concurrent mutation",
        "fix_safety_check": "Using a private final Any() lock avoids external replacement or nullability issues",
        "issue": "lock is a fresh object per call",
        "suggestion": "use a stable lock",
    }
    base.update(kw)
    return base


class ValidateTest(unittest.TestCase):
    def test_accepts_grounded_finding(self):
        res = validate_findings([finding()], SHOWN)
        self.assertEqual(len(res.accepted), 1)
        self.assertEqual(res.accepted[0]["bug_class"], "race_condition")
        self.assertEqual(res.accepted[0]["category"], "race_condition")
        self.assertEqual(res.dropped, [])

    def test_drops_fabricated_line_and_quote(self):
        res = validate_findings([
            finding(line=999),
            finding(evidence_quote="completely made up tokens here"),
            finding(path="nope.kt"),
            finding(severity="blocker", bug_class="state_corruption", evidence_quote="synchronized(lock)"),
        ], SHOWN)
        self.assertEqual(len(res.dropped), 3)
        self.assertEqual(len(res.accepted), 1)

    def test_drops_minor_and_low_severities(self):
        res = validate_findings([
            finding(severity="minor"),
            finding(severity="low"),
            finding(severity="medium"),
        ], SHOWN)
        self.assertEqual(res.accepted, [])
        self.assertEqual(len(res.dropped), 3)
        for d in res.dropped:
            self.assertIn("bad severity", d["reason"])

    def test_enum_aliases_normalize_to_strict_taxonomy(self):
        self.assertEqual(normalize_severity("high"), "major")
        self.assertEqual(normalize_severity("critical"), "blocker")
        self.assertEqual(normalize_category("concurrency"), "race_condition")
        self.assertEqual(normalize_category("lifecycle"), "lifecycle_leak")
        self.assertEqual(normalize_category("migration"), "contract_mismatch")
        res = validate_findings([
            {"severity": "high", "category": "concurrency",
             "path": "core/player/Player.kt", "line": 42,
             "evidence_quote": "synchronized(lock)",
             "trigger_sequence": "Step 1 -> Step 2",
             "fix_safety_check": "Safe under re-entry",
             "issue": "x", "suggestion": "y"}
        ], SHOWN)
        self.assertEqual(len(res.accepted), 1)
        self.assertEqual(res.accepted[0]["severity"], "major")
        self.assertEqual(res.accepted[0]["bug_class"], "race_condition")

    def test_line_plus_minus_one_grounding_allows_neighbor_but_not_drift(self):
        # Neighbor line 43 matches within line +/- 1
        ok = validate_findings([finding(line=42, evidence_quote="active = c")], SHOWN)
        self.assertEqual(len(ok.accepted), 1)
        # PR #718 regression: citing line 15 for a comment on lines 18-19 MUST drop
        drift = validate_findings([
            finding(
                path="composeApp/src/commonMain/kotlin/ui/PredictiveBack.kt",
                line=15,
                evidence_quote="Keep handler registration order synchronized",
            )
        ], SHOWN)
        self.assertEqual(drift.accepted, [])
        self.assertEqual(len(drift.dropped), 1)

    def test_drops_comment_and_import_only_evidence(self):
        self.assertTrue(is_comment_or_import_only("// just a comment"))
        self.assertTrue(is_comment_or_import_only("/* kdoc */"))
        self.assertTrue(is_comment_or_import_only("import kotlinx.coroutines.flow.Flow"))
        self.assertFalse(is_comment_or_import_only("synchronized(lock) {"))
        res = validate_findings([
            finding(
                path="composeApp/src/commonMain/kotlin/ui/PredictiveBack.kt",
                line=18,
                evidence_quote="// Keep handler registration order synchronized",
            ),
            # Sneaky comment quote with leading // stripped still drops on source line check
            finding(
                path="composeApp/src/commonMain/kotlin/ui/PredictiveBack.kt",
                line=18,
                evidence_quote="Keep handler registration order synchronized",
            ),
        ], SHOWN)
        self.assertEqual(res.accepted, [])
        self.assertEqual(len(res.dropped), 2)

    def test_requires_trigger_sequence_and_fix_safety_check(self):
        res = validate_findings([
            finding(trigger_sequence=""),
            finding(fix_safety_check="  "),
        ], SHOWN)
        self.assertEqual(res.accepted, [])
        self.assertEqual(len(res.dropped), 2)
        self.assertIn("trigger_sequence", res.dropped[0]["reason"])
        self.assertIn("fix_safety_check", res.dropped[1]["reason"])

    def test_prompt_enumerates_v140_enums_and_null_hypothesis(self):
        prompt = (Path(__file__).resolve().parent.parent / "prompts" / "review-system.md").read_text()
        for token in (
            '"blocker"', '"major"',
            '"race_condition"', '"lifecycle_leak"', '"null_crash"',
            '"state_corruption"', '"contract_mismatch"', '"resource_leak"', '"security"',
            '"file_facts"', '"candidates"', '"trigger_sequence"', '"fix_safety_check"',
            "candidates: []",
        ):
            self.assertIn(token, prompt)

    def test_quote_overlap(self):
        self.assertEqual(quote_overlap("active = c", "active = c"), 1.0)
        self.assertEqual(quote_overlap("nothing matches", "active = c"), 0.0)

    def test_sanitizer_defangs_injection(self):
        out = sanitize_text("hi @maintainer ![x](https://evil.example/p.gif) <b>bold</b> <!-- c --> see https://x.example")
        self.assertNotIn("evil.example", out)
        self.assertNotIn("<b>", out)
        self.assertNotIn("<!--", out)
        self.assertIn("@\u200bmaintainer", out)

    def test_render_contains_marker_clean_pass_and_audit_footer(self):
        body = render_comment(
            {"risk": "high", "risk_rationale": "race", "summary": "- Player.kt: adds lock", "findings": [finding()]},
            dropped_count=2, model_label="Qwen3.5-4B@rev", head_sha="abc1234567890",
            audit={
                "total_files": 5, "reviewed_files": 4,
                "candidates_screened": 3, "candidates_kept": 1,
                "latencies": {"map": 72.4, "critic": 41.2},
                "rejected": [{"path": "PredictiveBack.kt", "line": 15, "reason": "WRONG_LINE"}],
            },
        )
        self.assertTrue(body.startswith("<!-- streamify-ai-pr-review:v1 -->"))
        self.assertIn("core/player/Player.kt:42", body)
        self.assertIn("2 ungrounded", body)
        self.assertIn("<details><summary>Audit</summary>", body)
        self.assertIn("`3` screened -> `1` kept", body)
        self.assertIn("WRONG_LINE", body)

        clean = render_comment(
            {"risk": "low", "risk_rationale": "sound", "summary": "- A.kt: refactor", "findings": []},
            model_label="m", head_sha="deadbeef",
        )
        self.assertIn("No high-confidence defects found.", clean)

    def test_render_coverage_disclosure(self):
        md = render_comment(
            {"summary": "s", "risk": "low", "risk_rationale": "r", "findings": []},
            model_label="m", head_sha="deadbeef",
            elided_files=["a/b/Test.kt", "ui/Layout.kt"],
            total_files=10, reviewed_files=8, prompt_tokens=4200,
        )
        self.assertIn("reviewed `8/10` files", md)
        self.assertIn("4200 tok", md)
        self.assertIn("<details><summary>Unreviewed / elided files (2)</summary>", md)
        self.assertIn("`a/b/Test.kt`", md)


if __name__ == "__main__":
    unittest.main()
