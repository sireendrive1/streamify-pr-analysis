import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analyzer.render import render_comment, sanitize_text
from analyzer.validate import normalize_category, normalize_severity, quote_overlap, validate_findings

SHOWN = {"core/player/Player.kt": {42: "synchronized(lock) {", 43: "active = c"}}


def finding(**kw):
    base = {"severity": "major", "category": "concurrency",
            "path": "core/player/Player.kt", "line": 42,
            "evidence_quote": "synchronized(lock)",
            "issue": "lock is a fresh object per call", "suggestion": "use a stable lock"}
    base.update(kw)
    return base


class ValidateTest(unittest.TestCase):
    def test_accepts_grounded_finding(self):
        res = validate_findings([finding()], SHOWN)
        self.assertEqual(len(res.accepted), 1)
        self.assertEqual(res.dropped, [])

    def test_drops_fabricated_line_and_quote(self):
        res = validate_findings([
            finding(line=999),
            finding(evidence_quote="completely made up tokens here"),
            finding(path="nope.kt"),
            finding(severity="blocker", category="bug", evidence_quote="synchronized(lock)"),
        ], SHOWN)
        self.assertEqual(len(res.dropped), 3)
        self.assertEqual(len(res.accepted), 1)

    def test_enum_aliases_normalize_instead_of_dropping(self):
        # Fixture1 regression: severity "high" + category "race_condition"
        # is semantically correct and must be accepted as major/concurrency.
        self.assertEqual(normalize_severity("high"), "major")
        self.assertEqual(normalize_category("race_condition"), "concurrency")
        res = validate_findings([finding(severity="high", category="race_condition")], SHOWN)
        self.assertEqual(len(res.accepted), 1)
        self.assertEqual(res.accepted[0]["severity"], "major")
        self.assertEqual(res.accepted[0]["category"], "concurrency")

    def test_prompt_enumerates_enums(self):
        prompt = (Path(__file__).resolve().parent.parent / "prompts" / "review-system.md").read_text()
        for token in ('"blocker"', '"major"', '"minor"', '"bug"', '"concurrency"',
                      '"lifecycle"', '"invariant"', '"security"', '"migration"'):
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

    def test_render_contains_marker_and_dropped_count(self):
        body = render_comment(
            {"risk": "high", "risk_rationale": "race", "summary": "s", "findings": [finding()]},
            dropped_count=2, model_label="Qwen3.5-4B@rev", head_sha="abc1234567890")
        self.assertTrue(body.startswith("<!-- streamify-ai-pr-review:v1 -->"))
        self.assertIn("core/player/Player.kt:42", body)
        self.assertIn("2 ungrounded", body)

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
