import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analyzer.render import render_comment, sanitize_text
from analyzer.validate import quote_overlap, validate_findings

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


if __name__ == "__main__":
    unittest.main()
