import sys
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analyzer.comment import check_duplicate, find_sticky, upsert_sticky
from analyzer.gate import count_recent, decide
from analyzer.render import MARKER

BOT = "streamify-reviewer[bot]"
NOW = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)


def comment(cid, login, body):
    return {"id": cid, "user": {"login": login}, "body": body}


class FakeApi:
    def __init__(self, pr, comments):
        self.pr, self.comments = pr, comments
        self.created = self.updated = None

    def get_pr(self, repo, number):
        return self.pr

    def list_comments(self, repo, number):
        return self.comments

    def create_comment(self, repo, number, body):
        self.created = body
        return {}

    def update_comment(self, repo, cid, body):
        self.updated = (cid, body)
        return {}


def open_pr(sha="abc123"):
    return {"state": "open", "head": {"sha": sha}}


class CommentTest(unittest.TestCase):
    def test_sticky_requires_bot_author(self):
        comments = [
            comment(1, "someuser", f"{MARKER}\n<!-- sha:abc123 --> hijack"),
            comment(2, BOT, f"{MARKER}\n<!-- sha:old --> ours"),
        ]
        found = find_sticky(comments, BOT)
        self.assertEqual(found["id"], 2)

    def test_create_when_absent(self):
        api = FakeApi(open_pr(), [])
        self.assertEqual(upsert_sticky(api, "o/r", 1, "B", BOT, "abc123"), "created")
        self.assertEqual(api.created, "B")

    def test_update_existing_bot_sticky(self):
        api = FakeApi(open_pr(), [comment(7, BOT, f"{MARKER}\n<!-- sha:old -->")])
        self.assertEqual(upsert_sticky(api, "o/r", 1, "B2", BOT, "abc123"), "updated")
        self.assertEqual(api.updated, (7, "B2"))

    def test_duplicate_sha_skips(self):
        api = FakeApi(open_pr(), [comment(7, BOT, f"{MARKER}\n<!-- sha:abc123 -->")])
        self.assertEqual(upsert_sticky(api, "o/r", 1, "B", BOT, "abc123"), "skipped-duplicate")

    def test_early_dedupe_before_inference(self):
        api = FakeApi(open_pr(), [comment(7, BOT, f"{MARKER}\n<!-- sha:abc123 -->")])
        self.assertTrue(check_duplicate(api, "o/r", 1, BOT, "abc123"))
        self.assertFalse(check_duplicate(api, "o/r", 1, BOT, "other"))
        hijack = FakeApi(open_pr(), [comment(7, "user", f"{MARKER}\n<!-- sha:abc123 -->")])
        self.assertFalse(check_duplicate(hijack, "o/r", 1, BOT, "abc123"))

    def test_stale_head_and_closed_skip(self):
        stale = FakeApi(open_pr("different"), [])
        self.assertEqual(upsert_sticky(stale, "o/r", 1, "B", BOT, "abc123"), "skipped-stale")
        closed = FakeApi({"state": "closed", "head": {"sha": "abc123"}}, [])
        self.assertEqual(upsert_sticky(closed, "o/r", 1, "B", BOT, "abc123"), "skipped-closed")


class GateTest(unittest.TestCase):
    def iso(self, **kw):
        return (NOW - timedelta(**kw)).isoformat().replace("+00:00", "Z")

    def test_counts_windows(self):
        stamps = [self.iso(minutes=10), self.iso(hours=3), self.iso(days=2)]
        self.assertEqual(count_recent(stamps, NOW), (1, 2))

    def test_circuit_breaker_trips(self):
        stamps = [self.iso(minutes=5)] * 13
        self.assertEqual(decide(stamps, True, NOW), (False, "CIRCUIT_BREAKER"))
        stamps = [self.iso(hours=2)] * 61
        self.assertEqual(decide(stamps, True, NOW), (False, "CIRCUIT_BREAKER"))

    def test_cache_miss_and_ok(self):
        self.assertEqual(decide([], False, NOW), (False, "CACHE_MISS"))
        self.assertEqual(decide([], True, NOW), (True, ""))


if __name__ == "__main__":
    unittest.main()
