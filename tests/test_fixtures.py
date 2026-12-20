import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analyzer.cli import _files_from_fixture
from analyzer.packet import build_packet

FIXTURES = Path(__file__).resolve().parent.parent / "examples" / "fixtures"
# bug line each planted-bug fixture must expose in VALID_LINES
BUGLINES = {
    "concurrency-race": ("core/player/Player.kt", 5),
    "room-migration": ("core/data/src/commonMain/kotlin/db/MusicDatabase.kt", 8),
    "koin-binding": ("composeApp/src/commonMain/kotlin/di/PlayerModule.kt", 11),
}


class FixturesTest(unittest.TestCase):
    def test_all_fixtures_build_packets(self):
        for path in sorted(FIXTURES.glob("*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            title, body, files, signals, docs = _files_from_fixture(data)
            packet = build_packet(title=title, body=body, files=files, signals=signals,
                                  system_docs=docs, base_contents=data.get("base_contents", {}))
            self.assertTrue(packet.shown_lines, path.name)

    def test_planted_bug_lines_are_visible_to_model(self):
        for name, (fpath, line_no) in BUGLINES.items():
            data = json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))
            title, body, files, signals, docs = _files_from_fixture(data)
            packet = build_packet(title=title, body=body, files=files, signals=signals,
                                  system_docs=docs, base_contents=data.get("base_contents", {}))
            self.assertIn(line_no, packet.shown_lines[fpath], name)

    def test_clean_control_shows_the_lock(self):
        data = json.loads((FIXTURES / "clean-control.json").read_text(encoding="utf-8"))
        title, body, files, signals, docs = _files_from_fixture(data)
        packet = build_packet(title=title, body=body, files=files, signals=signals,
                              system_docs=docs, base_contents=data.get("base_contents", {}))
        shown = packet.shown_lines["core/player/Player.kt"]
        self.assertTrue(any("synchronized" in text for text in shown.values()))


if __name__ == "__main__":
    unittest.main()
