import hashlib
import json
import stat
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analyzer.downloader import load_lock, select_quant, sha256_file, shell_lines, verify_file
from analyzer.spike import (
    build_command, choose_mode, clean_env, compute_ctx,
    extract_json, normalize_risk, parse_timings, run_spike,
)


class Phase02Test(unittest.TestCase):
    def test_lock_pins(self):
        lock = load_lock()
        self.assertEqual(lock["hf_revision"], "e87f176479d0855a907a41277aca2f8ee7a09523")
        for name in ("Q4_K_M", "Q4_0"):
            _, spec = select_quant(lock, name)
            self.assertEqual(len(spec["sha256"]), 64)
            self.assertGreater(spec["size"], 2_000_000_000)
        env = shell_lines(lock, "Q4_K_M")
        self.assertEqual(env["MODEL_FILE"], "Qwen3.5-4B-Q4_K_M.gguf")
        self.assertTrue(env["GGUF_CACHE_KEY"].endswith("-00fe7986ff5f"))

        critic_env = shell_lines(lock, "Q4_K_M", role="critic")
        self.assertEqual(critic_env["MODEL_ROLE"], "critic")
        self.assertEqual(critic_env["MODEL_REPO"], "ornith-ai/Ornith-1.5-9B-GGUF")
        self.assertEqual(critic_env["MODEL_FILE"], "Ornith-1.5-9B-Q4_K_M.gguf")
        self.assertEqual(critic_env["GGUF_CACHE_KEY"], "gguf-ornith15-9b-q4_k_m-70c112196e0b")
        self.assertEqual(len(critic_env["MODEL_SHA256"]), 64)
        self.assertGreater(int(critic_env["MODEL_SIZE"]), 5_000_000_000)

    def test_sha256_and_verify(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "m.gguf"
            p.write_bytes(b"abc")
            self.assertEqual(sha256_file(p), hashlib.sha256(b"abc").hexdigest())
            verify_file(p, {"size": 3, "sha256": hashlib.sha256(b"abc").hexdigest()})
            with self.assertRaises(SystemExit):
                verify_file(p, {"size": 3, "sha256": "0" * 64})

    def test_command_and_clean_env(self):
        cmd_think = build_command("llama-cli", "m.gguf", "prompt.txt")
        for flag in ("--no-mmproj", "--reasoning-budget", "180", "--flash-attn", "on",
                     "-ctk", "q8_0", "-n", "750", "--min-p", "0.0", "--poll", "0",
                     "--presence-penalty", "0.5", "--temp", "0.6"):
            self.assertIn(flag, cmd_think)
        self.assertNotIn("--json-schema-file", cmd_think)

        cmd_xl = build_command("llama-cli", "m.gguf", "prompt.txt",
                               thinking=False, json_schema_file="schema.json", ctx=6144)
        self.assertIn("--chat-template-kwargs", cmd_xl)
        self.assertIn('{"enable_thinking":false}', cmd_xl)
        self.assertIn("--json-schema-file", cmd_xl)
        self.assertNotIn("--reasoning-budget", cmd_xl)
        self.assertIn("6144", cmd_xl)

        self.assertEqual(choose_mode(2000), (True, 180))
        self.assertEqual(choose_mode(4500), (False, 0))
        self.assertEqual(compute_ctx(4500, 750), 5632)
        self.assertEqual(clean_env(), {"PATH": "/usr/bin:/bin"})
        self.assertEqual(clean_env("/tmp/x/llama-cli"),
                         {"PATH": "/usr/bin:/bin", "LD_LIBRARY_PATH": "/tmp/x"})

    def test_extract_json_strips_think(self):
        out = extract_json("<think>draft reasoning</think>\n```json\n{\"summary\": \"ok\"}\n```")
        self.assertEqual(out["summary"], "ok")

    def test_extract_json_repairs_pr719_trailing_backslash_quote(self):
        # Captured from PR #719 run 50742006571: shell line ending in `\` was
        # emitted as `\"` right before `,"issue":`, breaking strict JSON decode.
        raw = (
            "[Start thinking]\nshort trace\n[End thinking]\n"
            '```json\n'
            '{"summary":"Updates dispatch pin","risk":"low","risk_rationale":"CI only",'
            '"findings":[{"severity":"minor","category":"migration",'
            '"path":".github/workflows/pr-analysis-dispatch.yml","line":113,'
            '"evidence_quote":"--arg target \\"$TARGET_REPO\\" --arg pr \\"$PR_NUMBER\\" \\",'
            '"issue":"arg updated","suggestion":"verify"}]}\n```'
        )
        out = extract_json(raw)
        self.assertEqual(out["risk"], "low")
        self.assertEqual(len(out["findings"]), 1)
        self.assertEqual(out["findings"][0]["issue"], "arg updated")

    def test_extract_json_handles_llama_cli_interactive_output(self):
        # Shape captured from real spike run 50652469500 (PR #700).
        raw = ("banner stuff signals: {'files_changed': 2}\n"
               "[Start thinking]\nverbose reasoning {not json}\n[End thinking]\n"
               '{"summary": "real", "risk": "low", "findings": []}\n'
               "[ Prompt: 33.0 t/s | Generation: 11.5 t/s ]\n> \nExiting...\n")
        out = extract_json(raw)
        self.assertEqual(out["summary"], "real")
        t = parse_timings(raw)
        self.assertEqual(t["prefill"]["tps"], 33.0)
        self.assertEqual(t["decode"]["tps"], 11.5)

    def test_parse_timings(self):
        stderr = ("llama_perf_context_print: prompt eval time = 85000.00 ms / 6500 tokens (76.47 tokens per second)\n"
                  "llama_perf_context_print:        eval time = 65000.00 ms / 950 tokens (14.62 tokens per second)\n")
        t = parse_timings(stderr)
        self.assertEqual(t["prefill"]["tps"], 76.47)
        self.assertEqual(t["decode"]["tokens"], 950)

    def test_run_spike_with_fake_llama(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake = root / "llama-cli"
            fake.write_text("#!/bin/sh\nprintf '%s' "
                            "'{\"file_facts\":[\"core/player/Player.kt: adds lock\"],\"risk\":\"low\",\"risk_rationale\":\"r\","
                            "\"candidates\":[{\"severity\":\"major\",\"bug_class\":\"race_condition\","
                            "\"path\":\"core/player/Player.kt\",\"line\":43,"
                            "\"evidence_quote\":\"synchronized(lock)\","
                            "\"trigger_sequence\":\"T1 -> T2 -> race\","
                            "\"fix_safety_check\":\"final lock avoids replacement\","
                            "\"issue\":\"x\",\"suggestion\":\"y\"}]}'\n")
            fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
            packet_md = root / "packet.md"
            packet_md.write_text("FILE: core/player/Player.kt\nL0043 +synchronized(lock) {\n")
            packet_json = root / "packet.json"
            packet_json.write_text(json.dumps(
                {"shown_lines": {"core/player/Player.kt": {"43": "synchronized(lock) {"}}}))
            system = root / "sys.md"
            system.write_text("system prompt")
            record = run_spike(llama_cli=str(fake), model="m.gguf", packet_md=packet_md,
                               packet_json=packet_json, system_prompt=system,
                               out_dir=root / "spike-out", runner_label="fake-arm", quant="Q4_K_M")
            self.assertEqual(record["status"], "OK")
            self.assertEqual(record["accepted"], 1)
            self.assertTrue((root / "spike-out" / "metrics.csv").exists())
            self.assertTrue((root / "spike-out" / "comment-preview.md").exists())

    def test_normalize_risk_aliases(self):
        self.assertEqual(normalize_risk("none"), "low")
        self.assertEqual(normalize_risk(" Low "), "low")
        self.assertEqual(normalize_risk("HIGH"), "high")
        self.assertEqual(normalize_risk("banana"), "banana")

    def test_bad_risk_enum_falls_back(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake = root / "llama-cli"
            fake.write_text("#!/bin/sh\nprintf '%s' "
                            "'{\"summary\":\"s\",\"risk\":\"banana\",\"risk_rationale\":\"r\",\"findings\":[]}'\n")
            fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
            packet_md = root / "packet.md"
            packet_md.write_text("x")
            packet_json = root / "packet.json"
            packet_json.write_text(json.dumps({"shown_lines": {}}))
            system = root / "sys.md"
            system.write_text("s")
            record = run_spike(llama_cli=str(fake), model="m.gguf", packet_md=packet_md,
                               packet_json=packet_json, system_prompt=system,
                               out_dir=root / "o", runner_label="fake", quant="Q4_K_M")
            self.assertEqual(record["status"], "FALLBACK:BAD_RISK")

    def test_timeout_preserves_partial_output(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake = root / "llama-cli"
            fake.write_text("#!/bin/sh\necho partial-progress >&2\necho '{\"partial\":' \nsleep 5\n")
            fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
            packet_md = root / "packet.md"
            packet_md.write_text("x")
            packet_json = root / "packet.json"
            packet_json.write_text(json.dumps({"shown_lines": {}}))
            system = root / "sys.md"
            system.write_text("s")
            record = run_spike(llama_cli=str(fake), model="m.gguf", packet_md=packet_md,
                               packet_json=packet_json, system_prompt=system,
                               out_dir=root / "o", runner_label="fake", quant="Q4_K_M",
                               timeout_s=1)
            self.assertEqual(record["status"], "FALLBACK:INFERENCE_TIMEOUT")
            self.assertIn("partial-progress", record["stderr_tail"])
            self.assertIn("partial", (root / "o" / "llama-stdout.txt").read_text())


if __name__ == "__main__":
    unittest.main()
