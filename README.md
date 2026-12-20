# streamify-pr-analysis

Dedicated PR analysis service for `meraxes89/streamify-apk` — see RFC-011
in that repo (`docs/rfc/RFC-011-dedicated-pr-analysis-service.md`) for the
full architecture, decisions, and Phase-0 exit criteria.

## Status: Phase 0.1 (local scaffold, no remote yet)

- [x] Read-only GitHub API fetcher + unified-diff parser (`analyzer/fetcher.py`)
- [x] Stage-0 Review Packet builder: deterministic signals, Sxx-invariant
      extraction, enclosing-context (Tier-2-lite regex; Tree-sitter in 0.2),
      risk-prioritized line-numbered hunks, `VALID_LINES`, elision markers,
      nonce fenced untrusted metadata (`analyzer/packet.py`)
- [x] Grounding validator: path/line/evidence_quote must match the real diff
      (`analyzer/validate.py`)
- [x] Sanitizer + sticky-comment renderer (`analyzer/render.py`)
- [x] System prompt draft (`prompts/review-system.md`)
- [x] Phase 0.2 draft (local, unexecuted): pinned model lock
      (`config/model.lock.json`, HF revision + sizes + SHA-256 verified
      2026-12-20), single-file downloader/verifier, env-scrubbed spike
      runner, `cache-warm.yml` (sole cache writer) + `pr-analysis-spike.yml`
      (restore-only, artifact-only, never posts a comment)
- [ ] Phase 0.2 execution: after this repo exists on GitHub — run Cache Warm
      once per quant/runner, then the Arm-vs-x64 × model A/B golden replay
- [ ] Phase 0.3: two GitHub Apps + Streamify thin trigger (after spike passes)

No model calls, no comment posting, and no GitHub write access in Phase 0.1.
The packet CLI optionally reads a public PR via the API; a token, if used,
comes only from the `GH_TOKEN`/`GITHUB_TOKEN` environment variable.

## Run tests

```bash
python3 -m unittest discover -s tests -v
```

## Build a packet for a PR (read-only)

```bash
# offline fixture (no network):
python3 -m analyzer.cli --fixture examples/fixture.json --out-dir out

# live public PR (token optional, env only):
GH_TOKEN=… python3 -m analyzer.cli --repo meraxes89/streamify-apk --pr 709 --out-dir out
```

Outputs `out/packet.md` (the model-facing packet) and `out/packet.json`
(`VALID_LINES`, shown lines, elision info for the validator).

## Local-only git hygiene

This repo is intentionally separate from any `meraxes89` checkout: its git
identity is `--local` (set before first commit), its remote (once the bot
owner handle is chosen) contains no embedded credential, and `gh` runs
against it use an isolated `GH_CONFIG_DIR`. Runtime credentials for the
service are the two GitHub Apps from RFC-011 — never a personal PAT.
