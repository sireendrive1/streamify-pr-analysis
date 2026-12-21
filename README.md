# streamify-pr-analysis

Dedicated PR analysis service for `meraxes89/streamify-apk` — see RFC-011 in
that repo (`docs/rfc/RFC-011-dedicated-pr-analysis-service.md`) for the
two-App security boundary and rollout contract.

Advisory only: maintains one sticky PR comment (`<!-- streamify-ai-pr-review:v1 -->`),
never approves, never blocks merge, and never pushes commits.

## Architecture (`v1.4.0`)

Asymmetric **Plan -> Map (4B) -> Adversarial Critic & Reduce (9B) -> Merge**
pipeline running on GitHub Actions `ubuntu-latest` with portable **AVX-512
VNNI+BF16** binaries (`ggml-org/llama.cpp` `v1.2.0`, `--no-mmproj`).

```text
Streamify PR Event (workflow_dispatch pinned to v1.4.0)
  -> Job 1: plan    (Python, ~10s)   dedupe, static checks, PR Contract Header, coupled shards, PR class/visibility
  -> Job 2: gemini  (optional, public repos) full-context 1 call (gemini-3.8-flash) + 1 Lite adjudication, result cache
       ├─ ok=true  -> skips groq/analyze/critic -> merge (cache hit = 0 RPD)
       └─ ok=false -> falls back to Groq pool below
  -> Job 3: groq    (optional fast)  multi-key Groq pool (qwen3.8-27b + gpt-oss-120b)
       ├─ ok=true  -> skips analyze & critic -> merge (~10-30s total)
       └─ ok=false -> falls back automatically to AVX-512 below
  -> Job 4: analyze (1-6 AVX-512)    Qwen3.5-4B (Q4_K_M) -> candidates[] + file_facts[]
  -> Job 5: critic  (1 Zen 5)        Ornith-1.5-9B (Q4_K_M) -> adversarial verify + 3-bullet summary
  -> Job 6: merge   (Python, ~5s)    union coverage, Audit footer, upsert 1 sticky comment
```

### Optional Gemini Full-Context Lane (free tier, public repos only)

Two calls per PR: one `gemini-3.8-flash` review over the whole diff (≤160K
tokens, no sharding; Lite primary when the top tier's daily quota is spent)
plus one `gemini-3.5-flash-lite` adjudication over all grounded candidates.
Five keys = five Google projects (limits are per project: 20 RPD top /
500 RPD Lite); `analyzer/gemini_pool.py` rotates deterministically, parses
429 `quotaId`s (per-day disables until Pacific midnight, per-minute cools
down), and serializes one in-flight call per project (TPM semaphore).
Results are cached in Actions cache by content hash — repeat packets cost
0 RPD. Free keys are refused on private repos unless `GEMINI_PAID=true`.
Kill switch: variable `ANALYSIS_PRIMARY=groq`. Push local keys from
`.gemini-keys.env` (gitignored) with `scripts/set-gemini-secrets.sh`:
- Secrets: `GEMINI_API_KEY_1`…`GEMINI_API_KEY_5` + `GEMINI_PROJECT_ID_1`…`_5`
- Optional variables: `GEMINI_PRIMARY_MODEL`, `GEMINI_FALLBACK_MODEL`

### Optional Groq Fast Lane (multi-secret pool)

Configure in **Settings -> Secrets and variables -> Actions**:
- Secrets: `GROQ_API_KEY` (slot 1) plus optional `GROQ_API_KEY_2`…`GROQ_API_KEY_6`.
  All set keys form one pool (`analyzer/groq_pool.py`): Map shards and Critic
  candidates run in parallel across keys, tasks reroute when a key rate-limits
  or exhausts its daily quota, and a 150s pool deadline falls back cleanly to
  AVX-512. With only slot 1 set, behavior is the original single-key lane.
  Push local keys from `.groq-keys.env` (gitignored) with
  `scripts/set-groq-secrets.sh`.
- Optional variable: `GROQ_MAP_MODEL` (default: `qwen/qwen3.8-27b` for Map + Reduce)
- Optional variable: `GROQ_CRITIC_MODEL` (default: `openai/gpt-oss-120b` for Stage 2 Critic)

### Models (pinned in `config/model.lock.json`)

| Role | Model | Quant | Size | Purpose |
|---|---|---|---|---|
| **Map** | `unsloth/Qwen3.5-4B-GGUF` | `Q4_K_M` | `2.74 GB` | Scans disjoint shard hunks, emits `candidates[]` + 1-line `file_facts[]` |
| **Critic & Reduce** | `ornith-ai/Ornith-1.5-9B-GGUF` | `Q4_K_M` | `5.78 GB` | Prosecutes top 8 candidates against `+/-25` lines + referenced defs (`thinking ON`, `--reasoning-budget 250`), then emits 1 crisp 3-bullet summary (`thinking OFF`, strict JSON schema) |

Both models are single-file GGUF downloads verified by exact Hugging Face
revision, byte size, and SHA-256. No `mmproj` vision weights are loaded.

### Key Pipeline Guarantees

- **Zero token overlap / strict disjoint sharding:** Up to `6` parallel shards
  (`<= 3,500` est. code tok -> `1` shard; else `ceil(tok / 3,800)`, capped at
  `6`). `P3` docs do not trigger extra shards. Coupled files (imports & shared
  CamelCase types) stay together in **Shard 0**.
- **Hardware-weighted sizing (Zen 5 first):** Probes require `avx512f` +
  `avx512_vnni` + `avx512_bf16`. `AuthenticAMD` family `26` (Zen 5) hosts sort
  first (claiming Shard 0 and Critic) and receive `4,500` tok budgets; standard
  AVX-512 hosts receive `3,000` tok budgets.
- **Precision floor & strict grounding (`analyzer/validate.py`):**
  - Only `blocker` and `major` severities (`minor`/`low`/`medium` dropped).
  - Strict 7 bug classes: `race_condition`, `lifecycle_leak`, `null_crash`,
    `state_corruption`, `contract_mismatch`, `resource_leak`, `security`.
  - `evidence_quote` must match within `line +/- 1` and cannot be comment-only
    or import-only.
  - Non-empty `trigger_sequence` and `fix_safety_check` required.
- **Deterministic Stage 0 checks (`analyzer/static_checks.py`):** Zero-token
  KMP `expect`/`actual` parity and migration straggler scanning (`>= 3` files).
- **Adversarial Critic (`analyzer/critic.py`):** Presumption-of-innocence
  verification (`KEEP` requires `high`/`medium` confidence). Rejections log
  explicit codes (`FACTUAL_ERROR`, `FIX_REGRESSION`, `WRONG_LINE`, `STYLE_NIT`,
  `UNPROVEN_CONTRADICTION`) in the collapsed `<details><summary>Audit</summary>`
  footer. Timeouts and bad JSON fail closed (drop).
- **Scrubbed inference env:** `REVIEWER_APP` tokens are minted only for `plan`,
  packet fetch, and `merge`. Every `llama-cli` invocation runs with `PATH` and
  `LD_LIBRARY_PATH` only — no GitHub tokens enter inference.

## Repository Layout

```text
analyzer/
  cli.py           # --plan-only shard planning & per-shard packet builder
  comment.py       # sticky comment lookup, early dedupe, and upsert
  context.py       # symbol/import parser, PR Contract Header, coupled clustering, hydration
  critic.py        # Stage 2 Adversarial Critic & Stage 3 Reduce runner
  downloader.py    # pinned GGUF selector/verifier (--role map|critic)
  fetcher.py       # read-only GitHub API fetcher + unified diff parser
  gate.py          # circuit breaker (12/hr, 60/day) + cache presence check
  gemini_pool.py   # Gemini streaming client + 5-project quota pool (429 taxonomy, PT-midnight rotation)
  gemini_runner.py # full-context review + single Lite adjudication, packet-hash result cache
  groq_pool.py     # multi-key Groq orchestrator (work-stealing pool)
  groq_runner.py   # Groq Map/Critic/Reduce lane (pool-backed, AVX-512 fallback)
  merge.py         # fan-in merger, union coverage, Audit footer builder
  packet.py        # 4-tier packetizer, hardware-weighted shard planning
  render.py        # markdown sanitizer + sticky comment renderer
  spike.py         # scrubbed llama-cli runner (live streaming + SIGINT flush)
  static_checks.py # KMP expect/actual parity & migration straggler scanner
  validate.py      # precision floor & line+/-1 grounding validator
config/model.lock.json
prompts/           # review-system.md, critic-system.md, reduce-system.md
evals/             # golden eval suite (run_eval.py + cases/*.json)
tests/             # unit test suite (91 tests)
.github/workflows/
  cache-warm.yml   # sole cache writer (role=map|critic, portable AVX-512 VNNI+BF16)
  pr-analysis.yml  # production 4-job pipeline (plan -> analyze -> critic -> merge)
```

## Verify Locally

```bash
# Unit tests
python3 -m unittest discover -s tests -v

# Golden eval suite (deterministic dry run)
python3 -m evals.run_eval --dry-run

# Offline packet build
python3 -m analyzer.cli --fixture examples/fixtures/clean-control.json --out-dir out

# Live public PR packet (read-only; token optional via env)
GH_TOKEN=… python3 -m analyzer.cli --repo meraxes89/streamify-apk --pr 718 --out-dir out --plan-only
```

## Cache Warming

`cache-warm.yml` is the **only** cache writer; `pr-analysis.yml` is restore-only.

- **Map (4B):** run `cache-warm.yml` with `role=map`, `quant=Q4_K_M`
- **Critic (9B):** run `cache-warm.yml` with `role=critic`, `quant=Q4_K_M`
- Combined cache footprint: `2.74 GB` (4B) + `5.78 GB` (Ornith-1.5-9B) +
  `~0.1 GB` (`llama.cpp`) ≈ `8.6 GB` (stays under GitHub's `10 GB` repo cap
  when unused legacy caches are pruned).
