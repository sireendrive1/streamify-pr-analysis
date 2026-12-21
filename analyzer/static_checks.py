"""Deterministic Stage 0 static checks (v1.4.0 Commit 2).

Zero LLM tokens, 100% precision checks run before inference:
- KMP expect/actual parity across touched platform source sets.
- Migration completeness scanner (flags unmigrated stragglers when an older
  API is replaced across >=3 files in the PR).
"""
from __future__ import annotations

import re
from collections import Counter

from .context import extract_declared_symbols
from .fetcher import ChangedFile

_PLATFORM_SETS = ("androidMain", "jvmMain", "desktopMain", "iosMain", "wasmJsMain")
_CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_IGNORE_CALLS = {
    "if", "for", "while", "when", "switch", "return", "catch", "println",
    "print", "listOf", "mapOf", "setOf", "mutableListOf", "mutableStateOf",
    "remember", "LaunchedEffect", "DisposableEffect", "Modifier", "require",
    "check", "error", "let", "run", "also", "apply", "with", "copy", "toString",
}


def _platform_of(path: str) -> str | None:
    for p in _PLATFORM_SETS:
        if f"/{p}/" in f"/{path}":
            return p
    return None


def check_expect_actual_parity(
    files: list[ChangedFile],
    *,
    head_contents: dict[str, str] | None = None,
) -> list[dict]:
    """Flag new/edited commonMain `expect` declarations missing `actual` siblings."""
    contents = head_contents or {}
    touched_platforms: set[str] = set()
    for p in [cf.path for cf in files] + list(contents.keys()):
        plat = _platform_of(p)
        if plat:
            touched_platforms.add(plat)
    if not touched_platforms:
        return []

    actuals: dict[str, set[str]] = {}  # symbol_name -> set of platforms
    for path, text in contents.items():
        plat = _platform_of(path)
        if not plat:
            continue
        for sym in extract_declared_symbols(text, path=path):
            if sym.is_actual:
                actuals.setdefault(sym.name, set()).add(plat)
    for cf in files:
        plat = _platform_of(cf.path)
        if not plat or cf.path in contents:
            continue
        text = "\n".join(ln.text for ln in cf.lines if ln.new_line is not None)
        for sym in extract_declared_symbols(text, path=cf.path):
            if sym.is_actual:
                actuals.setdefault(sym.name, set()).add(plat)

    findings: list[dict] = []
    for cf in files:
        if "/commonMain/" not in f"/{cf.path}":
            continue
        added_text = "\n".join(ln.text for ln in cf.lines if ln.kind == "+")
        for sym in extract_declared_symbols(added_text, path=cf.path):
            if not sym.is_expect:
                continue
            present = actuals.get(sym.name, set())
            missing = sorted(touched_platforms - present)
            if not missing:
                continue
            line_no = next(
                (ln.new_line for ln in cf.lines if ln.kind == "+" and sym.name in ln.text and ln.new_line),
                1,
            )
            findings.append({
                "source": "static_check",
                "severity": "major",
                "bug_class": "contract_mismatch",
                "path": cf.path,
                "line": line_no,
                "evidence_quote": sym.signature[:80],
                "trigger_sequence": f"Build targets {', '.join(missing)} -> missing actual for expect {sym.name} -> compile failure",
                "fix_safety_check": "Adding matching actual implementations preserves KMP multiplatform parity",
                "issue": f"`expect {sym.kind} {sym.name}` is missing `actual` in: {', '.join(missing)}",
                "suggestion": f"Add matching `actual {sym.kind} {sym.name}` in {', '.join(missing)}.",
            })
    return findings


def check_migration_stragglers(
    files: list[ChangedFile],
    *,
    head_contents: dict[str, str] | None = None,
    min_files: int = 3,
) -> list[dict]:
    """Flag unmigrated call sites when an older API is removed in >= min_files."""
    removed_in_files: Counter[str] = Counter()
    added_in_files: Counter[str] = Counter()
    for cf in files:
        rem_calls = {
            c for ln in cf.lines if ln.kind == "-"
            for c in _CALL_RE.findall(ln.text)
            if c not in _IGNORE_CALLS and len(c) >= 6
        }
        add_calls = {
            c for ln in cf.lines if ln.kind == "+"
            for c in _CALL_RE.findall(ln.text)
            if c not in _IGNORE_CALLS and len(c) >= 6
        }
        for c in rem_calls - add_calls:
            removed_in_files[c] += 1
        for c in add_calls - rem_calls:
            added_in_files[c] += 1

    candidates = [api for api, count in removed_in_files.items() if count >= min_files]
    if not candidates or not added_in_files:
        return []
    replacement = added_in_files.most_common(1)[0][0]
    contents = head_contents or {}
    findings: list[dict] = []
    for api in sorted(candidates):
        call_pat = re.compile(rf"\b{re.escape(api)}\s*\(")
        for path in sorted(contents):
            for idx, line_text in enumerate(contents[path].splitlines(), start=1):
                stripped = line_text.strip()
                if stripped.startswith(("//", "/*", "*", "import ")):
                    continue
                if call_pat.search(line_text):
                    findings.append({
                        "source": "static_check",
                        "severity": "major",
                        "bug_class": "contract_mismatch",
                        "path": path,
                        "line": idx,
                        "evidence_quote": stripped[:80],
                        "trigger_sequence": f"Code path enters {path}:{idx} -> still calls deprecated {api}() instead of {replacement}() -> inconsistent migration behavior",
                        "fix_safety_check": f"Verify caller contract before migrating {api}() to {replacement}()",
                        "issue": f"Unmigrated `{api}(...)` call remains while PR replaces it across {removed_in_files[api]} files (likely with `{replacement}`)",
                        "suggestion": f"Migrate `{api}(...)` to `{replacement}(...)` or document why it stays.",
                    })
    return findings


def run_static_checks(
    files: list[ChangedFile],
    *,
    head_contents: dict[str, str] | None = None,
) -> list[dict]:
    """Run all deterministic Stage 0 checks and return deduplicated findings."""
    combined = (
        check_expect_actual_parity(files, head_contents=head_contents)
        + check_migration_stragglers(files, head_contents=head_contents)
    )
    seen: set[tuple[str, int, str]] = set()
    out: list[dict] = []
    for item in combined:
        key = (item["path"], int(item["line"]), item["issue"])
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out
