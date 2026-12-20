"""Grounding validator: model output is data, never text-to-post.

A finding survives only if its path was in the packet, its line is one of
the lines actually shown, and its evidence_quote overlaps the real line.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

SEVERITIES = {"blocker": 0, "major": 1, "minor": 2}
CATEGORIES = {"bug", "concurrency", "lifecycle", "invariant", "security", "migration"}
# Model synonym aliases (fixture1: severity "high" + category
# "race_condition" dropped a semantically correct finding). Normalize
# instead of dropping; genuinely unknown values still drop below.
SEVERITY_ALIASES = {"critical": "blocker", "high": "major", "medium": "minor",
                    "moderate": "minor", "low": "minor"}
CATEGORY_ALIASES = {"race_condition": "concurrency", "race": "concurrency",
                    "data_race": "concurrency", "deadlock": "concurrency",
                    "schema": "migration", "database": "migration"}
TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _norm_key(value: object) -> str:
    return re.sub(r"[\s\-]+", "_", str(value or "").strip().lower())


def normalize_severity(value: object) -> str:
    s = _norm_key(value)
    return SEVERITY_ALIASES.get(s, s)


def normalize_category(value: object) -> str:
    s = _norm_key(value)
    return CATEGORY_ALIASES.get(s, s)


def _tokens(text: str) -> set[str]:
    return set(TOKEN_RE.findall(text.lower()))


def quote_overlap(quote: str, line_text: str) -> float:
    """Fraction of quote tokens present in the cited line (0..1)."""
    q = _tokens(quote)
    if not q:
        return 0.0
    return len(q & _tokens(line_text)) / len(q)


@dataclass
class ValidationResult:
    accepted: list[dict]
    dropped: list[dict]  # {"finding": ..., "reason": ...}


def validate_findings(
    findings: list,
    shown_lines: dict[str, dict[int, str]],
    *,
    max_findings: int = 8,
    min_overlap: float = 0.6,
) -> ValidationResult:
    accepted: list[dict] = []
    dropped: list[dict] = []
    for raw in findings if isinstance(findings, list) else []:
        f = raw
        if isinstance(f, dict):
            f = {**f, "severity": normalize_severity(f.get("severity")),
                 "category": normalize_category(f.get("category"))}
        reason = None
        if not isinstance(f, dict):
            reason = "finding is not an object"
        elif f.get("severity") not in SEVERITIES:
            reason = f"bad severity {f.get('severity')!r}"
        elif f.get("category") not in CATEGORIES:
            reason = f"bad category {f.get('category')!r}"
        elif f.get("path") not in shown_lines:
            reason = "path not in packet"
        elif f.get("line") not in shown_lines.get(f.get("path"), {}):
            reason = "line not in shown hunks"
        elif quote_overlap(str(f.get("evidence_quote", "")), shown_lines[f["path"]][f["line"]]) < min_overlap:
            reason = "evidence_quote does not match cited line"
        if reason:
            dropped.append({"finding": f, "reason": reason})
        else:
            accepted.append(f)
    accepted.sort(key=lambda f: (SEVERITIES[f["severity"]], f["path"], f["line"]))
    return ValidationResult(accepted=accepted[:max_findings], dropped=dropped)
