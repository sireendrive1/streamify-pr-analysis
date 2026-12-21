"""Grounding validator: model output is data, never text-to-post.

A candidate survives only if it clears the precision floor (blocker/major,
strict 7 bug_class taxonomy), its path and line are shown, its evidence_quote
is non-comment/non-import code matching within line +/- 1, and it includes
concrete trigger_sequence and fix_safety_check fields.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

SEVERITIES = {"blocker": 0, "major": 1}
CATEGORIES = {
    "race_condition",
    "lifecycle_leak",
    "null_crash",
    "state_corruption",
    "contract_mismatch",
    "resource_leak",
    "security",
}
# Map synonym aliases to the strict v1.4.0 taxonomy; low/minor/style/doc
# values are intentionally omitted so they drop at the precision floor.
SEVERITY_ALIASES = {"critical": "blocker", "high": "major"}
CATEGORY_ALIASES = {
    "concurrency": "race_condition",
    "race": "race_condition",
    "data_race": "race_condition",
    "deadlock": "race_condition",
    "lifecycle": "lifecycle_leak",
    "migration": "contract_mismatch",
    "schema": "contract_mismatch",
    "database": "contract_mismatch",
    "invariant": "contract_mismatch",
    "contract": "contract_mismatch",
    "npe": "null_crash",
    "null": "null_crash",
    "null_pointer": "null_crash",
    "leak": "resource_leak",
    "resource": "resource_leak",
}
TOKEN_RE = re.compile(r"[a-z0-9_]+")
_COMMENT_OR_IMPORT_PREFIXES = ("//", "/*", "*", "*/", "#", "<!--", "-->", "import ", "package ")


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


def is_comment_or_import_only(text: str) -> bool:
    """Return True if every non-empty line is a comment, import, or package line."""
    lines = [ln.strip() for ln in str(text or "").splitlines() if ln.strip()]
    if not lines:
        return False
    return all(ln.startswith(_COMMENT_OR_IMPORT_PREFIXES) for ln in lines)


def quote_overlap(quote: str, line_text: str) -> float:
    """Fraction of quote tokens present in the cited line (0..1)."""
    q = _tokens(quote)
    if not q:
        return 0.0
    return len(q & _tokens(line_text)) / len(q)


def best_line_overlap(
    quote: str,
    path_lines: dict[int, str],
    line: int,
) -> tuple[float, int | None, str]:
    """Match quote against line +/- 1 (preferring exact line on ties)."""
    best_score = 0.0
    best_no: int | None = None
    best_text = ""
    for candidate_no in (line, line - 1, line + 1):
        if candidate_no not in path_lines:
            continue
        text = path_lines[candidate_no]
        score = quote_overlap(quote, text)
        if score > best_score:
            best_score = score
            best_no = candidate_no
            best_text = text
    return best_score, best_no, best_text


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
    require_reasoning_fields: bool = True,
) -> ValidationResult:
    accepted: list[dict] = []
    dropped: list[dict] = []
    for raw in findings if isinstance(findings, list) else []:
        f = raw
        if isinstance(f, dict):
            raw_cat = f.get("bug_class") if f.get("bug_class") is not None else f.get("category")
            norm_cat = normalize_category(raw_cat)
            f = {
                **f,
                "severity": normalize_severity(f.get("severity")),
                "bug_class": norm_cat,
                "category": norm_cat,
            }
        reason = None
        if not isinstance(f, dict):
            reason = "finding is not an object"
        elif f.get("severity") not in SEVERITIES:
            reason = f"bad severity {f.get('severity')!r}"
        elif f.get("bug_class") not in CATEGORIES:
            reason = f"bad bug_class {f.get('bug_class')!r}"
        elif f.get("path") not in shown_lines:
            reason = "path not in packet"
        elif f.get("line") not in shown_lines.get(f.get("path"), {}):
            reason = "line not in shown hunks"
        else:
            quote = str(f.get("evidence_quote", ""))
            if is_comment_or_import_only(quote):
                reason = "evidence_quote is comment-only or import-only"
            else:
                score, matched_no, matched_text = best_line_overlap(
                    quote, shown_lines[f["path"]], f["line"]
                )
                if score < min_overlap or matched_no is None:
                    reason = "evidence_quote does not match cited line (+/-1)"
                elif is_comment_or_import_only(matched_text):
                    reason = "cited line is comment-only or import-only"
                elif require_reasoning_fields:
                    if not str(f.get("trigger_sequence") or "").strip():
                        reason = "missing trigger_sequence"
                    elif not str(f.get("fix_safety_check") or "").strip():
                        reason = "missing fix_safety_check"
        if reason:
            dropped.append({"finding": f, "reason": reason})
        else:
            accepted.append(f)
    accepted.sort(key=lambda f: (SEVERITIES[f["severity"]], f["path"], f["line"]))
    return ValidationResult(accepted=accepted[:max_findings], dropped=dropped)
