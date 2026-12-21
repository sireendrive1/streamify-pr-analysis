"""Deterministic symbol/import context intelligence (v1.4.0 Commit 2).

Stdlib-only helper used by:
- Stage 0 (packet.py): PR Contract Header + import/symbol-coupled sharding.
- Stage 2 (critic.py): candidate verification hydration (+/-25 lines around
  cited line plus referenced symbol definitions from repo HEAD).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .fetcher import ChangedFile

CHARS_PER_TOKEN = 2.8

_PACKAGE_RE = re.compile(r"^\s*package\s+([\w.]+)")
_KT_IMPORT_RE = re.compile(r"^\s*import\s+([\w.*]+)")
_PY_IMPORT_RE = re.compile(r"^\s*(?:from\s+([\w.]+)\s+import\s+([\w., *]+)|import\s+([\w., ]+))")
_TS_IMPORT_RE = re.compile(r"""^\s*import\s+.*?\s+from\s+['"]([^'"]+)['"]""")

_KT_DECL_RE = re.compile(
    r"^\s*(?:@\w+(?:\([^)]*\))?\s+)*"
    r"(?:(?P<mods>(?:(?:public|private|internal|protected|open|final|abstract|"
    r"data|sealed|enum|value|inline|suspend|override|expect|actual)\s+)*))"
    r"(?P<kind>enum\s+class|sealed\s+class|sealed\s+interface|data\s+class|"
    r"class|interface|object|fun|typealias)\s+"
    r"(?:<[^>]+>\s+)?(?P<name>[A-Za-z_]\w*)"
)
_PY_DECL_RE = re.compile(r"^\s*(?:async\s+)?(?P<kind>class|def)\s+(?P<name>[A-Za-z_]\w*)")
_TS_DECL_RE = re.compile(
    r"^\s*(?:export\s+)?(?:default\s+)?(?:declare\s+)?"
    r"(?P<kind>interface|class|enum|type|function)\s+(?P<name>[A-Za-z_]\w*)"
)
_TYPE_IDENT_RE = re.compile(r"\b([A-Z][A-Za-z0-9_]{3,})\b")


@dataclass
class SymbolInfo:
    kind: str
    name: str
    signature: str
    line_no: int
    is_expect: bool = False
    is_actual: bool = False
    is_public: bool = True


@dataclass
class FileSymbols:
    path: str
    package: str = ""
    imports: list[str] = field(default_factory=list)
    declared: list[SymbolInfo] = field(default_factory=list)
    referenced_types: set[str] = field(default_factory=set)


def _est_tokens(text: str) -> int:
    if not text:
        return 0
    return int((len(text) + CHARS_PER_TOKEN - 1) // CHARS_PER_TOKEN)


def extract_package(text: str) -> str:
    for ln in text.splitlines()[:40]:
        m = _PACKAGE_RE.match(ln)
        if m:
            return m.group(1)
    return ""


def extract_imports(text: str) -> list[str]:
    out: list[str] = []
    for ln in text.splitlines()[:120]:
        m = _KT_IMPORT_RE.match(ln)
        if m:
            out.append(m.group(1))
            continue
        m = _PY_IMPORT_RE.match(ln)
        if m:
            if m.group(1):
                for part in m.group(2).split(","):
                    sym = part.strip().split(" as ")[0].strip()
                    if sym:
                        out.append(f"{m.group(1)}.{sym}")
            elif m.group(3):
                for part in m.group(3).split(","):
                    mod = part.strip().split(" as ")[0].strip()
                    if mod:
                        out.append(mod)
            continue
        m = _TS_IMPORT_RE.match(ln)
        if m:
            out.append(m.group(1))
    return out


def extract_declared_symbols(text: str, *, path: str = "") -> list[SymbolInfo]:
    is_py = path.endswith(".py")
    is_ts = path.endswith((".ts", ".tsx", ".js", ".jsx"))
    out: list[SymbolInfo] = []
    for idx, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith(("//", "/*", "*", "#")):
            continue
        if is_py:
            m = _PY_DECL_RE.match(raw)
            if m:
                name = m.group("name")
                out.append(SymbolInfo(
                    kind=m.group("kind"), name=name, signature=stripped[:140],
                    line_no=idx, is_public=not name.startswith("_"),
                ))
            continue
        if is_ts:
            m = _TS_DECL_RE.match(raw)
            if m:
                out.append(SymbolInfo(
                    kind=m.group("kind"), name=m.group("name"), signature=stripped[:140],
                    line_no=idx, is_public=stripped.startswith("export "),
                ))
            continue
        m = _KT_DECL_RE.match(raw)
        if m:
            mods = (m.group("mods") or "").split()
            out.append(SymbolInfo(
                kind=m.group("kind"),
                name=m.group("name"),
                signature=stripped[:140],
                line_no=idx,
                is_expect="expect" in mods,
                is_actual="actual" in mods,
                is_public="private" not in mods and "protected" not in mods,
            ))
    return out


def file_symbols_from_changed(cf: ChangedFile, content: str | None = None) -> FileSymbols:
    text = content if content else "\n".join(ln.text for ln in cf.lines if ln.new_line is not None)
    declared = extract_declared_symbols(text, path=cf.path)
    imports = extract_imports(text)
    pkg = extract_package(text)
    refs = set(_TYPE_IDENT_RE.findall(text))
    for sym in declared:
        refs.discard(sym.name)
    return FileSymbols(
        path=cf.path,
        package=pkg,
        imports=imports,
        declared=declared,
        referenced_types=refs,
    )


def build_pr_contract_header(
    title: str,
    files: list[ChangedFile],
    *,
    head_contents: dict[str, str] | None = None,
    max_tokens: int = 320,
) -> str:
    """Build a compact 250-350 token PR Contract Header shared by all shards."""
    contents = head_contents or {}
    lines = [f"PR: {title.strip()}"] if title.strip() else []
    sig_entries: list[tuple[int, str]] = []
    seen: set[str] = set()
    for cf in files:
        if cf.patch is None:
            continue
        fs = file_symbols_from_changed(cf, contents.get(cf.path))
        for sym in fs.declared:
            if not sym.is_public:
                continue
            key = f"{sym.kind}:{sym.name}"
            if key in seen:
                continue
            seen.add(key)
            # Prioritize expect/actual, enum/sealed/interface/class/object over helpers.
            if sym.is_expect or sym.is_actual:
                prio = 0
            elif sym.kind in ("enum class", "sealed class", "sealed interface", "interface"):
                prio = 1
            elif sym.kind in ("class", "object", "data class"):
                prio = 2
            else:
                prio = 3
            sig = sym.signature.rstrip("{").strip()
            sig_entries.append((prio, f"- {cf.path.rsplit('/', 1)[-1]}: {sig}"))

    sig_entries.sort(key=lambda item: item[0])
    used_tok = _est_tokens("\n".join(lines))
    for _prio, entry in sig_entries:
        cost = _est_tokens(entry + "\n")
        if used_tok + cost > max_tokens:
            break
        lines.append(entry)
        used_tok += cost
    return "\n".join(lines).strip()


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def cluster_coupled_files(
    files: list[ChangedFile],
    *,
    contents: dict[str, str] | None = None,
) -> list[list[ChangedFile]]:
    """Group files connected by imports or shared declared type references.

    Returns connected components sorted so the largest/most-coupled component
    comes first (allowing Shard 0 to keep core state machines + bridges together).
    """
    if len(files) <= 1:
        return [list(files)] if files else []

    contents = contents or {}
    sym_map = [file_symbols_from_changed(cf, contents.get(cf.path)) for cf in files]
    declared_by_name: dict[str, list[int]] = {}
    pkg_to_indices: dict[str, list[int]] = {}
    for idx, fs in enumerate(sym_map):
        for sym in fs.declared:
            if len(sym.name) >= 4:
                declared_by_name.setdefault(sym.name, []).append(idx)
        if fs.package:
            pkg_to_indices.setdefault(fs.package, []).append(idx)

    uf = _UnionFind(len(files))
    for idx, fs in enumerate(sym_map):
        for imp in fs.imports:
            # Exact symbol import: pkg.Symbol
            tail = imp.rsplit(".", 1)[-1]
            if tail != "*" and tail in declared_by_name:
                for target in declared_by_name[tail]:
                    uf.union(idx, target)
            # Wildcard package import: pkg.*
            elif imp.endswith(".*"):
                pkg = imp[:-2]
                for target in pkg_to_indices.get(pkg, []):
                    uf.union(idx, target)
        # Direct CamelCase type reference between changed files
        for ref in fs.referenced_types:
            if ref in declared_by_name:
                targets = declared_by_name[ref]
                # Avoid uniting unrelated files on ubiquitous short names
                if len(targets) <= 3:
                    for target in targets:
                        uf.union(idx, target)

    comps: dict[int, list[ChangedFile]] = {}
    for idx, cf in enumerate(files):
        comps.setdefault(uf.find(idx), []).append(cf)
    ordered = sorted(
        comps.values(),
        key=lambda group: (-len(group), min(c.path for c in group)),
    )
    return ordered


def _find_symbol_snippet(
    symbol_name: str,
    contents: dict[str, str],
    *,
    exclude_path: str = "",
    max_lines: int = 18,
) -> str | None:
    decl_re = re.compile(
        rf"^\s*(?:(?:public|private|internal|protected|open|final|abstract|data|sealed|enum|"
        rf"inline|suspend|expect|actual|export|default|async)\s+)*"
        rf"(?:enum\s+class|sealed\s+class|sealed\s+interface|data\s+class|"
        rf"class|interface|object|fun|def|function|typealias|type)\s+"
        rf"(?:<[^>]+>\s+)?{re.escape(symbol_name)}\b"
    )
    for path in sorted(contents):
        if path == exclude_path:
            continue
        lines = contents[path].splitlines()
        for i, raw in enumerate(lines):
            if decl_re.match(raw):
                end = min(len(lines), i + max_lines)
                numbered = [f"L{ln_no:04d} {lines[ln_no - 1]}" for ln_no in range(i + 1, end + 1)]
                return f"DEF {path}:{i + 1} ({symbol_name})\n" + "\n".join(numbered)
    return None


def hydrate_candidate_context(
    path: str,
    line: int,
    *,
    head_contents: dict[str, str],
    all_contents: dict[str, str] | None = None,
    window: int = 25,
    max_ref_defs: int = 6,
) -> str:
    """Hydrate +/-window lines around (path, line) plus referenced symbol defs."""
    source_map = all_contents if all_contents is not None else head_contents
    body = head_contents.get(path) or source_map.get(path) or ""
    if not body:
        return f"(no source available for {path}:{line})"
    lines = body.splitlines()
    start = max(1, int(line or 1) - window)
    end = min(len(lines), int(line or 1) + window)
    window_lines = [f"L{n:04d} {lines[n - 1]}" for n in range(start, end + 1)]
    window_text = "\n".join(lines[start - 1:end])
    sections = [f"SOURCE {path} (L{start}-L{end}, cited L{line})\n" + "\n".join(window_lines)]

    # Exclude symbols already declared inside the window itself.
    local_decls = {s.name for s in extract_declared_symbols(window_text, path=path)}
    refs = sorted(r for r in set(_TYPE_IDENT_RE.findall(window_text)) if r not in local_decls)
    found_defs: list[str] = []
    for sym_name in refs:
        if len(found_defs) >= max_ref_defs:
            break
        snippet = _find_symbol_snippet(sym_name, source_map, exclude_path=path)
        if snippet:
            found_defs.append(snippet)
    if found_defs:
        sections.append("REFERENCED DEFINITIONS:\n" + "\n\n".join(found_defs))
    return "\n\n".join(sections)
