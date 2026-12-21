"""Pinned-model selection, download, and SHA-256 verification (RFC-011).

Downloads exactly one GGUF file (never a blanket snapshot — that would
pull the separate mmproj vision files too) at a pinned HF revision and
verifies size + SHA-256 from config/model.lock.json before use.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

LOCK_PATH = Path(__file__).resolve().parent.parent / "config" / "model.lock.json"
DEFAULT_QUANT = "Q4_K_M"
ROLES = ("map", "critic")


def load_lock(path: Path = LOCK_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def resolve_section(lock: dict, role: str = "map") -> dict:
    if role == "map":
        return lock
    if role == "critic" and "critic" in lock:
        return lock["critic"]
    raise SystemExit(f"unknown role {role!r}; choices: {ROLES}")


def select_quant(lock: dict, quant: str | None, *, role: str = "map") -> tuple[str, dict]:
    section = resolve_section(lock, role)
    default_q = section.get("default_quant") or DEFAULT_QUANT
    name = quant or default_q
    if name not in section["quants"]:
        raise SystemExit(f"unknown quant {name!r} for role {role!r}; choices: {sorted(section['quants'])}")
    return name, section["quants"][name]


def shell_lines(lock: dict, quant: str | None, *, role: str = "map") -> dict[str, str]:
    section = resolve_section(lock, role)
    name, spec = select_quant(lock, quant, role=role)
    prefix = section.get("cache_prefix") or ("gguf-qwen35-9b" if role == "critic" else "gguf-qwen35-4b")
    return {
        "MODEL_ROLE": role,
        "MODEL_QUANT": name,
        "MODEL_REPO": section["hf_repo"],
        "MODEL_REVISION": section["hf_revision"],
        "MODEL_FILE": spec["file"],
        "MODEL_SIZE": str(spec["size"]),
        "MODEL_SHA256": spec["sha256"],
        "GGUF_CACHE_KEY": f"{prefix}-{name.lower()}-{spec['sha256'][:12]}",
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_file(path: Path, spec: dict) -> None:
    size = path.stat().st_size
    if size != spec["size"]:
        raise SystemExit(f"size mismatch for {path}: {size} != {spec['size']}")
    digest = sha256_file(path)
    if digest != spec["sha256"]:
        raise SystemExit(f"sha256 mismatch for {path}: {digest} != {spec['sha256']}")


def download_verify(lock: dict, quant: str | None, dest_dir: Path, *, role: str = "map") -> Path:
    section = resolve_section(lock, role)
    _, spec = select_quant(lock, quant, role=role)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / spec["file"]
    if dest.exists():
        verify_file(dest, spec)
        return dest
    url = f"https://huggingface.co/{section['hf_repo']}/resolve/{section['hf_revision']}/{spec['file']}"
    part = dest.with_suffix(".gguf.part")
    req = urllib.request.Request(url, headers={"User-Agent": "streamify-pr-analysis/0.2"})
    with urllib.request.urlopen(req, timeout=600) as resp, open(part, "wb") as fh:  # noqa: S310 - fixed huggingface.co host from lock
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            fh.write(chunk)
    verify_file(part, spec)
    part.rename(dest)
    return dest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pinned GGUF model downloader/verifier.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("shell", "fetch", "verify"):
        p = sub.add_parser(name)
        p.add_argument("--role", choices=ROLES, default="map", help="Model role: map (4B) or critic (9B).")
        p.add_argument("--quant", default="", help=f"Quant name (default {DEFAULT_QUANT} for map, Q4_0 for critic).")
        p.add_argument("--dest-dir", default="models")
    args = ap.parse_args(argv)
    lock = load_lock()
    if args.cmd == "shell":
        for k, v in shell_lines(lock, args.quant or None, role=args.role).items():
            print(f"{k}={v}")
    elif args.cmd == "fetch":
        dest = download_verify(lock, args.quant or None, Path(args.dest_dir), role=args.role)
        print(f"verified {dest}")
    else:
        _, spec = select_quant(lock, args.quant or None, role=args.role)
        verify_file(Path(args.dest_dir) / spec["file"], spec)
        print(f"verified {spec['file']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
