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


def load_lock(path: Path = LOCK_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def select_quant(lock: dict, quant: str | None) -> tuple[str, dict]:
    name = quant or DEFAULT_QUANT
    if name not in lock["quants"]:
        raise SystemExit(f"unknown quant {name!r}; choices: {sorted(lock['quants'])}")
    return name, lock["quants"][name]


def shell_lines(lock: dict, quant: str | None) -> dict[str, str]:
    name, spec = select_quant(lock, quant)
    return {
        "MODEL_QUANT": name,
        "MODEL_REPO": lock["hf_repo"],
        "MODEL_REVISION": lock["hf_revision"],
        "MODEL_FILE": spec["file"],
        "MODEL_SIZE": str(spec["size"]),
        "MODEL_SHA256": spec["sha256"],
        "GGUF_CACHE_KEY": f"gguf-qwen35-4b-{name.lower()}-{spec['sha256'][:12]}",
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


def download_verify(lock: dict, quant: str | None, dest_dir: Path) -> Path:
    _, spec = select_quant(lock, quant)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / spec["file"]
    if dest.exists():
        verify_file(dest, spec)
        return dest
    url = f"https://huggingface.co/{lock['hf_repo']}/resolve/{lock['hf_revision']}/{spec['file']}"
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
        p.add_argument("--quant", default="", help=f"Quant name (default {DEFAULT_QUANT}).")
        p.add_argument("--dest-dir", default="models")
    args = ap.parse_args(argv)
    lock = load_lock()
    if args.cmd == "shell":
        for k, v in shell_lines(lock, args.quant or None).items():
            print(f"{k}={v}")
    elif args.cmd == "fetch":
        dest = download_verify(lock, args.quant or None, Path(args.dest_dir))
        print(f"verified {dest}")
    else:
        _, spec = select_quant(lock, args.quant or None)
        verify_file(Path(args.dest_dir) / spec["file"], spec)
        print(f"verified {spec['file']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
