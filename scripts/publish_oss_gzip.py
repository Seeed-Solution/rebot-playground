#!/usr/bin/env python3
"""
Deterministic Gzip-compressed static publisher for reBot Cyclops (`dist/` -> Alibaba Cloud OSS).

Usage:
  python3 scripts/publish_oss_gzip.py --dry-run   # Show manifest + compressed sizes only
  python3 scripts/publish_oss_gzip.py --publish   # Stage gzip files and upload via ossutil
"""

from __future__ import annotations

import argparse
import gzip
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST_DIR = ROOT / "dist"
STAGE_DIR = Path("/tmp/cyclops-oss-gzip")
OSS_PREFIX = os.environ.get("OSS_PREFIX", "oss://sensecraft-statics/solution-app/rebot-cyclops")
OSSUTIL = Path(os.environ.get("OSSUTIL", shutil.which("ossutil") or str(Path.home() / ".local/bin/ossutil")))

MIME_TYPES: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".wasm": "application/wasm",
    ".json": "application/json; charset=utf-8",
    ".bin": "application/octet-stream",
    ".onnx": "application/octet-stream",
    ".stl": "model/stl",
    ".urdf": "application/xml; charset=utf-8",
    ".xml": "application/xml; charset=utf-8",
}


def should_skip(rel_posix: str) -> bool:
    return rel_posix.endswith(".d.ts") or rel_posix.endswith(".map")


def cache_control_for(rel_posix: str) -> str:
    if (
        rel_posix == "index.html"
        or rel_posix.endswith(".json")
        or rel_posix.endswith(".urdf")
        or rel_posix.endswith(".onnx")
    ):
        return "no-cache"
    if rel_posix.startswith("assets/"):
        return "public, max-age=31536000, immutable"
    return "public, max-age=86400"


def mime_for(rel_posix: str) -> str:
    suffix = Path(rel_posix).suffix.lower()
    return MIME_TYPES.get(suffix, "application/octet-stream")


def stage_assets() -> list[dict]:
    if not DIST_DIR.is_dir():
        raise FileNotFoundError(f"dist directory not found: {DIST_DIR} (run npm run build first)")
    if STAGE_DIR.exists():
        shutil.rmtree(STAGE_DIR)
    STAGE_DIR.mkdir(parents=True, exist_ok=True)

    entries: list[dict] = []
    files = sorted(p for p in DIST_DIR.rglob("*") if p.is_file())
    for src in files:
        rel_posix = src.relative_to(DIST_DIR).as_posix()
        if should_skip(rel_posix):
            continue
        dst = STAGE_DIR / rel_posix
        dst.parent.mkdir(parents=True, exist_ok=True)
        raw_bytes = src.read_bytes()
        with open(dst, "wb") as f_out:
            with gzip.GzipFile(filename="", mode="wb", fileobj=f_out, compresslevel=9, mtime=0) as gz:
                gz.write(raw_bytes)
        gz_size = dst.stat().st_size
        entries.append(
            {
                "rel": rel_posix,
                "stage_path": dst,
                "raw_size": len(raw_bytes),
                "gz_size": gz_size,
                "mime": mime_for(rel_posix),
                "cache_control": cache_control_for(rel_posix),
                "oss_uri": f"{OSS_PREFIX}/{rel_posix}",
            }
        )

    # Always upload non-HTML assets first, index.html strictly last
    entries.sort(key=lambda e: (1 if e["rel"] == "index.html" else 0, e["rel"]))
    return entries


def main() -> int:
    parser = argparse.ArgumentParser(description="Publish reBot Cyclops dist/ to OSS with Gzip headers.")
    parser.add_argument("--dry-run", action="store_true", help="Print upload manifest and gzip stats only.")
    parser.add_argument("--publish", action="store_true", help="Upload staged gzipped assets via ossutil.")
    parser.add_argument(
        "--paths",
        nargs="*",
        default=None,
        help="Optional relative POSIX paths under dist/ to publish selectively.",
    )
    args = parser.parse_args()

    if not args.dry_run and not args.publish:
        parser.print_help()
        return 1

    entries = stage_assets()
    if args.paths:
        available = {e["rel"] for e in entries}
        missing = [p for p in args.paths if p not in available]
        if missing:
            raise ValueError(f"Requested --paths not found in dist/: {', '.join(missing)}")
        selected = set(args.paths)
        entries = [e for e in entries if e["rel"] in selected]
        entries.sort(key=lambda e: (1 if e["rel"] == "index.html" else 0, e["rel"]))
    total_raw = sum(e["raw_size"] for e in entries)
    total_gz = sum(e["gz_size"] for e in entries)

    print(f"Manifest ({len(entries)} files; total raw={total_raw:,} B -> gzip={total_gz:,} B):")
    for e in entries:
        pct = 100.0 * (1.0 - (e["gz_size"] / e["raw_size"])) if e["raw_size"] else 0.0
        print(
            f"  {e['rel']:<48} raw={e['raw_size']:>9,}  gz={e['gz_size']:>9,} ({pct:>4.1f}% saved)  "
            f"[{e['mime']} | {e['cache_control']}]"
        )

    if args.dry_run:
        return 0

    if not OSSUTIL.exists():
        print(f"ERROR: ossutil not found at {OSSUTIL}", file=sys.stderr)
        return 1

    for idx, e in enumerate(entries, start=1):
        cmd = [
            str(OSSUTIL),
            "cp",
            "-f",
            str(e["stage_path"]),
            e["oss_uri"],
            "--content-encoding",
            "gzip",
            "--content-type",
            e["mime"],
            "--cache-control",
            e["cache_control"],
        ]
        res = subprocess.run(cmd, check=False, capture_output=True, text=True)
        if res.returncode != 0:
            print(f"FAILED [{idx}/{len(entries)}] {e['rel']}:\n{res.stdout}\n{res.stderr}", file=sys.stderr)
            return res.returncode
        print(f"[{idx}/{len(entries)}] Uploaded {e['oss_uri']} ({e['gz_size']:,} B gzipped)")

    print("PUBLISH_SUCCESS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
