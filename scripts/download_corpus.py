"""Download the corpus from the manufacturer's official URLs and verify it.

The datasheets are copyrighted by their manufacturer and are not redistributed in this repository.
This script fetches each document listed in corpus/manifest.json, then checks that the file is a PDF,
that its page count matches the manifest and that its SHA-256 checksum matches (a mismatch usually
means that the manufacturer published a new revision: the file is kept aside and reported).

Usage:  python scripts/download_corpus.py [--force]
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import httpx
import pymupdf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.rag.loading import load_corpus_manifest  # noqa: E402

CORPUS_DIR = ROOT / "corpus"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) IndusAI-corpus-downloader"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="download again even if the file is present")
    args = parser.parse_args()

    entries = load_corpus_manifest(CORPUS_DIR)
    target_dir = CORPUS_DIR / "pdfs"
    target_dir.mkdir(parents=True, exist_ok=True)
    failures = 0
    total_pages = 0
    for entry in entries:
        path = entry.local_path(CORPUS_DIR)
        if path.is_file() and not args.force:
            data = path.read_bytes()
            origin = "already present"
        else:
            try:
                response = httpx.get(entry.source_url, headers=HEADERS, follow_redirects=True, timeout=60)
                response.raise_for_status()
            except httpx.HTTPError as exc:
                print(f"[FAIL] {entry.filename}: download error {exc!r}")
                failures += 1
                continue
            data = response.content
            origin = "downloaded"
        if not data.startswith(b"%PDF"):
            print(f"[FAIL] {entry.filename}: the server did not return a PDF (access blocked?)")
            failures += 1
            continue
        digest = hashlib.sha256(data).hexdigest()
        with pymupdf.open(stream=data, filetype="pdf") as document:
            pages = document.page_count
            chars = sum(len(page.get_text()) for page in document)
        if entry.sha256 and digest != entry.sha256:
            aside = path.with_suffix(".new.pdf")
            aside.write_bytes(data)
            print(f"[WARN] {entry.filename}: checksum differs from the manifest (new revision?). Saved as {aside.name}; "
                  "the evaluation results refer to the manifest revision.")
            failures += 1
            continue
        if origin == "downloaded":
            path.write_bytes(data)
        total_pages += pages
        status = "OK" if pages == entry.page_count else f"PAGE COUNT {pages} != manifest {entry.page_count}"
        print(f"[{status}] {entry.filename}: {origin}, {pages} pages, {chars} extractable characters, sha256 {digest[:12]}…")
    print(f"\n{len(entries) - failures}/{len(entries)} documents ready, {total_pages} pages in total -> {target_dir}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
