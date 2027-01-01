#!/usr/bin/env python3
"""Build the JAMES corpus from the firm's public-domain library.

Corpus = the full public-domain texts of the same 24 books in our PD
library (Project Gutenberg plain text, license headers/footers
stripped at the START/END markers), concatenated in Gutenberg-ID
order. Writes data/corpus.txt + data/corpus-manifest.json with the
corpus sha256.
"""
import hashlib
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "gutenberg"
OUT = ROOT / "data" / "corpus.txt"
MANIFEST = ROOT / "data" / "corpus-manifest.json"

START = re.compile(r"\*\*\* START OF (THE|THIS) PROJECT GUTENBERG.*?\*\*\*", re.S)
END = re.compile(r"\*\*\* END OF (THE|THIS) PROJECT GUTENBERG.*", re.S)


def clean(text: str) -> str:
    m = START.search(text)
    if m:
        text = text[m.end():]
    text = END.sub("", text)
    return text.strip() + "\n"


def main() -> None:
    parts = []
    books = []
    for f in sorted(SRC.glob("pg*.txt"), key=lambda p: int(p.stem[2:])):
        raw = f.read_bytes().decode("utf-8", errors="replace")
        body = clean(raw)
        if len(body) < 5000:
            print(f"SKIP {f.name}: only {len(body)} chars after clean")
            continue
        parts.append(body.encode("utf-8"))
        parts.append(b"\n\n")
        books.append({"gutenberg_id": int(f.stem[2:]), "bytes": len(body.encode("utf-8"))})
    corpus = b"".join(parts)
    OUT.write_bytes(corpus)
    manifest = {
        "corpus": "james-corpus-v1",
        "source": "full public-domain texts of the firm's 24-book PD library (Project Gutenberg, headers stripped)",
        "books": books,
        "total_bytes": len(corpus),
        "sha256": hashlib.sha256(corpus).hexdigest(),
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2))
    print(f"books: {len(books)}  corpus bytes: {len(corpus)}  sha256: {manifest['sha256']}")


if __name__ == "__main__":
    main()
