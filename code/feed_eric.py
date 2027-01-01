#!/usr/bin/env python3
"""Append Eric's own words to JAMES's personal feed file.

Usage: feed_eric.py "the exact text Eric wants fed to James"

The text is appended verbatim (one trailing newline added). The
trainer picks the file up on its next step: half of every batch
becomes Eric's text, read in order, on loop. Nothing is interpreted,
summarized, or filtered — Eric's terminal is literal.
"""
import pathlib
import sys

FEED = pathlib.Path(__file__).resolve().parent.parent / "data" / "eric_feed.txt"


def main() -> int:
    if len(sys.argv) < 2 or not sys.argv[1].strip():
        print("usage: feed_eric.py \"<text>\"")
        return 2
    text = sys.argv[1]
    with FEED.open("a", encoding="utf-8") as fh:
        fh.write(text.rstrip("\n") + "\n")
    total = len(FEED.read_bytes())
    print(f"queued for James: {len(text)} chars (his Eric-file now {total} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
