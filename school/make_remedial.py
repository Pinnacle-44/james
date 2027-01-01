#!/usr/bin/env python3
"""Seed school/remedial.txt from the current checkpoint without a
full exam: rebuilds the battery v1 items, grades teacher-forced
accuracy only (fast, no generation), and writes the failed passages
as homework. exam.py does this itself at the end of every full exam;
this exists so homework can be assigned between exams."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "chat"))
sys.path.insert(0, str(ROOT / "school"))

from chat_model import JamesNumpy  # noqa: E402
import exam as ex  # noqa: E402


def main() -> int:
    subprocess.run([str(ROOT / ".venv" / "bin" / "python"),
                    str(ROOT / "chat" / "export_weights.py")],
                   check=True, capture_output=True)
    model = JamesNumpy.from_npz(ROOT / "chat" / "weights.npz")
    status = json.loads((ROOT / "status" / "status.json").read_text())
    data = (ROOT / "data" / ("nursery.txt" if status.get("stage") == "nursery"
                             else "corpus.txt")).read_bytes()
    split = int(len(data) * 0.95)
    train_region, val_region = data[:split], data[split:]

    rng = np.random.default_rng(ex.BATTERY_SEED)
    item_sets = [ex.items_from(train_region, 8, rng),
                 ex.items_from(val_region, 8, rng),
                 ex.eric_items(),
                 ex.sparring_items(val_region, 8)]
    failures = []
    for items in item_sets[0:2] + item_sets[3:]:
        for prompt, truth in items:
            seq = np.frombuffer(prompt + truth,
                                dtype=np.uint8).astype(np.int64)
            lg = model.logits(seq[:-1])
            pred = lg[len(prompt) - 1:].argmax(axis=-1)
            tgt = np.frombuffer(truth, dtype=np.uint8).astype(np.int64)
            acc = float((pred == tgt).mean())
            if acc < ex.FAIL_BELOW:
                failures.append((round(acc, 4), prompt + truth))
    failures.sort(key=lambda t: t[0])
    seen, homework = set(), []
    for _, passage in failures:
        if passage not in seen:
            seen.add(passage)
            homework.append(passage)
    homework = homework[:24]
    out = ROOT / "school" / "remedial.txt"
    out.write_bytes(b"\n".join(homework))
    print(f"homework passages: {len(homework)} "
          f"({out.stat().st_size} bytes) from {len(failures)} failures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
