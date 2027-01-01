#!/usr/bin/env python3
"""JAMES's school examinations — tests, quizzes, sparring, seminars.

Run by hand or by the james-school-exams cron. Grades the CURRENT
checkpoint (exported fresh) on a FIXED battery so scores are
comparable across his whole life: current James vs past James is
the standing sparring match.

Sets:
  RECALL   — passages from the training region of his current diet
             (has he learned his world?)
  QUIZ     — passages from the held-out validation region he has
             never trained on (does it generalize?)
  ERIC     — continuations of his master's own words
  SPARRING — validation passages cut at adversarial points: mid-word,
             after digits, after quotes, into capital runs. The
             beat-him-up set: no softballs.
  SEMINAR  — open prompts from his world; his continuations are
             recorded verbatim as his schoolwork.

Scores per set: tf_acc (teacher-forced next-byte accuracy, the fair
grade) and ride (how many bytes his free greedy continuation matches
the truth before the first miss).
Appends one JSON line to record.jsonl and a block to seminars.md.
"""
import json
import pathlib
import subprocess
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCHOOL = ROOT / "school"
sys.path.insert(0, str(ROOT / "chat"))
from chat_model import JamesNumpy  # noqa: E402

PROMPT_N = 48
TRUTH_N = 32
BATTERY_SEED = 777


def items_from(region: bytes, n: int, rng: np.random.Generator):
    out = []
    span = len(region) - PROMPT_N - TRUTH_N
    for off in rng.integers(0, span, size=n * 3):
        seg = region[int(off):int(off) + PROMPT_N + TRUTH_N]
        if b"\n\n\n" in seg:
            continue
        out.append((seg[:PROMPT_N], seg[PROMPT_N:]))
        if len(out) == n:
            break
    return out


def sparring_items(region: bytes, n: int):
    out = []
    i = 0
    L = len(region)
    while len(out) < n and i < L - PROMPT_N - TRUTH_N - 1:
        cut = i + PROMPT_N
        prev_b, at = region[cut - 1], region[cut:cut + TRUTH_N]
        nasty = (
            (65 <= prev_b <= 90 or 97 <= prev_b <= 122)
            and (65 <= region[cut] <= 90 or 97 <= region[cut] <= 122)  # mid-word
            or 48 <= prev_b <= 57                                       # after a digit
            or prev_b in (34, 39)                                       # after a quote
            or sum(1 for c in at[:16] if 48 <= c <= 57) >= 3            # into digits
        )
        if nasty:
            out.append((region[i:cut], bytes(at)))
            i += 4096
        else:
            i += 613
    return out


def eric_items() -> list:
    raw = (ROOT / "data" / "eric_feed.txt").read_bytes()
    out = []
    for chunk in raw.split(b". "):
        chunk = chunk.strip()
        if len(chunk) >= 56:
            out.append((chunk[:40], chunk[40:72]))
    return out


RIDE_CAP = 16  # battery v1: free-run match measured over the first 16 bytes


FAIL_BELOW = 0.65  # an item scored under this becomes homework


def grade(model: JamesNumpy, items):
    tf_hits = tf_total = 0
    rides = []
    failures = []
    for prompt, truth in items:
        seq = np.frombuffer(prompt + truth, dtype=np.uint8).astype(np.int64)
        lg = model.logits(seq[:-1])
        pred = lg[len(prompt) - 1:].argmax(axis=-1)
        tgt = np.frombuffer(truth, dtype=np.uint8).astype(np.int64)
        hits = int((pred == tgt).sum())
        tf_hits += hits
        tf_total += len(tgt)
        if hits / max(len(tgt), 1) < FAIL_BELOW:
            failures.append((round(hits / max(len(tgt), 1), 4),
                             prompt + truth))
        gen = model.generate(prompt, max_new=RIDE_CAP, temperature=0.0)
        ride = 0
        for a, b in zip(gen, truth):
            if a == b:
                ride += 1
            else:
                break
        rides.append(ride)
    stats = {"n": len(items),
             "tf_acc": round(tf_hits / max(1, tf_total), 4),
             "ride_mean": round(float(np.mean(rides)), 2) if rides else 0.0,
             "ride_best": max(rides) if rides else 0}
    return stats, failures


SEMINAR_PROMPTS = [
    "Justice is ",
    "The republic ",
    "I maintain that ",
    "Taxation is ",
    "The soul ",
    "My master ",
]


def main() -> int:
    subprocess.run([str(ROOT / ".venv" / "bin" / "python"),
                    str(ROOT / "chat" / "export_weights.py")],
                   check=True, capture_output=True)
    meta = json.loads((ROOT / "chat" / "weights-meta.json").read_text())
    model = JamesNumpy.from_npz(ROOT / "chat" / "weights.npz")

    status = json.loads((ROOT / "status" / "status.json").read_text())
    data_path = ROOT / "data" / ("nursery.txt" if status.get("stage") == "nursery"
                                 else "corpus.txt")
    data = data_path.read_bytes()
    split = int(len(data) * 0.95)
    train_region, val_region = data[:split], data[split:]

    rng = np.random.default_rng(BATTERY_SEED)
    sets = {}
    failures = []
    for name, items in (
        ("recall", items_from(train_region, 8, rng)),
        ("quiz", items_from(val_region, 8, rng)),
        ("eric", eric_items()),
        ("sparring", sparring_items(val_region, 8)),
    ):
        sets[name], f = grade(model, items)
        if name != "eric":
            failures += f
        print("graded:", name, sets[name], flush=True)
    # The testing effect, made mechanical: what he failed becomes
    # homework, mixed into his diet until a later exam passes it.
    failures.sort(key=lambda t: t[0])
    seen, homework = set(), []
    for _, passage in failures:
        if passage not in seen:
            seen.add(passage)
            homework.append(passage)
    homework = homework[:24]
    (ROOT / "school" / "remedial.txt").write_bytes(b"\n".join(homework))
    print(f"homework assigned: {len(homework)} passages", flush=True)
    seminar = [{"prompt": p,
                "reply": model.generate(p.encode(), max_new=48,
                                        temperature=0.0).decode("latin-1")}
               for p in SEMINAR_PROMPTS]

    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "battery": "v1",
           "live_step": status["step"],
           "examined_step": meta["step"],
           "stage": status.get("stage", "library"),
           "sets": sets,
           "homework": len(homework),
           "seminar": seminar}
    SCHOOL.mkdir(exist_ok=True)
    with open(SCHOOL / "record.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    with open(SCHOOL / "seminars.md", "a") as f:
        f.write(f"\n## Seminar — step {meta['step']} "
                f"({rec['ts']}, stage {rec['stage']})\n")
        for s in seminar:
            f.write(f"- **{s['prompt']}** → {s['reply']!r}\n")
    print(json.dumps({k: rec[k] for k in ("live_step", "examined_step", "stage")}))
    print(json.dumps(sets, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
