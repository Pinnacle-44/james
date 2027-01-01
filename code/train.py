#!/usr/bin/env python3
"""JAMES — a tiny language model trained from absolute zero.

Byte-level transformer (nanoGPT-style anatomy), randomly initialized
from a fixed seed. No pretrained weights, no pretrained tokenizer:
the vocabulary is the 256 possible bytes. Trains continuously on the
corpus, checkpoints as it goes, and writes a live status file the
website reads.

Genesis rule: the first start records a genesis.json with the seed,
the config, the corpus hash, and a hash of the initial weights.
Every later start resumes from the latest checkpoint — JAMES keeps
his past.
"""
import hashlib
import json
import math
import os
import pathlib
import time

import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F

ROOT = pathlib.Path(__file__).resolve().parent.parent
CORPUS = pathlib.Path(os.environ.get("JAMES_DATA", ROOT / "data" / "corpus.txt"))
STAGE = os.environ.get("JAMES_STAGE", "library")
MANIFEST_NAME = os.environ.get("JAMES_MANIFEST", "corpus-manifest.json")
ERIC_FEED = ROOT / "data" / "eric_feed.txt"
CKPT_DIR = ROOT / "checkpoints"
STATUS_DIR = ROOT / "status"
CKPT_DIR.mkdir(exist_ok=True)
STATUS_DIR.mkdir(exist_ok=True)

SEED = 4401
CONFIG = dict(
    vocab_size=256,       # one token per byte — no learned tokenizer
    block_size=192,
    n_layer=4,
    n_head=4,
    n_embd=192,
    dropout=0.0,
    batch_size=24,
    lr=2e-3,
    min_lr=2e-4,
    warmup_steps=100,
    eval_every=200,
    ckpt_every=100,
    status_every=20,
)


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        n = cfg["n_embd"]
        self.ln1 = nn.LayerNorm(n)
        self.attn = nn.MultiheadAttention(n, cfg["n_head"], dropout=0.0, batch_first=True)
        self.ln2 = nn.LayerNorm(n)
        self.mlp = nn.Sequential(nn.Linear(n, 4 * n), nn.GELU(), nn.Linear(4 * n, n))

    def forward(self, x):
        h = self.ln1(x)
        mask = torch.triu(torch.ones(x.size(1), x.size(1), device=x.device) * float("-inf"), diagonal=1)
        a, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x


class JAMES(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok = nn.Embedding(cfg["vocab_size"], cfg["n_embd"])
        self.pos = nn.Embedding(cfg["block_size"], cfg["n_embd"])
        self.blocks = nn.Sequential(*[Block(cfg) for _ in range(cfg["n_layer"])])
        self.ln = nn.LayerNorm(cfg["n_embd"])
        self.head = nn.Linear(cfg["n_embd"], cfg["vocab_size"], bias=False)

    def forward(self, idx, targets=None):
        t = idx.size(1)
        x = self.tok(idx) + self.pos(torch.arange(t, device=idx.device))[None, :, :]
        x = self.ln(self.blocks(x))
        logits = self.head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, prompt: bytes, max_new: int = 200, temperature: float = 0.8) -> str:
        self.eval()
        idx = torch.tensor([list(prompt)], dtype=torch.long)
        for _ in range(max_new):
            window = idx[:, -CONFIG["block_size"]:]
            logits, _ = self(window)
            logits = logits[:, -1, :] / temperature
            topv, _ = torch.topk(logits, 40)
            logits[logits < topv[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, 1)
            idx = torch.cat([idx, nxt], dim=1)
        self.train()
        return bytes(idx[0].tolist()).decode("utf-8", errors="replace")


def weights_hash(model: nn.Module) -> str:
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.numpy().tobytes())
    return h.hexdigest()


def get_batch(data, rng):
    bs, bl = CONFIG["batch_size"], CONFIG["block_size"]
    ix = rng.integers(0, len(data) - bl - 1, size=bs)
    x = np.stack([data[i:i + bl] for i in ix]).astype(np.int64)
    y = np.stack([data[i + 1:i + bl + 1] for i in ix]).astype(np.int64)
    return torch.from_numpy(x), torch.from_numpy(y)


def eric_windows(eric, pos, n, bl):
    """n windows of length bl read circularly from Eric's own text, in
    order — a baby hears his father's words on repeat, from the top,
    wrapping around. Works for any length, even a single sentence."""
    L = len(eric)
    xs, ys = [], []
    for k in range(n):
        start = (pos + k * bl) % L
        idx = (start + np.arange(bl)) % L
        xs.append(eric[idx].astype(np.int64))
        ys.append(eric[(idx + 1) % L].astype(np.int64))
    return xs, ys


@torch.no_grad()
def estimate_val(model, val):
    model.eval()
    losses = []
    rng = np.random.default_rng(123)
    for _ in range(20):
        x, y = get_batch(val, rng)
        _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


def write_status(status: dict) -> None:
    tmp = STATUS_DIR / "status.json.tmp"
    tmp.write_text(json.dumps(status, indent=2))
    os.replace(tmp, STATUS_DIR / "status.json")


def append_history(step: int, train_loss, val_loss) -> None:
    path = STATUS_DIR / "history.json"
    hist = []
    if path.exists():
        try:
            hist = json.loads(path.read_text())
        except Exception:
            hist = []
    hist.append({"step": step, "train_loss": train_loss, "val_loss": val_loss,
                 "t": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    hist = hist[-300:]
    tmp = STATUS_DIR / "history.json.tmp"
    tmp.write_text(json.dumps(hist))
    os.replace(tmp, path)


def main() -> None:
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    model = JAMES(CONFIG)
    n_params = sum(p.numel() for p in model.parameters())
    corpus_sha = hashlib.sha256(CORPUS.read_bytes()).hexdigest()
    data = np.frombuffer(CORPUS.read_bytes(), dtype=np.uint8).copy()
    split = int(len(data) * 0.95)
    train_data, val_data = data[:split], data[split:]

    # Eric's own words: a second food source. When the file has text,
    # half of every batch is Eric's text read in order on loop; the
    # other half is the library at random. Reloaded when it changes.
    eric_data = None
    eric_mtime = None
    eric_pos = 0

    # Homework: passages he failed on his exams (school/remedial.txt,
    # written by school/exam.py). When present, a quarter of the
    # library half of every batch is drawn from it — the testing
    # effect as a diet rule. Reloaded when it changes.
    remedial_data = None
    remedial_mtime = None

    def refresh_remedial():
        nonlocal remedial_data, remedial_mtime
        path = ROOT / "school" / "remedial.txt"
        try:
            mt = path.stat().st_mtime
        except OSError:
            remedial_data, remedial_mtime = None, None
            return
        if mt != remedial_mtime:
            raw = path.read_bytes()
            remedial_data = (np.frombuffer(raw, dtype=np.uint8).copy()
                             if len(raw) > CONFIG["block_size"] + 1 else None)
            remedial_mtime = mt

    refresh_remedial()

    def refresh_eric():
        nonlocal eric_data, eric_mtime
        try:
            mt = ERIC_FEED.stat().st_mtime
        except OSError:
            eric_data, eric_mtime = None, None
            return
        if mt != eric_mtime:
            raw = ERIC_FEED.read_bytes()
            eric_data = (np.frombuffer(raw, dtype=np.uint8).copy()
                         if raw.strip() else None)
            eric_mtime = mt

    refresh_eric()

    genesis_path = STATUS_DIR / "genesis.json"
    latest = CKPT_DIR / "latest.pt"
    step = 0
    best_val = None
    if latest.exists():
        ckpt = torch.load(latest, weights_only=False)
        model.load_state_dict(ckpt["model"])
        step = ckpt["step"]
        best_val = ckpt.get("best_val")
        print(f"resumed at step {step}", flush=True)
    else:
        if not genesis_path.exists():
            genesis = {
                "name": "JAMES",
                "born_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "seed": SEED,
                "config": CONFIG,
                "params": n_params,
                "corpus_sha256": corpus_sha,
                "corpus_bytes": len(data),
                "initial_weights_sha256": weights_hash(model),
                "note": "Randomly initialized. No pretrained weights, no pretrained tokenizer. Byte-level.",
            }
            genesis_path.write_text(json.dumps(genesis, indent=2))
        print(f"GENESIS params={n_params} weights={weights_hash(model)[:16]}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=CONFIG["lr"], weight_decay=0.01)
    if latest.exists() and "opt" in ckpt:
        try:
            opt.load_state_dict(ckpt["opt"])
        except Exception:
            pass
    corpus_books = []
    manifest_path = ROOT / "data" / MANIFEST_NAME
    if manifest_path.exists():
        try:
            corpus_books = [b["gutenberg_id"] for b in json.loads(manifest_path.read_text())["books"]]
        except Exception:
            corpus_books = []
    rng = np.random.default_rng(SEED + 7)
    ema = None
    last_feed = []
    born_at = json.loads(genesis_path.read_text())["born_at"] if genesis_path.exists() else None
    t0 = time.time()
    tokens_at_start = step * CONFIG["batch_size"] * CONFIG["block_size"]
    sample = ""
    val_loss = None

    while True:
        step += 1
        # lr: warmup then cosine decay to min_lr over a long horizon, then hold
        if step < CONFIG["warmup_steps"]:
            lr = CONFIG["lr"] * step / CONFIG["warmup_steps"]
        else:
            horizon = 20000
            p = min(1.0, (step - CONFIG["warmup_steps"]) / horizon)
            lr = CONFIG["min_lr"] + 0.5 * (CONFIG["lr"] - CONFIG["min_lr"]) * (1 + math.cos(math.pi * p))
        for g in opt.param_groups:
            g["lr"] = lr
        refresh_eric()
        refresh_remedial()
        bs, bl = CONFIG["batch_size"], CONFIG["block_size"]
        xs, ys, srcs = [], [], []
        n_eric = bs // 2 if eric_data is not None else 0
        if n_eric:
            ex, ey = eric_windows(eric_data, eric_pos, n_eric, bl)
            eric_pos = (eric_pos + n_eric * bl) % len(eric_data)
            xs += ex; ys += ey; srcs += ["eric"] * n_eric
        lx, ly = get_batch(train_data, rng)
        lxn, lyn = lx.numpy(), ly.numpy()
        take = bs - n_eric
        n_rem = take // 4 if remedial_data is not None else 0
        n_lib = take - n_rem
        xs += [lxn[i] for i in range(n_lib)]
        ys += [lyn[i] for i in range(n_lib)]
        srcs += [STAGE] * n_lib
        if n_rem:
            rx, ry = get_batch(remedial_data, rng)
            rxn, ryn = rx.numpy(), ry.numpy()
            xs += [rxn[i] for i in range(n_rem)]
            ys += [ryn[i] for i in range(n_rem)]
            srcs += ["remedial"] * n_rem
        order = rng.permutation(bs)
        x = torch.from_numpy(np.stack([xs[i] for i in order]))
        y = torch.from_numpy(np.stack([ys[i] for i in order]))
        srcs = [srcs[i] for i in order]
        last_feed = [{"src": s,
                      "text": bytes(r.tolist()).decode("utf-8", errors="replace")}
                     for s, r in list(zip(srcs, x))[:8]]
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ema = loss.item() if ema is None else 0.98 * ema + 0.02 * loss.item()

        if step % CONFIG["eval_every"] == 0:
            val_loss = estimate_val(model, val_data)
            sample = model.generate(b"James ")
            append_history(step, round(ema, 4) if ema is not None else None,
                           round(val_loss, 4) if val_loss is not None else None)
            if best_val is None or val_loss < best_val:
                best_val = val_loss
        if step % CONFIG["ckpt_every"] == 0:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "step": step, "best_val": best_val}, latest)
        if step % CONFIG["status_every"] == 0 or step == 1:
            write_status({
                "name": "JAMES",
                "state": "training",
                "stage": STAGE,
                "seed": SEED,
                "corpus_books_gutenberg_ids": corpus_books,
                "step": step,
                "train_loss": round(ema, 4) if ema is not None else None,
                "val_loss": round(val_loss, 4) if val_loss is not None else None,
                "best_val_loss": round(best_val, 4) if best_val is not None else None,
                "tokens_seen": tokens_at_start + step * CONFIG["batch_size"] * CONFIG["block_size"],
                "params": n_params,
                "lr": lr,
                "born_at": born_at,
                "corpus_bytes": len(data),
                "corpus_sha256": corpus_sha,
                "sample": sample,
                "feed": last_feed,
                "eric_feed_bytes": int(len(eric_data)) if eric_data is not None else 0,
                "remedial_bytes": int(len(remedial_data)) if remedial_data is not None else 0,
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "uptime_s_this_run": int(time.time() - t0),
            })
        if step % 100 == 0:
            print(f"step {step} loss {ema:.3f} val {val_loss}", flush=True)


if __name__ == "__main__":
    main()
