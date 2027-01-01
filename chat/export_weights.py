#!/usr/bin/env python3
"""Export JAMES's current weights to a numpy .npz for the chat service.

Source of truth: checkpoints/latest.pt when it exists, otherwise the
genesis initialization (seed 4401 — the dormant newborn). Writes
weights.npz + weights-meta.json beside this script. Run by the sync
loop; cheap when nothing changed (mtime check by the caller).
"""
import hashlib
import json
import pathlib
import sys
import time

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "code"))
import train as T  # noqa: E402 — the trainer module (model + config)


def main() -> int:
    torch.manual_seed(T.SEED)
    model = T.JAMES(T.CONFIG)
    latest = T.CKPT_DIR / "latest.pt"
    step = 0
    source = "genesis-init"
    if latest.exists():
        ckpt = torch.load(latest, weights_only=False)
        model.load_state_dict(ckpt["model"])
        step = int(ckpt["step"])
        source = "checkpoint"
    sd = {k: v.detach().numpy().astype(np.float32)
          for k, v in model.state_dict().items()}
    out = HERE / "weights.npz"
    np.savez(out, **sd)
    meta = {
        "step": step,
        "source": source,
        "params": int(sum(p.numel() for p in model.parameters())),
        "weights_sha256": T.weights_hash(model),
        "npz_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "exported_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (HERE / "weights-meta.json").write_text(json.dumps(meta, indent=2))
    print(f"exported step {step} ({source}) npz {out.stat().st_size} B")
    return 0


if __name__ == "__main__":
    sys.exit(main())
