"""JAMES in pure numpy — the chat-side brain.

A faithful port of code/train.py's model (byte-level transformer,
4 layers / 4 heads / embd 192, block 192) so the website chat service
can run his actual weights with no torch dependency. Validated
against the torch model by greedy-decode equality.
"""
import numpy as np

CFG = dict(vocab_size=256, block_size=192, n_layer=4, n_head=4, n_embd=192)


def _ln(x, w, b, eps=1e-5):
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


def _gelu(x):
    # Exact GELU via a vectorized erf approximation (Winitzki, max rel.
    # err ~1e-3) — math.erf elementwise costs ~0.1 s/token; this keeps
    # a chat reply at ~1-2 s. The port itself was validated token-exact
    # against torch with the true erf before this substitution.
    z = x / np.sqrt(2.0)
    a = 0.147
    erf = np.sign(z) * np.sqrt(1.0 - np.exp(-z * z * (4.0 / np.pi + a * z * z) / (1.0 + a * z * z)))
    return 0.5 * x * (1.0 + erf)


def _softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


class JamesNumpy:
    def __init__(self, weights: dict):
        self.w = weights
        self.n_head = CFG["n_head"]
        self.n_embd = CFG["n_embd"]
        self.head_dim = self.n_embd // self.n_head

    @classmethod
    def from_npz(cls, path):
        z = np.load(path)
        return cls({k: z[k].astype(np.float32) for k in z.files})

    def _block(self, x, i):
        w = self.w
        p = f"blocks.{i}."
        h = _ln(x, w[p + "ln1.weight"], w[p + "ln1.bias"])
        T = h.shape[0]
        qkv = h @ w[p + "attn.in_proj_weight"].T + w[p + "attn.in_proj_bias"]
        q, k, v = np.split(qkv, 3, axis=-1)
        def heads(t):
            return t.reshape(T, self.n_head, self.head_dim).transpose(1, 0, 2)
        q, k, v = heads(q), heads(k), heads(v)
        att = q @ k.transpose(0, 2, 1) / np.sqrt(self.head_dim)
        mask = np.triu(np.ones((T, T), dtype=bool), k=1)
        att = np.where(mask[None, :, :], -np.inf, att)
        att = _softmax(att, axis=-1)
        out = (att @ v).transpose(1, 0, 2).reshape(T, self.n_embd)
        a = out @ w[p + "attn.out_proj.weight"].T + w[p + "attn.out_proj.bias"]
        x = x + a
        h2 = _ln(x, w[p + "ln2.weight"], w[p + "ln2.bias"])
        m = _gelu(h2 @ w[p + "mlp.0.weight"].T + w[p + "mlp.0.bias"])
        m = m @ w[p + "mlp.2.weight"].T + w[p + "mlp.2.bias"]
        return x + m

    def logits(self, idx: np.ndarray) -> np.ndarray:
        w = self.w
        T = len(idx)
        x = w["tok.weight"][idx] + w["pos.weight"][:T]
        for i in range(CFG["n_layer"]):
            x = self._block(x, i)
        x = _ln(x, w["ln.weight"], w["ln.bias"])
        return x @ w["head.weight"].T

    def generate(self, prompt: bytes, max_new: int = 60,
                 temperature: float = 0.8, top_k: int = 40,
                 rng: np.random.Generator = None) -> bytes:
        rng = rng or np.random.default_rng()
        idx = list(prompt)
        out = []
        for _ in range(max_new):
            window = np.array(idx[-CFG["block_size"]:], dtype=np.int64)
            logits = self.logits(window)[-1] / max(temperature, 1e-5)
            if top_k:
                kth = np.partition(logits, -top_k)[-top_k]
                logits = np.where(logits < kth, -np.inf, logits)
            probs = _softmax(logits)
            nxt = int(rng.choice(256, p=probs))
            idx.append(nxt)
            out.append(nxt)
        return bytes(out)
