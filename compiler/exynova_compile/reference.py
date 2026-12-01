"""Independent numpy implementation of the ExyNova decoder forward pass.

Used to verify that a compiled container produces the same greedy token
sequence as a straightforward reference, without involving the C++ runtime.
Math mirrors ``LlmEngine::forward_token``: float64 accumulation for matvec and
attention dots, float32 for elementwise ops, NeoX half-split RoPE, GQA.
"""

from __future__ import annotations

import numpy as np

from .core_reader import CoreConfig, CoreModel


def _matvec(w: np.ndarray, x: np.ndarray) -> np.ndarray:
    return (w.astype(np.float64) @ x.astype(np.float64)).astype(np.float32)


def _rmsnorm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    scale = np.float32(1.0) / np.sqrt(np.mean(x.astype(np.float32) ** 2) + np.float32(eps))
    return (x * scale * w).astype(np.float32)


def _rope(x: np.ndarray, pos: int, heads: int, head_dim: int, theta: float) -> np.ndarray:
    out = x.copy()
    half = head_dim // 2
    j = np.arange(half, dtype=np.float64)
    inv = np.power(float(theta), -2.0 * j / float(head_dim))
    angle = float(pos) * inv
    c = np.cos(angle).astype(np.float32)
    s = np.sin(angle).astype(np.float32)
    for h in range(heads):
        base = h * head_dim
        x0 = x[base : base + half]
        x1 = x[base + half : base + head_dim]
        out[base : base + half] = x0 * c - x1 * s
        out[base + half : base + head_dim] = x0 * s + x1 * c
    return out


def _softmax(v: np.ndarray) -> np.ndarray:
    m = np.max(v)
    e = np.exp(v - m)
    return (e / np.sum(e)).astype(np.float32)


class ReferenceState:
    def __init__(self, model: CoreModel):
        cfg = model.config
        self.model = model
        self.cfg = cfg
        self.k = np.zeros((cfg.n_layers, cfg.max_seq_len, cfg.kv_dim), dtype=np.float32)
        self.v = np.zeros((cfg.n_layers, cfg.max_seq_len, cfg.kv_dim), dtype=np.float32)

    def forward(self, token_id: int, pos: int) -> np.ndarray:
        cfg = self.cfg
        if token_id >= cfg.vocab_size:
            raise ValueError("token id out of range")
        if pos >= cfg.max_seq_len:
            raise ValueError("position exceeds max_seq_len")
        dim = cfg.dim
        hd = cfg.head_dim
        kv_dim = cfg.kv_dim
        kv_mul = cfg.n_heads // cfg.n_kv_heads
        inv_sqrt_hd = np.float32(1.0 / np.sqrt(float(hd)))
        seq = pos + 1

        x = self.model.embedding[token_id].astype(np.float32).copy()
        for li, layer in enumerate(self.model.layers):
            xa = _rmsnorm(x, layer.attn_norm, cfg.rms_eps)
            q = _matvec(layer.wq, xa)
            k = _matvec(layer.wk, xa)
            v = _matvec(layer.wv, xa)
            if layer.bq is not None:
                q = q + layer.bq
                k = k + layer.bk
                v = v + layer.bv
            q = _rope(q, pos, cfg.n_heads, hd, cfg.rope_theta)
            k = _rope(k, pos, cfg.n_kv_heads, hd, cfg.rope_theta)
            self.k[li, pos] = k
            self.v[li, pos] = v

            attn = np.zeros(dim, dtype=np.float32)
            for h in range(cfg.n_heads):
                kh = h // kv_mul
                qh = q[h * hd : (h + 1) * hd].astype(np.float64)
                keys = self.k[li, :seq, kh * hd : (kh + 1) * hd].astype(np.float64)
                scores = (keys @ qh).astype(np.float32) * inv_sqrt_hd
                probs = _softmax(scores)
                vals = self.v[li, :seq, kh * hd : (kh + 1) * hd]
                attn[h * hd : (h + 1) * hd] = (probs @ vals).astype(np.float32)

            x = (x + _matvec(layer.wo, attn)).astype(np.float32)
            xf = _rmsnorm(x, layer.ffn_norm, cfg.rms_eps)
            gate = _matvec(layer.w1, xf)
            up = _matvec(layer.w3, xf)
            act = (gate / (np.float32(1.0) + np.exp(-gate))) * up
            x = (x + _matvec(layer.w2, act)).astype(np.float32)

        xf = _rmsnorm(x, self.model.final_norm, cfg.rms_eps)
        return _matvec(self.model.lm_head, xf)


def greedy_generate(
    model: CoreModel,
    prompt_ids: list[int],
    max_new_tokens: int,
    *,
    repetition_penalty: float = 1.12,
    stop_ids: tuple[int, ...] = (),
) -> dict[str, object]:
    """Reproduce ``LlmEngine::generate`` greedy sampling, including its penalty."""
    cfg = model.config
    state = ReferenceState(model)
    logits = np.zeros(cfg.vocab_size, dtype=np.float32)
    pos = 0
    for tid in prompt_ids:
        logits = state.forward(int(tid), pos)
        pos += 1
    out: list[int] = []
    recent: list[int] = []
    for step in range(max_new_tokens):
        if pos >= cfg.max_seq_len:
            break
        work = logits.copy()
        for rt in recent[-48:]:
            if rt < work.size:
                work[rt] = work[rt] / repetition_penalty if work[rt] > 0 else work[rt] * repetition_penalty
        nxt = int(np.argmax(work))
        if nxt in stop_ids or nxt == cfg.eos_id or (cfg.alt_eos_id and nxt == cfg.alt_eos_id):
            break
        recent.append(nxt)
        out.append(nxt)
        if step + 1 >= max_new_tokens:
            break
        logits = state.forward(nxt, pos)
        pos += 1
    return {"token_ids": out, "logits_sha256": _digest(logits), "vocab": cfg.vocab_size}


def _digest(arr: np.ndarray) -> str:
    import hashlib

    return hashlib.sha256(np.ascontiguousarray(arr, dtype="<f4").tobytes()).hexdigest()[:16]
