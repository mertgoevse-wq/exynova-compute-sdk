"""Tokenizer handling: HuggingFace tokenizer.json, GGUF vocabulary and ETOK emission.

The runtime reads a compact ``ETOK`` file; for the compiled single-file package
the same bytes are embedded as a section.  ``tok_style`` follows the runtime:

* ``0`` – SentencePiece pieces containing the ``▁`` marker;
* ``1`` – byte-level BPE pieces containing ``Ġ``/``Ċ``;
* ``2`` – raw UTF-8 bytes already decoded from the byte-level alphabet
  (what the previous HF converter produced and what ``encode_prompt`` expects
  for BPE models).
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path

ETOK_VERSION = 1


@dataclass
class Vocabulary:
    pieces: list[bytes]
    scores: list[float]
    bos_id: int
    eos_id: int
    style: int
    model: str = "unknown"

    def to_etok(self) -> bytes:
        out = bytearray(b"ETOK")
        out += struct.pack("<5I", ETOK_VERSION, len(self.pieces), self.bos_id, self.eos_id, self.style)
        for score, piece in zip(self.scores, self.pieces):
            out += struct.pack("<fI", float(score), len(piece))
            out += piece
        return bytes(out)


def _gpt2_unicode_to_bytes() -> dict[str, bytes]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): bytes([b]) for b, c in zip(bs, cs)}


def _decode_gpt2_piece(s: str, u2b: dict[str, bytes], is_added: bool) -> bytes:
    if is_added:
        return s.encode("utf-8")
    out = bytearray()
    for ch in s:
        b = u2b.get(ch)
        if b is not None:
            out.extend(b)
        else:
            out.extend(ch.encode("utf-8"))
    return bytes(out)


def from_hf_tokenizer_json(path: str | Path, vocab_size: int, bos_id: int, eos_id: int) -> Vocabulary:
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    model = obj.get("model", {})
    model_type = str(model.get("type", "")).lower()
    if model_type and model_type != "bpe":
        raise ValueError(
            f"tokenizer model {model_type!r} is not supported yet; the compiler embeds "
            "byte-level BPE vocabularies only (SentencePiece/Unigram/WordPiece pending)"
        )
    vocab_map: dict[str, int] = dict(model.get("vocab", {}))
    added_set: set[str] = set()
    for added in obj.get("added_tokens", []):
        content = str(added["content"])
        vocab_map[content] = int(added["id"])
        added_set.add(content)

    u2b = _gpt2_unicode_to_bytes()
    merges = model.get("merges", [])
    merge_rank: dict[bytes, int] = {}
    for rank, m in enumerate(merges):
        m_str = "".join(m) if isinstance(m, list) else m.replace(" ", "")
        m_bytes = _decode_gpt2_piece(m_str, u2b, False)
        if m_bytes not in merge_rank:
            merge_rank[m_bytes] = rank

    pieces: list[bytes] = [b"" for _ in range(vocab_size)]
    scores: list[float] = [0.0 for _ in range(vocab_size)]
    filled = 0
    for piece_str, tid in vocab_map.items():
        if 0 <= tid < vocab_size:
            pbytes = _decode_gpt2_piece(piece_str, u2b, piece_str in added_set)
            rank = merge_rank.get(pbytes)
            pieces[tid] = pbytes
            scores[tid] = -float(rank) if rank is not None else -1_000_000.0
            filled += 1
    if filled < max(1, vocab_size // 2):
        raise ValueError(
            f"tokenizer.json covers only {filled}/{vocab_size} ids; refusing to emit a broken vocabulary"
        )
    return Vocabulary(pieces, scores, bos_id, eos_id, style=2, model=str(model.get("type", "BPE")))


def from_gguf_metadata(kv: dict[str, object], vocab_size: int, bos_id: int, eos_id: int) -> Vocabulary:
    tokens = kv.get("tokenizer.ggml.tokens")
    if not isinstance(tokens, list) or len(tokens) < vocab_size:
        raise ValueError("GGUF has no usable tokenizer.ggml.tokens array")
    scores_raw = kv.get("tokenizer.ggml.scores")
    scores = [float(x) for x in scores_raw] if isinstance(scores_raw, list) else [0.0] * len(tokens)
    model = str(kv.get("tokenizer.ggml.model", "llama"))
    u2b = _gpt2_unicode_to_bytes()
    style = 0 if model == "llama" else 2
    pieces: list[bytes] = []
    for tok in tokens[:vocab_size]:
        text = str(tok)
        if model == "llama":
            pieces.append(text.encode("utf-8"))
        else:
            pieces.append(_decode_gpt2_piece(text, u2b, False))
    return Vocabulary(pieces, scores[:vocab_size], bos_id, eos_id, style=style, model=model)


def ascii_vocabulary(vocab_size: int, bos_id: int, eos_id: int) -> Vocabulary:
    """Deterministic fallback vocabulary for synthetic/test models only."""
    pieces = [f"<{i}>".encode() for i in range(vocab_size)]
    pieces[0] = b" "
    for i in range(min(95, vocab_size)):
        pieces[i] = bytes([32 + i])
    return Vocabulary(pieces, [0.0] * vocab_size, bos_id, eos_id, style=2, model="ascii")
