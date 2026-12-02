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


def _has_component_type(node: object, target_type: str) -> bool:
    if not isinstance(node, dict):
        return False
    t = str(node.get("type", "")).lower()
    if t == target_type:
        return True
    for key in ("pre_tokenizers", "decoders", "normalizers"):
        sub = node.get(key)
        if isinstance(sub, list) and any(_has_component_type(item, target_type) for item in sub):
            return True
    return False


def _is_sentencepiece_bpe(obj: dict, vocab_map: dict[str, int]) -> bool:
    decoder = obj.get("decoder")
    pre = obj.get("pre_tokenizer")
    if _has_component_type(decoder, "metaspace") or _has_component_type(pre, "metaspace"):
        return True
    if _has_component_type(decoder, "bytelevel") or _has_component_type(pre, "bytelevel"):
        return False
    has_sp_marker = any("\u2581" in str(k) for k in vocab_map)
    has_gpt2_marker = any("\u0120" in str(k) or "\u010a" in str(k) for k in vocab_map)
    return has_sp_marker and not has_gpt2_marker


def from_hf_tokenizer_json(path: str | Path, vocab_size: int, bos_id: int, eos_id: int) -> Vocabulary:
    if vocab_size <= 0:
        raise ValueError(f"vocab_size must be positive, got {vocab_size}")
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    model = obj.get("model", {})
    model_type = str(model.get("type", "")).lower()
    if not model_type:
        # Infer from model.vocab shape if "type" is omitted.
        raw_v = model.get("vocab")
        if isinstance(raw_v, list):
            model_type = "unigram"
        elif "continuing_subword_prefix" in model:
            model_type = "wordpiece"
        else:
            model_type = "bpe"

    if model_type not in ("bpe", "unigram", "wordpiece"):
        raise ValueError(
            f"tokenizer model {model_type!r} is not supported (expected BPE, Unigram, or WordPiece)"
        )

    added_set: set[str] = set()
    added_entries: list[tuple[str, int]] = []
    for added in obj.get("added_tokens", []):
        content = str(added["content"])
        tid = int(added["id"])
        added_set.add(content)
        added_entries.append((content, tid))

    pieces: list[bytes] = [b"" for _ in range(vocab_size)]
    scores: list[float] = [0.0 for _ in range(vocab_size)]
    filled_ids: set[int] = set()

    if model_type == "unigram":
        vocab_list = model.get("vocab", [])
        if not isinstance(vocab_list, list):
            raise ValueError("Unigram tokenizer.json model.vocab must be a list of [piece, score]")
        for tid, entry in enumerate(vocab_list):
            if tid >= vocab_size:
                break
            if not isinstance(entry, (list, tuple)) or len(entry) < 2:
                raise ValueError(f"invalid Unigram vocab entry at id {tid}: {entry!r}")
            piece_str, score_val = str(entry[0]), float(entry[1])
            pieces[tid] = piece_str.encode("utf-8")
            scores[tid] = score_val
            filled_ids.add(tid)
        for content, tid in added_entries:
            if 0 <= tid < vocab_size:
                pieces[tid] = content.encode("utf-8")
                scores[tid] = -1_000_000.0 if tid not in filled_ids else scores[tid]
                filled_ids.add(tid)
        style = 0
        out_model = str(model.get("type", "Unigram"))
    elif model_type == "wordpiece":
        raw_vocab = model.get("vocab", {})
        if not isinstance(raw_vocab, dict):
            raise ValueError("WordPiece tokenizer.json model.vocab must be a dict")
        prefix = str(model.get("continuing_subword_prefix", "##"))
        vocab_map = {str(k): int(v) for k, v in raw_vocab.items()}
        for content, tid in added_entries:
            vocab_map[content] = tid
        for piece_str, tid in vocab_map.items():
            if not (0 <= tid < vocab_size):
                continue
            is_special = (
                piece_str in added_set
                or (piece_str.startswith("[") and piece_str.endswith("]"))
                or (piece_str.startswith("<") and piece_str.endswith(">"))
            )
            if is_special:
                pbytes = piece_str.encode("utf-8")
                sc = -1_000_000.0
            elif prefix and piece_str.startswith(prefix):
                pbytes = piece_str[len(prefix) :].encode("utf-8")
                sc = -float(tid)
            else:
                norm_piece = piece_str if piece_str.startswith("\u2581") else f"\u2581{piece_str}"
                pbytes = norm_piece.encode("utf-8")
                sc = -float(tid)
            pieces[tid] = pbytes
            scores[tid] = sc
            filled_ids.add(tid)
        style = 0
        out_model = str(model.get("type", "WordPiece"))
    else:
        raw_vocab = model.get("vocab", {})
        if not isinstance(raw_vocab, dict):
            raise ValueError("BPE tokenizer.json model.vocab must be a dict")
        vocab_map = {str(k): int(v) for k, v in raw_vocab.items()}
        for content, tid in added_entries:
            vocab_map[content] = tid

        sp_bpe = _is_sentencepiece_bpe(obj, vocab_map)
        u2b = _gpt2_unicode_to_bytes()
        merges = model.get("merges", [])
        merge_rank: dict[bytes, int] = {}
        for rank, m in enumerate(merges):
            m_str = "".join(m) if isinstance(m, list) else m.replace(" ", "")
            m_bytes = m_str.encode("utf-8") if sp_bpe else _decode_gpt2_piece(m_str, u2b, False)
            if m_bytes not in merge_rank:
                merge_rank[m_bytes] = rank

        for piece_str, tid in vocab_map.items():
            if 0 <= tid < vocab_size:
                if sp_bpe:
                    pbytes = piece_str.encode("utf-8")
                else:
                    pbytes = _decode_gpt2_piece(piece_str, u2b, piece_str in added_set)
                rank = merge_rank.get(pbytes)
                pieces[tid] = pbytes
                scores[tid] = -float(rank) if rank is not None else -1_000_000.0
                filled_ids.add(tid)
        style = 0 if sp_bpe else 2
        out_model = "sentencepiece-bpe" if sp_bpe else str(model.get("type", "BPE"))

    filled = len(filled_ids)
    if filled < max(1, vocab_size // 2):
        raise ValueError(
            f"tokenizer.json covers only {filled}/{vocab_size} ids; refusing to emit a broken vocabulary"
        )
    return Vocabulary(pieces, scores, bos_id, eos_id, style=style, model=out_model)


def _pb_read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    val = 0
    shift = 0
    while pos < len(buf):
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            return val, pos
        shift += 7
        if shift > 63:
            raise ValueError("malformed protobuf varint")
    raise ValueError("truncated protobuf varint")


def _pb_skip_field(buf: bytes, pos: int, wire_type: int) -> int:
    if wire_type == 0:
        _, pos = _pb_read_varint(buf, pos)
        return pos
    if wire_type == 1:
        if pos + 8 > len(buf):
            raise ValueError("truncated protobuf 64-bit field")
        return pos + 8
    if wire_type == 2:
        length, pos = _pb_read_varint(buf, pos)
        if pos + length > len(buf):
            raise ValueError("truncated protobuf length-delimited field")
        return pos + length
    if wire_type == 5:
        if pos + 4 > len(buf):
            raise ValueError("truncated protobuf 32-bit field")
        return pos + 4
    raise ValueError(f"unsupported protobuf wire type {wire_type}")


def _pb_parse_sentencepiece(msg: bytes) -> tuple[bytes, float, int]:
    pos = 0
    piece = b""
    score = 0.0
    ptype = 1
    while pos < len(msg):
        tag, pos = _pb_read_varint(msg, pos)
        field_num = tag >> 3
        wire_type = tag & 0x7
        if field_num == 1 and wire_type == 2:
            length, pos = _pb_read_varint(msg, pos)
            if pos + length > len(msg):
                raise ValueError("truncated SentencePiece.piece")
            piece = msg[pos : pos + length]
            pos += length
        elif field_num == 2 and wire_type == 5:
            if pos + 4 > len(msg):
                raise ValueError("truncated SentencePiece.score")
            score = struct.unpack_from("<f", msg, pos)[0]
            pos += 4
        elif field_num == 3 and wire_type == 0:
            ptype, pos = _pb_read_varint(msg, pos)
        else:
            pos = _pb_skip_field(msg, pos, wire_type)
    return piece, float(score), int(ptype)


def _pb_parse_trainer_spec(msg: bytes) -> dict[str, int]:
    pos = 0
    out: dict[str, int] = {}
    while pos < len(msg):
        tag, pos = _pb_read_varint(msg, pos)
        field_num = tag >> 3
        wire_type = tag & 0x7
        if field_num == 3 and wire_type == 0:
            out["model_type"], pos = _pb_read_varint(msg, pos)
        elif field_num == 41 and wire_type == 0:
            out["bos_id"], pos = _pb_read_varint(msg, pos)
        elif field_num == 42 and wire_type == 0:
            out["eos_id"], pos = _pb_read_varint(msg, pos)
        else:
            pos = _pb_skip_field(msg, pos, wire_type)
    return out


def from_sentencepiece_model(
    path: str | Path,
    vocab_size: int = 0,
    bos_id: int = 1,
    eos_id: int = 2,
) -> Vocabulary:
    """Pure-Python zero-dependency SentencePiece ``.model`` (ModelProto) reader."""
    raw = Path(path).read_bytes()
    pos = 0
    pieces: list[bytes] = []
    scores: list[float] = []
    trainer_info: dict[str, int] = {}
    while pos < len(raw):
        tag, pos = _pb_read_varint(raw, pos)
        field_num = tag >> 3
        wire_type = tag & 0x7
        if field_num == 1 and wire_type == 2:
            length, pos = _pb_read_varint(raw, pos)
            if pos + length > len(raw):
                raise ValueError(f"{path}: truncated SentencePiece entry")
            p, s, _ptype = _pb_parse_sentencepiece(raw[pos : pos + length])
            pieces.append(p)
            scores.append(s)
            pos += length
        elif field_num == 2 and wire_type == 2:
            length, pos = _pb_read_varint(raw, pos)
            if pos + length > len(raw):
                raise ValueError(f"{path}: truncated TrainerSpec entry")
            trainer_info = _pb_parse_trainer_spec(raw[pos : pos + length])
            pos += length
        else:
            pos = _pb_skip_field(raw, pos, wire_type)

    if not pieces:
        raise ValueError(f"{path}: SentencePiece model contains no pieces")

    target_vocab = vocab_size if vocab_size > 0 else len(pieces)
    if len(pieces) < max(1, target_vocab // 2):
        raise ValueError(
            f"{path}: SentencePiece model covers only {len(pieces)}/{target_vocab} ids"
        )
    if len(pieces) > target_vocab:
        pieces = pieces[:target_vocab]
        scores = scores[:target_vocab]
    elif len(pieces) < target_vocab:
        pad_n = target_vocab - len(pieces)
        pieces.extend([b""] * pad_n)
        scores.extend([-1_000_000.0] * pad_n)

    sp_model_types = {1: "sentencepiece-unigram", 2: "sentencepiece-bpe", 3: "sentencepiece-word", 4: "sentencepiece-char"}
    model_name = sp_model_types.get(trainer_info.get("model_type", 1), "sentencepiece")
    return Vocabulary(
        pieces=pieces,
        scores=scores,
        bos_id=bos_id,
        eos_id=eos_id,
        style=0,
        model=model_name,
    )


def _pb_encode_varint(value: int) -> bytes:
    out = bytearray()
    v = value & 0xFFFFFFFFFFFFFFFF
    while True:
        byte = v & 0x7F
        v >>= 7
        if v:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            break
    return bytes(out)


def build_sentencepiece_model_bytes(
    entries: list[tuple[str, float, int]],
    *,
    model_type: int = 1,
    bos_id: int = 1,
    eos_id: int = 2,
) -> bytes:
    """Serialize a minimal valid SentencePiece ModelProto (for tests/fixtures)."""
    out = bytearray()
    for piece_str, score, ptype in entries:
        pbytes = piece_str.encode("utf-8")
        sub = bytearray()
        sub.extend(_pb_encode_varint((1 << 3) | 2))
        sub.extend(_pb_encode_varint(len(pbytes)))
        sub.extend(pbytes)
        sub.extend(_pb_encode_varint((2 << 3) | 5))
        sub.extend(struct.pack("<f", float(score)))
        sub.extend(_pb_encode_varint((3 << 3) | 0))
        sub.extend(_pb_encode_varint(int(ptype)))
        out.extend(_pb_encode_varint((1 << 3) | 2))
        out.extend(_pb_encode_varint(len(sub)))
        out.extend(sub)
    trainer = bytearray()
    for fnum, val in ((3, model_type), (41, bos_id), (42, eos_id)):
        trainer.extend(_pb_encode_varint((fnum << 3) | 0))
        trainer.extend(_pb_encode_varint(int(val)))
    out.extend(_pb_encode_varint((2 << 3) | 2))
    out.extend(_pb_encode_varint(len(trainer)))
    out.extend(trainer)
    return bytes(out)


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
