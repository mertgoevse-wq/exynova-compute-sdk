"""Single-file ``.exyllm`` v4 container.

Layout (all integers little-endian)::

    offset 0   char[4]  "ELLM"
    offset 4   u32      version = 4
    offset 8   u32      flags  (bit0 tokenizer, bit1 plan, bit2 npu segments)
    offset 12  u32      manifest_len
    offset 16  u32      section_count
    offset 20  u64      payload_offset
    offset 28  u32      reserved
    offset 32  u32      reserved
    offset 36  manifest JSON bytes (manifest_len)
    ...        section table: section_count * 40 bytes
                  char[16] name, u64 offset, u64 length, u32 crc32, u32 reserved
    payload_offset  section payloads (4096-byte aligned)
    EOF-32     SHA-256 over every preceding byte

Section offsets are absolute file offsets, so the runtime can seek straight to
the object stream without copying it.  The trailing digest covers the header,
manifest and every payload; each section additionally carries a CRC32 for
fast corruption localisation.
"""

from __future__ import annotations

import hashlib
import io
import json
import struct
import zlib
from dataclasses import dataclass, field
from pathlib import Path

MAGIC = b"ELLM"
VERSION = 4
HEADER = struct.Struct("<4sIIIIQIII")
SECTION = struct.Struct("<16sQQII")
HEADER_SIZE = HEADER.size  # 40
SECTION_SIZE = SECTION.size  # 40
DIGEST_SIZE = 32
DEFAULT_ALIGN = 4096

FLAG_TOKENIZER = 1
FLAG_PLAN = 2
FLAG_NPU = 4


class ContainerError(ValueError):
    pass


@dataclass
class Section:
    name: str
    data: bytes

    def __post_init__(self) -> None:
        raw = self.name.encode("ascii", "strict")
        if not raw or len(raw) > 16:
            raise ValueError(f"section name {self.name!r} must be 1..16 ASCII bytes")


@dataclass
class SectionInfo:
    name: str
    offset: int
    length: int
    crc32: int


@dataclass
class ContainerInfo:
    path: Path
    version: int
    flags: int
    manifest: dict
    sections: list[SectionInfo] = field(default_factory=list)
    file_size: int = 0
    sha256: str = ""
    verified: bool = False
    problems: list[str] = field(default_factory=list)

    def section(self, name: str) -> SectionInfo | None:
        for s in self.sections:
            if s.name == name:
                return s
        return None

    def read_section(self, name: str) -> bytes:
        info = self.section(name)
        if info is None:
            raise ContainerError(f"section {name!r} not present")
        with self.path.open("rb") as f:
            f.seek(info.offset)
            data = f.read(info.length)
        if len(data) != info.length:
            raise ContainerError(f"section {name!r} is truncated")
        if zlib.crc32(data) & 0xFFFFFFFF != info.crc32:
            raise ContainerError(f"section {name!r} failed CRC32 verification")
        return data

    def read_core_stream(self):
        """Return an open binary stream positioned at the object stream."""
        info = self.section("CORE")
        if info is None:
            raise ContainerError("container has no CORE section")
        handle = self.path.open("rb")
        handle.seek(info.offset)
        return handle, info.length


def _align(n: int, align: int = DEFAULT_ALIGN) -> int:
    return (n + align - 1) // align * align


def write_container(path: str | Path, manifest: dict, sections: list[Section]) -> dict[str, object]:
    names = [s.name for s in sections]
    if len(set(names)) != len(names):
        raise ValueError("duplicate section names")
    manifest_bytes = json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True).encode("utf-8")
    table_size = SECTION_SIZE * len(sections)
    table_start = HEADER_SIZE + len(manifest_bytes)
    payload_offset = _align(table_start + table_size)

    crcs = [zlib.crc32(s.data) & 0xFFFFFFFF for s in sections]
    offsets: list[int] = []
    cursor = payload_offset
    for s in sections:
        offsets.append(cursor)
        cursor += len(s.data)
    file_size = cursor + DIGEST_SIZE

    flags = 0
    if any(s.name == "TOK" for s in sections):
        flags |= FLAG_TOKENIZER
    if any(s.name == "PLAN" for s in sections):
        flags |= FLAG_PLAN
    if any(s.name.startswith("NPU") for s in sections):
        flags |= FLAG_NPU

    buf = io.BytesIO()
    buf.write(HEADER.pack(MAGIC, VERSION, flags, len(manifest_bytes), len(sections), payload_offset, 0, 0, 0))
    buf.write(manifest_bytes)
    for s, off, crc in zip(sections, offsets, crcs):
        buf.write(SECTION.pack(s.name.encode("ascii"), off, len(s.data), crc, 0))
    if buf.tell() > payload_offset:
        raise ValueError("internal layout error: header overlaps payload")
    buf.write(b"\0" * (payload_offset - buf.tell()))
    for s, off in zip(sections, offsets):
        if buf.tell() != off:
            raise ValueError("internal layout error: payload offset mismatch")
        buf.write(s.data)
    assert buf.tell() + DIGEST_SIZE == file_size
    digest = hashlib.sha256(buf.getvalue()).digest()
    buf.write(digest)
    blob = buf.getvalue()

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_bytes(blob)
    tmp.replace(out_path)
    return {
        "path": str(out_path),
        "bytes": len(blob),
        "sha256": digest.hex(),
        "sections": {s.name: {"offset": off, "length": len(s.data), "crc32": crc} for s, off, crc in zip(sections, offsets, crcs)},
    }


def read_container(path: str | Path, verify: bool = True) -> ContainerInfo:
    path = Path(path)
    size = path.stat().st_size
    if size < HEADER_SIZE + DIGEST_SIZE:
        raise ContainerError(f"{path}: too small to be an .exyllm container")
    with path.open("rb") as f:
        raw_header = f.read(HEADER_SIZE)
        magic, version, flags, manifest_len, section_count, payload_offset, _r0, _r1, _r2 = HEADER.unpack(raw_header)
        if magic != MAGIC:
            raise ContainerError(f"{path}: bad magic {magic!r} (expected {MAGIC!r})")
        if version != VERSION:
            raise ContainerError(f"{path}: version {version} is not the v4 format")
        if manifest_len > 8 * 1024 * 1024:
            raise ContainerError(f"{path}: unreasonable manifest length {manifest_len}")
        if section_count > 64:
            raise ContainerError(f"{path}: unreasonable section count {section_count}")
        table_end = HEADER_SIZE + manifest_len + section_count * SECTION_SIZE
        if payload_offset < table_end or payload_offset > size - DIGEST_SIZE:
            raise ContainerError(f"{path}: invalid payload offset {payload_offset}")
        manifest_raw = f.read(manifest_len)
        try:
            manifest = json.loads(manifest_raw)
        except json.JSONDecodeError as exc:
            raise ContainerError(f"{path}: manifest is not valid JSON: {exc}") from exc
        sections: list[SectionInfo] = []
        for _ in range(section_count):
            raw = f.read(SECTION_SIZE)
            if len(raw) != SECTION_SIZE:
                raise ContainerError(f"{path}: truncated section table")
            name_b, off, length, crc, _res = SECTION.unpack(raw)
            name = name_b.rstrip(b"\0").decode("ascii", "replace")
            if off < payload_offset or off + length > size - DIGEST_SIZE:
                raise ContainerError(f"{path}: section {name!r} out of bounds")
            sections.append(SectionInfo(name, off, length, crc))
        f.seek(size - DIGEST_SIZE)
        digest = f.read(DIGEST_SIZE)

    info = ContainerInfo(
        path=path,
        version=version,
        flags=flags,
        manifest=manifest,
        sections=sections,
        file_size=size,
        sha256=digest.hex(),
    )
    if verify:
        h = hashlib.sha256()
        remaining = size - DIGEST_SIZE
        with path.open("rb") as f:
            while remaining > 0:
                chunk = f.read(min(4 * 1024 * 1024, remaining))
                if not chunk:
                    break
                h.update(chunk)
                remaining -= len(chunk)
        if h.digest() != digest:
            info.problems.append("SHA-256 mismatch: file is corrupt or was modified")
        for s in sections:
            with path.open("rb") as f:
                f.seek(s.offset)
                crc = zlib.crc32(f.read(s.length)) & 0xFFFFFFFF
            if crc != s.crc32:
                info.problems.append(f"section {s.name!r} CRC32 mismatch")
    info.verified = not info.problems
    return info


def describe(info: ContainerInfo) -> dict[str, object]:
    m = info.manifest
    return {
        "path": str(info.path),
        "format": "exyllm-v4",
        "version": info.version,
        "bytes": info.file_size,
        "sha256": info.sha256,
        "verified": info.verified,
        "problems": info.problems,
        "model": m.get("model", {}),
        "quant": m.get("quant", {}),
        "tokenizer": m.get("tokenizer", {}),
        "source": m.get("source", {}),
        "plan": m.get("plan", {}),
        "sections": [{"name": s.name, "bytes": s.length, "crc32": f"{s.crc32:08x}"} for s in info.sections],
    }
