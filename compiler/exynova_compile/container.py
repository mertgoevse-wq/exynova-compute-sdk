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
    data: bytes = b""
    path: Path | None = None
    byte_length: int | None = None
    crc32: int | None = None

    def __post_init__(self) -> None:
        raw = self.name.encode("ascii", "strict")
        if not raw or len(raw) > 16:
            raise ValueError(f"section name {self.name!r} must be 1..16 ASCII bytes")
        if self.path is not None:
            self.path = Path(self.path)
            if self.byte_length is None:
                self.byte_length = self.path.stat().st_size
        else:
            if self.byte_length is None:
                self.byte_length = len(self.data)
            if self.crc32 is None:
                self.crc32 = zlib.crc32(self.data) & 0xFFFFFFFF

    @property
    def resolved_length(self) -> int:
        return int(self.byte_length if self.byte_length is not None else len(self.data))

    def compute_crc32(self) -> int:
        if self.crc32 is not None:
            return self.crc32 & 0xFFFFFFFF
        if self.path is None:
            self.crc32 = zlib.crc32(self.data) & 0xFFFFFFFF
            return self.crc32
        crc = 0
        with self.path.open("rb") as f:
            for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
                crc = zlib.crc32(chunk, crc)
        self.crc32 = crc & 0xFFFFFFFF
        return self.crc32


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
    file_sha256: str = ""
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

    crcs = [s.compute_crc32() for s in sections]
    lengths = [s.resolved_length for s in sections]
    offsets: list[int] = []
    cursor = payload_offset
    for length in lengths:
        offsets.append(cursor)
        cursor += length
    file_size = cursor + DIGEST_SIZE

    flags = 0
    if any(s.name == "TOK" for s in sections):
        flags |= FLAG_TOKENIZER
    if any(s.name == "PLAN" for s in sections):
        flags |= FLAG_PLAN
    if any(s.name.startswith("NPU") for s in sections):
        flags |= FLAG_NPU

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    hasher = hashlib.sha256()

    def emit(handle, blob: bytes) -> None:
        handle.write(blob)
        hasher.update(blob)

    digest = b""
    file_sha256 = ""
    try:
        with tmp.open("wb") as handle:
            emit(handle, HEADER.pack(MAGIC, VERSION, flags, len(manifest_bytes), len(sections), payload_offset, 0, 0, 0))
            emit(handle, manifest_bytes)
            for s, off, length, crc in zip(sections, offsets, lengths, crcs):
                emit(handle, SECTION.pack(s.name.encode("ascii"), off, length, crc, 0))
            if handle.tell() > payload_offset:
                raise ValueError("internal layout error: header overlaps payload")
            emit(handle, b"\0" * (payload_offset - handle.tell()))
            for s, off, length in zip(sections, offsets, lengths):
                if handle.tell() != off:
                    raise ValueError("internal layout error: payload offset mismatch")
                if s.path is not None:
                    written = 0
                    with s.path.open("rb") as src_f:
                        for chunk in iter(lambda: src_f.read(4 * 1024 * 1024), b""):
                            emit(handle, chunk)
                            written += len(chunk)
                    if written != length:
                        raise ValueError(
                            f"file-backed section {s.name!r} size changed during write ({written} != {length})"
                        )
                else:
                    emit(handle, s.data)
            if handle.tell() + DIGEST_SIZE != file_size:
                raise ValueError("internal layout error: final size mismatch")
            digest = hasher.digest()
            whole = hasher.copy()
            whole.update(digest)
            file_sha256 = whole.hexdigest()
            handle.write(digest)
        tmp.replace(out_path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return {
        "path": str(out_path),
        "bytes": file_size,
        "sha256": digest.hex(),
        "file_sha256": file_sha256,
        "sections": {s.name: {"offset": off, "length": length, "crc32": crc} for s, off, length, crc in zip(sections, offsets, lengths, crcs)},
    }


def read_container(path: str | Path, verify: bool = True) -> ContainerInfo:
    path = Path(path)
    size = path.stat().st_size
    if size < HEADER_SIZE + DIGEST_SIZE:
        raise ContainerError(f"{path}: too small to be an .exyllm container")
    with path.open("rb") as f:
        raw_header = f.read(HEADER_SIZE)
        if len(raw_header) != HEADER_SIZE:
            raise ContainerError(f"{path}: truncated header")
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
        if len(manifest_raw) != manifest_len:
            raise ContainerError(f"{path}: truncated manifest")
        try:
            manifest = json.loads(manifest_raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError) as exc:
            raise ContainerError(f"{path}: manifest is not valid JSON: {exc}") from exc
        if not isinstance(manifest, dict):
            raise ContainerError(f"{path}: manifest JSON must be an object, got {type(manifest).__name__}")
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
        if len(digest) != DIGEST_SIZE:
            raise ContainerError(f"{path}: truncated trailing digest")

    info = ContainerInfo(
        path=path,
        version=version,
        flags=flags,
        manifest=manifest,
        sections=sections,
        file_size=size,
        sha256=digest.hex(),
    )
    h = hashlib.sha256()
    if verify:
        remaining = size - DIGEST_SIZE
        with path.open("rb") as f:
            while remaining > 0:
                chunk = f.read(min(4 * 1024 * 1024, remaining))
                if not chunk:
                    break
                h.update(chunk)
                remaining -= len(chunk)
        whole = h.copy()
        whole.update(digest)
        info.file_sha256 = whole.hexdigest()
        if h.digest() != digest:
            info.problems.append("content SHA-256 mismatch: file is corrupt or was modified")
        for s in sections:
            crc = 0
            remaining = s.length
            with path.open("rb") as f:
                f.seek(s.offset)
                while remaining > 0:
                    chunk = f.read(min(4 * 1024 * 1024, remaining))
                    if not chunk:
                        break
                    crc = zlib.crc32(chunk, crc)
                    remaining -= len(chunk)
            if remaining != 0 or crc & 0xFFFFFFFF != s.crc32:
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
        "file_sha256": info.file_sha256,
        "verified": info.verified,
        "problems": info.problems,
        "model": m.get("model", {}),
        "quant": m.get("quant", {}),
        "tokenizer": m.get("tokenizer", {}),
        "source": m.get("source", {}),
        "plan": m.get("plan", {}),
        "sections": [{"name": s.name, "bytes": s.length, "crc32": f"{s.crc32:08x}"} for s in info.sections],
    }
