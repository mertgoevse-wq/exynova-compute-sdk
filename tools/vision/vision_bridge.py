"""Phase 8: Universal Vision Bridge (pure Python stdlib).

Provides:
- Pure `struct` PNG and JPEG dimension/channel/bit-depth metadata parsing.
- Base64 multimodal `media_ref` encoding with strict `max_bytes` guard.
- Capability Virtualization adapter formatting visual inputs for both
  multimodal vision models and text-only fallback models.
"""

from __future__ import annotations

import base64
from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path
import struct
from typing import Any


class VisionBridgeError(ValueError):
    """Raised when image parsing, validation, or encoding fails."""


class PayloadTooLargeError(VisionBridgeError):
    """Raised when an image payload exceeds `max_bytes`."""


_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_PNG_COLOR_TYPE_CHANNELS = {
    0: 1,  # Grayscale
    2: 3,  # Truecolor (RGB)
    3: 1,  # Indexed palette
    4: 2,  # Grayscale + Alpha
    6: 4,  # Truecolor + Alpha (RGBA)
}

_JPEG_SOF_MARKERS = frozenset(
    {
        0xC0,
        0xC1,
        0xC2,
        0xC3,
        0xC5,
        0xC6,
        0xC7,
        0xC9,
        0xCA,
        0xCB,
        0xCD,
        0xCE,
        0xCF,
    }
)
_JPEG_STANDALONE_MARKERS = frozenset({0x00, 0x01, 0xD0, 0xD1, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9})


@dataclass(frozen=True)
class ImageMetadata:
    """Structured metadata extracted from a PNG or JPEG image."""

    format: str
    width: int
    height: int
    channels: int
    bit_depth: int
    byte_size: int
    sha256: str
    mime_type: str

    @property
    def aspect_ratio(self) -> float:
        return round(self.width / self.height, 4) if self.height > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["aspect_ratio"] = self.aspect_ratio
        return payload


def parse_png_metadata(data: bytes) -> ImageMetadata:
    """Parse PNG IHDR chunk using pure stdlib `struct`."""
    if len(data) < 29 or data[:8] != _PNG_SIGNATURE:
        raise VisionBridgeError("Invalid PNG signature or truncated header.")

    chunk_len, chunk_type = struct.unpack(">I4s", data[8:16])
    if chunk_type != b"IHDR" or chunk_len != 13:
        raise VisionBridgeError(f"Expected PNG IHDR chunk of length 13, got {chunk_type!r} ({chunk_len}).")

    width, height, bit_depth, color_type, _comp, _filt, _interlace = struct.unpack(">IIBBBBB", data[16:29])
    if width <= 0 or height <= 0:
        raise VisionBridgeError(f"Invalid PNG dimensions: {width}x{height}.")
    if color_type not in _PNG_COLOR_TYPE_CHANNELS:
        raise VisionBridgeError(f"Unsupported PNG color type: {color_type}.")

    return ImageMetadata(
        format="png",
        width=width,
        height=height,
        channels=_PNG_COLOR_TYPE_CHANNELS[color_type],
        bit_depth=bit_depth,
        byte_size=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        mime_type="image/png",
    )


def parse_jpeg_metadata(data: bytes) -> ImageMetadata:
    """Parse JPEG SOF frame header using pure stdlib `struct`."""
    if len(data) < 4 or data[:2] != b"\xff\xd8":
        raise VisionBridgeError("Invalid JPEG SOI marker or truncated stream.")

    idx = 2
    n = len(data)
    while idx < n:
        while idx < n and data[idx] != 0xFF:
            idx += 1
        while idx < n and data[idx] == 0xFF:
            idx += 1
        if idx >= n:
            break

        marker = data[idx]
        idx += 1

        if marker == 0xD9:  # EOI
            break
        if marker in _JPEG_STANDALONE_MARKERS:
            continue
        if marker == 0xDA:  # SOS - compressed scan data begins
            break

        if idx + 2 > n:
            raise VisionBridgeError("Truncated JPEG segment length.")
        (seg_len,) = struct.unpack(">H", data[idx : idx + 2])
        if seg_len < 2 or idx + seg_len > n:
            raise VisionBridgeError(f"Invalid JPEG segment length {seg_len} at offset {idx}.")

        if marker in _JPEG_SOF_MARKERS:
            if seg_len < 8:
                raise VisionBridgeError("Truncated JPEG SOF segment.")
            precision, height, width, channels = struct.unpack(">BHHB", data[idx + 2 : idx + 8])
            if width <= 0 or height <= 0 or channels <= 0:
                raise VisionBridgeError(f"Invalid JPEG dimensions/channels: {width}x{height}x{channels}.")
            return ImageMetadata(
                format="jpeg",
                width=width,
                height=height,
                channels=channels,
                bit_depth=precision,
                byte_size=len(data),
                sha256=hashlib.sha256(data).hexdigest(),
                mime_type="image/jpeg",
            )

        idx += seg_len

    raise VisionBridgeError("No JPEG SOF frame header found.")


def inspect_image_bytes(data: bytes) -> ImageMetadata:
    """Inspect raw PNG or JPEG bytes and return `ImageMetadata`."""
    if not isinstance(data, (bytes, bytearray)):
        raise VisionBridgeError("Image input must be bytes.")
    raw = bytes(data)
    if raw.startswith(_PNG_SIGNATURE):
        return parse_png_metadata(raw)
    if raw.startswith(b"\xff\xd8"):
        return parse_jpeg_metadata(raw)
    raise VisionBridgeError("Unsupported image format (expected PNG or JPEG).")


def inspect_image_file(path: str | Path) -> ImageMetadata:
    """Read an image file from disk and return `ImageMetadata`."""
    img_path = Path(path)
    if not img_path.is_file():
        raise VisionBridgeError(f"Image file not found: {img_path}")
    return inspect_image_bytes(img_path.read_bytes())


def encode_media_ref(
    source: str | Path | bytes,
    *,
    mime_type: str | None = None,
    max_bytes: int = 4 * 1024 * 1024,
    detail: str = "auto",
) -> dict[str, Any]:
    """Encode a PNG/JPEG image into a multimodal `media_ref` dict with `max_bytes` guard."""
    if max_bytes <= 0:
        raise VisionBridgeError("max_bytes must be positive.")

    source_name: str | None = None
    if isinstance(source, (str, Path)):
        src_path = Path(source)
        if not src_path.is_file():
            raise VisionBridgeError(f"Media source file not found: {src_path}")
        source_name = src_path.name
        raw = src_path.read_bytes()
    elif isinstance(source, (bytes, bytearray)):
        raw = bytes(source)
    else:
        raise VisionBridgeError("source must be a file path or bytes.")

    if len(raw) > max_bytes:
        raise PayloadTooLargeError(f"Media payload size {len(raw)} bytes exceeds max_bytes={max_bytes}.")

    metadata = inspect_image_bytes(raw)
    resolved_mime = mime_type or metadata.mime_type
    b64 = base64.b64encode(raw).decode("ascii")

    return {
        "type": "media_ref",
        "mime_type": resolved_mime,
        "detail": detail,
        "source_name": source_name,
        "byte_size": len(raw),
        "sha256": metadata.sha256,
        "base64": b64,
        "data_url": f"data:{resolved_mime};base64,{b64}",
        "metadata": metadata.to_dict(),
    }


def _format_visual_summary(
    media_refs: list[dict[str, Any]],
    *,
    ocr_hints: list[str] | None = None,
    ui_elements: list[dict[str, Any]] | None = None,
    video_metadata: dict[str, Any] | None = None,
) -> str:
    """Build deterministic structured visual metadata text for capability virtualization."""
    lines: list[str] = ["[VISUAL CONTEXT]"]

    if video_metadata:
        lines.append(
            "Video: "
            f"{video_metadata.get('width', '?')}x{video_metadata.get('height', '?')} "
            f"codec={video_metadata.get('codec', 'unknown')} "
            f"fps={video_metadata.get('fps', '?')} "
            f"duration_s={video_metadata.get('duration_s', '?')}"
        )

    lines.append(f"Frames/Images: {len(media_refs)}")
    for idx, ref in enumerate(media_refs):
        meta = ref.get("metadata") or {}
        label = ref.get("source_name") or f"frame_{idx}"
        ts = ref.get("timestamp_s")
        ts_part = f" t={ts:.3f}s" if isinstance(ts, (int, float)) else ""
        lines.append(
            f"- [{idx}] {label}{ts_part}: {meta.get('format', ref.get('mime_type', 'unknown'))} "
            f"{meta.get('width', '?')}x{meta.get('height', '?')} "
            f"ch={meta.get('channels', '?')} depth={meta.get('bit_depth', '?')}bit "
            f"bytes={ref.get('byte_size', meta.get('byte_size', '?'))} "
            f"sha256={str(ref.get('sha256', meta.get('sha256', '')))[:12]}"
        )

    if ocr_hints:
        lines.append("OCR Hints:")
        for hint in ocr_hints:
            lines.append(f"  * {hint}")

    if ui_elements:
        lines.append(f"Interactive UI Elements ({len(ui_elements)}):")
        for el in ui_elements[:25]:
            label = el.get("text") or el.get("content_desc") or el.get("resource_id") or el.get("class_name") or "node"
            center = el.get("center")
            bounds = el.get("bounds")
            lines.append(f"  * {label!r} center={center} bounds={bounds} clickable={el.get('clickable')}")

    return "\n".join(lines)


def adapt_visual_input(
    media_refs: list[dict[str, Any]],
    *,
    supports_vision: bool,
    prompt: str = "",
    ocr_hints: list[str] | None = None,
    ui_elements: list[dict[str, Any]] | None = None,
    video_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Capability Virtualization adapter for vision and text-only models.

    - When `supports_vision=True`, emits multimodal content blocks containing text
      metadata plus `image_url` / `media_ref` payloads.
    - When `supports_vision=False`, strips binary base64 payloads and provides a
      structured textual virtualization of visual metadata, OCR hints, and UI tree.
    """
    summary = _format_visual_summary(
        media_refs,
        ocr_hints=ocr_hints,
        ui_elements=ui_elements,
        video_metadata=video_metadata,
    )
    header_text = f"{prompt.strip()}\n\n{summary}".strip() if prompt.strip() else summary

    if supports_vision:
        content_parts: list[dict[str, Any]] = [{"type": "text", "text": header_text}]
        for ref in media_refs:
            content_parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": ref["data_url"], "detail": ref.get("detail", "auto")},
                    "media_ref": {
                        "mime_type": ref["mime_type"],
                        "sha256": ref["sha256"],
                        "byte_size": ref["byte_size"],
                        "metadata": ref.get("metadata", {}),
                    },
                }
            )
        return {
            "mode": "multimodal",
            "supports_vision": True,
            "media_count": len(media_refs),
            "omitted_binary_count": 0,
            "visual_summary": summary,
            "messages": [{"role": "user", "content": content_parts}],
        }

    notice = (
        "[CAPABILITY VIRTUALIZATION] Target model does not support binary vision inputs. "
        "Base64 image payloads were omitted; structured metadata is provided above."
    )
    text_body = f"{header_text}\n\n{notice}"
    return {
        "mode": "text_virtualized",
        "supports_vision": False,
        "media_count": len(media_refs),
        "omitted_binary_count": len(media_refs),
        "visual_summary": summary,
        "messages": [{"role": "user", "content": text_body}],
    }
