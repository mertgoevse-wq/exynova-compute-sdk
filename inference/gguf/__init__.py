"""Pure-Python GGUF parser, curated model downloader, and llama.cpp adapter."""

from .gguf_parser import (
    GGUF_MAGIC,
    GgufMetadata,
    GgufParseError,
    GgufTensorInfo,
    GgufValueType,
    build_minimal_gguf_bytes,
    parse_gguf_bytes,
    parse_gguf_file,
)
from .llamacpp_adapter import (
    HARDWARE_PROFILES,
    LlamaCppAdapter,
    LlamaCppServerManager,
    json_schema_to_gbnf,
)
from .model_manager import (
    CURATED_MODELS,
    ChecksumMismatchError,
    CuratedModel,
    DownloadResult,
    InsufficientDiskSpaceError,
    ModelManager,
)

__all__ = [
    "CURATED_MODELS",
    "ChecksumMismatchError",
    "CuratedModel",
    "DownloadResult",
    "GGUF_MAGIC",
    "GgufMetadata",
    "GgufParseError",
    "GgufTensorInfo",
    "GgufValueType",
    "HARDWARE_PROFILES",
    "InsufficientDiskSpaceError",
    "LlamaCppAdapter",
    "LlamaCppServerManager",
    "ModelManager",
    "build_minimal_gguf_bytes",
    "json_schema_to_gbnf",
    "parse_gguf_bytes",
    "parse_gguf_file",
]
