"""ExyNova Phase 4 local inference modules (GGUF, llama.cpp bridge, native comparison)."""

from .gguf import (
    CURATED_MODELS,
    CuratedModel,
    GgufMetadata,
    GgufParseError,
    GgufTensorInfo,
    GgufValueType,
    LlamaCppAdapter,
    LlamaCppServerManager,
    ModelManager,
    build_minimal_gguf_bytes,
    json_schema_to_gbnf,
    parse_gguf_bytes,
    parse_gguf_file,
)
from .native import (
    NativeBridge,
    compare_local_models,
    format_comparison_markdown,
)

__all__ = [
    "CURATED_MODELS",
    "CuratedModel",
    "GgufMetadata",
    "GgufParseError",
    "GgufTensorInfo",
    "GgufValueType",
    "LlamaCppAdapter",
    "LlamaCppServerManager",
    "ModelManager",
    "NativeBridge",
    "build_minimal_gguf_bytes",
    "compare_local_models",
    "format_comparison_markdown",
    "json_schema_to_gbnf",
    "parse_gguf_bytes",
    "parse_gguf_file",
]
