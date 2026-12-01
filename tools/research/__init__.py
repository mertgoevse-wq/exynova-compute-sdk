"""ExyNova Phase 11 primary-source academic research adapters and citation verification."""

from .academic import (
    AcademicRecord,
    AcademicResearchClient,
    UnverifiedCitationError,
    VerifiedCitationLedger,
    extract_citation_ids,
    normalize_citation_id,
    parse_arxiv_atom_xml,
    parse_crossref_works_json,
    parse_openalex_works_json,
    parse_pubmed_esearch_json,
    parse_pubmed_esummary_json,
)

__all__ = [
    "AcademicRecord",
    "AcademicResearchClient",
    "UnverifiedCitationError",
    "VerifiedCitationLedger",
    "extract_citation_ids",
    "normalize_citation_id",
    "parse_arxiv_atom_xml",
    "parse_crossref_works_json",
    "parse_openalex_works_json",
    "parse_pubmed_esearch_json",
    "parse_pubmed_esummary_json",
]
