"""Primary-source academic research adapters (arXiv, Crossref, OpenAlex, PubMed) and VerifiedCitationLedger."""

from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable

_ATOM_NS = "{http://www.w3.org/2005/Atom}"
_ARXIV_NS = "{http://arxiv.org/schemas/atom}"

_DOI_URL_RE = re.compile(r"^https?://(?:dx\.)?doi\.org/", re.IGNORECASE)
_ARXIV_ID_RE = re.compile(r"(\d{4}\.\d{4,5}|[a-z\-]+(?:\.[a-z\-]+)?/\d{7})(v\d+)?", re.IGNORECASE)
_INLINE_CITATION_RE = re.compile(
    r"(?:https?://(?:dx\.)?doi\.org/(10\.\d{4,9}/[^\s\]\),;\"']+))"
    r"|(?:doi:\s*(10\.\d{4,9}/[^\s\]\),;\"']+))"
    r"|(?:arxiv:\s*(\d{4}\.\d{4,5}(?:v\d+)?|[a-z\-]+(?:\.[a-z\-]+)?/\d{7}(?:v\d+)?))"
    r"|(?:pmid:\s*(\d+))"
    r"|(?:openalex:\s*(W\d+))",
    re.IGNORECASE,
)


class UnverifiedCitationError(ValueError):
    """Raised when a claim or report references an unretrieved or fabricated citation ID."""


@dataclass(frozen=True)
class AcademicRecord:
    """Normalized bibliographic record retrieved from a primary-source API."""

    citation_id: str
    source: str
    title: str
    authors: list[str] = field(default_factory=list)
    published: str = ""
    doi: str | None = None
    arxiv_id: str | None = None
    pmid: str | None = None
    openalex_id: str | None = None
    url: str = ""
    abstract: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_citation_id(raw_id: str) -> str:
    """Normalize DOI, arXiv, PMID, or OpenAlex identifiers to canonical lowercase prefixes."""
    cleaned = raw_id.strip().strip("[]().,;")
    if not cleaned:
        raise ValueError("Empty citation ID")

    lower = cleaned.lower()
    if _DOI_URL_RE.match(cleaned):
        doi = _DOI_URL_RE.sub("", cleaned).strip().lower()
        return f"doi:{doi}"
    if lower.startswith("doi:"):
        return f"doi:{cleaned[4:].strip().lower()}"
    if re.match(r"^10\.\d{4,9}/\S+$", cleaned):
        return f"doi:{cleaned.lower()}"

    if lower.startswith("arxiv:") or "arxiv.org/abs/" in lower or "arxiv.org/pdf/" in lower:
        m = _ARXIV_ID_RE.search(cleaned)
        if m:
            return f"arxiv:{m.group(1).lower()}"
        return f"arxiv:{cleaned.split(':', 1)[-1].strip().lower()}"

    if lower.startswith("pmid:"):
        digits = cleaned.split(":", 1)[1].strip()
        return f"pmid:{digits}"

    if lower.startswith("openalex:") or "openalex.org/w" in lower:
        tail = cleaned.rstrip("/").rsplit("/", 1)[-1]
        if ":" in tail:
            tail = tail.split(":", 1)[-1]
        return f"openalex:{tail.upper()}"

    if re.fullmatch(r"W\d+", cleaned, re.IGNORECASE):
        return f"openalex:{cleaned.upper()}"

    if re.fullmatch(r"\d{4}\.\d{4,5}(?:v\d+)?", cleaned):
        base = re.sub(r"v\d+$", "", cleaned)
        return f"arxiv:{base.lower()}"

    return lower


def extract_citation_ids(text: str) -> list[str]:
    """Extract and normalize inline citation IDs (DOI, arXiv, PMID, OpenAlex) from text."""
    found: list[str] = []
    seen: set[str] = set()
    for match in _INLINE_CITATION_RE.finditer(text):
        doi_url, doi_pref, arxiv_val, pmid_val, oa_val = match.groups()
        raw = ""
        if doi_url:
            raw = f"doi:{doi_url}"
        elif doi_pref:
            raw = f"doi:{doi_pref}"
        elif arxiv_val:
            raw = f"arxiv:{arxiv_val}"
        elif pmid_val:
            raw = f"pmid:{pmid_val}"
        elif oa_val:
            raw = f"openalex:{oa_val}"
        if raw:
            norm = normalize_citation_id(raw)
            if norm not in seen:
                seen.add(norm)
                found.append(norm)
    return found


def _clean_ws(text: str | None) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", text).strip()


def _strip_jats_tags(text: str) -> str:
    if not text:
        return ""
    return _clean_ws(re.sub(r"<[^>]+>", " ", text))


def parse_arxiv_atom_xml(xml_text: str) -> list[AcademicRecord]:
    """Parse an arXiv API Atom XML response into normalized AcademicRecord entries."""
    root = ET.fromstring(xml_text)
    records: list[AcademicRecord] = []

    for entry in root.findall(f"{_ATOM_NS}entry"):
        raw_id_url = _clean_ws(entry.findtext(f"{_ATOM_NS}id"))
        if not raw_id_url:
            continue
        m = _ARXIV_ID_RE.search(raw_id_url)
        arxiv_base = m.group(1).lower() if m else raw_id_url.rsplit("/", 1)[-1].lower()

        title = _clean_ws(entry.findtext(f"{_ATOM_NS}title"))
        summary = _clean_ws(entry.findtext(f"{_ATOM_NS}summary"))
        published = _clean_ws(entry.findtext(f"{_ATOM_NS}published"))

        authors: list[str] = []
        for author_el in entry.findall(f"{_ATOM_NS}author"):
            name = _clean_ws(author_el.findtext(f"{_ATOM_NS}name"))
            if name:
                authors.append(name)

        doi_raw = _clean_ws(entry.findtext(f"{_ARXIV_NS}doi"))
        doi = doi_raw.lower() if doi_raw else None

        url = raw_id_url
        for link_el in entry.findall(f"{_ATOM_NS}link"):
            if link_el.attrib.get("rel") == "alternate" and link_el.attrib.get("href"):
                url = link_el.attrib["href"]
                break

        records.append(
            AcademicRecord(
                citation_id=f"arxiv:{arxiv_base}",
                source="arxiv",
                title=title,
                authors=authors,
                published=published,
                doi=doi,
                arxiv_id=arxiv_base,
                url=url,
                abstract=summary,
            )
        )

    return records


def _extract_crossref_date(item: dict[str, Any]) -> str:
    for key in ("published-print", "published-online", "issued", "created"):
        part = item.get(key)
        if isinstance(part, dict):
            date_parts = part.get("date-parts")
            if isinstance(date_parts, list) and date_parts and isinstance(date_parts[0], list):
                return "-".join(str(x) for x in date_parts[0])
    return ""


def parse_crossref_works_json(payload: dict[str, Any] | str) -> list[AcademicRecord]:
    """Parse Crossref /works JSON (list or single-work payload) into AcademicRecord entries."""
    data = json.loads(payload) if isinstance(payload, str) else payload
    message = data.get("message", data)
    items = message.get("items") if isinstance(message, dict) and "items" in message else [message]

    records: list[AcademicRecord] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        doi_raw = str(item.get("DOI") or "").strip()
        if not doi_raw:
            continue
        doi = doi_raw.lower()

        raw_title = item.get("title") or []
        title = _clean_ws(raw_title[0] if isinstance(raw_title, list) and raw_title else str(raw_title or ""))

        authors: list[str] = []
        for auth in item.get("author", []) or []:
            if isinstance(auth, dict):
                full = " ".join(p for p in (auth.get("given"), auth.get("family")) if p).strip()
                if not full and auth.get("name"):
                    full = str(auth["name"]).strip()
                if full:
                    authors.append(full)

        records.append(
            AcademicRecord(
                citation_id=f"doi:{doi}",
                source="crossref",
                title=title,
                authors=authors,
                published=_extract_crossref_date(item),
                doi=doi,
                url=str(item.get("URL") or f"https://doi.org/{doi}"),
                abstract=_strip_jats_tags(str(item.get("abstract") or "")),
            )
        )

    return records


def _reconstruct_openalex_abstract(inverted_index: dict[str, list[int]] | None) -> str:
    if not isinstance(inverted_index, dict) or not inverted_index:
        return ""
    max_idx = -1
    for positions in inverted_index.values():
        if isinstance(positions, list) and positions:
            max_idx = max(max_idx, max(int(p) for p in positions))
    if max_idx < 0:
        return ""
    tokens = [""] * (max_idx + 1)
    for word, positions in inverted_index.items():
        if isinstance(positions, list):
            for pos in positions:
                idx = int(pos)
                if 0 <= idx <= max_idx:
                    tokens[idx] = word
    return _clean_ws(" ".join(t for t in tokens if t))


def parse_openalex_works_json(payload: dict[str, Any] | str) -> list[AcademicRecord]:
    """Parse OpenAlex /works JSON (search results or single work) into AcademicRecord entries."""
    data = json.loads(payload) if isinstance(payload, str) else payload
    items = data.get("results") if isinstance(data, dict) and "results" in data else [data]

    records: list[AcademicRecord] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        oa_raw = str(item.get("id") or "").strip()
        oa_id = oa_raw.rstrip("/").rsplit("/", 1)[-1].upper() if oa_raw else ""

        doi_field = str(item.get("doi") or "").strip()
        doi = _DOI_URL_RE.sub("", doi_field).strip().lower() if doi_field else None

        if doi:
            citation_id = f"doi:{doi}"
        elif oa_id:
            citation_id = f"openalex:{oa_id}"
        else:
            continue

        title = _clean_ws(str(item.get("title") or item.get("display_name") or ""))
        published = str(item.get("publication_date") or item.get("publication_year") or "")

        authors: list[str] = []
        for authorship in item.get("authorships", []) or []:
            if isinstance(authorship, dict):
                author_obj = authorship.get("author") or {}
                if isinstance(author_obj, dict) and author_obj.get("display_name"):
                    authors.append(str(author_obj["display_name"]).strip())

        abstract = _reconstruct_openalex_abstract(item.get("abstract_inverted_index"))
        url = oa_raw or (f"https://doi.org/{doi}" if doi else "")

        records.append(
            AcademicRecord(
                citation_id=citation_id,
                source="openalex",
                title=title,
                authors=authors,
                published=published,
                doi=doi,
                openalex_id=oa_id or None,
                url=url,
                abstract=abstract,
            )
        )

    return records


def parse_pubmed_esearch_json(payload: dict[str, Any] | str) -> list[str]:
    """Parse PubMed E-utilities esearch.fcgi JSON into a list of PMID strings."""
    data = json.loads(payload) if isinstance(payload, str) else payload
    esearch = data.get("esearchresult", {})
    id_list = esearch.get("idlist", [])
    return [str(uid).strip() for uid in id_list if str(uid).strip()]


def parse_pubmed_esummary_json(payload: dict[str, Any] | str) -> list[AcademicRecord]:
    """Parse PubMed E-utilities esummary.fcgi JSON into AcademicRecord entries."""
    data = json.loads(payload) if isinstance(payload, str) else payload
    result = data.get("result", {})
    uids = result.get("uids", [])

    records: list[AcademicRecord] = []
    for uid in uids:
        uid_str = str(uid).strip()
        entry = result.get(uid_str)
        if not isinstance(entry, dict):
            continue

        title = _clean_ws(str(entry.get("title") or ""))
        published = str(entry.get("pubdate") or entry.get("epubdate") or "").strip()

        authors: list[str] = []
        for auth in entry.get("authors", []) or []:
            if isinstance(auth, dict) and auth.get("name"):
                authors.append(str(auth["name"]).strip())

        doi: str | None = None
        for art_id in entry.get("articleids", []) or []:
            if isinstance(art_id, dict) and str(art_id.get("idtype")).lower() == "doi":
                val = str(art_id.get("value") or "").strip().lower()
                if val:
                    doi = val
                    break

        records.append(
            AcademicRecord(
                citation_id=f"pmid:{uid_str}",
                source="pubmed",
                title=title,
                authors=authors,
                published=published,
                doi=doi,
                pmid=uid_str,
                url=f"https://pubmed.ncbi.nlm.nih.gov/{uid_str}/",
            )
        )

    return records


class VerifiedCitationLedger:
    """Authoritative ledger of retrieved primary-source records; blocks unverified/fabricated citations."""

    def __init__(self) -> None:
        self._records: dict[str, AcademicRecord] = {}
        self._aliases: dict[str, str] = {}

    def register(self, record: AcademicRecord) -> str:
        """Index a retrieved AcademicRecord by its canonical ID and secondary identifiers."""
        canonical = normalize_citation_id(record.citation_id)
        self._records[canonical] = record
        self._aliases[canonical] = canonical

        if record.doi:
            self._aliases[normalize_citation_id(f"doi:{record.doi}")] = canonical
        if record.arxiv_id:
            self._aliases[normalize_citation_id(f"arxiv:{record.arxiv_id}")] = canonical
        if record.pmid:
            self._aliases[normalize_citation_id(f"pmid:{record.pmid}")] = canonical
        if record.openalex_id:
            self._aliases[normalize_citation_id(f"openalex:{record.openalex_id}")] = canonical

        return canonical

    def register_many(self, records: Iterable[AcademicRecord]) -> list[str]:
        return [self.register(rec) for rec in records]

    def is_verified(self, citation_id: str) -> bool:
        try:
            norm = normalize_citation_id(citation_id)
        except ValueError:
            return False
        return norm in self._aliases

    def get(self, citation_id: str) -> AcademicRecord | None:
        try:
            norm = normalize_citation_id(citation_id)
        except ValueError:
            return None
        canonical = self._aliases.get(norm)
        if canonical is None:
            return None
        return self._records.get(canonical)

    def list_records(self) -> list[AcademicRecord]:
        return list(self._records.values())

    def verify_claim(
        self,
        claim_text: str,
        cited_ids: Iterable[str] | None = None,
        require_at_least_one: bool = True,
    ) -> dict[str, Any]:
        """Verify that every citation ID referenced in a claim exists in the retrieved ledger."""
        combined: list[str] = []
        seen: set[str] = set()

        for cid in extract_citation_ids(claim_text):
            if cid not in seen:
                seen.add(cid)
                combined.append(cid)

        if cited_ids is not None:
            for raw in cited_ids:
                norm = normalize_citation_id(raw)
                if norm not in seen:
                    seen.add(norm)
                    combined.append(norm)

        if require_at_least_one and not combined:
            raise UnverifiedCitationError(
                "CLAIM_MISSING_CITATION: Claim does not reference any retrieved citation ID"
            )

        unverified = [cid for cid in combined if not self.is_verified(cid)]
        if unverified:
            raise UnverifiedCitationError(
                f"UNVERIFIED_CITATION_BLOCKED: Fabricated or unretrieved citation ID(s): {', '.join(unverified)}"
            )

        return {
            "verified": True,
            "claim_text": claim_text,
            "citations": [self.get(cid).to_dict() for cid in combined if self.get(cid) is not None],
        }

    def verify_report(self, claims: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Validate all claims in a research report; fails closed on any unverified citation."""
        verified_entries: list[dict[str, Any]] = []
        for idx, item in enumerate(claims):
            if not isinstance(item, dict) or "text" not in item:
                raise ValueError(f"Claim at index {idx} must be a dict with 'text'")
            cited = item.get("citations") or item.get("cited_ids")
            verified_entries.append(self.verify_claim(str(item["text"]), cited_ids=cited))
        return verified_entries


class AcademicResearchClient:
    """Stdlib HTTP client for arXiv, Crossref, OpenAlex, and PubMed E-utilities."""

    def __init__(
        self,
        ledger: VerifiedCitationLedger | None = None,
        arxiv_base_url: str = "https://export.arxiv.org/api/query",
        crossref_base_url: str = "https://api.crossref.org/works",
        openalex_base_url: str = "https://api.openalex.org/works",
        pubmed_base_url: str = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils",
        user_agent: str = "ExyNova-Research/1.0 (mailto:research@exynova.local)",
        timeout_s: float = 15.0,
    ) -> None:
        self.ledger = ledger if ledger is not None else VerifiedCitationLedger()
        self.arxiv_base_url = arxiv_base_url.rstrip("/")
        self.crossref_base_url = crossref_base_url.rstrip("/")
        self.openalex_base_url = openalex_base_url.rstrip("/")
        self.pubmed_base_url = pubmed_base_url.rstrip("/")
        self.user_agent = user_agent
        self.timeout_s = timeout_s

    def _http_get_text(self, url: str) -> str:
        req = urllib.request.Request(
            url,
            method="GET",
            headers={"User-Agent": self.user_agent, "Accept": "application/json, application/atom+xml, text/xml"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return resp.read().decode("utf-8")

    def search_arxiv(self, query: str, max_results: int = 5) -> list[AcademicRecord]:
        params = urllib.parse.urlencode({"search_query": f"all:{query}", "start": 0, "max_results": max_results})
        xml_text = self._http_get_text(f"{self.arxiv_base_url}?{params}")
        records = parse_arxiv_atom_xml(xml_text)
        self.ledger.register_many(records)
        return records

    def search_crossref(self, query: str, rows: int = 5) -> list[AcademicRecord]:
        params = urllib.parse.urlencode({"query": query, "rows": rows})
        payload = self._http_get_text(f"{self.crossref_base_url}?{params}")
        records = parse_crossref_works_json(payload)
        self.ledger.register_many(records)
        return records

    def search_openalex(self, query: str, per_page: int = 5) -> list[AcademicRecord]:
        params = urllib.parse.urlencode({"search": query, "per-page": per_page})
        payload = self._http_get_text(f"{self.openalex_base_url}?{params}")
        records = parse_openalex_works_json(payload)
        self.ledger.register_many(records)
        return records

    def search_pubmed(self, query: str, retmax: int = 5) -> list[AcademicRecord]:
        esearch_params = urllib.parse.urlencode(
            {"db": "pubmed", "term": query, "retmax": retmax, "retmode": "json"}
        )
        esearch_payload = self._http_get_text(f"{self.pubmed_base_url}/esearch.fcgi?{esearch_params}")
        pmids = parse_pubmed_esearch_json(esearch_payload)
        if not pmids:
            return []

        esummary_params = urllib.parse.urlencode(
            {"db": "pubmed", "id": ",".join(pmids), "retmode": "json"}
        )
        esummary_payload = self._http_get_text(f"{self.pubmed_base_url}/esummary.fcgi?{esummary_params}")
        records = parse_pubmed_esummary_json(esummary_payload)
        self.ledger.register_many(records)
        return records

    def search_all(self, query: str, limit_per_source: int = 3) -> dict[str, list[AcademicRecord]]:
        return {
            "arxiv": self.search_arxiv(query, max_results=limit_per_source),
            "crossref": self.search_crossref(query, rows=limit_per_source),
            "openalex": self.search_openalex(query, per_page=limit_per_source),
            "pubmed": self.search_pubmed(query, retmax=limit_per_source),
        }
