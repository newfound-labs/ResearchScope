"""Recognise arXiv identifiers in the values connectors already receive.

Connectors use these helpers to keep an arXiv ID they see in a source record
(Semantic Scholar ``externalIds.ArXiv``, a CVF listing's arXiv link, an
OpenAlex arXiv DOI or ``arxiv.org/pdf`` link) so dedup can link a preprint to
its published version by ID instead of by title.

Only new-style IDs (``YYMM.NNNNN``) are recognised, matching
``src.dedup.deduplicator``. The deduplicator's own ``_arxiv_id`` is separate
(issue #63 extends it); the two can share this module later.
"""

from __future__ import annotations

import re

_BARE_RE = re.compile(r"^(?:arxiv:)?(\d{4}\.\d{4,5})(?:v\d+)?$", re.IGNORECASE)
_URL_RE = re.compile(
    r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})(?:v\d+)?(?:\.pdf)?(?![\d.])",
    re.IGNORECASE,
)
_DOI_RE = re.compile(
    r"10\.48550/arxiv\.(\d{4}\.\d{4,5})(?:v\d+)?(?![\d.])", re.IGNORECASE
)


def bare_arxiv_id(value: object) -> str | None:
    """Bare ID for ``2503.21761``, ``2503.21761v2`` or ``arXiv:2503.21761``."""
    if not isinstance(value, str):
        return None
    m = _BARE_RE.match(value.strip())
    return m.group(1) if m else None


def arxiv_id_from_url(url: object) -> str | None:
    """Return the bare arXiv ID in an arxiv.org abs/pdf URL or arXiv DOI, else None."""
    if not isinstance(url, str) or not url:
        return None
    m = _URL_RE.search(url) or _DOI_RE.search(url)
    return m.group(1) if m else None


def arxiv_canonical_id(arxiv_id: str) -> str:
    """The ``canonical_id`` value used for a work that has an arXiv ID."""
    return f"arxiv:{arxiv_id}"
