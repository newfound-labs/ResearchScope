"""Link the versions of one paper that dedup merges (issue #71).

When the deduplicator merges two records of the same work (an arXiv preprint
and its conference version, or two copies from different sources), the loser
used to be thrown away. ``link_versions`` keeps it as an entry in the winner's
``versions`` list, and ``finalise_versions`` fills ``first_seen``,
``accepted_at`` and ``canonical_id`` on every paper dedup returns.

Dates are only taken from data a source gives. Most connectors know only the
year and store ``published_date`` as ``"<year>-01-01"``; that placeholder is
never used as a date. ``accepted_at`` is never guessed: it is the venue and
year of a version that came from a peer-reviewed listing, or empty.
"""

from __future__ import annotations

import re
from typing import Any

from src.normalization.arxiv_ids import (
    arxiv_canonical_id,
    arxiv_id_from_url,
    bare_arxiv_id,
)
from src.normalization.schema import Paper

# Sources whose published_date is a real date from the source record:
# arXiv (submission date of v1) and OpenReview (pdate / odate / cdate). The
# OpenReview connector falls back to "<year>-01-01" when the note has no
# timestamp, so that value is treated as a placeholder for it too.
_DATED_SOURCES = {"arxiv", "openreview"}
_PEER_REVIEWED_TYPES = {"conference", "journal", "workshop"}
_NON_VENUES = {"", "arxiv", "unknown"}
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_DOI_URL_RE = re.compile(r"doi\.org/(10\.\d{4,9}/\S+)$", re.IGNORECASE)

VERSION_KEYS = ("id", "source", "source_type", "venue", "year", "date", "url")


def source_date(paper: Paper) -> str:
    """The date the source gave (YYYY-MM-DD), or "" when it gave only a year."""
    date = (paper.published_date or "")[:10]
    if paper.source not in _DATED_SOURCES or not _ISO_DATE_RE.match(date):
        return ""
    if paper.source != "arxiv" and paper.year and date == f"{paper.year}-01-01":
        return ""
    return date


def version_entry(paper: Paper) -> dict[str, Any]:
    """One ``versions`` entry describing this source record."""
    try:
        year = int(paper.year or 0)
    except (TypeError, ValueError):
        year = 0
    return {
        "id": paper.id,
        "source": paper.source,
        "source_type": paper.source_type,
        "venue": paper.venue,
        "year": year,
        "date": source_date(paper),
        "url": paper.paper_url,
    }


def is_peer_reviewed(entry: dict[str, Any]) -> bool:
    """True for a version that came from a conference, journal or workshop listing."""
    venue = str(entry.get("venue") or "").strip().lower()
    return entry.get("source_type") in _PEER_REVIEWED_TYPES and venue not in _NON_VENUES


def _sort_key(entry: dict[str, Any]) -> tuple:
    # Oldest first by year; within a year the preprint comes before the
    # peer-reviewed version; then by exact date where one is known.
    return (
        entry.get("year") or 9999,
        1 if is_peer_reviewed(entry) else 0,
        entry.get("date") or "9999-99-99",
        str(entry.get("id") or ""),
    )


def canonical_arxiv_id(paper: Paper) -> str | None:
    """The arXiv ID recorded in ``canonical_id`` (by a connector or an earlier run)."""
    cid = paper.canonical_id or ""
    return bare_arxiv_id(cid) if cid.lower().startswith("arxiv:") else None


def note_arxiv_id(paper: Paper, arxiv_id: str | None) -> None:
    """Record an arXiv ID found by dedup as the paper's canonical_id."""
    if arxiv_id and not (paper.canonical_id or "").lower().startswith("arxiv:"):
        paper.canonical_id = arxiv_canonical_id(arxiv_id)


def _own_canonical(paper: Paper) -> str:
    """canonical_id if set, else one derived from a DOI paper_url, else ""."""
    if paper.canonical_id:
        return paper.canonical_id
    m = _DOI_URL_RE.search(paper.paper_url or "")
    if not m:
        return ""
    aid = arxiv_id_from_url(m.group(0))
    return arxiv_canonical_id(aid) if aid else f"doi:{m.group(1).lower()}"


def _rank(cid: str) -> int:
    low = cid.lower()
    return 0 if low.startswith("arxiv:") else 1 if low.startswith("doi:") else 2


def _entries(paper: Paper) -> list[dict[str, Any]]:
    """The paper's versions, with its own entry refreshed from its current fields."""
    own = version_entry(paper)
    out = [
        dict(e)
        for e in paper.versions
        if isinstance(e, dict) and e.get("id") != paper.id
    ]
    return [own, *out]


def _union(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge entries by id: keep the first, fill its empty fields from later ones."""
    by_id: dict[str, dict[str, Any]] = {}
    for e in entries:
        key = str(e.get("id") or "")
        if key in by_id:
            kept = by_id[key]
            for k in VERSION_KEYS:
                if not kept.get(k) and e.get(k):
                    kept[k] = e[k]
        else:
            by_id[key] = {k: e.get(k, 0 if k == "year" else "") for k in VERSION_KEYS}
    return sorted(by_id.values(), key=_sort_key)


def _earliest_date(*dates: str) -> str:
    real = [d for d in dates if d and _ISO_DATE_RE.match(d)]
    return min(real) if real else ""


def link_versions(winner: Paper, loser: Paper) -> None:
    """Keep ``loser`` as a version of ``winner`` instead of discarding it."""
    entries = _union(_entries(winner) + _entries(loser))
    winner.versions = entries
    winner.first_seen = _earliest_date(
        winner.first_seen, loser.first_seen, *(e["date"] for e in entries)
    )
    if not winner.accepted_at:
        winner.accepted_at = loser.accepted_at
    wc, lc = _own_canonical(winner), _own_canonical(loser)
    if lc and (not wc or _rank(lc) < _rank(wc)):
        winner.canonical_id = lc
    elif wc:
        winner.canonical_id = wc


def _accepted_at(entries: list[dict[str, Any]]) -> str:
    reviewed = [e for e in entries if is_peer_reviewed(e) and e.get("year")]
    if not reviewed:
        return ""
    first = min(reviewed, key=_sort_key)
    venue, year = str(first["venue"]).strip(), str(first["year"])
    return venue if venue.endswith(year) else f"{venue} {year}"


def finalise_versions(paper: Paper) -> Paper:
    """Fill versions, first_seen, accepted_at and canonical_id after dedup."""
    entries = _union(_entries(paper))
    paper.versions = entries if len(entries) >= 2 else []
    paper.first_seen = _earliest_date(paper.first_seen, *(e["date"] for e in entries))
    paper.accepted_at = _accepted_at(entries) or paper.accepted_at
    paper.canonical_id = _own_canonical(paper) or paper.id
    return paper
