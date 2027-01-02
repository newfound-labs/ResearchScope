"""Deduplication logic for Paper objects.

Two-pass strategy:
  1. Exact arXiv-ID match  — most conference papers also appear on arXiv;
     S2 returns the arXiv ID via externalIds / paper_url, so this catches the
     most common conference↔preprint duplicate cheaply and reliably.
  2. Title Jaccard similarity — catches remaining near-duplicates where no
     shared arXiv ID exists (e.g. two conference versions, or an ACL paper
     that was never on arXiv).
     Optionally (``config/dedup.yaml``, ``method: embedding``) the title check
     is replaced by cosine similarity of sentence embeddings; see
     ``src/dedup/semantic.py``. Off by default, with Jaccard as the fallback.

When two papers are merged we keep the one with the richer metadata, but
always prefer a non-arXiv venue/rank when merging an arXiv preprint with
its accepted conference version.
"""
from __future__ import annotations

import logging
import re
import unicodedata
from collections import defaultdict

from src.dedup.semantic import (
    DedupConfig,
    EmbeddingMatcher,
    Encoder,
    load_sentence_transformer,
)
from src.normalization.schema import Paper

log = logging.getLogger(__name__)

# ── Helpers ───────────────────────────────────────────────────────────────────

def _normalise_title(title: str) -> str:
    title = unicodedata.normalize("NFKC", title).lower()
    title = re.sub(r"[^\w\s]", " ", title)
    return re.sub(r"\s+", " ", title).strip()


_ARXIV_BARE_ID = r"(?:\d{4}\.\d{4,5}|[a-z-]+(?:\.[a-z-]+)?/\d{7})"
_ARXIV_URL_RE = re.compile(
    rf"(?:(?:^|://|\.)arxiv\.org/(?:abs|pdf)/"
    rf"|(?:^|://|\.)doi\.org/10\.48550/arxiv\.)"
    rf"({_ARXIV_BARE_ID})(?:v\d+)?(?:\.pdf)?/?(?:[?#].*)?$",
    re.IGNORECASE,
)
_ARXIV_ID_RE = re.compile(rf"^arxiv:({_ARXIV_BARE_ID})(?:v\d+)?$", re.IGNORECASE)


def _arxiv_id(paper: Paper) -> str | None:
    """Extract a bare arXiv ID (e.g. '2501.12345') from a paper, if available."""
    # arXiv-sourced papers: id = "arxiv:2501.12345v2"
    m = _ARXIV_ID_RE.match(paper.id)
    if m:
        return m.group(1).lower()
    # S2/OpenAlex/conference papers whose paper_url or pdf_url points to arXiv
    for url in (paper.paper_url, paper.pdf_url):
        if not url:
            continue
        m = _ARXIV_URL_RE.search(url.strip())
        if m:
            return m.group(1).lower()
    return None


def _completeness(paper: Paper) -> int:
    """Score how much useful metadata a paper has (higher = keep this one)."""
    score = 0
    for value in (paper.abstract, paper.pdf_url, paper.summary, paper.why_it_matters):
        if value:
            score += 1
    score += len(paper.authors)
    score += len(paper.tags)
    score += len(paper.limitations)
    score += len(paper.future_work)
    if paper.citations:
        score += 1
    # Prefer accepted conference version over bare arXiv preprint
    if paper.venue and paper.venue.lower() not in ("arxiv", ""):
        score += 5
    if paper.conference_rank:
        score += 3
    return score


def _similarity(wa: set[str], wb: set[str]) -> float:
    if not wa or not wb:
        return 0.0
    shared = len(wa & wb)
    return shared / (len(wa) + len(wb) - shared)


def _merge(winner: Paper, loser: Paper) -> Paper:
    """Fill missing fields in winner from loser where winner is empty."""
    if not winner.abstract and loser.abstract:
        winner.abstract = loser.abstract
    if not winner.pdf_url and loser.pdf_url:
        winner.pdf_url = loser.pdf_url
    if not winner.affiliations_raw and loser.affiliations_raw:
        winner.affiliations_raw = loser.affiliations_raw
    if not winner.citations and loser.citations:
        winner.citations = loser.citations
    return winner


# ── Deduplicator ──────────────────────────────────────────────────────────────

class Deduplicator:
    """Remove duplicate / near-duplicate papers from a list."""

    def __init__(
        self, threshold: float = 0.85, matcher: EmbeddingMatcher | None = None
    ) -> None:
        self.threshold = threshold
        # None = title Jaccard in pass 2 (default); else cosine via the matcher
        self.matcher = matcher

    @classmethod
    def from_config(
        cls, cfg: DedupConfig | None = None, encoder: Encoder | None = None
    ) -> Deduplicator:
        """Build from ``config/dedup.yaml`` settings, falling back to Jaccard.

        With ``method: jaccard`` (the default) this equals ``Deduplicator()``.
        With ``method: embedding`` the injected ``encoder`` is used, or the
        configured sentence-transformers model is loaded; if that fails the
        deduplicator logs once and uses Jaccard.
        """
        cfg = cfg or DedupConfig()
        if cfg.method != "embedding":
            return cls(cfg.jaccard_threshold)
        if encoder is None:
            encoder = load_sentence_transformer(cfg.model, cfg.batch_size)
        if encoder is None:
            return cls(cfg.jaccard_threshold)
        return cls(cfg.jaccard_threshold, EmbeddingMatcher.from_config(cfg, encoder))

    def _prepared_matcher(self, papers: list[Paper]) -> EmbeddingMatcher | None:
        """Embed ``papers`` for pass 2; on any encoder failure, use Jaccard."""
        if self.matcher is None:
            return None
        try:
            self.matcher.prepare(papers)
        except Exception as exc:  # noqa: BLE001 - dedup must not fail the run
            log.warning("[dedup] embedding failed (%s); using Jaccard", exc)
            return None
        return self.matcher

    def deduplicate(self, papers: list[Paper]) -> list[Paper]:
        # ── Pass 1: exact arXiv-ID match ──────────────────────────────────────
        arxiv_index: dict[str, int] = {}   # arXiv ID → index in `result`
        result: list[Paper] = []

        for paper in papers:
            aid = _arxiv_id(paper)
            if aid and aid in arxiv_index:
                existing = result[arxiv_index[aid]]
                if _completeness(paper) > _completeness(existing):
                    result[arxiv_index[aid]] = _merge(paper, existing)
                else:
                    _merge(existing, paper)
                continue

            idx = len(result)
            result.append(paper)
            if aid:
                arxiv_index[aid] = idx

        # ── Pass 2: title Jaccard similarity via bigram inverted index ────────
        # O(n²) linear scan is too slow at >10k papers.  Instead, build an
        # inverted index: title-bigram → [kept paper indices].  For each new
        # paper we only compare against kept papers that share ≥1 bigram with
        # it — typically ≪1% of the corpus, giving near-O(n) performance.
        terms: list[set[str]] = []
        matcher = self._prepared_matcher(result)

        # bigram → list of indices already in `kept`
        bigram_idx: dict[tuple[str, str], list[int]] = defaultdict(list)
        kept: list[int] = []

        for i in range(len(result)):
            words = _normalise_title(result[i].title).split()
            terms.append(set(words))
            # Build bigrams; fall back to unigrams for very short titles
            bigrams: list[tuple[str, str]] = (
                [(words[k], words[k + 1]) for k in range(len(words) - 1)]
                if len(words) >= 2
                else [(w, "") for w in words]
            )

            # Gather candidate kept-paper indices sharing ≥1 bigram
            candidates: set[int] = set()
            for bg in bigrams:
                candidates.update(bigram_idx.get(bg, []))

            # Check Jaccard only against candidates
            best_match: int | None = None
            if matcher is not None:
                best_match = matcher.best_match(i, candidates)
            else:
                for j in candidates:
                    if _similarity(terms[i], terms[j]) >= self.threshold:
                        best_match = j
                        break

            if best_match is None:
                kept.append(i)
                if matcher is not None:
                    matcher.keep(i)
                for bg in set(bigrams):
                    bigram_idx[bg].append(i)
            else:
                existing = result[best_match]
                if _completeness(result[i]) > _completeness(existing):
                    result[best_match] = _merge(result[i], existing)
                else:
                    result[best_match] = _merge(existing, result[i])

        return [result[i] for i in kept]
