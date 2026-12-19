"""Tests for Deduplicator."""
from __future__ import annotations

import pytest

from src.dedup.deduplicator import Deduplicator
from src.normalization.schema import Paper


def _paper(title: str, pid: str = "", abstract: str = "") -> Paper:
    return Paper(id=pid or title[:8], title=title, abstract=abstract)


class TestDeduplicator:
    def setup_method(self):
        self.dedup = Deduplicator(threshold=0.85)

    def test_exact_title_match(self):
        p1 = _paper("Attention Is All You Need", "p1")
        p2 = _paper("Attention Is All You Need", "p2")
        result = self.dedup.deduplicate([p1, p2])
        assert len(result) == 1

    def test_similar_title_deduped(self):
        p1 = _paper("Attention Is All You Need Revisited", "p1")
        p2 = _paper("Attention Is All You Need Revisited", "p2")
        result = self.dedup.deduplicate([p1, p2])
        assert len(result) == 1

    def test_different_titles_not_deduped(self):
        p1 = _paper("BERT: Pre-training of Deep Bidirectional Transformers", "p1")
        p2 = _paper("GPT-3: Language Models are Few-Shot Learners", "p2")
        result = self.dedup.deduplicate([p1, p2])
        assert len(result) == 2

    def test_prefers_more_complete_paper(self):
        p1 = _paper("Shared Title", "p1", abstract="")
        p2 = _paper("Shared Title", "p2", abstract="A full abstract here.")
        result = self.dedup.deduplicate([p1, p2])
        assert len(result) == 1
        assert result[0].id == "p2"

    @pytest.mark.parametrize("conference_first", [True, False])
    def test_title_match_merges_missing_metadata(self, conference_first: bool) -> None:
        """Keep the conference record and fill its gaps in either input order."""
        acl = Paper(id="acl:1", title="Shared Title", venue="ACL")
        duplicate = Paper(
            id="s2:2",
            title="Shared Title",
            abstract="A full abstract.",
            pdf_url="https://example.org/paper.pdf",
            affiliations_raw=["Example University"],
            citations=12,
        )
        papers = [acl, duplicate] if conference_first else [duplicate, acl]

        (kept,) = self.dedup.deduplicate(papers)

        assert kept.id == "acl:1"
        assert kept.abstract == duplicate.abstract
        assert kept.pdf_url == duplicate.pdf_url
        assert kept.affiliations_raw == duplicate.affiliations_raw
        assert kept.citations == duplicate.citations

    def test_title_match_keeps_first_values_on_tie(self) -> None:
        """An equally complete duplicate can fill gaps without replacing values."""
        first = Paper(id="p1", title="Shared Title", abstract="Original", citations=5)
        second = Paper(id="p2", title="Shared Title", abstract="Other", pdf_url="p.pdf")

        (kept,) = self.dedup.deduplicate([first, second])

        assert kept.id == "p1"
        assert kept.abstract == "Original"
        assert kept.pdf_url == "p.pdf"

    def test_empty_list(self):
        assert self.dedup.deduplicate([]) == []

    def test_single_paper(self, sample_paper):
        result = self.dedup.deduplicate([sample_paper])
        assert len(result) == 1
