"""Tests for Deduplicator."""
from __future__ import annotations

import pytest

from src.dedup.deduplicator import Deduplicator, _arxiv_id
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


class TestArxivIdExtraction:
    @pytest.mark.parametrize(
        ("pid", "paper_url", "pdf_url", "expected"),
        [
            # Existing forms: arxiv: prefix and /abs/ URL
            ("arxiv:2401.00001v2", "", "", "2401.00001"),
            ("arxiv:2401.00001", "", "", "2401.00001"),
            ("arxiv:hep-th/9901001v2", "", "", "hep-th/9901001"),
            ("arxiv:math.GT/0309136v1", "", "", "math.gt/0309136"),
            ("oa:1", "https://arxiv.org/abs/2401.00001v2", "", "2401.00001"),
            ("oa:1", "https://arxiv.org/abs/2401.00001", "", "2401.00001"),
            ("oa:1", "https://arxiv.org/abs/math.GT/0309136v1", "", "math.gt/0309136"),
            # /pdf/ URLs in paper_url
            ("oa:1", "https://arxiv.org/pdf/2401.00001", "", "2401.00001"),
            ("oa:1", "https://arxiv.org/pdf/2401.00001.pdf", "", "2401.00001"),
            ("oa:1", "https://arxiv.org/pdf/2401.00001v2", "", "2401.00001"),
            ("oa:1", "https://arxiv.org/pdf/2401.00001v2.pdf", "", "2401.00001"),
            ("oa:1", "https://arxiv.org/pdf/hep-th/9901001", "", "hep-th/9901001"),
            (
                "oa:1",
                "https://arxiv.org/pdf/hep-th/9901001v2.pdf",
                "",
                "hep-th/9901001",
            ),
            ("oa:1", "https://arxiv.org/pdf/2301.12345.pdf?raw=1", "", "2301.12345"),
            # arXiv DOIs (case-insensitive)
            ("oa:1", "https://doi.org/10.48550/arXiv.2401.00001", "", "2401.00001"),
            ("oa:1", "https://doi.org/10.48550/arxiv.2401.00001v3", "", "2401.00001"),
            ("oa:1", "http://dx.doi.org/10.48550/ARXIV.2401.00001", "", "2401.00001"),
            (
                "oa:1",
                "https://doi.org/10.48550/arXiv.hep-th/9901001",
                "",
                "hep-th/9901001",
            ),
            # pdf_url fallback after id and paper_url
            (
                "oa:1",
                "https://doi.org/10.1145/1234567.1234568",
                "https://arxiv.org/pdf/2308.08747",
                "2308.08747",
            ),
            ("oa:1", "", "https://arxiv.org/pdf/2308.08747v2.pdf", "2308.08747"),
            (
                "oa:1",
                "https://openreview.net/forum?id=abc",
                "https://arxiv.org/pdf/hep-th/9901001.pdf",
                "hep-th/9901001",
            ),
            # Precedence: id > paper_url > pdf_url
            (
                "arxiv:2401.00001v1",
                "https://arxiv.org/pdf/2401.00002.pdf",
                "https://arxiv.org/pdf/2401.00003.pdf",
                "2401.00001",
            ),
            (
                "oa:1",
                "https://doi.org/10.48550/arXiv.2401.00002",
                "https://arxiv.org/pdf/2401.00003.pdf",
                "2401.00002",
            ),
            # Non-arXiv and invalid forms must return None
            ("oa:1", "https://doi.org/10.1145/1234567.1234568", "", None),
            ("oa:1", "https://doi.org/10.1000/182", "", None),
            ("oa:1", "https://openreview.net/forum?id=abcdef", "", None),
            ("oa:1", "https://aclanthology.org/2024.acl-long.1.pdf", "", None),
            ("oa:1", "https://example.org/pdf/2401.00001.pdf", "", None),
            ("oa:1", "https://notarxiv.org/abs/2401.00001", "", None),
            ("oa:1", "https://notdoi.org/10.48550/arXiv.2401.00001", "", None),
            ("oa:1", "https://arxiv.org/abs/not-an-id", "", None),
            ("oa:1", "https://arxiv.org/pdf/2401.000012", "", None),
            ("arxiv:2401.00001foo", "", "", None),
            ("oa:1", "", "", None),
        ],
    )
    def test_arxiv_id_forms(
        self, pid: str, paper_url: str, pdf_url: str, expected: str | None
    ) -> None:
        paper = Paper(id=pid, title="Some Title", paper_url=paper_url, pdf_url=pdf_url)
        assert _arxiv_id(paper) == expected


class TestDeduplicatorPass1ArxivId:
    def setup_method(self) -> None:
        self.dedup = Deduplicator(threshold=0.85)

    @pytest.mark.parametrize(
        ("arxiv_id", "paper_url", "pdf_url"),
        [
            ("arxiv:2401.00001v2", "https://arxiv.org/pdf/2401.00001.pdf", ""),
            ("arxiv:2401.00001v2", "https://arxiv.org/pdf/2401.00001v2", ""),
            ("arxiv:2401.00001v2", "https://doi.org/10.48550/arXiv.2401.00001", ""),
            (
                "arxiv:2308.08747v1",
                "https://doi.org/10.1145/1234567.1234568",
                "https://arxiv.org/pdf/2308.08747",
            ),
            (
                "arxiv:hep-th/9901001v1",
                "https://doi.org/10.1000/182",
                "https://arxiv.org/pdf/hep-th/9901001v2.pdf",
            ),
            (
                "arxiv:math.GT/0309136v1",
                "https://doi.org/10.48550/arxiv.math.gt/0309136",
                "",
            ),
        ],
    )
    @pytest.mark.parametrize("published_first", [False, True])
    def test_openalex_merges_with_arxiv_by_id_and_keeps_published(
        self,
        arxiv_id: str,
        paper_url: str,
        pdf_url: str,
        published_first: bool,
    ) -> None:
        """Distinct titles prove pass 1 merges by ID and keeps the published venue."""
        preprint = Paper(
            id=arxiv_id,
            source="arxiv",
            title="Preprint Alpha Beta Gamma",
            abstract="Preprint abstract.",
            venue="arXiv",
            pdf_url="https://arxiv.org/pdf/fallback.pdf",
        )
        published = Paper(
            id="openalex:W12345",
            source="openalex",
            title="Completely Different Published Title",
            venue="NeurIPS",
            conference_rank="A*",
            paper_url=paper_url,
            pdf_url=pdf_url,
            citations=42,
        )
        papers = [published, preprint] if published_first else [preprint, published]

        (kept,) = self.dedup.deduplicate(papers)

        assert kept.id == "openalex:W12345"
        assert kept.venue == "NeurIPS"
        assert kept.abstract == "Preprint abstract."
        assert kept.citations == 42

    def test_non_arxiv_urls_with_different_titles_do_not_merge(self) -> None:
        p1 = Paper(
            id="openalex:W1",
            source="openalex",
            title="First Unrelated Paper About Vision",
            paper_url="https://doi.org/10.1145/1234567.1234568",
            pdf_url="https://example.org/paper1.pdf",
        )
        p2 = Paper(
            id="openalex:W2",
            source="openalex",
            title="Second Unrelated Paper About Audio",
            paper_url="https://doi.org/10.1000/182",
            pdf_url="https://notarxiv.org/pdf/2401.00001.pdf",
        )

        result = self.dedup.deduplicate([p1, p2])

        assert len(result) == 2
