"""Tests for preprint ↔ published version linking (issue #71).

All source records below are hand-made from the documented response shapes of
each source; none was fetched from a live API.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.connectors.cvf_connector import CVFConnector, _CVFListParser
from src.connectors.openalex_connector import _work_to_paper
from src.connectors.semantic_scholar_connector import SemanticScholarConnector
from src.dedup.deduplicator import Deduplicator
from src.dedup.versions import VERSION_KEYS, source_date
from src.normalization.arxiv_ids import arxiv_id_from_url, bare_arxiv_id
from src.normalization.schema import Paper
from src.pipeline import _carry_version_fields
from src.sitegen.generator import SiteGenerator

_SITE_DATA = Path(__file__).resolve().parent.parent / "site" / "data"
_NEW_FIELDS = {"versions", "first_seen", "accepted_at"}


# ── fixtures ──────────────────────────────────────────────────────────────────


def _arxiv(**kw) -> Paper:
    base = dict(
        id="arxiv:2503.21761v2",
        source="arxiv",
        source_type="preprint",
        title="Sparse Voxel Rasterization for Scenes",
        venue="arXiv",
        year=2025,
        published_date="2025-03-27",
        paper_url="https://arxiv.org/abs/2503.21761",
        abstract="We rasterize sparse voxels.",
        authors=["A. One", "B. Two"],
    )
    base.update(kw)
    return Paper(**base)


def _cvf(**kw) -> Paper:
    # Built the way CVFConnector._record_to_paper builds it: year from the
    # listing key, published_date the "<year>-01-01" placeholder.
    base = dict(
        id="cvf:Sun_Sparse_Voxel_CVPR_2025_paper.html",
        source="cvf",
        source_type="conference",
        title="Sparse Voxel Rasterization for Scenes",
        venue="CVPR",
        conference_rank="A*",
        year=2025,
        published_date="2025-01-01",
        paper_url="https://openaccess.thecvf.com/content/CVPR2025/html/Sun_Sparse_Voxel_CVPR_2025_paper.html",
        authors=["A. One", "B. Two"],
        canonical_id="arxiv:2503.21761",
    )
    base.update(kw)
    return Paper(**base)


def _roundtrip(papers: list[Paper]) -> list[Paper]:
    """Write and reload as the pipeline does between runs (JSON on disk)."""
    return [
        Paper.from_dict(d)
        for d in json.loads(json.dumps([p.to_dict() for p in papers]))
    ]


# ── linking instead of dropping ───────────────────────────────────────────────


@pytest.mark.parametrize("preprint_first", [True, False])
def test_preprint_and_published_version_are_linked_by_arxiv_id(
    preprint_first: bool,
) -> None:
    pair = [_arxiv(), _cvf()] if preprint_first else [_cvf(), _arxiv()]
    out = Deduplicator().deduplicate(pair)

    assert len(out) == 1
    paper = out[0]
    assert paper.id == _cvf().id  # published version is kept
    assert (
        paper.abstract == "We rasterize sparse voxels."
    )  # and filled from the preprint
    assert [v["id"] for v in paper.versions] == ["arxiv:2503.21761v2", _cvf().id]
    assert paper.versions[0] == {
        "id": "arxiv:2503.21761v2",
        "source": "arxiv",
        "source_type": "preprint",
        "venue": "arXiv",
        "year": 2025,
        "date": "2025-03-27",
        "url": "https://arxiv.org/abs/2503.21761",
    }
    assert paper.versions[1]["date"] == ""  # placeholder date is not used
    assert paper.first_seen == "2025-03-27"
    assert paper.accepted_at == "CVPR 2025"
    assert paper.canonical_id == "arxiv:2503.21761"


@pytest.mark.parametrize("conference_first", [True, False])
def test_title_match_links_versions_in_both_win_directions(
    conference_first: bool,
) -> None:
    acl = Paper(
        id="acl:2024.acl-long.1",
        source="acl_anthology",
        source_type="conference",
        title="A Study of Things",
        venue="ACL",
        conference_rank="A*",
        year=2024,
        published_date="2024-01-01",
        authors=["x", "y"],
        paper_url="https://aclanthology.org/2024.acl-long.1/",
    )
    s2 = Paper(
        id="s2:abc",
        source="semantic_scholar",
        source_type="conference",
        title="A Study of Things",
        venue="ACL",
        year=2024,
        published_date="2024-01-01",
        paper_url="https://doi.org/10.18653/V1/2024.ACL-LONG.1",
    )
    out = Deduplicator().deduplicate([acl, s2] if conference_first else [s2, acl])

    assert len(out) == 1
    assert sorted(v["id"] for v in out[0].versions) == ["acl:2024.acl-long.1", "s2:abc"]
    assert out[0].first_seen == ""  # neither source gives a date
    assert out[0].accepted_at == "ACL 2024"
    assert out[0].canonical_id == "doi:10.18653/v1/2024.acl-long.1"


def test_versions_are_oldest_first_and_unique() -> None:
    openalex_copy = Paper(
        id="openalex:W1",
        source="openalex",
        source_type="conference",
        title="Sparse Voxel Rasterization for Scenes",
        venue="CVPR",
        year=2025,
        published_date="2025-01-01",
        canonical_id="arxiv:2503.21761",
    )
    workshop = Paper(
        id="openreview:wk1",
        source="openreview",
        source_type="workshop",
        title="Sparse Voxel Rasterization for Scenes",
        venue="NeurIPS Workshop",
        year=2024,
        published_date="2024-12-10",
        canonical_id="arxiv:2503.21761",
    )
    out = Deduplicator().deduplicate(
        [_cvf(), openalex_copy, _arxiv(), _arxiv(), workshop]
    )

    assert len(out) == 1
    ids = [v["id"] for v in out[0].versions]
    # 2024 workshop, then the 2025 preprint before the 2025 peer-reviewed copies
    assert ids == ["openreview:wk1", "arxiv:2503.21761v2", _cvf().id, "openalex:W1"]
    assert len(ids) == len(set(ids))
    assert all(set(v) == set(VERSION_KEYS) for v in out[0].versions)
    assert out[0].first_seen == "2024-12-10"
    assert out[0].accepted_at == "NeurIPS Workshop 2024"


def test_single_paper_gets_no_versions_list() -> None:
    (paper,) = Deduplicator().deduplicate([_arxiv()])
    assert paper.versions == []
    assert paper.first_seen == "2025-03-27"
    assert paper.accepted_at == ""
    assert paper.canonical_id == "arxiv:2503.21761"

    (other,) = Deduplicator().deduplicate(
        [Paper(id="acl:x", title="Lonely", source="acl_anthology")]
    )
    assert other.canonical_id == "acl:x"


# ── persistence across runs ───────────────────────────────────────────────────


def test_first_seen_and_versions_survive_later_runs() -> None:
    run1 = _roundtrip(Deduplicator().deduplicate([_arxiv(), _cvf()]))

    # Run 2: the preprint has left the arXiv window, only a fresh CVF copy
    # (no version data of its own) is fetched next to the stored record.
    fresh = _cvf(canonical_id="")
    run2 = _roundtrip(Deduplicator().deduplicate([fresh] + run1))
    assert len(run2) == 1
    assert run2[0].first_seen == "2025-03-27"
    assert run2[0].accepted_at == "CVPR 2025"
    assert [v["id"] for v in run2[0].versions] == ["arxiv:2503.21761v2", _cvf().id]

    # Run 3: the preprint is fetched again; no duplicate entry appears.
    run3 = Deduplicator().deduplicate([_arxiv()] + run2)
    assert [v["id"] for v in run3[0].versions] == ["arxiv:2503.21761v2", _cvf().id]
    assert run3[0].first_seen == "2025-03-27"


def test_dedup_is_idempotent_on_its_output() -> None:
    once = Deduplicator().deduplicate([_arxiv(), _cvf()])
    twice = Deduplicator().deduplicate(_roundtrip(once))
    assert [p.to_dict() | {"fetched_at": ""} for p in twice] == [
        p.to_dict() | {"fetched_at": ""} for p in _roundtrip(once)
    ]


# ── dates and acceptance come only from the source ────────────────────────────


def test_accepted_at_empty_without_a_peer_reviewed_version() -> None:
    # arXiv preprint + an OpenAlex copy hosted on a repository (source_type preprint)
    oa_repo = Paper(
        id="openalex:W9",
        source="openalex",
        source_type="preprint",
        title="Sparse Voxel Rasterization for Scenes",
        venue="arXiv (Cornell University)",
        year=2025,
        published_date="2025-01-01",
        canonical_id="arxiv:2503.21761",
    )
    (paper,) = Deduplicator().deduplicate([_arxiv(), oa_repo])
    assert len(paper.versions) == 2
    assert paper.accepted_at == ""


def test_accepted_at_empty_when_source_gives_no_year() -> None:
    no_year = _cvf(year=0, published_date="")
    (paper,) = Deduplicator().deduplicate([_arxiv(), no_year])
    assert paper.accepted_at == ""


def test_conference_record_alone_gets_accepted_at_but_no_first_seen() -> None:
    (paper,) = Deduplicator().deduplicate([_cvf()])
    assert paper.accepted_at == "CVPR 2025"
    assert paper.first_seen == ""  # CVF gives only a year


@pytest.mark.parametrize(
    ("paper", "expected"),
    [
        (_arxiv(), "2025-03-27"),
        (
            _arxiv(published_date="2025-01-01", year=2025),
            "2025-01-01",
        ),  # arXiv dates are real
        (_arxiv(published_date=""), ""),
        (
            Paper(source="openreview", year=2025, published_date="2025-05-01"),
            "2025-05-01",
        ),
        (
            Paper(source="openreview", year=2025, published_date="2025-01-01"),
            "",
        ),  # fallback
        (_cvf(), ""),
        (Paper(source="semantic_scholar", year=2024, published_date="2024-06-03"), ""),
        (Paper(source="acl_anthology", year=2024, published_date="2024-01-01"), ""),
    ],
)
def test_source_date(paper: Paper, expected: str) -> None:
    assert source_date(paper) == expected


# ── old records ───────────────────────────────────────────────────────────────


def test_old_record_without_new_fields_loads_with_defaults() -> None:
    old = _cvf().to_dict()
    for key in _NEW_FIELDS:
        old.pop(key)
    paper = Paper.from_dict(old)
    assert paper.versions == [] and paper.first_seen == "" and paper.accepted_at == ""
    assert paper.title == old["title"]


def test_null_version_fields_load_with_defaults() -> None:
    paper = Paper.from_dict(
        {"id": "x", "versions": None, "first_seen": None, "accepted_at": None}
    )
    assert paper.versions == [] and paper.first_seen == "" and paper.accepted_at == ""


@pytest.mark.parametrize("name", ["papers.json", "conferences.json"])
def test_published_site_json_still_loads_and_dedups(name: str) -> None:
    path = _SITE_DATA / name
    if not path.exists():
        pytest.skip(f"{name} not checked out")
    raw = json.loads(path.read_text(encoding="utf-8"))
    papers = [Paper.from_dict(d) for d in raw]
    for d, p in zip(raw, papers):
        # every field the stored record had loads unchanged
        assert {k: v for k, v in p.to_dict().items() if k in d} == d
    Deduplicator().deduplicate(papers)


# ── site output ───────────────────────────────────────────────────────────────


def test_slim_keeps_canonical_id_and_versions_and_omits_empty_fields() -> None:
    (linked,) = Deduplicator().deduplicate([_arxiv(), _cvf()])
    d = SiteGenerator._slim(linked)
    assert d["canonical_id"] == "arxiv:2503.21761"
    assert len(d["versions"]) == 2
    assert d["first_seen"] == "2025-03-27" and d["accepted_at"] == "CVPR 2025"

    (single,) = Deduplicator().deduplicate(
        [Paper(id="acl:y", title="Alone", source="acl_anthology")]
    )
    d = SiteGenerator._slim(single)
    assert _NEW_FIELDS.isdisjoint(d)
    assert Paper.from_dict(d).versions == []


def test_railway_archive_rows_get_version_fields_from_json_db() -> None:
    (stored,) = _roundtrip(Deduplicator().deduplicate([_arxiv(), _cvf()]))
    # Railway rows carry only its column set, so the version fields are missing
    archive_row = Paper.from_dict(
        {"id": stored.id, "title": stored.title, "venue": "CVPR"}
    )
    other = Paper(id="cvf:other", title="Other")
    _carry_version_fields([archive_row, other], [stored])
    assert archive_row.versions == stored.versions
    assert archive_row.first_seen == "2025-03-27"
    assert archive_row.accepted_at == "CVPR 2025"
    assert archive_row.canonical_id == "arxiv:2503.21761"
    assert other.versions == [] and other.canonical_id == ""


# ── connectors keep the arXiv ID they see ─────────────────────────────────────


def test_semantic_scholar_keeps_external_arxiv_id() -> None:
    rec = {  # shape of a /graph/v1/paper/search/bulk "data" item
        "paperId": "649def34f8be52c8b66281af98ae884c09aef38b",
        "title": "Sparse Voxel Rasterization for Scenes",
        "abstract": None,
        "year": 2025,
        "venue": "AAAI",
        "authors": [{"name": "A. One"}],
        "externalIds": {"ArXiv": "2503.21761", "DOI": "10.1609/aaai.v39i1.1"},
        "openAccessPdf": None,
        "fieldsOfStudy": ["Computer Science"],
    }
    paper = SemanticScholarConnector()._record_to_paper(rec, "AAAI", "A*")
    assert paper.canonical_id == "arxiv:2503.21761"

    rec["externalIds"] = {"DOI": "10.1609/aaai.v39i1.1"}
    assert (
        SemanticScholarConnector()._record_to_paper(rec, "AAAI", "A*").canonical_id
        == ""
    )


def test_cvf_listing_arxiv_link_is_kept() -> None:
    parser = _CVFListParser()
    parser.feed("""
    <dl>
      <dt class="ptitle"><a href="/content/first.html">First Paper</a></dt>
      <dd><a>Ada Example</a></dd>
      <dd>[<a href="/content/CVPR2025/papers/first.pdf">pdf</a>]
          [<a href="http://arxiv.org/abs/2503.21761">arXiv</a>]
          <div class="link2">BibTeX</div></dd>
      <dt class="ptitle"><a href="/content/second.html">Second Paper</a></dt>
      <dd><a>Cy Example</a></dd>
      <dd>[<a href="/content/CVPR2025/papers/second.pdf">pdf</a>]</dd>
    </dl>
    """)
    papers = [
        CVFConnector._record_to_paper(r, "CVPR", "A*", 2025) for r in parser.papers
    ]
    assert [p.canonical_id for p in papers] == ["arxiv:2503.21761", ""]
    assert papers[0].pdf_url.endswith("/papers/first.pdf")
    assert papers[0].authors == ["Ada Example"]


@pytest.mark.parametrize(
    ("doi", "oa_url", "expected"),
    [
        ("https://doi.org/10.48550/arXiv.2401.00001", None, "arxiv:2401.00001"),
        (
            "https://doi.org/10.1109/cvpr.2025.1",
            "https://arxiv.org/pdf/2308.08747",
            "arxiv:2308.08747",
        ),
        ("https://doi.org/10.1109/cvpr.2025.1", "https://example.org/paper.pdf", ""),
        (None, None, ""),
    ],
)
def test_openalex_keeps_arxiv_id_from_doi_or_oa_url(doi, oa_url, expected) -> None:
    work = {  # shape of an OpenAlex /works result with the connector's select
        "id": "https://openalex.org/W1",
        "doi": doi,
        "title": "A Work",
        "type": "article",
        "publication_year": 2025,
        "cited_by_count": 0,
        "authorships": [],
        "concepts": [],
        "abstract_inverted_index": None,
        "primary_location": {"source": {"display_name": "CVPR", "type": "conference"}},
        "open_access": {"oa_url": oa_url},
    }
    assert _work_to_paper(work).canonical_id == expected


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://arxiv.org/abs/2401.00001v2", "2401.00001"),
        ("http://arxiv.org/abs/2503.21761", "2503.21761"),
        ("https://arxiv.org/pdf/2401.00001", "2401.00001"),
        ("https://arxiv.org/pdf/2401.00001v3.pdf", "2401.00001"),
        ("https://doi.org/10.48550/arXiv.2401.00001", "2401.00001"),
        ("https://doi.org/10.48550/ARXIV.2401.00001", "2401.00001"),
        ("https://doi.org/10.1109/cvpr.2025.00001", None),
        ("https://openreview.net/forum?id=abc", None),
        ("https://arxiv.org/abs/2401.000011", None),
        ("", None),
        (None, None),
    ],
)
def test_arxiv_id_from_url(url, expected) -> None:
    assert arxiv_id_from_url(url) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("2503.21761", "2503.21761"),
        ("2503.21761v4", "2503.21761"),
        ("arXiv:2503.21761", "2503.21761"),
        ("hep-th/9901001", None),
        ("", None),
        (None, None),
    ],
)
def test_bare_arxiv_id(value, expected) -> None:
    assert bare_arxiv_id(value) == expected
