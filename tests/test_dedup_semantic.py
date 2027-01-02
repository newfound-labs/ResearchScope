"""Tests for the optional embedding matcher in dedup pass 2 (issue #70).

No model is downloaded: every test injects a deterministic fake encoder, or makes
the sentence-transformers import fail on purpose.
"""

from __future__ import annotations

import logging
import re
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from src.dedup.deduplicator import Deduplicator
from src.dedup.semantic import (
    DedupConfig,
    EmbeddingCache,
    EmbeddingMatcher,
    load_dedup_config,
    load_sentence_transformer,
)
from src.normalization.schema import Paper

REPO_CONFIG = Path(__file__).resolve().parents[1] / "config" / "dedup.yaml"

# ── Fake encoder ──────────────────────────────────────────────────────────────
# Maps known words to "concepts" and returns a presence vector over concepts, so
# paraphrases that use different words for the same concepts get cosine 1.0.

_CONCEPTS = {
    "lora": "peft",
    "low": "peft",
    "rank": "peft",
    "adapters": "peft",
    "adaptation": "peft",
    "fine": "peft",
    "tuning": "peft",
    "finetuning": "peft",
    "llm": "llm",
    "llms": "llm",
    "language": "llm",
    "large": "llm",
    "bert": "bert",
    "masked": "bert",
    "pretraining": "bert",
    "editorial": "editorial",
    "introduction": "editorial",
    "graphs": "graph",
    "graph": "graph",
    "proteins": "protein",
    "protein": "protein",
    "speech": "speech",
    "audio": "speech",
}
_AXES = sorted(set(_CONCEPTS.values()))


class FakeEncoder:
    """Deterministic concept-presence encoder that records what it was asked."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def __call__(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        out = []
        for t in texts:
            found = {
                _CONCEPTS[w] for w in re.findall(r"[a-z]+", t.lower()) if w in _CONCEPTS
            }
            out.append([1.0 if a in found else 0.0 for a in _AXES])
        return out


def _matcher(encoder=None, **kw) -> EmbeddingMatcher:
    return EmbeddingMatcher(encoder or FakeEncoder(), kw.pop("threshold", 0.9), **kw)


def _ids(papers: list[Paper]) -> list[str]:
    return [p.id for p in papers]


# Paraphrased / retitled versions of one paper: no shared title bigram, so
# title Jaccard never even compares them.
def _paraphrase_pair() -> list[Paper]:
    return [
        Paper(
            id="arxiv:2301.00001",
            title="Low-Rank Adapters for Large Language Models",
            abstract="We fine-tune LLMs cheaply.",
            authors=["Ana Silva", "B. Ng"],
            year=2023,
            venue="arXiv",
        ),
        Paper(
            id="acl:2024.1",
            title="LoRA: Cheap Finetuning of LLMs",
            abstract="Low rank adaptation of large language models.",
            authors=["Ana Silva"],
            year=2024,
            venue="ACL",
        ),
    ]


# ── Fixture set for "flag off = identical to main" ────────────────────────────


def _fixture_corpus() -> list[Paper]:
    """Mixed corpus: arXiv-ID dups, exact and near title dups, ties, distinct papers."""
    papers = [
        Paper(
            id="arxiv:2401.00001v1",
            title="Attention Is All You Need Revisited",
            authors=["A. Smith"],
            year=2024,
            venue="arXiv",
        ),
        Paper(
            id="s2:1",
            title="Attention is all you need, revisited!",
            paper_url="https://arxiv.org/abs/2401.00001",
            abstract="Abs.",
            authors=["A. Smith"],
            year=2024,
            venue="NeurIPS",
            conference_rank="A*",
        ),
        Paper(id="acl:1", title="Shared Title For Two Records", venue="ACL"),
        Paper(
            id="oa:1",
            title="Shared Title For Two Records",
            abstract="x",
            pdf_url="p.pdf",
            citations=3,
        ),
        Paper(
            id="p1",
            title="Graph Neural Networks for Molecules",
            abstract="Original",
            citations=5,
        ),
        Paper(
            id="p2",
            title="Graph Neural Networks for Molecules",
            abstract="Other",
            pdf_url="q.pdf",
        ),
        Paper(id="p3", title="Graph Neural Networks for Proteins"),
        *_paraphrase_pair(),
        Paper(id="ed1", title="Editorial", abstract="On graphs."),
        Paper(id="ed2", title="Editorial", abstract="On proteins."),
        Paper(
            id="x1",
            title="A Survey of Speech Recognition",
            authors=["Ana Silva"],
            year=2024,
        ),
        Paper(id="x2", title="", abstract=""),
        Paper(id="x3", title="", abstract=""),
        Paper(id="arxiv:2402.00002", title="Masked Pretraining at Scale v1"),
        Paper(id="arxiv:2402.00002v3", title="Masked Pretraining at Scale"),
    ]
    for p in papers:
        p.fetched_at = (
            "2026-01-01T00:00:00+00:00"  # default is now(); fix it to compare
        )
    return papers


# Output of src/dedup/deduplicator.py at main (ae0d4fa) on _fixture_corpus(),
# recorded before this change.
_MAIN_KEPT_IDS = [
    "s2:1",
    "acl:1",
    "p1",
    "p3",
    "arxiv:2301.00001",
    "acl:2024.1",
    "ed1",
    "x1",
    "x2",
    "x3",
    "arxiv:2402.00002",
]


class TestFlagOff:
    def test_repo_config_defaults_to_jaccard(self):
        cfg = load_dedup_config(REPO_CONFIG)
        assert cfg.method == "jaccard"
        assert cfg.jaccard_threshold == 0.85

    def test_missing_config_file_gives_defaults(self, tmp_path):
        assert load_dedup_config(tmp_path / "nope.yaml") == DedupConfig()

    @pytest.mark.parametrize(
        "make",
        [
            lambda: Deduplicator(),
            lambda: Deduplicator.from_config(),
            lambda: Deduplicator.from_config(load_dedup_config(REPO_CONFIG)),
            # flag off: an encoder, even if passed, is never used
            lambda: Deduplicator.from_config(DedupConfig(), encoder=FakeEncoder()),
        ],
    )
    def test_output_identical_to_main(self, make):
        dedup = make()
        assert dedup.matcher is None
        out = dedup.deduplicate(_fixture_corpus())
        assert _ids(out) == _MAIN_KEPT_IDS
        ref = Deduplicator().deduplicate(_fixture_corpus())
        assert [p.to_dict() for p in out] == [p.to_dict() for p in ref]

    def test_unknown_method_is_treated_as_jaccard(self, tmp_path, caplog):
        cfg_file = tmp_path / "dedup.yaml"
        cfg_file.write_text("dedup:\n  method: embeddings\n")
        with caplog.at_level(logging.WARNING):
            cfg = load_dedup_config(cfg_file)
        assert cfg.method == "jaccard"
        assert "unknown method" in caplog.text

    def test_jaccard_threshold_from_config(self, tmp_path):
        cfg_file = tmp_path / "dedup.yaml"
        cfg_file.write_text("dedup:\n  jaccard_threshold: 0.5\n")
        dedup = Deduplicator.from_config(load_dedup_config(cfg_file))
        assert dedup.threshold == 0.5
        p1 = Paper(id="a", title="Graph Neural Networks for Molecules")
        p2 = Paper(id="b", title="Graph Neural Networks for Proteins")
        assert len(dedup.deduplicate([p1, p2])) == 1
        assert len(Deduplicator().deduplicate([p1, p2])) == 2


class TestEmbeddingMethod:
    def test_paraphrase_merges_with_embeddings_not_jaccard(self):
        assert len(Deduplicator().deduplicate(_paraphrase_pair())) == 2
        (kept,) = Deduplicator(matcher=_matcher()).deduplicate(_paraphrase_pair())
        assert kept.id == "acl:2024.1"  # conference version wins as in Jaccard path

    def test_unrelated_same_author_pair_stays_apart(self):
        papers = [
            _paraphrase_pair()[0],
            Paper(
                id="x1",
                title="A Survey of Speech Recognition",
                abstract="Audio models.",
                authors=["Ana Silva"],
                year=2023,
            ),
        ]
        assert len(Deduplicator(matcher=_matcher()).deduplicate(papers)) == 2

    def test_near_identical_title_negative_stays_apart(self):
        papers = [
            Paper(id="ed1", title="Editorial", abstract="On graphs."),
            Paper(id="ed2", title="Editorial", abstract="On proteins."),
        ]
        assert len(Deduplicator().deduplicate(papers)) == 1  # Jaccard merges
        out = Deduplicator(matcher=_matcher()).deduplicate(papers)
        assert _ids(out) == ["ed1", "ed2"]  # cosine 0.5

    def test_arxiv_pass_still_runs_first(self):
        enc = FakeEncoder()
        papers = [
            Paper(id="arxiv:2402.00002", title="Speech"),
            Paper(id="arxiv:2402.00002v3", title="Proteins"),
        ]
        out = Deduplicator(matcher=_matcher(enc)).deduplicate(papers)
        assert len(out) == 1
        assert len(enc.calls[0]) == 1  # only the survivor of pass 1 is embedded

    def test_threshold_is_configurable(self, tmp_path):
        # cosine of these two is 1/sqrt(2) ~ 0.707 under the fake encoder
        papers = [
            Paper(id="a", title="Graph", authors=["Lee"], year=2020),
            Paper(id="b", title="Graph proteins", authors=["Lee"], year=2020),
        ]
        for threshold, expected in ((0.9, 2), (0.7, 1)):
            cfg_file = tmp_path / "dedup.yaml"
            cfg_file.write_text(
                f"dedup:\n  method: embedding\n  threshold: {threshold}\n"
                "  cache_path: ''\n"
            )
            cfg = load_dedup_config(cfg_file)
            dedup = Deduplicator.from_config(cfg, encoder=FakeEncoder())
            assert dedup.matcher is not None and dedup.matcher.threshold == threshold
            assert len(dedup.deduplicate(papers)) == expected

    def test_title_only_mode_ignores_abstract(self):
        papers = [
            Paper(id="ed1", title="Editorial", abstract="On graphs."),
            Paper(id="ed2", title="Editorial", abstract="On proteins."),
        ]
        out = Deduplicator(matcher=_matcher(text="title")).deduplicate(papers)
        assert len(out) == 1

    def test_pair_similarity_for_evaluation(self):
        a, b = _paraphrase_pair()
        m = _matcher()
        assert m.similarity(a, b) == pytest.approx(1.0)
        assert m.similarity(a, Paper(id="z", title="Speech")) == pytest.approx(0.0)


class TestBlocking:
    def _corpus(self, n_authors: int = 20, per_author: int = 15) -> list[Paper]:
        # Titles made of unique tokens: no shared bigrams, so only the author
        # block can produce candidates.
        papers = []
        for a in range(n_authors):
            for k in range(per_author):
                papers.append(
                    Paper(
                        id=f"a{a}-{k}",
                        title=f"t{a}x{k} u{a}y{k}",
                        authors=[f"First Author{a}"],
                        year=2010 + k,
                    )
                )
        return papers

    def test_comparisons_bounded_by_blocks(self):
        papers = self._corpus()
        m = _matcher(year_window=1, max_block=200)
        out = Deduplicator(matcher=m).deduplicate(papers)
        assert len(out) == len(papers)  # all-zero vectors never merge
        n = len(papers)
        # within one author, a paper sees only kept papers from the previous year
        assert m.comparisons == 20 * 14
        assert m.comparisons < n * (n - 1) // 2 // 100

    def test_max_block_caps_comparisons(self):
        papers = self._corpus(n_authors=1, per_author=50)
        for p in papers:
            p.year = 2020
        m = _matcher(max_block=5)
        Deduplicator(matcher=m).deduplicate(papers)
        assert m.comparisons <= 5 * len(papers)
        assert m.comparisons == sum(min(i, 5) for i in range(50))

    def test_year_window_excludes_distant_versions(self):
        a, b = _paraphrase_pair()
        b.year = 2030
        assert (
            len(Deduplicator(matcher=_matcher(year_window=1)).deduplicate([a, b])) == 2
        )
        assert (
            len(Deduplicator(matcher=_matcher(year_window=10)).deduplicate([a, b])) == 1
        )

    def test_no_author_and_no_shared_bigram_is_not_compared(self):
        a, b = _paraphrase_pair()
        a.authors, b.authors = [], []
        m = _matcher()
        assert len(Deduplicator(matcher=m).deduplicate([a, b])) == 2
        assert m.comparisons == 0


class TestFallback:
    def _embedding_cfg(self) -> DedupConfig:
        return DedupConfig(method="embedding", cache_path="")

    def test_library_missing_falls_back(self, monkeypatch, caplog):
        monkeypatch.setitem(sys.modules, "sentence_transformers", None)  # ImportError
        with caplog.at_level(logging.WARNING):
            dedup = Deduplicator.from_config(self._embedding_cfg())
        assert dedup.matcher is None
        assert "sentence-transformers is not installed" in caplog.text
        assert caplog.text.count("using Jaccard") == 1
        out = dedup.deduplicate(_fixture_corpus())
        assert _ids(out) == _MAIN_KEPT_IDS

    def test_model_load_failure_falls_back(self, monkeypatch, caplog):
        fake = types.ModuleType("sentence_transformers")

        def boom(*_a, **_k):
            raise OSError("no such model")

        fake.SentenceTransformer = boom
        monkeypatch.setitem(sys.modules, "sentence_transformers", fake)
        with caplog.at_level(logging.WARNING):
            assert load_sentence_transformer("missing/model") is None
            dedup = Deduplicator.from_config(self._embedding_cfg())
        assert dedup.matcher is None
        assert "could not load model" in caplog.text

    def test_loaded_model_is_wrapped_as_encoder(self, monkeypatch):
        fake = types.ModuleType("sentence_transformers")

        class Model:
            def __init__(self, name, device):
                self.name, self.device = name, device

            def encode(self, texts, **kw):
                assert kw["normalize_embeddings"] is True
                return [[float(len(t)), 1.0] for t in texts]

        fake.SentenceTransformer = Model
        monkeypatch.setitem(sys.modules, "sentence_transformers", fake)
        dedup = Deduplicator.from_config(self._embedding_cfg())
        assert dedup.matcher is not None
        assert dedup.matcher.encoder(["ab"]) == [[2.0, 1.0]]

    def test_encoder_error_at_run_time_falls_back(self, caplog):
        def broken(texts):
            raise RuntimeError("out of memory")

        with caplog.at_level(logging.WARNING):
            out = Deduplicator(matcher=_matcher(broken)).deduplicate(_fixture_corpus())
        assert _ids(out) == _MAIN_KEPT_IDS
        assert "embedding failed" in caplog.text

    def test_encoder_wrong_shape_falls_back(self):
        out = Deduplicator(matcher=_matcher(lambda t: [[1.0]])).deduplicate(
            _fixture_corpus()
        )
        assert _ids(out) == _MAIN_KEPT_IDS


class TestCache:
    def test_reload_keeps_the_uncached_decision(self, tmp_path: Path) -> None:
        # The second vector's cosine rounds from 0.899996 to 0.900020 in float16.
        calls: list[int] = []

        def encode(texts: list[str]) -> list[list[float]]:
            calls.append(len(texts))
            return [[1.0, 0.0], [0.9, 0.4359]]

        cfg = DedupConfig(
            method="embedding", threshold=0.90, cache_path=str(tmp_path / "emb.npz")
        )
        for _ in range(2):
            dedup = Deduplicator.from_config(cfg, encoder=encode)
            papers = _paraphrase_pair()
            expected = _ids(papers)
            assert _ids(dedup.deduplicate(papers)) == expected
        assert calls == [2]

    def test_half_precision_cache_is_refreshed_once(self, tmp_path: Path) -> None:
        path = tmp_path / "emb.npz"
        np.savez_compressed(
            path, ids=["a"], keys=["k"], vecs=np.ones((1, 2), np.float16)
        )
        cache = EmbeddingCache.load(path)
        assert cache.get("a", "k") is None
        vector = np.array([0.9, 0.4359], dtype=np.float32)
        cache.put("a", "k", vector)
        cache.save(path)
        np.testing.assert_array_equal(EmbeddingCache.load(path).get("a", "k"), vector)

    def test_cache_avoids_re_embedding_and_tracks_abstract(self, tmp_path):
        path = tmp_path / "emb.npz"
        enc = FakeEncoder()
        m = _matcher(enc, cache=EmbeddingCache.load(path), cache_path=path)
        Deduplicator(matcher=m).deduplicate(_paraphrase_pair())
        assert path.exists() and len(enc.calls[-1]) == 2

        enc2 = FakeEncoder()
        m2 = _matcher(enc2, cache=EmbeddingCache.load(path), cache_path=path)
        papers = _paraphrase_pair()
        Deduplicator(matcher=m2).deduplicate(papers)
        assert enc2.calls == []  # everything from cache

        papers = _paraphrase_pair()
        papers[1].abstract = "Speech audio."  # revised abstract -> re-embed that one
        Deduplicator(matcher=m2).deduplicate(papers)
        assert enc2.calls == [[f"{papers[1].title}. Speech audio."]]

    def test_model_change_invalidates_cache(self, tmp_path):
        path = tmp_path / "emb.npz"
        _matcher(cache=EmbeddingCache(), cache_path=path, model_name="m1").prepare(
            _paraphrase_pair()
        )
        enc = FakeEncoder()
        _matcher(
            enc, cache=EmbeddingCache.load(path), cache_path=path, model_name="m2"
        ).prepare(_paraphrase_pair())
        assert len(enc.calls[0]) == 2

    def test_unreadable_cache_is_ignored(self, tmp_path):
        bad = tmp_path / "emb.npz"
        bad.write_bytes(b"not a zip")
        assert len(EmbeddingCache.load(bad)) == 0

    def test_relative_cache_path_resolves_to_repo_root(self):
        cfg = load_dedup_config(REPO_CONFIG)
        assert Path(cfg.cache_path).is_absolute()
        assert cfg.cache_path.endswith("data/dedup_embeddings.npz")
