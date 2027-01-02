"""Optional embedding matcher for pass 2 of the deduplicator (issue #70).

Off by default. ``config/dedup.yaml`` selects the method:

    method: jaccard      # today's title-Jaccard path (default)
    method: embedding    # cosine similarity of sentence embeddings

The embedding path needs ``sentence-transformers`` (``requirements-embeddings.txt``),
which is imported lazily. If the flag is off, the library is missing, the model does
not load, or encoding fails, the deduplicator logs one line and uses the Jaccard path.

The encoder is injected: any callable that takes a list of strings and returns one
vector per string. Tests pass a deterministic fake, so no model is downloaded in CI.

Cost. Comparing all pairs is quadratic, so each paper is compared only with kept
papers from two blocks:

* the title-bigram candidates the Jaccard path already uses, and
* papers with the same first-author surname whose year is within ``year_window``
  (catches retitled versions that share no title bigram), capped at the
  ``max_block`` most recent kept papers of that author.

So the comparisons per paper are at most (bigram candidates + ``max_block``),
and each comparison is one dot product of normalised vectors.
"""

from __future__ import annotations

import hashlib
import logging
import re
import unicodedata
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.normalization.schema import Paper

log = logging.getLogger(__name__)

# list of texts in, one vector per text out
Encoder = Callable[[list[str]], Sequence[Sequence[float]]]

METHODS = ("jaccard", "embedding")
TEXT_MODES = ("title", "title+abstract")

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = ROOT / "config" / "dedup.yaml"


# ── Configuration ─────────────────────────────────────────────────────────────


@dataclass
class DedupConfig:
    """Settings read from ``config/dedup.yaml``; the defaults reproduce main."""

    method: str = "jaccard"
    jaccard_threshold: float = 0.85
    model: str = "sentence-transformers/all-MiniLM-L6-v2"
    threshold: float = 0.90  # cosine; not yet tuned (see #69)
    text: str = "title+abstract"
    year_window: int = 1
    max_block: int = 200
    batch_size: int = 64
    cache_path: str = ""  # "" = no on-disk embedding cache

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> DedupConfig:
        """Build a config from a ``dedup:`` mapping, ignoring unknown keys.

        An invalid ``method`` or ``text`` value is logged and replaced by the
        default, so a typo can never switch the pipeline to an unintended path.
        """
        data = dict(data or {})
        known = {k: data[k] for k in cls.__dataclass_fields__ if k in data}
        cfg = cls(**known)
        if cfg.method not in METHODS:
            log.warning("[dedup] unknown method %r; using jaccard", cfg.method)
            cfg.method = "jaccard"
        if cfg.text not in TEXT_MODES:
            log.warning("[dedup] unknown text mode %r; using title+abstract", cfg.text)
            cfg.text = "title+abstract"
        cfg.jaccard_threshold = float(cfg.jaccard_threshold)
        cfg.threshold = float(cfg.threshold)
        cfg.year_window = int(cfg.year_window)
        cfg.max_block = int(cfg.max_block)
        return cfg


def load_dedup_config(path: Path | str = DEFAULT_CONFIG_PATH) -> DedupConfig:
    """Read the ``dedup:`` block of a YAML file; missing or unreadable → defaults."""
    path = Path(path)
    if not path.exists():
        return DedupConfig()
    try:
        import yaml

        with open(path, encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
    except Exception as exc:  # noqa: BLE001 - config must never break the run
        log.warning("[dedup] could not read %s (%s); using defaults", path, exc)
        return DedupConfig()
    cfg = DedupConfig.from_dict(raw.get("dedup", raw))
    if cfg.cache_path and not Path(cfg.cache_path).is_absolute():
        cfg.cache_path = str(ROOT / cfg.cache_path)
    return cfg


# ── Real encoder (optional dependency) ────────────────────────────────────────


def load_sentence_transformer(model_name: str, batch_size: int = 64) -> Encoder | None:
    """Return an encoder backed by sentence-transformers, or None if unavailable.

    Never raises: a missing library or a model that fails to load returns None,
    and the caller falls back to Jaccard.
    """
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore
    except ImportError:
        log.warning(
            "[dedup] method=embedding but sentence-transformers is not installed "
            "(pip install -r requirements-embeddings.txt); using Jaccard"
        )
        return None
    try:
        model = SentenceTransformer(model_name, device="cpu")
    except Exception as exc:  # noqa: BLE001
        log.warning(
            "[dedup] could not load model %s (%s); using Jaccard", model_name, exc
        )
        return None

    def encode(texts: list[str]) -> Sequence[Sequence[float]]:
        return model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    return encode


# ── Text, blocking keys, cache ────────────────────────────────────────────────


def paper_text(paper: Paper, mode: str = "title+abstract") -> str:
    """The text that is embedded for a paper."""
    title = (paper.title or "").strip()
    if mode == "title":
        return title
    abstract = (paper.abstract or "").strip()
    return f"{title}. {abstract}" if abstract else title


def _first_author_key(paper: Paper) -> str:
    """Normalised surname of the first author ('' if unknown)."""
    if not paper.authors:
        return ""
    name = paper.authors[0] or ""
    name = name.split(",")[0] if "," in name else (name.split() or [""])[-1]
    name = unicodedata.normalize("NFKD", name)
    name = "".join(c for c in name if not unicodedata.combining(c)).lower()
    return re.sub(r"[^a-z0-9]", "", name)


def _text_key(model: str, text: str) -> str:
    return hashlib.sha256(f"{model}\n{text}".encode()).hexdigest()[:16]


class EmbeddingCache:
    """Embeddings keyed by paper id, valid while the model + text hash matches.

    Same idea as ``src/content/llm_cache.py``: a revised title or abstract (or a
    different model) changes the hash, so that paper is re-embedded.
    """

    def __init__(self) -> None:
        self._entries: dict[str, tuple[str, np.ndarray]] = {}
        self.dirty = False

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, paper_id: str, key: str) -> np.ndarray | None:
        """Cached vector for this id if its hash still matches."""
        e = self._entries.get(paper_id)
        return e[1] if e and e[0] == key else None

    def put(self, paper_id: str, key: str, vec: np.ndarray) -> None:
        """Store a vector."""
        self._entries[paper_id] = (key, np.asarray(vec, dtype=np.float32))
        self.dirty = True

    @classmethod
    def load(cls, path: Path | str) -> EmbeddingCache:
        """Load an ``.npz`` cache; a missing or broken file gives an empty cache."""
        cache = cls()
        path = Path(path)
        if not path.exists():
            return cache
        try:
            with np.load(path, allow_pickle=False) as z:
                vecs = z["vecs"]
                # Upcasting the old float16 cache cannot recover lost precision.
                if vecs.dtype != np.float32:
                    log.info("[dedup] rebuilding %s embedding cache", vecs.dtype)
                    return cache
                for pid, key, vec in zip(z["ids"], z["keys"], vecs):
                    cache._entries[str(pid)] = (str(key), vec)
        except Exception as exc:  # noqa: BLE001
            log.warning(
                "[dedup] ignoring unreadable embedding cache %s (%s)", path, exc
            )
            return cls()
        log.info("[dedup] %d cached embeddings loaded", len(cache))
        return cache

    def save(self, path: Path | str) -> None:
        """Keep the float32 precision used for cosine comparisons across runs."""
        if not self._entries:
            return
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        ids = list(self._entries)
        np.savez_compressed(
            path,
            ids=np.array(ids),
            keys=np.array([self._entries[i][0] for i in ids]),
            vecs=np.stack([self._entries[i][1] for i in ids]),
        )
        self.dirty = False


def _normalise_rows(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


# ── Matcher ───────────────────────────────────────────────────────────────────


class EmbeddingMatcher:
    """Cosine matcher used by ``Deduplicator`` pass 2 when method=embedding.

    Lifecycle per ``deduplicate()`` call: ``prepare(papers)`` embeds everything
    (cache misses only, in batches), then for each paper in order the deduplicator
    calls ``best_match(i, bigram_candidates)`` and, if the paper is kept,
    ``keep(i)``.
    """

    def __init__(
        self,
        encoder: Encoder,
        threshold: float = 0.90,
        *,
        text: str = "title+abstract",
        year_window: int = 1,
        max_block: int = 200,
        model_name: str = "injected",
        cache: EmbeddingCache | None = None,
        cache_path: str | Path = "",
    ) -> None:
        self.encoder = encoder
        self.threshold = threshold
        self.text = text
        self.year_window = year_window
        self.max_block = max_block
        self.model_name = model_name
        self.cache = cache
        self.cache_path = Path(cache_path) if cache_path else None
        self.comparisons = 0  # cosine evaluations in the last run
        self._vecs = np.zeros((0, 0), dtype=np.float32)
        self._authors: list[str] = []
        self._years: list[int] = []
        self._block: dict[str, list[int]] = defaultdict(list)

    @classmethod
    def from_config(cls, cfg: DedupConfig, encoder: Encoder) -> EmbeddingMatcher:
        """Build from ``DedupConfig``, loading the on-disk cache if one is set."""
        cache = EmbeddingCache.load(cfg.cache_path) if cfg.cache_path else None
        return cls(
            encoder,
            cfg.threshold,
            text=cfg.text,
            year_window=cfg.year_window,
            max_block=cfg.max_block,
            model_name=cfg.model,
            cache=cache,
            cache_path=cfg.cache_path,
        )

    def embed(self, papers: list[Paper]) -> np.ndarray:
        """Normalised embedding matrix (one row per paper), using the cache."""
        texts = [paper_text(p, self.text) for p in papers]
        keys = [_text_key(self.model_name, t) for t in texts]
        rows: list[np.ndarray | None] = [None] * len(papers)
        missing: list[int] = []
        for k, (p, key) in enumerate(zip(papers, keys)):
            hit = self.cache.get(p.id, key) if self.cache is not None and p.id else None
            if hit is None:
                missing.append(k)
            else:
                rows[k] = hit
        if missing:
            out = self.encoder([texts[k] for k in missing])
            vecs = np.asarray(out, dtype=np.float32)
            if vecs.ndim != 2 or vecs.shape[0] != len(missing):
                raise ValueError(
                    f"encoder returned shape {vecs.shape} for {len(missing)} texts"
                )
            for k, vec in zip(missing, vecs):
                rows[k] = vec
                if self.cache is not None and papers[k].id:
                    self.cache.put(papers[k].id, keys[k], vec)
        log.debug(
            "[dedup] embeddings: %d computed, %d from cache",
            len(missing),
            len(papers) - len(missing),
        )
        if not papers:
            return np.zeros((0, 0), dtype=np.float32)
        return _normalise_rows(np.stack(rows).astype(np.float32))

    def prepare(self, papers: list[Paper]) -> None:
        """Embed all papers and reset the blocking index; raises on encoder failure."""
        self._vecs = self.embed(papers)
        self._authors = [_first_author_key(p) for p in papers]
        self._years = [p.year or 0 for p in papers]
        self._block = defaultdict(list)
        self.comparisons = 0
        log.info(
            "[dedup] embedding method: %d papers embedded (%s)",
            len(papers),
            self.model_name,
        )
        if self.cache is not None and self.cache_path is not None and self.cache.dirty:
            try:
                self.cache.save(self.cache_path)
            except OSError as exc:
                log.warning("[dedup] could not save embedding cache: %s", exc)

    def _author_candidates(self, i: int) -> list[int]:
        key = self._authors[i]
        if not key:
            return []
        year = self._years[i]
        out: list[int] = []
        # most recent kept papers first, so the cap drops the oldest
        for j in reversed(self._block.get(key, [])):
            yj = self._years[j]
            if year and yj and abs(year - yj) > self.year_window:
                continue
            out.append(j)
            if len(out) >= self.max_block:
                break
        return out

    def best_match(self, i: int, bigram_candidates: set[int]) -> int | None:
        """Index of the most similar kept paper at or above threshold, else None."""
        cands = set(bigram_candidates)
        cands.update(self._author_candidates(i))
        if not cands:
            return None
        idx = np.fromiter(sorted(cands), dtype=np.int64)
        sims = self._vecs[idx] @ self._vecs[i]
        self.comparisons += len(idx)
        k = int(np.argmax(sims))  # first maximum = lowest index on ties
        return int(idx[k]) if sims[k] >= self.threshold else None

    def keep(self, i: int) -> None:
        """Register paper ``i`` as kept so later papers can match it."""
        if self._authors[i]:
            self._block[self._authors[i]].append(i)

    def similarity(self, a: Paper, b: Paper) -> float:
        """Cosine similarity of two papers, as a ``(Paper, Paper) -> float`` matcher.

        This is the shape the #69 evaluation script takes, so it can sweep the
        threshold on the labelled pairs.
        """
        m = self.embed([a, b])
        return float(m[0] @ m[1])
