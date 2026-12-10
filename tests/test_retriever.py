"""Tests for the Retriever (D147, R4β): one place for the modes bm25, dense, hybrid.

A small made-up corpus: a real SearchIndex (BM25) and a real VectorIndex with
hand-picked vectors, and a fake embedder that turns known questions into known
vectors. No model, no GPU.
"""
import time
from pathlib import Path

import numpy as np
import pytest

from rag_fs.config import RetrievalConfig
from rag_fs.index.greeklish import greek_question
from rag_fs.index.store import SearchIndex
from rag_fs.index.vectors import VectorIndex
from rag_fs.models import Chunk, Hit, RetrievalResult
from rag_fs.retrieve.fusion import rrf
from rag_fs.retrieve.retriever import Retriever, rank_files

#          path                  start end  text                               vector (animal, vehicle, food, other)
CORPUS = [("notes/cats.txt",      0,   26, "the cat sleeps on the sofa",       [1.0, 0.0, 0.0, 0.0]),
          ("notes/cats.txt",      27,  47, "a cat and a dog play",             [0.9, 0.0, 0.0, 0.1]),
          ("notes/cars.txt",      0,   19, "the red car is fast",              [0.0, 1.0, 0.0, 0.0]),
          ("notes/trains.txt",    0,   23, "the train leaves at noon",         [0.0, 0.8, 0.0, 0.2]),
          ("notes/food.md",       0,   17, "pizza with cheese",                [0.0, 0.0, 1.0, 0.0]),
          ("greek/γάτα.txt",      0,   27, "η γάτα κοιμάται στον καναπέ",      [0.95, 0.0, 0.0, 0.05]),
          ("bin/tool.class",      0,   0,  "",                                 [0.0, 0.0, 0.0, 1.0])]

QUESTIONS = {"cat": [1.0, 0.0, 0.0, 0.0],
             "fast car": [0.0, 1.0, 0.0, 0.0],
             "pizza": [0.0, 0.0, 1.0, 0.0]}
OTHER = [0.0, 0.0, 0.0, 1.0]


def make_chunks():
    chunks = []
    for path, start, end, text, _ in CORPUS:
        index_text = f"File: {path}\n{text}" if text else f"File: {path}"
        chunks.append(Chunk(chunk_id=f"{path}#{start}-{end}", file_path=Path(path), char_start=start,
                            char_end=end, text=text, index_text=index_text, content_type="text",
                            chunk_strategy="content_aware"))
    return chunks


CHUNKS = make_chunks()
PATH_OF = {c.chunk_id: c.file_path for c in CHUNKS}


class FakeEmbedder:
    """Known question -> known vector; anything else -> the 'other' vector. Remembers every call."""

    def __init__(self, sleep: float = 0.0):
        self.calls: list[str] = []
        self.sleep = sleep

    def embed_query(self, text):
        self.calls.append(text)
        if self.sleep:
            time.sleep(self.sleep)
        return np.array(QUESTIONS.get(text, OTHER), dtype=np.float32)


class NoModel:
    def embed_query(self, text):
        raise AssertionError("the bm25 mode must not use the model")


class Spy:
    """Wraps an index, remembers the n of every search, can be slow."""

    def __init__(self, inner, sleep: float = 0.0):
        self.inner = inner
        self.ns: list[int] = []
        self.queries: list = []
        self.sleep = sleep

    def search(self, query, n=10):
        self.ns.append(n)
        self.queries.append(query)
        if self.sleep:
            time.sleep(self.sleep)
        return self.inner.search(query, n)

    def __getattr__(self, name):
        return getattr(self.inner, name)


@pytest.fixture(scope="module")
def index():
    return SearchIndex.build(CHUNKS)


@pytest.fixture(scope="module")
def vectors():
    return VectorIndex.build(CHUNKS, np.array([row[4] for row in CORPUS], dtype=np.float32))


def config(**changes):
    values = {"retriever": "hybrid", "pool_size": 30, "top_k": 5, "rrf_k": 60}
    values.update(changes)
    return RetrievalConfig(**values)


def ids(hits):
    return [h.chunk_id for h in hits]


def bm25_of(index, question, n=30):
    return index.search(question, n)


def dense_of(index, vectors, question, n=30):
    return vectors.search(np.array(QUESTIONS.get(greek_question(question, index.lookup), OTHER)), n)


# ---------- Hit and RetrievalResult ----------

def test_hit_defaults():
    hit = Hit(chunk_id="a#0-1", file_path=Path("a"), score=1.5)
    assert hit.bm25_rank is None and hit.dense_rank is None and hit.rerank_score is None


def test_hit_fields():
    hit = Hit(chunk_id="a#0-1", file_path=Path("a"), score=0.5, bm25_rank=3, dense_rank=1, rerank_score=2.0)
    assert (hit.chunk_id, hit.file_path, hit.score, hit.bm25_rank, hit.dense_rank, hit.rerank_score) == \
        ("a#0-1", Path("a"), 0.5, 3, 1, 2.0)


def test_result_fields():
    hit = Hit(chunk_id="a#0-1", file_path=Path("a"), score=1.0)
    result = RetrievalResult(question="q", mode="bm25", pool=[hit], final=[hit], timings={"total": 1.0})
    assert result.question == "q" and result.mode == "bm25"
    assert result.pool == [hit] and result.final == [hit] and result.timings == {"total": 1.0}


# ---------- bm25 mode ----------

def test_bm25_pool_is_the_bm25_search(index):
    result = Retriever(config(), index).search("cat", mode="bm25")
    assert [(h.chunk_id, h.score) for h in result.pool] == bm25_of(index, "cat")
    assert len(result.pool) > 0


def test_bm25_ranks(index):
    result = Retriever(config(), index).search("cat", mode="bm25")
    assert [h.bm25_rank for h in result.pool] == list(range(1, len(result.pool) + 1))
    assert all(h.dense_rank is None for h in result.pool)


def test_bm25_needs_no_model(index):
    result = Retriever(config(), index, None, None).search("pizza", mode="bm25")
    assert ids(result.pool)[0] == "notes/food.md#0-17"


def test_bm25_never_calls_the_model(index, vectors):
    Retriever(config(), index, vectors, NoModel()).search("cat", mode="bm25")


def test_bm25_timings(index):
    result = Retriever(config(), index).search("cat", mode="bm25")
    assert set(result.timings) == {"bm25", "total"}


def test_bm25_finds_file_by_name(index):
    # an empty chunk is found by its file name (D32)
    result = Retriever(config(), index).search("tool.class", mode="bm25")
    assert ids(result.pool)[0] == "bin/tool.class#0-0"


# ---------- dense mode ----------

def test_dense_pool_is_the_vector_search(index, vectors):
    result = Retriever(config(), index, vectors, FakeEmbedder()).search("cat", mode="dense")
    assert [(h.chunk_id, h.score) for h in result.pool] == dense_of(index, vectors, "cat")


def test_dense_ranks(index, vectors):
    result = Retriever(config(), index, vectors, FakeEmbedder()).search("cat", mode="dense")
    assert [h.dense_rank for h in result.pool] == list(range(1, len(result.pool) + 1))
    assert all(h.bm25_rank is None for h in result.pool)


def test_dense_finds_other_language(index, vectors):
    # "cat" has no Greek word, but the Greek chunk is close in meaning
    result = Retriever(config(), index, vectors, FakeEmbedder()).search("cat", mode="dense")
    assert "greek/γάτα.txt#0-27" in ids(result.pool[:3])


def test_dense_embeds_the_greek_question(index, vectors):
    embedder = FakeEmbedder()
    Retriever(config(), index, vectors, embedder).search("gata kanape", mode="dense")
    assert embedder.calls == [greek_question("gata kanape", index.lookup)]


def test_dense_embeds_once_per_search(index, vectors):
    embedder = FakeEmbedder()
    retriever = Retriever(config(), index, vectors, embedder)
    retriever.search("cat", mode="dense")
    retriever.search("pizza", mode="dense")
    assert embedder.calls == ["cat", "pizza"]


def test_dense_timings(index, vectors):
    result = Retriever(config(), index, vectors, FakeEmbedder()).search("cat", mode="dense")
    assert set(result.timings) == {"embed_query", "dense", "total"}


@pytest.mark.parametrize("missing", ["vectors", "embedder", "both"])
@pytest.mark.parametrize("mode", ["dense", "hybrid"])
def test_model_modes_need_vectors_and_embedder(index, vectors, missing, mode):
    v = None if missing in ("vectors", "both") else vectors
    e = None if missing in ("embedder", "both") else FakeEmbedder()
    with pytest.raises(ValueError):
        Retriever(config(), index, v, e).search("cat", mode=mode)


# ---------- hybrid mode ----------

@pytest.mark.parametrize("question", ["cat", "fast car", "pizza", "gata", "the"])
def test_hybrid_pool_is_rrf_of_both(index, vectors, question):
    result = Retriever(config(), index, vectors, FakeEmbedder()).search(question, mode="hybrid")
    expected = rrf([bm25_of(index, question), dense_of(index, vectors, question)], k=60, n=30)
    assert ids(result.pool) == [chunk_id for chunk_id, _ in expected]
    assert [h.score for h in result.pool] == pytest.approx([score for _, score in expected])


def test_hybrid_ranks_say_where_each_hit_came_from(index, vectors):
    result = Retriever(config(), index, vectors, FakeEmbedder()).search("cat", mode="hybrid")
    bm25 = {cid: place for place, (cid, _) in enumerate(bm25_of(index, "cat"), start=1)}
    dense = {cid: place for place, (cid, _) in enumerate(dense_of(index, vectors, "cat"), start=1)}
    for hit in result.pool:
        assert hit.bm25_rank == bm25.get(hit.chunk_id)
        assert hit.dense_rank == dense.get(hit.chunk_id)


def test_hybrid_has_hits_from_one_side_only(index, vectors):
    result = Retriever(config(), index, vectors, FakeEmbedder()).search("cat", mode="hybrid")
    greek = next(h for h in result.pool if h.chunk_id == "greek/γάτα.txt#0-27")
    assert greek.bm25_rank is None and greek.dense_rank is not None
    both = [h for h in result.pool if h.bm25_rank is not None and h.dense_rank is not None]
    assert both, "the English cat chunks are found by both"


def test_hybrid_bm25_finds_nothing(index, vectors):
    result = Retriever(config(), index, vectors, FakeEmbedder()).search("qqqxxzzv", mode="hybrid")
    assert len(result.pool) > 0
    assert all(h.bm25_rank is None for h in result.pool)


def test_hybrid_timings(index, vectors):
    result = Retriever(config(), index, vectors, FakeEmbedder()).search("cat", mode="hybrid")
    assert set(result.timings) == {"bm25", "embed_query", "dense", "fusion", "total"}


def test_hybrid_uses_rrf_k_from_config(index, vectors):
    result = Retriever(config(rrf_k=7), index, vectors, FakeEmbedder()).search("cat", mode="hybrid")
    expected = rrf([bm25_of(index, "cat"), dense_of(index, vectors, "cat")], k=7, n=30)
    assert [h.score for h in result.pool] == pytest.approx([s for _, s in expected])


def test_hybrid_embeds_the_greek_question(index, vectors):
    embedder = FakeEmbedder()
    Retriever(config(), index, vectors, embedder).search("gata kanape", mode="hybrid")
    assert embedder.calls == [greek_question("gata kanape", index.lookup)]


def test_hybrid_bm25_gets_the_typed_question(index, vectors):
    spy = Spy(index)
    Retriever(config(), spy, vectors, FakeEmbedder()).search("gata kanape", mode="hybrid")
    assert spy.queries == ["gata kanape"]
    result = Retriever(config(), index, vectors, FakeEmbedder()).search("gata kanape", mode="hybrid")
    bm25 = {cid for cid, _ in bm25_of(index, "gata kanape")}
    assert {h.chunk_id for h in result.pool if h.bm25_rank is not None} == bm25


# ---------- pool_size and top_k ----------

@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_each_list_asks_for_pool_size(index, vectors, mode):
    keyword, vector = Spy(index), Spy(vectors)
    Retriever(config(pool_size=3), keyword, vector, FakeEmbedder()).search("cat", mode=mode)
    assert keyword.ns == ([3] if mode != "dense" else [])
    assert vector.ns == ([3] if mode != "bm25" else [])


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_pool_is_at_most_pool_size(index, vectors, mode):
    result = Retriever(config(pool_size=3), index, vectors, FakeEmbedder()).search("cat", mode=mode)
    assert len(result.pool) <= 3


def test_hybrid_small_pool_is_rrf_of_the_cut_lists(index, vectors):
    result = Retriever(config(pool_size=2), index, vectors, FakeEmbedder()).search("cat", mode="hybrid")
    expected = rrf([bm25_of(index, "cat", 2), dense_of(index, vectors, "cat", 2)], k=60, n=2)
    assert ids(result.pool) == [cid for cid, _ in expected]


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_final_is_the_top_of_the_pool(index, vectors, mode):
    result = Retriever(config(top_k=2), index, vectors, FakeEmbedder()).search("cat", mode=mode)
    assert result.final == result.pool[:2]
    assert len(result.final) == 2


def test_top_k_larger_than_pool(index, vectors):
    result = Retriever(config(top_k=100), index, vectors, FakeEmbedder()).search("cat", mode="hybrid")
    assert result.final == result.pool


def test_top_k_default(index, vectors):
    result = Retriever(config(), index, vectors, FakeEmbedder()).search("cat", mode="dense")
    assert len(result.final) == 5


# ---------- every hit ----------

@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_hits_have_the_right_file_path(index, vectors, mode):
    result = Retriever(config(), index, vectors, FakeEmbedder()).search("cat", mode=mode)
    for hit in result.pool:
        assert isinstance(hit.file_path, Path)
        assert hit.file_path == PATH_OF[hit.chunk_id]


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_no_rerank_score_yet(index, vectors, mode):
    result = Retriever(config(), index, vectors, FakeEmbedder()).search("cat", mode=mode)
    assert all(h.rerank_score is None for h in result.pool)


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_hits_are_hit_objects_with_float_scores(index, vectors, mode):
    result = Retriever(config(), index, vectors, FakeEmbedder()).search("cat", mode=mode)
    for hit in result.pool:
        assert isinstance(hit, Hit) and isinstance(hit.score, float)


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_pool_has_no_duplicates(index, vectors, mode):
    result = Retriever(config(), index, vectors, FakeEmbedder()).search("cat", mode=mode)
    assert len(set(ids(result.pool))) == len(result.pool)


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_same_result_every_time(index, vectors, mode):
    retriever = Retriever(config(), index, vectors, FakeEmbedder())
    assert retriever.search("cat", mode=mode).pool == retriever.search("cat", mode=mode).pool


# ---------- the result ----------

@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_result_keeps_the_typed_question_and_mode(index, vectors, mode):
    result = Retriever(config(), index, vectors, FakeEmbedder()).search("gata kanape", mode=mode)
    assert isinstance(result, RetrievalResult)
    assert result.question == "gata kanape"
    assert result.mode == mode


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_timings_are_milliseconds_and_total_covers_the_rest(index, vectors, mode):
    result = Retriever(config(), index, vectors, FakeEmbedder()).search("cat", mode=mode)
    for value in result.timings.values():
        assert isinstance(value, float) and value >= 0
    stages = sum(v for k, v in result.timings.items() if k != "total")
    assert result.timings["total"] >= stages


def test_embed_time_goes_to_embed_query(index, vectors):
    result = Retriever(config(), index, vectors, FakeEmbedder(sleep=0.05)).search("cat", mode="hybrid")
    assert result.timings["embed_query"] >= 50
    assert result.timings["dense"] < 50 and result.timings["bm25"] < 50 and result.timings["fusion"] < 50
    assert result.timings["total"] >= 50


def test_bm25_time_goes_to_bm25(index, vectors):
    result = Retriever(config(), Spy(index, sleep=0.05), vectors, FakeEmbedder()).search("cat", mode="hybrid")
    assert result.timings["bm25"] >= 50
    assert result.timings["embed_query"] < 50 and result.timings["dense"] < 50


def test_dense_time_goes_to_dense(index, vectors):
    result = Retriever(config(), index, Spy(vectors, sleep=0.05), FakeEmbedder()).search("cat", mode="dense")
    assert result.timings["dense"] >= 50
    assert result.timings["embed_query"] < 50


# ---------- choosing the mode ----------

@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_mode_comes_from_config_when_not_given(index, vectors, mode):
    result = Retriever(config(retriever=mode), index, vectors, FakeEmbedder()).search("cat")
    assert result.mode == mode


def test_given_mode_wins_over_config(index, vectors):
    result = Retriever(config(retriever="hybrid"), index, vectors, FakeEmbedder()).search("cat", mode="bm25")
    assert result.mode == "bm25"
    assert set(result.timings) == {"bm25", "total"}


@pytest.mark.parametrize("mode", ["BM25", "keyword", "", "rerank", "hybrid "])
def test_unknown_mode_is_an_error(index, vectors, mode):
    with pytest.raises(ValueError):
        Retriever(config(), index, vectors, FakeEmbedder()).search("cat", mode=mode)


def test_unknown_mode_in_config_is_an_error(index, vectors):
    with pytest.raises(ValueError):
        Retriever(config(retriever="semantic"), index, vectors, FakeEmbedder()).search("cat")


@pytest.mark.parametrize("question", ["", "   ", "\n\t"])
def test_blank_question_is_an_error(index, vectors, question):
    with pytest.raises(ValueError):
        Retriever(config(), index, vectors, FakeEmbedder()).search(question, mode="bm25")


def test_retriever_can_be_made_without_model(index):
    Retriever(config(), index)


# ---------- rank_files ----------

def hit(chunk_id, path):
    return Hit(chunk_id=chunk_id, file_path=Path(path), score=0.0)


def test_rank_files_by_best_chunk():
    hits = [hit("a#0-1", "a"), hit("b#0-1", "b"), hit("a#1-2", "a"), hit("c#0-1", "c")]
    assert rank_files(hits) == [Path("a"), Path("b"), Path("c")]


def test_rank_files_later_chunk_does_not_move_a_file():
    hits = [hit("b#0-1", "b"), hit("a#0-1", "a"), hit("b#5-9", "b"), hit("b#9-12", "b")]
    assert rank_files(hits) == [Path("b"), Path("a")]


def test_rank_files_empty():
    assert rank_files([]) == []


def test_rank_files_keeps_paths_as_paths():
    assert all(isinstance(p, Path) for p in rank_files([hit("x#0-1", "d/x.txt")]))


def test_rank_files_on_a_real_result(index, vectors):
    result = Retriever(config(), index, vectors, FakeEmbedder()).search("cat", mode="hybrid")
    files = rank_files(result.pool)
    assert len(files) == len(set(files))
    assert files[0] == result.pool[0].file_path
    assert set(files) == {h.file_path for h in result.pool}
    assert files.index(Path("notes/cats.txt")) < files.index(Path("notes/food.md"))


def test_rank_files_does_not_change_the_hits():
    hits = [hit("a#0-1", "a"), hit("a#1-2", "a")]
    rank_files(hits)
    assert ids(hits) == ["a#0-1", "a#1-2"]
