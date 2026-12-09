# the vector index (R3.1, D125, D136): the vectors of the chunks in memory, exact cosine search
# no model here: the vectors are written by hand
import statistics
import time
from pathlib import Path

import numpy as np
import pytest

from rag_fs.index.vectors import VectorIndex
from rag_fs.models import Chunk


def chunk(chunk_id, path="notes.txt"):
    return Chunk(chunk_id=chunk_id, file_path=Path(path), char_start=0, char_end=4, text="text", index_text="text",
                 content_type="narrative", chunk_strategy="content_aware")


def chunks(*ids):
    return [chunk(i) for i in ids]


def ids(hits):
    return [h[0] for h in hits]


# an index where the chunk id is also the path: {"a.txt": vector}
def index_of(vectors):
    return VectorIndex.build([chunk(path, path) for path in vectors], list(vectors.values()))


# --- scores: the cosine of the angle, by hand ---

def test_scores_by_hand():
    index = VectorIndex.build(chunks("same", "near", "side", "back"), [[1, 0], [3, 4], [0, 1], [-1, 0]])
    assert index.search([1, 0]) == [("same", 1.0), ("near", pytest.approx(0.6, abs=1e-5)), ("side", 0.0), ("back", -1.0)]


def test_three_dimensions():
    index = VectorIndex.build(chunks("a", "b"), [[1, 2, 2], [2, 0, 0]])
    assert index.search([0, 3, 4]) == [("a", pytest.approx(14 / 15, abs=2e-5)), ("b", 0.0)]


# only the direction counts, not how long a vector is
@pytest.mark.parametrize("size", [0.001, 1, 250])
def test_length_does_not_count(size):
    index = VectorIndex.build(chunks("long", "near"), [[0, 100 * size], [0.6 * size, 0.8 * size]])
    assert index.search([0.6 / size, 0.8 / size]) == [("near", pytest.approx(1.0, abs=1e-5)), ("long", pytest.approx(0.8, abs=1e-5))]


def test_scores_are_floats():
    (found, score), = VectorIndex.build(chunks("a"), [[1, 0]]).search([1, 1])
    assert type(found) is str and type(score) is float


# the model gives float16 arrays, and they must not be changed
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_array_types(dtype):
    vectors, query = np.array([[3, 4], [100, 0]], dtype=dtype), np.array([30, 40], dtype=dtype)
    index = VectorIndex.build(chunks("a", "b"), vectors)
    assert index.search(query) == [("a", pytest.approx(1.0, abs=1e-5)), ("b", pytest.approx(0.6, abs=1e-5))]
    assert vectors.tolist() == [[3, 4], [100, 0]] and query.tolist() == [30, 40]
    assert index.matrix.dtype == np.float32


# float16 cannot hold 300 * 300: the length must be found in float32
def test_big_float16():
    index = VectorIndex.build(chunks("a"), np.array([[300, 400]], dtype=np.float16))
    assert index.search([3, 4]) == [("a", pytest.approx(1.0, abs=1e-5))]


# --- n and the order ---

@pytest.mark.parametrize("n,expected", [(1, 1), (3, 3), (5, 5), (50, 5), (0, 0), (-2, 0)])
def test_n(n, expected):
    index = VectorIndex.build(chunks(*"abcde"), [[1, i] for i in range(5)])
    assert ids(index.search([1, 0], n)) == list("abcde")[:expected]


def test_n_default():
    index = VectorIndex.build(chunks(*[f"c{i:02}" for i in range(30)]), [[1, i] for i in range(30)])
    assert ids(index.search([1, 0])) == [f"c{i:02}" for i in range(10)]


# every chunk has a score, also the ones that point elsewhere: with few chunks they come too
def test_negative_scores_stay():
    index = VectorIndex.build(chunks("a", "b"), [[-1, 0], [-1, -1]])
    assert ids(index.search([1, 0])) == ["b", "a"]


# same score: the order of the ids, also when not all of them fit
@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6])
def test_ties(n):
    index = VectorIndex.build(chunks("d", "b", "top", "a", "c", "low"), [[1, 1], [1, 1], [1, 0], [1, 1], [1, 1], [0, 1]])
    assert ids(index.search([1, 0], n)) == ["top", "a", "b", "c", "d", "low"][:n]


# copies of a file have the same vector, but a multiplication of many rows can differ in the last digits: without
# rounding the order of the copies is random (a few can still fall on the edge of the rounding)
def test_ties_of_many_copies():
    in_order = 0
    for seed in range(20):
        rng = np.random.default_rng(seed)
        names = [f"c{i:03}" for i in rng.permutation(501)]
        index = VectorIndex.build(chunks(*names), np.tile(rng.normal(size=384), (501, 1)))
        in_order += ids(index.search(rng.normal(size=384), 100)) == [f"c{i:03}" for i in range(100)]
    assert in_order >= 18


# --- the edges ---

def test_empty_index():
    assert VectorIndex().search([1, 0]) == [] and len(VectorIndex()) == 0
    assert VectorIndex.build([], []).search([1, 0]) == []
    assert VectorIndex.build([], np.zeros((0, 8))).search([1, 0]) == []


# a vector of zeros has no direction: score 0, not nan
def test_zero_vector():
    index = VectorIndex.build(chunks("zero", "a", "back"), [[0, 0], [1, 1], [-1, 0]])
    assert index.search([1, 0]) == [("a", pytest.approx(0.707107, abs=1e-5)), ("zero", 0.0), ("back", -1.0)]
    assert index.search([0, 0]) == [("a", 0.0), ("back", 0.0), ("zero", 0.0)]


# a model in float16 can give nan: it must be seen, not become a wrong order
@pytest.mark.parametrize("wrong", [float("nan"), float("inf")])
def test_not_a_number(wrong):
    with pytest.raises(ValueError):
        VectorIndex.build(chunks("a", "b"), [[1, 0], [wrong, 1]])
    index = VectorIndex.build(chunks("a"), [[1, 0]])
    with pytest.raises(ValueError):
        index.search([1, wrong])


@pytest.mark.parametrize("vectors", [[[1, 0]], [[1, 0], [0, 1], [1, 1]], []])
def test_one_vector_per_chunk(vectors):
    with pytest.raises(ValueError):
        VectorIndex.build(chunks("a", "b"), vectors)


# the vectors of another model
def test_other_dimension():
    index = VectorIndex.build(chunks("a"), [[1, 0]])
    with pytest.raises(ValueError):
        index.search([1, 0, 0])
    with pytest.raises(ValueError):
        index.add(chunks("b"), [[1, 0, 0]])


# --- add ---

def test_add():
    index = VectorIndex.build(chunks("a"), [[1, 0]])
    index.add(chunks("b", "c"), [[5, 5], [0, 2]])
    assert len(index) == 3
    assert index.search([0, 1]) == [("c", 1.0), ("b", pytest.approx(0.707107, abs=1e-5)), ("a", 0.0)]


def test_add_to_empty():
    index = VectorIndex()
    index.add(chunks("a"), [[3, 4]])
    assert index.search([3, 4]) == [("a", pytest.approx(1.0, abs=1e-5))]


def test_add_nothing():
    index = VectorIndex.build(chunks("a"), [[1, 0]])
    index.add([], [])
    assert index.search([1, 0]) == [("a", 1.0)]


# an add that fails leaves the index as it was
@pytest.mark.parametrize("new,vectors", [(["b", "a"], [[0, 1], [0, 1]]), (["b", "b"], [[0, 1], [0, 1]]), (["b"], [[0, 1, 0]]),
                                         (["b"], [[float("nan"), 1]]), (["b", "c"], [[0, 1]])])
def test_add_fails(new, vectors):
    index = VectorIndex.build(chunks("a"), [[1, 0]])
    with pytest.raises(ValueError):
        index.add(chunks(*new), vectors)
    assert len(index) == 1 and index.search([1, 0]) == [("a", 1.0)]
    index.add(chunks("z"), [[0, 1]])
    assert ids(index.search([0, 1])) == ["z", "a"]


def test_build_same_id():
    with pytest.raises(ValueError):
        VectorIndex.build(chunks("a", "a"), [[1, 0], [0, 1]])


# --- remove: as in the keyword index ---

FILES = {"a.txt": [1, 0], "a.txt.bak": [1, 1], "dir/b.txt": [1, 2], "dir/sub/c.txt": [1, 3], "dir2/d.txt": [1, 4],
         "pack.zip/in.txt": [1, 5]}


@pytest.mark.parametrize("gone", [["a.txt"], ["dir"], ["dir/sub"], ["pack.zip"], ["a.txt", "pack.zip"], list(FILES), ["no.txt"], []])
def test_remove(gone):
    index = index_of(FILES)
    left = {path: v for path, v in FILES.items() if not any(path == g or path.startswith(g + "/") for g in gone)}
    assert index.remove([Path(g) for g in gone]) == len(FILES) - len(left)
    assert len(index) == len(left)
    assert index.search([1, 0]) == index_of(left).search([1, 0])


# all the chunks of a file
def test_remove_many_chunks():
    index = VectorIndex.build([chunk("a1", "a.txt"), chunk("b1", "b.txt"), chunk("a2", "a.txt")], [[1, 0], [1, 1], [0, 1]])
    assert index.remove([Path("a.txt")]) == 2
    assert index.search([1, 0]) == [("b1", pytest.approx(0.707107, abs=1e-5))]


def test_remove_twice():
    index = index_of(FILES)
    assert [index.remove([Path("a.txt")]), index.remove([Path("a.txt")])] == [1, 0]


# a file that changed: its old chunks go and the new ones come, with the same ids
def test_changed_file():
    index = index_of(FILES)
    index.remove([Path("a.txt")])
    index.add([chunk("a.txt", "a.txt")], [[0, 1]])
    assert index.search([0, 1], 1) == [("a.txt", 1.0)]


# after everything is gone it can start again, even with another model
def test_start_again():
    index = index_of(FILES)
    index.remove([Path(p) for p in FILES])
    assert index.search([1, 0]) == []
    index.add(chunks("new"), [[0, 1, 0]])
    assert index.search([0, 1, 0]) == [("new", 1.0)]


# after any changes: the same answers as a new index
@pytest.mark.parametrize("seed", range(6))
def test_random_changes(seed):
    rng = np.random.default_rng(seed)
    index, now, made = VectorIndex(), {}, 0
    for _ in range(40):
        if rng.random() < 0.6 or not now:
            new = {f"d{rng.integers(4)}/f{made + i}.txt": rng.normal(size=8) for i in range(rng.integers(1, 5))}
            made += 5
            index.add([chunk(p, p) for p in new], list(new.values()))
            now.update(new)
        else:
            gone = list(rng.choice(list(now), size=min(len(now), 2), replace=False))
            if rng.random() < 0.2:
                gone.append("d1")
            index.remove([Path(g) for g in gone])
            now = {p: v for p, v in now.items() if p not in gone and not ("d1" in gone and p.startswith("d1/"))}
        query = rng.normal(size=8)
        got, fresh = index.search(query, 7), index_of(now).search(query, 7)
        assert ids(got) == ids(fresh) and [h[1] for h in got] == pytest.approx([h[1] for h in fresh], abs=3e-5)
        assert len(index) == len(now)


# --- speed: the search must not sort every chunk in python ---

def test_search_is_fast():
    rng = np.random.default_rng(0)
    index = VectorIndex.build(chunks(*[f"c{i}" for i in range(40_000)]), rng.normal(size=(40_000, 32)))
    times = []
    for _ in range(15):
        query = rng.normal(size=32)
        start = time.perf_counter()
        index.search(query, 10)
        times.append(time.perf_counter() - start)
    assert statistics.median(times) < 0.030  # alone ~0.2 ms, sorting every chunk ~60 ms; 8 test workers at once can give 12 ms
