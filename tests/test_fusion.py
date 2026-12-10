"""Tests for rrf: reciprocal rank fusion of ranked lists (D147).

Each ranking is a list of (chunk_id, score) as the indexes return it, best first.
Only the positions count, never the scores: a chunk at position p (from 1) in a list
gets 1/(k + p) from that list, and the scores of all lists are added.
Ties go to the smaller chunk_id, so the order is the same on every run.
"""
import copy

import pytest

from rag_fs.config import RetrievalConfig
from rag_fs.retrieve.fusion import rrf


def ranking(*ids):
    """A ranked list with made-up, falling scores, like the indexes return."""
    return [(chunk_id, 100.0 - place) for place, chunk_id in enumerate(ids)]


def ids_of(result):
    return [chunk_id for chunk_id, _ in result]


# ---------- the example from the explanation ----------

def test_hand_example_order():
    bm25 = ranking("A", "B", "C")
    dense = ranking("B", "D", "A")
    assert ids_of(rrf([bm25, dense], k=60)) == ["B", "A", "D", "C"]


def test_hand_example_scores():
    result = dict(rrf([ranking("A", "B", "C"), ranking("B", "D", "A")], k=60))
    assert result["A"] == pytest.approx(1 / 61 + 1 / 63)
    assert result["B"] == pytest.approx(1 / 62 + 1 / 61)
    assert result["C"] == pytest.approx(1 / 63)
    assert result["D"] == pytest.approx(1 / 62)


# ---------- positions start at 1, scores are ignored ----------

def test_first_place_is_position_one_not_zero():
    (top, score), = rrf([ranking("A")], k=60)
    assert top == "A"
    assert score == pytest.approx(1 / 61)


def test_single_list_keeps_its_order():
    ids = ["c3", "a1", "b2", "z9", "m5"]
    result = rrf([ranking(*ids)], k=60)
    assert ids_of(result) == ids
    assert [s for _, s in result] == pytest.approx([1 / (60 + p) for p in range(1, 6)])


def test_input_scores_are_ignored():
    by_rank = rrf([ranking("A", "B", "C"), ranking("C", "B", "A")], k=60)
    weird = rrf([[("A", 0.001), ("B", 0.0), ("C", -5.0)],
                 [("C", 9999.0), ("B", 3.0), ("A", 2.9)]], k=60)
    assert by_rank == weird


def test_scores_on_different_scales_do_not_matter():
    # BM25 scores ~10-50, cosine ~0.3-0.7: a huge score must not win by itself
    bm25 = [("A", 48.0), ("B", 12.0)]
    dense = [("B", 0.71), ("A", 0.30)]
    result = dict(rrf([bm25, dense], k=60))
    assert result["A"] == pytest.approx(result["B"])


# ---------- chunks found by only one list ----------

def test_chunk_in_one_list_gets_one_term():
    result = dict(rrf([ranking("A", "B"), ranking("C")], k=60))
    assert result["B"] == pytest.approx(1 / 62)
    assert result["C"] == pytest.approx(1 / 61)


def test_found_by_both_beats_top_of_one():
    # 2nd in both lists: 2/62 > 1/61
    result = rrf([ranking("X", "both"), ranking("Y", "both")], k=60)
    assert ids_of(result)[0] == "both"


def test_every_chunk_appears_once():
    result = rrf([ranking("A", "B", "C"), ranking("C", "B", "A", "D")], k=60)
    assert sorted(ids_of(result)) == ["A", "B", "C", "D"]


# ---------- ties ----------

def test_tie_goes_to_smaller_chunk_id():
    # both first in one list each: same score
    result = rrf([ranking("b"), ranking("a")], k=60)
    assert ids_of(result) == ["a", "b"]
    assert result[0][1] == result[1][1]


def test_tie_order_does_not_depend_on_list_order():
    first = rrf([ranking("zeta", "beta"), ranking("alpha", "gamma")], k=60)
    second = rrf([ranking("alpha", "gamma"), ranking("zeta", "beta")], k=60)
    assert ids_of(first) == ids_of(second) == ["alpha", "zeta", "beta", "gamma"]


def test_tie_with_real_chunk_ids():
    a = "University/x.pdf#0-100"
    b = "University/x.pdf#100-200"
    assert ids_of(rrf([ranking(b), ranking(a)], k=60)) == [a, b]


def test_list_order_does_not_change_result():
    one = ranking("A", "B", "C", "D")
    two = ranking("D", "C", "E")
    assert ids_of(rrf([one, two], k=60)) == ids_of(rrf([two, one], k=60))


# ---------- n ----------

def test_n_cuts_the_result():
    result = rrf([ranking("A", "B", "C"), ranking("D", "E", "F")], k=60, n=4)
    assert len(result) == 4
    assert ids_of(result) == ["A", "D", "B", "E"]


def test_n_cuts_after_fusion_not_before():
    # "late" is 3rd in both lists; with n=1 it must still win over the two 1sts
    # only if fusion happened over the full lists first: 2/63 > 1/61
    result = rrf([ranking("x", "y", "late"), ranking("p", "q", "late")], k=60, n=1)
    assert ids_of(result) == ["late"]


def test_n_larger_than_everything():
    assert len(rrf([ranking("A", "B"), ranking("B", "C")], k=60, n=100)) == 3


def test_n_none_returns_all():
    assert len(rrf([ranking("A", "B"), ranking("C")], k=60, n=None)) == 3


def test_n_default_returns_all():
    assert len(rrf([ranking(*[f"c{i}" for i in range(50)])], k=60)) == 50


def test_n_zero_returns_nothing():
    assert rrf([ranking("A")], k=60, n=0) == []


def test_negative_n_is_an_error():
    with pytest.raises(ValueError):
        rrf([ranking("A")], k=60, n=-1)


# ---------- k ----------

def test_k_default_is_the_config_value():
    lists = [ranking("A", "B"), ranking("B", "C")]
    assert rrf(lists) == rrf(lists, k=RetrievalConfig().rrf_k)


def test_k_changes_the_scores():
    result = dict(rrf([ranking("A", "B")], k=0))
    assert result["A"] == pytest.approx(1.0)
    assert result["B"] == pytest.approx(0.5)


def test_k_changes_the_order():
    # A: 1st in list one only. B: 3rd in both.
    # k=60: 1/61 < 2/63, B wins.  k=0: 1/1 > 2/3, A wins.
    lists = [ranking("A", "x", "B"), ranking("y", "z", "B")]
    assert ids_of(rrf(lists, k=60))[0] == "B"
    assert ids_of(rrf(lists, k=0))[0] == "A"


def test_negative_k_is_an_error():
    with pytest.raises(ValueError):
        rrf([ranking("A")], k=-1)


# ---------- empty and odd inputs ----------

def test_no_lists():
    assert rrf([], k=60) == []


def test_empty_lists():
    assert rrf([[], []], k=60) == []


def test_one_empty_one_full():
    assert ids_of(rrf([[], ranking("A", "B")], k=60)) == ["A", "B"]


def test_three_lists():
    result = dict(rrf([ranking("A"), ranking("A"), ranking("B", "A")], k=60))
    assert result["A"] == pytest.approx(2 / 61 + 1 / 62)
    assert result["B"] == pytest.approx(1 / 61)


def test_repeated_id_in_one_list_counts_once_at_best_place():
    result = dict(rrf([[("A", 3.0), ("B", 2.0), ("A", 1.0)]], k=60))
    assert result["A"] == pytest.approx(1 / 61)
    assert result["B"] == pytest.approx(1 / 62)


def test_repeated_id_does_not_shift_the_others():
    # B is still at position 2 of its list: positions are not renumbered
    result = dict(rrf([[("A", 3.0), ("B", 2.0), ("A", 1.0), ("C", 0.5)]], k=60))
    assert result["C"] == pytest.approx(1 / 64)


# ---------- output shape and no side effects ----------

def test_result_is_list_of_id_float_pairs():
    result = rrf([ranking("A", "B"), ranking("B")], k=60)
    assert isinstance(result, list)
    for item in result:
        assert isinstance(item, tuple) and len(item) == 2
        assert isinstance(item[0], str) and isinstance(item[1], float)


def test_scores_fall_down_the_list():
    result = rrf([ranking(*"ABCDEFG"), ranking(*"GFEDXYZ")], k=60)
    scores = [s for _, s in result]
    assert scores == sorted(scores, reverse=True)


def test_inputs_are_not_changed():
    lists = [ranking("A", "B", "C"), ranking("C", "D")]
    before = copy.deepcopy(lists)
    rrf(lists, k=60, n=2)
    assert lists == before


def test_same_result_every_time():
    lists = [ranking(*[f"c{i}" for i in range(30)]), ranking(*[f"c{i}" for i in range(29, -1, -1)])]
    assert rrf(lists, k=60) == rrf(lists, k=60)


def test_pool_size_like_real_use():
    # 30 from each list, as the Retriever will call it
    bm25 = ranking(*[f"b{i:02d}" for i in range(30)])
    dense = ranking(*[f"d{i:02d}" for i in range(15)] + [f"b{i:02d}" for i in range(15)])
    result = rrf([bm25, dense], k=60, n=30)
    assert len(result) == 30
    assert len(set(ids_of(result))) == 30
