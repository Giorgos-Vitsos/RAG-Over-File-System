# the BM25 index (R2.1, D125, D130, D132): word counts per chunk in a sparse matrix, BM25 worked out when a question comes
# a question comes as groups of variants (D130): each group counts as one word, with the counts of its variants added
# and its df the chunks that have any of them
import random
import statistics
import time
from pathlib import Path

import pytest

from rag_fs.index.greeklish import GreeklishLookup, expand_query
from rag_fs.index.keyword import B, K1, KeywordIndex, tokenize_all
from rag_fs.index.tokenizer import TokenizerOptions, tokenize
from rag_fs.index.typos import TypoIndex
from rag_fs.models import Chunk


def chunk(chunk_id, index_text, path="notes.txt"):
    return Chunk(chunk_id=chunk_id, file_path=Path(path), char_start=0, char_end=len(index_text),
                 text=index_text, index_text=index_text, content_type="narrative", chunk_strategy="content_aware")


def words(query):
    return [[t] for t in tokenize(query)]


# three chunks small enough to work out by hand:
# c1 = apple banana apple (3 words), c2 = banana cherry (2), c3 = cherry cherry cherry date (4)
# N = 3, average length = 3, k1 = 1.2, b = 0.75
# idf = ln(1 + (N - df + 0.5) / (df + 0.5)):  df 1 -> 0.980829,  df 2 -> 0.470004
# score = idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / average))
SMALL = [chunk("c1", "apple banana apple"), chunk("c2", "banana cherry"), chunk("c3", "cherry cherry cherry date")]


@pytest.fixture
def small():
    return KeywordIndex.build(SMALL)


def scores(hits):
    return {chunk_id: pytest.approx(score, rel=1e-9) for chunk_id, score in hits}


def test_defaults():
    assert (K1, B) == (1.2, 0.75)


# --- the scores, worked out by hand ---

def test_one_word_in_one_chunk(small):
    # apple: df 1, c1 has it twice: 0.980829 * 2 * 2.2 / (2 + 1.2 * (0.25 + 0.75 * 3/3))
    assert small.search([["apple"]]) == [("c1", pytest.approx(1.3486402228911236))]


# a longer chunk needs more of the word for the same score: c3 has cherry 3 times in 4 words
def test_length_matters(small):
    assert small.search([["cherry"]]) == [("c3", pytest.approx(0.6893386562270789)),
                                          ("c2", pytest.approx(0.5442147286003255))]


# the scores of the words of the question are added
def test_words_add_up(small):
    hits = small.search([["banana"], ["cherry"]])
    assert [h[0] for h in hits] == ["c2", "c3", "c1"]
    assert scores(hits) == {"c2": 1.088429457200651, "c3": 0.6893386562270789, "c1": 0.47000362924573563}


# --- groups (D130): the variants of one word count as one word ---

# apple and date as one group: df is the union (c1 and c3, so 2), tf is the sum of the variants
def test_group_is_one_word(small):
    hits = small.search([["apple", "date"]])
    assert scores(hits) == {"c1": 0.6462549902128865, "c3": 0.4136031937362474}


# the same two words as two groups give other scores: each has df 1, so a higher idf
def test_group_is_not_two_words(small):
    hits = small.search([["apple"], ["date"]])
    assert scores(hits) == {"c1": 1.3486402228911236, "c3": 0.8631297426503192}


# c2 has both variants: it is counted once in df (union: c1, c2, c3, so df 3, not 4), and its tf is 1 + 1
# idf = ln(1 + 0.5 / 3.5) = 0.133531
def test_group_df_counts_each_chunk_once(small):
    hits = small.search([["banana", "cherry"]])
    assert scores(hits) == {"c1": 0.13353139262452257, "c2": 0.20259935432686185, "c3": 0.19584604251596646}


# two variants in the same chunk add their counts, but the group still counts once
def test_variants_in_one_chunk_add_counts():
    index = KeywordIndex.build([chunk("a", "ωρα ορα"), chunk("b", "ωρα αλλο"), chunk("c", "αλλο κειμενο")])
    group = dict(index.search([["ωρα", "ορα"]]))
    one = dict(index.search([["ωρα"], ["ορα"]]))
    assert group["a"] > group["b"]
    assert group["a"] < one["a"]           # as two words it would count twice


def test_unknown_variants_are_left_out(small):
    assert small.search([["apple", "zzz"]]) == small.search([["apple"]])


def test_variant_given_twice_counts_once(small):
    assert small.search([["apple", "apple"]]) == small.search([["apple"]])


def test_unknown_group_adds_nothing(small):
    assert small.search([["zzz"]]) == []
    assert small.search([["apple"], ["zzz"]]) == small.search([["apple"]])


# a word asked twice counts twice, as in Lucene and rank-bm25
def test_group_given_twice_counts_twice(small):
    once = dict(small.search([["apple"]]))
    twice = dict(small.search([["apple"], ["apple"]]))
    assert twice["c1"] == pytest.approx(2 * once["c1"])


# --- what comes back ---

def test_empty_question(small):
    assert small.search([]) == []
    assert small.search([[]]) == []


def test_n(small):
    assert [h[0] for h in small.search([["banana"], ["cherry"]], n=1)] == ["c2"]
    assert len(small.search([["banana"], ["cherry"]], n=100)) == 3
    assert small.search([["apple"]], n=0) == []
    assert small.search([["banana"], ["cherry"]], n=-1) == []


# chunks without any word of the question are not returned (score 0)
def test_no_zero_scores(small):
    assert [h[0] for h in small.search([["apple"]])] == ["c1"]


# equal scores: by chunk id, so the order is the same on every run
def test_ties_by_chunk_id():
    index = KeywordIndex.build([chunk("b", "same words"), chunk("c", "same words"), chunk("a", "same words"),
                                chunk("d", "other")])
    assert [h[0] for h in index.search([["same"]])] == ["a", "b", "c"]


def test_types(small):
    chunk_id, score = small.search([["apple"]])[0]
    assert type(chunk_id) is str and type(score) is float


def test_search_changes_nothing(small):
    first = small.search([["banana"], ["cherry"]])
    small.search([["apple", "date"]])
    assert small.search([["banana"], ["cherry"]]) == first


# --- building ---

def test_empty_index():
    index = KeywordIndex.build([])
    assert len(index) == 0
    assert index.search([["apple"]]) == []
    assert index.document_frequencies() == {}


# chunks without any word (only signs) are in the index but never found
def test_chunks_without_words():
    index = KeywordIndex.build([chunk("a", "!!! ---"), chunk("b", "...")])
    assert len(index) == 2
    assert index.search([["a"]]) == []


# a chunk without words still counts in N and in the average length (0 words):
# N = 2, average 0.5, idf = ln(2), score = ln(2) * 2.2 / (1 + 1.2 * (0.25 + 0.75 * 1 / 0.5))
def test_one_chunk_without_words_among_others():
    index = KeywordIndex.build([chunk("a", "!!!"), chunk("b", "apple")])
    assert index.search([["apple"]]) == [("b", pytest.approx(0.4919109023328644))]


def test_chunk_ids_must_be_unique():
    with pytest.raises(ValueError):
        KeywordIndex.build([chunk("a", "apple"), chunk("a", "banana")])


def test_length(small):
    assert len(small) == 3


# df: in how many chunks each word is, the vocabulary that greeklish and typos need
def test_document_frequencies(small):
    assert small.document_frequencies() == {"apple": 1, "banana": 2, "cherry": 2, "date": 1}


# the index uses index_text (with the File: header), not text
def test_uses_index_text():
    c = Chunk(chunk_id="a", file_path=Path("x.txt"), char_start=0, char_end=5, text="apple",
              index_text="File: x.txt\nbanana", content_type="narrative", chunk_strategy="content_aware")
    index = KeywordIndex.build([c])
    assert index.search([["banana"]]) != []
    assert index.search([["apple"]]) == []


# the words are the tokenizer's: names in parts, no accents, final sigma, stop words out
def test_uses_the_tokenizer():
    index = KeywordIndex.build([chunk("a", "BoardMovement της Πτυχιακής"), chunk("b", "other")])
    for word in ["boardmovement", "board", "movement", "πτυχιακησ"]:
        assert index.search([[word]]) != [], word
    assert index.search([["της"]]) == []


def test_tokenizer_options():
    texts = [chunk("a", "the apple"), chunk("b", "other")]
    assert KeywordIndex.build(texts).search([["the"]]) == []
    kept = KeywordIndex.build(texts, options=TokenizerOptions(stop_words=False))
    assert [h[0] for h in kept.search([["the"]])] == ["a"]
    # the index keeps them: a question must be tokenized the same way, and they are saved with it (R2.3)
    assert kept.options == TokenizerOptions(stop_words=False)
    assert KeywordIndex.build(texts).options == TokenizerOptions()


def test_own_k1_and_b():
    index = KeywordIndex.build(SMALL, k1=2.0, b=0.0)
    # b = 0: length does not matter; idf(1) * 2 * 3 / (2 + 2)
    assert index.search([["apple"]]) == [("c1", pytest.approx(0.9808292530117263 * 6 / 4))]


# --- tokenizing in parallel gives the same as one by one ---

TEXTS = ["BoardMovement in main.py", "Η πτυχιακή μου", "inv-2024-0031 budget_2024.xlsx", "", "!!!",
         "the quick brown fox", "C:\\Users\\me\\file.txt"] * 20


def test_tokenize_all_one_worker():
    assert tokenize_all(TEXTS) == [tokenize(t) for t in TEXTS]


def test_tokenize_all_in_parallel():
    assert tokenize_all(TEXTS, workers=3) == [tokenize(t) for t in TEXTS]


def test_tokenize_all_options():
    options = TokenizerOptions(stop_words=False)
    assert tokenize_all(TEXTS, options, workers=2) == [tokenize(t, options) for t in TEXTS]


def test_tokenize_all_empty():
    assert tokenize_all([], workers=4) == []


def test_build_in_parallel_is_the_same():
    chunks = [chunk(f"c{i}", t) for i, t in enumerate(TEXTS)]
    one = KeywordIndex.build(chunks)
    many = KeywordIndex.build(chunks, workers=3)
    for query in [[["board"]], [["πτυχιακη"], ["μου"]], [["2024"]], [["fox", "brown"]]]:
        assert one.search(query, n=200) == many.search(query, n=200)


# --- done when (plan, Step 7): an exact name finds its own chunk first ---

NAMES = [
    chunk("code", "def compute_player_movement(self, speed):\n    return speed", "game/player.py"),
    chunk("notes1", "player movement notes: the player movement is slow, player movement again", "notes/game.md"),
    chunk("notes2", "movement of the player, movement speed, player speed", "notes/ideas.md"),
    chunk("file", "File: finance/budget_2024.xlsx\nrent 400 food 200", "finance/budget_2024.xlsx"),
    chunk("other", "budget for 2024: budget budget 2024 2024", "notes/money.md"),
    chunk("empty", "File: docs/empty_report.pdf", "docs/empty_report.pdf"),
]


@pytest.mark.parametrize("query,first", [
    ("compute_player_movement", "code"),
    ("budget_2024.xlsx", "file"),
    ("empty_report", "empty"),
])
def test_exact_name_first(query, first):
    index = KeywordIndex.build(NAMES)
    assert index.search(words(query))[0][0] == first


# --- with greeklish and typos (D129, D131): the question goes through expand_query ---

GREEK = [chunk("thesis", "Η πτυχιακή μου δουλεύει"), chunk("other", "άλλο κείμενο για κάτι"),
         chunk("retr", "the retriever finds chunks")]


@pytest.fixture
def greek():
    index = KeywordIndex.build(GREEK)
    vocab = index.document_frequencies()
    return index, GreeklishLookup(vocab), TypoIndex(vocab)


@pytest.mark.parametrize("query,first", [("ptyxiakh", "thesis"), ("πτυχιακι", "thesis"), ("retreiver", "retr"),
                                         ("douleyei", "thesis")])
def test_expanded_question(greek, query, first):
    index, lookup, typos = greek
    groups = expand_query(tokenize(query), lookup, typos)
    assert index.search(groups)[0][0] == first


# --- fast: a question only reads the columns of its words ---

def test_speed():
    rng = random.Random(5)
    vocab = ["".join(rng.choice("abcdefghijklmnop") for _ in range(rng.randint(3, 9))) for _ in range(3000)]
    chunks = [chunk(f"c{i}", " ".join(rng.choice(vocab) for _ in range(40))) for i in range(5000)]
    index = KeywordIndex.build(chunks)
    times = []
    for _ in range(100):
        groups = [[rng.choice(vocab) for _ in range(3)] for _ in range(5)]
        start = time.perf_counter()
        index.search(groups)
        times.append(time.perf_counter() - start)
    assert statistics.median(times) < 0.01
