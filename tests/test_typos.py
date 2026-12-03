# typos in questions (R1 part 3, D131): an unknown word finds the near words of the index, in the same group (D130)
# the search is SymSpell: every word of the index with up to k letters deleted, so a question needs only lookups
import random
import statistics
import time

import pytest

from rag_fs.index.greeklish import GreeklishLookup, expand_query
from rag_fs.index.tokenizer import STOP_WORDS
from rag_fs.index.typos import PREFIX, TypoIndex, deletions, max_distance, osa_distance


# --- how far a typo may be: like fuzziness AUTO of Elasticsearch ---

@pytest.mark.parametrize("word,k", [("", 0), ("a", 0), ("ab", 0), ("abc", 1), ("abcde", 1), ("abcdef", 2),
                                    ("πτυχιακη", 2), ("internationalization", 2)])
def test_max_distance(word, k):
    assert max_distance(word) == k


# --- the distance: insert, delete, change, or swap two letters next to each other, each costs 1 ---

@pytest.mark.parametrize("a,b,d", [
    ("model", "model", 0),
    ("model", "modal", 1),          # change
    ("model", "models", 1),         # insert
    ("model", "mode", 1),           # delete
    ("retreiver", "retriever", 1),  # swap: the most common typing mistake
    ("πτυχιακι", "πτυχιακη", 1),
    ("ab", "ba", 1),
    ("model", "nodal", 2),
    ("", "abc", 3),
    ("", "", 0),
])
def test_osa_distance(a, b, d):
    assert osa_distance(a, b, 5) == d
    assert osa_distance(b, a, 5) == d


# over the limit it stops early and gives limit + 1, whatever the real distance is
def test_osa_distance_limit():
    assert osa_distance("abcdefgh", "zyxwvuts", 2) == 3
    assert osa_distance("a", "abcdefgh", 2) == 3
    assert osa_distance("model", "nodal", 1) == 2
    assert osa_distance("model", "nodal", 2) == 2
    assert osa_distance("aa", "bbbb", 2) == 3        # the last row is near, but the end is 4 away
    assert osa_distance("aa", "bbbb", 5) == 4


# a swap is one edit only when the two letters are next to each other
def test_osa_distance_swap_far_apart():
    assert osa_distance("abcd", "dbca", 5) == 2


# --- the deletions that SymSpell stores ---

def test_deletions():
    assert deletions("abc", 0) == {"abc"}
    assert deletions("abc", 1) == {"abc", "bc", "ac", "ab"}
    assert deletions("abc", 2) == {"abc", "bc", "ac", "ab", "a", "b", "c"}
    assert deletions("aab", 1) == {"aab", "ab", "aa"}
    assert deletions("", 2) == {""}


def test_prefix():
    assert PREFIX == 7


# --- the index ---

def test_finds_a_greek_typo():
    assert TypoIndex({"πτυχιακη": 40}).near("πτυχιακι") == ["πτυχιακη"]


def test_finds_a_swap():
    assert TypoIndex({"retriever": 3}).near("retreiver") == ["retriever"]


# a word of the index is never changed, even if another word is near it
def test_known_word_stays():
    assert TypoIndex({"data": 5, "date": 9}).near("data") == []


def test_two_letters_are_never_corrected():
    assert TypoIndex({"ab": 3}).near("ac") == []


def test_short_words_one_edit():
    index = TypoIndex({"model": 5})
    assert index.near("mdoel") == ["model"]
    assert index.near("mxdxl") == []           # two edits in five letters is another word


def test_long_words_two_edits():
    index = TypoIndex({"retriever": 3})
    assert index.near("retrivr") == ["retriever"]   # two letters missing
    assert index.near("rtrivr") == []               # three


# nearest first, then the most common, then by the word, so the order never changes
def test_ranking():
    index = TypoIndex({"color": 10, "colours": 50, "coleur": 99, "calnur": 1000, "colour2": 5})
    assert index.near("colour") == ["coleur", "colours", "color"]
    assert index.near("colour", limit=4) == ["coleur", "colours", "color", "calnur"]
    assert index.near("colour", limit=None) == ["coleur", "colours", "color", "calnur"]
    assert index.near("colour", limit=1) == ["coleur"]


def test_ties_by_word():
    index = TypoIndex({"mob": 5, "mod": 5, "moa": 5})
    assert index.near("mox") == ["moa", "mob", "mod"]


# an id with a digit or a name with a dot is no typo: inv-2024-0032 is another invoice, not a mistake
def test_words_with_digits_or_joiners_are_not_corrected():
    index = TypoIndex({"cs345": 5, "main.py": 3, "inv": 2})
    assert index.near("cs346") == []
    assert index.near("main.pi") == []
    assert index.near("my_mian") == []
    plain = TypoIndex({"model": 5})
    assert plain.near("model2") == []          # one edit from a word, but it has a digit
    assert plain.near("mo_del") == []


# and they are never the answer either
def test_answers_are_plain_words():
    index = TypoIndex({"model2": 5, "models": 3, "model_s": 9})
    assert index.near("modelz") == ["models"]


# a stop word is never the answer: it would add nothing to the search
def test_no_stop_words():
    assert TypoIndex({"την": 500, "the": 900}).near("τηξ") == []
    assert TypoIndex({"the": 900}).near("thx") == []


# words that are in fewer chunks than min_df are left out (smaller and faster, chosen on dev)
def test_min_df():
    vocab = {"thesis": 1, "basis": 9}
    assert TypoIndex(vocab).near("thesys") == ["thesis"]
    assert TypoIndex(vocab, min_df=2).near("thesys") == []


# the prefix only makes the index smaller: a typo after letter 7 is still found
def test_long_words_past_the_prefix():
    index = TypoIndex({"internationalization": 3})
    assert index.near("internationalisation") == ["internationalization"]
    assert index.near("intrenationalization") == ["internationalization"]
    assert index.near("internationalizatoin") == ["internationalization"]
    assert index.near("internationalizati") == ["internationalization"]


def test_empty_index():
    assert TypoIndex({}).near("model") == []


def test_own_distance():
    index = TypoIndex({"abcdefg": 1, "abc": 1}, distance=lambda w: 1)
    assert index.near("abcdefx") == ["abcdefg"]
    assert index.near("abcdxfx") == []
    assert index.near("abx") == ["abc"]


# the same answers as comparing with every word (the slow, sure way), on random words that are near each other
def test_same_as_comparing_every_word():
    rng = random.Random(7)
    vocab = {"".join(rng.choice("abcde") for _ in range(rng.randint(1, 10))): rng.randint(1, 9) for _ in range(3000)}
    index = TypoIndex(vocab)
    for _ in range(300):
        q = "".join(rng.choice("abcdef") for _ in range(rng.randint(1, 11)))
        if q in vocab:
            continue
        k = max_distance(q)
        expected = sorted((osa_distance(q, w, k), -n, w) for w, n in vocab.items()
                          if k and w not in STOP_WORDS and osa_distance(q, w, k) <= k)
        assert index.near(q, limit=None) == [w for _, _, w in expected], q


# fast: a question must not compare with every word (measured 30/11 on the corpus: about 2 ms a word)
def test_speed():
    rng = random.Random(3)
    letters = "αβγδεζηθικλμνξοπρστυφχψω"
    vocab = {"".join(rng.choice(letters) for _ in range(rng.randint(4, 14))): rng.randint(1, 50) for _ in range(50_000)}
    index = TypoIndex(vocab)
    words = list(vocab)
    times = []
    for _ in range(200):
        w = rng.choice(words)
        q = w[:2] + rng.choice(letters) + w[3:]
        start = time.perf_counter()
        index.near(q)
        times.append(time.perf_counter() - start)
    assert statistics.median(times) < 0.02


# --- greeklish spellings near a key (D129 point 5): "kateftian" leaves out the θ ---

def test_greeklish_near_key():
    lookup = GreeklishLookup({"κατευθειαν": 7, "κατευθεια": 50})
    assert lookup.to_greek("kateftian") == ["κατευθειαν"]


# the same key wins: a near key is tried only when nothing has the same key
def test_greeklish_same_key_first():
    lookup = GreeklishLookup({"υπολογιστησ": 3, "υπολογιστη": 90})
    assert lookup.to_greek("ypologisths") == ["υπολογιστησ"]


# short keys have too many neighbours: no near keys under 6 letters
def test_greeklish_no_near_short_keys():
    assert GreeklishLookup({"ωρα": 5}).to_greek("wrx") == []


def test_greeklish_near_can_be_off():
    assert GreeklishLookup({"κατευθειαν": 7}, near=False).to_greek("kateftian") == []


# --- in the question: typos go in the group of the word, so they count as one word (D130) ---

VOCAB = {"πτυχιακη": 40, "retriever": 3, "δουλευει": 4, "bm25": 9, "ptyxiak": 1, "readme": 50}


@pytest.fixture
def lookup():
    return GreeklishLookup(VOCAB)


@pytest.fixture
def typos():
    return TypoIndex(VOCAB)


def test_expand_greek_typo(lookup, typos):
    assert expand_query(["πτυχιακι"], lookup, typos) == [["πτυχιακι", "πτυχιακη"]]


def test_expand_known_word(lookup, typos):
    assert expand_query(["πτυχιακη"], lookup, typos) == [["πτυχιακη"]]


def test_expand_english_typo(lookup, typos):
    assert expand_query(["retreiver"], lookup, typos) == [["retreiver", "retriever"]]


# greeklish found the word, so no typos are added on top of it
def test_expand_greeklish_before_typos(lookup, typos):
    assert expand_query(["ptyxiakh"], lookup, typos) == [["ptyxiakh", "πτυχιακη"]]


def test_expand_numbers_are_not_corrected(lookup, typos):
    assert expand_query(["bm26"], lookup, typos) == [["bm26"]]


def test_expand_small_words_still_go(lookup, typos):
    assert expand_query(["ti", "gia", "readme"], lookup, typos) == [["readme"]]


def test_expand_without_typos(lookup):
    assert expand_query(["πτυχιακι", "retreiver"], lookup) == [["πτυχιακι"], ["retreiver"]]
