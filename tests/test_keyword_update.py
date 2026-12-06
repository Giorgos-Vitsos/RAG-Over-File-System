# the BM25 index when files change (R2.2, D132): add and remove, without building everything again
# the rule: after any adds and removes, the index gives exactly what a new build of the same chunks gives
import math
import random
import time
from pathlib import Path

import pytest

from rag_fs.index.keyword import KeywordIndex
from rag_fs.index.tokenizer import TokenizerOptions
from rag_fs.index.typos import TypoIndex
from rag_fs.models import Chunk


def chunk(chunk_id, index_text, path="notes.txt"):
    return Chunk(chunk_id=chunk_id, file_path=Path(path), char_start=0, char_end=len(index_text),
                 text=index_text, index_text=index_text, content_type="narrative", chunk_strategy="content_aware")


C1 = chunk("c1", "apple banana apple", "a.txt")
C2 = chunk("c2", "banana cherry", "b.txt")
C3 = chunk("c3", "cherry cherry cherry date", "c.txt")
QUESTIONS = [[["apple"]], [["banana"]], [["cherry"], ["date"]], [["apple", "date"]], [["banana", "cherry"]], [["zzz"]]]


# the same results as a new build, to the last digit
def same(index, chunks, questions=QUESTIONS, **settings):
    fresh = KeywordIndex.build(chunks, **settings)
    assert len(index) == len(fresh)
    assert index.document_frequencies() == fresh.document_frequencies()
    for groups in questions:
        assert index.search(groups, n=1000) == fresh.search(groups, n=1000), groups


# --- add ---

def test_add_one():
    index = KeywordIndex.build([C1, C2])
    index.add([C3])
    same(index, [C1, C2, C3])


def test_add_many_at_once():
    index = KeywordIndex.build([C1])
    index.add([C2, C3])
    same(index, [C1, C2, C3])


def test_add_to_empty():
    index = KeywordIndex.build([])
    index.add([C1, C2, C3])
    same(index, [C1, C2, C3])
    plain = KeywordIndex()
    plain.add([C1, C2, C3])
    same(plain, [C1, C2, C3])


def test_add_nothing():
    index = KeywordIndex.build([C1, C2, C3])
    index.add([])
    same(index, [C1, C2, C3])


# the old chunks change score too: there are more chunks now and the average length is another
# c1 alone: idf = ln(1 + 0.5 / 1.5), norm = 1.2     c1 of 2: idf = ln(2), average 2.5, norm = 1.2 * (0.25 + 0.75 * 3 / 2.5)
def test_add_changes_the_old_scores():
    index = KeywordIndex.build([C1])
    assert index.search([["apple"]]) == [("c1", pytest.approx(math.log(1 + 0.5 / 1.5) * 4.4 / 3.2))]
    index.add([C2])
    assert index.search([["apple"]]) == [("c1", pytest.approx(math.log(2) * 4.4 / (2 + 1.38)))]


# chunks with no new word, and chunks with only new words
def test_add_known_and_new_words():
    index = KeywordIndex.build([C1])
    same_words, new_words = chunk("x", "banana apple"), chunk("y", "kiwi lemon kiwi")
    index.add([same_words])
    same(index, [C1, same_words])
    index.add([new_words])
    same(index, [C1, same_words, new_words], QUESTIONS + [[["kiwi"]], [["lemon"], ["apple"]]])


# a chunk without words counts in N and in the average length
def test_add_chunk_without_words():
    index = KeywordIndex.build([C1, C2])
    index.add([chunk("x", "!!!")])
    same(index, [C1, C2, chunk("x", "!!!")])


# the new chunks are tokenized with the options of the index, and its k1 and b stay
def test_add_keeps_the_settings():
    options = TokenizerOptions(stop_words=False)
    index = KeywordIndex.build([C1], options=options, k1=2.0, b=0.5)
    extra = chunk("x", "the apple")
    index.add([extra])
    assert [h[0] for h in index.search([["the"]])] == ["x"]
    same(index, [C1, extra], options=options, k1=2.0, b=0.5)


def test_add_in_parallel():
    texts = [chunk(f"p{i}", t) for i, t in enumerate(["apple kiwi", "", "Η πτυχιακή μου", "cherry date date"] * 10)]
    index = KeywordIndex.build([C1, C2])
    index.add(texts, workers=3)
    same(index, [C1, C2, *texts], QUESTIONS + [[["πτυχιακη"]], [["kiwi"]]])


# an id that is already there, or twice in the new ones: an error, and the index stays as it was
@pytest.mark.parametrize("new", [
    [chunk("x", "kiwi"), chunk("c1", "lemon")],
    [chunk("x", "kiwi"), chunk("x", "lemon")],
])
def test_add_same_id(new):
    index = KeywordIndex.build([C1, C2])
    with pytest.raises(ValueError):
        index.add(new)
    same(index, [C1, C2], QUESTIONS + [[["kiwi"]]])
    assert "kiwi" not in index.vocabulary
    index.add([C3])                              # and it still works
    same(index, [C1, C2, C3])


# the index does not touch the list it was given
def test_add_leaves_the_list():
    chunks = [C2, C3]
    index = KeywordIndex.build([C1])
    index.add(chunks)
    index.remove([Path("b.txt")])
    assert chunks == [C2, C3]


# --- remove ---

@pytest.mark.parametrize("path,left", [("a.txt", [C2, C3]), ("b.txt", [C1, C3]), ("c.txt", [C1, C2])])
def test_remove_one_file(path, left):
    index = KeywordIndex.build([C1, C2, C3])
    assert index.remove([Path(path)]) == 1
    same(index, left)


# N = 2, average 2.5: the numbers of what is left, by hand
def test_remove_changes_the_scores():
    index = KeywordIndex.build([C1, C2, C3])
    index.remove([Path("c.txt")])
    assert index.search([["apple"]]) == [("c1", pytest.approx(math.log(2) * 4.4 / (2 + 1.38)))]


# all the chunks of a file go, wherever they are among the others; the answer is how many chunks
def test_remove_all_chunks_of_the_file():
    chunks = [chunk("1", "apple", "x.txt"), C1, chunk("2", "kiwi", "x.txt"), C2, C3, chunk("3", "date", "x.txt")]
    index = KeywordIndex.build(chunks)
    assert index.remove([Path("x.txt")]) == 3
    same(index, [C1, C2, C3], QUESTIONS + [[["kiwi"]]])


def test_remove_many_files():
    index = KeywordIndex.build([C1, C2, C3])
    assert index.remove([Path("a.txt"), Path("c.txt"), Path("a.txt"), Path("none.txt")]) == 2
    same(index, [C2])


@pytest.mark.parametrize("paths", [[], [Path("none.txt")], [Path("A.TXT")]])
def test_remove_nothing(paths):
    index = KeywordIndex.build([C1, C2, C3])
    assert index.remove(paths) == 0
    same(index, [C1, C2, C3])


def test_remove_from_empty():
    index = KeywordIndex.build([])
    assert index.remove([Path("a.txt")]) == 0
    same(index, [])


def test_remove_everything_and_start_again():
    index = KeywordIndex.build([C1, C2, C3])
    assert index.remove([Path("a.txt"), Path("b.txt"), Path("c.txt")]) == 3
    same(index, [])
    assert index.search([["apple"]]) == []
    index.add([C3, C1])
    same(index, [C1, C3])


# a removed file can be removed again: nothing is left to remove
def test_remove_twice():
    index = KeywordIndex.build([C1, C2])
    assert index.remove([Path("a.txt")]) == 1
    assert index.remove([Path("a.txt")]) == 0
    same(index, [C2])


def test_remove_chunk_without_words():
    index = KeywordIndex.build([C1, chunk("x", "!!!", "x.txt"), C2])
    assert index.remove([Path("x.txt")]) == 1
    same(index, [C1, C2])


# the words that only the removed file had are gone from the index: a deleted file leaves nothing behind,
# and the typos do not offer words that are in no file any more
def test_remove_forgets_the_words():
    index = KeywordIndex.build([C1, C2, chunk("x", "retriever banana", "x.txt")])
    index.remove([Path("x.txt")])
    assert set(index.vocabulary) == {"apple", "banana", "cherry"}
    assert TypoIndex(index.document_frequencies()).near("retreiver") == []


# a file inside an archive has the archive in its path: when the archive goes, so do its files, at any depth
def test_remove_archive():
    inside = [chunk("i1", "apple", "pack.zip/in.txt"), chunk("i2", "date", "pack.zip/b.zip/deep.txt")]
    index = KeywordIndex.build([*inside, C1, C2])
    assert index.remove([Path("pack.zip")]) == 2
    same(index, [C1, C2])


def test_remove_one_file_of_an_archive():
    i1, i2 = chunk("i1", "apple", "pack.zip/in.txt"), chunk("i2", "date", "pack.zip/other.txt")
    index = KeywordIndex.build([i1, i2, C1])
    assert index.remove([Path("pack.zip/in.txt")]) == 1
    same(index, [i2, C1])


def test_remove_folder():
    chunks = [chunk("1", "apple", "uni/os/notes.md"), chunk("2", "date", "uni/readme.txt"), C2]
    index = KeywordIndex.build(chunks)
    assert index.remove([Path("uni")]) == 2
    same(index, [C2])


# names that only look alike stay: the same start, the same end, the same name elsewhere
def test_remove_leaves_similar_names():
    others = [chunk("1", "apple", "notes.txt.bak"), chunk("2", "apple", "notes.txt2"), chunk("3", "date", "my/notes.txt"),
              chunk("4", "cherry", "old-notes.txt"), chunk("5", "banana", "notes"), chunk("6", "kiwi", "notes.md")]
    index = KeywordIndex.build([*others, chunk("x", "apple", "notes.txt")])
    assert index.remove([Path("notes.txt")]) == 1
    same(index, others)
    assert index.remove([Path("not")]) == 0


def test_remove_keeps_the_settings():
    options = TokenizerOptions(stop_words=False)
    index = KeywordIndex.build([C1, C2, C3], options=options, k1=2.0, b=0.5)
    index.remove([Path("a.txt")])
    assert (index.options, index.k1, index.b) == (options, 2.0, 0.5)
    same(index, [C2, C3], options=options, k1=2.0, b=0.5)


# --- a file that changed: remove, then add its new chunks ---

def test_changed_file():
    index = KeywordIndex.build([C1, C2, C3])
    new = chunk("c2", "kiwi banana kiwi", "b.txt")     # even with the same id
    index.remove([Path("b.txt")])
    index.add([new])
    same(index, [C1, new, C3], QUESTIONS + [[["kiwi"]]])
    assert [h[0] for h in index.search([["kiwi"]])] == ["c2"]


# removed and added back: exactly as before
def test_there_and_back():
    index = KeywordIndex.build([C1, C2, C3])
    for _ in range(5):
        index.remove([Path("a.txt")])
        index.add([C1])
    same(index, [C1, C2, C3])


# --- many random changes: after each one, the same as a new build ---

@pytest.mark.parametrize("seed", range(8))
def test_random_changes(seed):
    rng = random.Random(seed)
    vocab = [f"{a}{b}x" for a in "abcdefgh" for b in "klmnop"]
    files = [f"{folder}f{i}.txt" for folder in ["", "x/", "x/y.zip/"] for i in range(4)]
    here: list[Chunk] = []
    index = KeywordIndex.build([])
    made = 0
    for _ in range(40):
        if rng.random() < 0.6:
            new = []
            for _ in range(rng.randint(1, 4)):
                made += 1
                text = " ".join(rng.choice(vocab) for _ in range(rng.choice([0, 1, 5, 20])))
                new.append(chunk(f"id{rng.randint(0, 9)}-{made}", text, rng.choice(files)))
            index.add(new)
            here = here + new
        else:
            gone = rng.sample(files + ["x", "x/y.zip", "nothing"], rng.randint(1, 3))
            stay = [c for c in here if not any(Path(g) in [c.file_path, *c.file_path.parents] for g in gone)]
            assert index.remove([Path(g) for g in gone]) == len(here) - len(stay)
            here = stay
        questions = [[[rng.choice(vocab) for _ in range(rng.randint(1, 3))] for _ in range(rng.randint(1, 4))]
                     for _ in range(5)]
        same(index, here, questions)


# --- faster than building again ---

def test_update_is_faster_than_a_build():
    rng = random.Random(5)
    vocab = ["".join(rng.choice("abcdefghijklmnop") for _ in range(rng.randint(3, 9))) for _ in range(3000)]
    chunks = [chunk(f"c{i}", " ".join(rng.choice(vocab) for _ in range(40)), f"f{i // 10}.txt") for i in range(5000)]
    start = time.perf_counter()
    index = KeywordIndex.build(chunks)
    build = time.perf_counter() - start
    start = time.perf_counter()
    index.remove([Path("f7.txt")])
    index.add(chunks[70:80])
    update = time.perf_counter() - start
    print(f"build {build:.3f} s, update {update:.3f} s")
    assert len(index) == 5000
    assert update < build / 5
