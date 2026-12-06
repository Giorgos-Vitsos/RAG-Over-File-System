# the saved search index (R2.3): BM25, greeklish and typos in one file, so a search does not build them again
# the rule: what is loaded answers exactly as what was saved, and an old or damaged file is an error, never a wrong answer
import os
import pickle
import subprocess
import sys
from pathlib import Path

import pytest

from rag_fs.index import keyword, store
from rag_fs.index.greeklish import GreeklishLookup, expand_query
from rag_fs.index.keyword import KeywordIndex
from rag_fs.index.store import SearchIndex
from rag_fs.index.tokenizer import TokenizerOptions, tokenize
from rag_fs.index.typos import TypoIndex
from rag_fs.models import Chunk


def chunk(chunk_id, index_text, path="notes.txt"):
    return Chunk(chunk_id=chunk_id, file_path=Path(path), char_start=0, char_end=len(index_text),
                 text=index_text, index_text=index_text, content_type="narrative", chunk_strategy="content_aware")


CHUNKS = [chunk("thesis", "Η πτυχιακή μου δουλεύει", "σχολή/πτυχιακή.docx"),
          chunk("retr", "the retriever finds chunks, retriever", "src/retriever.py"),
          chunk("other", "άλλο κείμενο για budget_2024.xlsx", "money.txt"),
          chunk("empty", "!!!", "x.txt")]
# a word as it is, greeklish, typos in Greek and in Latin, a file name, many words, an unknown word, nothing
QUESTIONS = ["retriever", "ptyxiakh", "πτυχιακι", "retreiver", "budget_2024.xlsx", "douleyei to keimeno", "zzzzzz", ""]


def ask(index, question):
    groups = expand_query(tokenize(question, index.keyword.options), index.lookup, index.typos)
    return index.keyword.search(groups, n=100)


def answers(index):
    return {q: ask(index, q) for q in QUESTIONS}


@pytest.fixture
def index():
    return SearchIndex.build(CHUNKS)


@pytest.fixture
def path(tmp_path):
    return tmp_path / "index.pkl"


# --- build: the three parts, made from the same chunks ---

def test_build(index):
    assert isinstance(index.keyword, KeywordIndex)
    assert isinstance(index.lookup, GreeklishLookup)
    assert isinstance(index.typos, TypoIndex)
    assert len(index.keyword) == 4


@pytest.mark.parametrize("question,first", [("retriever", "retr"), ("ptyxiakh", "thesis"), ("πτυχιακι", "thesis"),
                                            ("retreiver", "retr"), ("budget_2024.xlsx", "other")])
def test_build_answers(index, question, first):
    assert ask(index, question)[0][0] == first


# greeklish and typos need in how many chunks each word is (df), not its column: the most common word comes first
def test_build_uses_the_frequencies():
    index = SearchIndex.build([chunk("1", "model πωλη"), chunk("2", "model πωλη"), chunk("3", "modem πολη")])
    assert index.typos.near("modeo") == ["model", "modem"]
    assert index.lookup.to_greek("poli") == ["πωλη", "πολη"]


def test_build_options():
    options = TokenizerOptions(stop_words=False)
    index = SearchIndex.build(CHUNKS, options=options)
    assert index.keyword.options == options
    assert [h[0] for h in index.keyword.search([["the"]])] == ["retr"]


def test_build_in_parallel():
    assert answers(SearchIndex.build(CHUNKS, workers=2)) == answers(SearchIndex.build(CHUNKS))


def test_build_same_ids():
    with pytest.raises(ValueError):
        SearchIndex.build([CHUNKS[0], CHUNKS[0]])


# --- save and load ---

def test_there_and_back(index, path):
    index.save(path, "abc")
    loaded = SearchIndex.load(path, "abc")
    assert isinstance(loaded, SearchIndex)
    assert answers(loaded) == answers(index)
    assert ask(loaded, "ptyxiakh") != []
    assert loaded.keyword.document_frequencies() == index.keyword.document_frequencies()
    assert loaded.keyword.file_paths == index.keyword.file_paths


def test_settings_are_saved(path):
    index = SearchIndex.build(CHUNKS, options=TokenizerOptions(stop_words=False))
    index.keyword.k1, index.keyword.b = 2.0, 0.5
    index.save(path, "abc")
    loaded = SearchIndex.load(path, "abc")
    assert (loaded.keyword.options, loaded.keyword.k1, loaded.keyword.b) == (TokenizerOptions(stop_words=False), 2.0, 0.5)
    assert answers(loaded) == answers(index)


def test_save_changes_nothing(index, path):
    before = answers(index)
    index.save(path, "abc")
    assert answers(index) == before


def test_empty_index(path):
    SearchIndex.build([]).save(path, "abc")
    loaded = SearchIndex.load(path, "abc")
    assert len(loaded.keyword) == 0
    assert ask(loaded, "retriever") == []


# the whole reason to save: loading builds nothing again
def test_load_builds_nothing(index, path, monkeypatch):
    index.save(path, "abc")
    before = answers(index)

    def no(*args, **kwargs):
        raise AssertionError("built again")
    monkeypatch.setattr(TypoIndex, "__init__", no)
    monkeypatch.setattr(GreeklishLookup, "__init__", no)
    monkeypatch.setattr(KeywordIndex, "__init__", no)
    monkeypatch.setattr(keyword, "tokenize_all", no)
    assert answers(SearchIndex.load(path, "abc")) == before


# saved by one process, loaded by another (Python gives other hash() numbers to each process)
@pytest.mark.parametrize("seed", ["1", "2"])
def test_other_process(index, path, seed):
    index.save(path, "abc")
    code = ("import sys; from pathlib import Path; from rag_fs.index.store import SearchIndex; "
            "i = SearchIndex.load(Path(sys.argv[1]), 'abc'); "
            "print(i.typos.near('retreiver') == ['retriever'], i.lookup.to_greek('ptyxiakh') == ['πτυχιακη'], "
            "i.keyword.search([['retriever']])[0][0])")
    env = dict(os.environ, PYTHONHASHSEED=seed, PYTHONPATH=os.pathsep.join(sys.path))
    out = subprocess.run([sys.executable, "-c", code, str(path)], capture_output=True, text=True, env=env)
    assert out.stdout.split() == ["True", "True", "retr"], out.stderr


# a loaded index can change like any other (R2.2), and be saved again
def test_loaded_index_can_change(index, path):
    index.save(path, "abc")
    loaded = SearchIndex.load(path, "abc")
    loaded.keyword.remove([Path("money.txt")])
    loaded.keyword.add([chunk("new", "kiwi retriever", "new.txt")])
    loaded.save(path, "def")
    again = SearchIndex.load(path, "def")
    fresh = KeywordIndex.build([CHUNKS[0], CHUNKS[1], CHUNKS[3], chunk("new", "kiwi retriever", "new.txt")])
    for groups in [[["kiwi"]], [["retriever"]], [["budget"]], [["πτυχιακη"], ["kiwi"]]]:
        assert again.keyword.search(groups) == fresh.search(groups)


# --- where it is saved ---

def test_makes_the_folders(index, tmp_path):
    path = tmp_path / "data" / "index" / "i.pkl"
    index.save(path, "abc")
    assert answers(SearchIndex.load(path, "abc")) == answers(index)


def test_greek_path_with_spaces(index, tmp_path):
    path = tmp_path / "τα αρχεία μου" / "ευρετήριο 1.pkl"
    index.save(path, "abc")
    assert answers(SearchIndex.load(path, "abc")) == answers(index)


def test_save_again_replaces(index, path):
    SearchIndex.build([chunk("old", "kiwi")]).save(path, "one")
    index.save(path, "two")
    assert answers(SearchIndex.load(path, "two")) == answers(index)
    with pytest.raises(ValueError):
        SearchIndex.load(path, "one")


def test_leaves_one_file(index, path):
    index.save(path, "abc")
    index.save(path, "abc")
    assert list(path.parent.iterdir()) == [path]


# a save that stops half way leaves the old file as it was (a lambda cannot be saved, so the save fails)
def test_failed_save_keeps_the_old_file(index, path):
    index.save(path, "abc")
    before = path.read_bytes()
    broken = SearchIndex.build(CHUNKS)
    broken.keyword.extra = lambda: 0
    with pytest.raises(Exception):
        broken.save(path, "def")
    assert path.read_bytes() == before
    assert answers(SearchIndex.load(path, "abc")) == answers(index)
    index.save(path, "def")                      # and the next save works
    assert answers(SearchIndex.load(path, "def")) == answers(index)


# --- a file that must not be used: an error that says what to do ---

def test_no_file(path):
    with pytest.raises(FileNotFoundError, match="run index"):
        SearchIndex.load(path, "abc")


def test_folder_in_its_place(tmp_path):
    with pytest.raises(FileNotFoundError, match="run index"):
        SearchIndex.load(tmp_path, "abc")


# the chunks changed since it was saved: source is the sha256 of the chunks file
@pytest.mark.parametrize("source", ["abd", "", "ABC", "abc "])
def test_other_chunks(index, path, source):
    index.save(path, "abc")
    with pytest.raises(ValueError, match="run index"):
        SearchIndex.load(path, source)


# the code of the index changed since it was saved
def test_other_version(index, path, monkeypatch):
    monkeypatch.setattr(store, "VERSION", store.VERSION + 1)
    index.save(path, "abc")
    monkeypatch.undo()
    with pytest.raises(ValueError, match="run index"):
        SearchIndex.load(path, "abc")


@pytest.mark.parametrize("content", [b"", b"hello", b"\x00" * 100, b"\x80\x05", b'{"version": 1}', "ευρετήριο".encode(),
                                     pickle.dumps(None), pickle.dumps([1, 2]), pickle.dumps({"a": 1})])
def test_not_an_index(path, content):
    path.write_bytes(content)
    with pytest.raises(ValueError, match="run index"):
        SearchIndex.load(path, "abc")


@pytest.mark.parametrize("part", [0.1, 0.5, 0.9, 0.999])
def test_cut_file(index, path, part):
    index.save(path, "abc")
    data = path.read_bytes()
    path.write_bytes(data[:int(len(data) * part)])
    with pytest.raises(ValueError, match="run index"):
        SearchIndex.load(path, "abc")


def test_cut_by_one_byte(index, path):
    index.save(path, "abc")
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="run index"):
        SearchIndex.load(path, "abc")


# the right start, but something else where the index should be
@pytest.mark.parametrize("other", [None, [1, 2], "index", {"keyword": 1}])
def test_something_else_inside(index, path, other):
    path.write_bytes(pickle.dumps({"version": store.VERSION, "source": "abc"}) + pickle.dumps(other))
    with pytest.raises(ValueError, match="run index"):
        SearchIndex.load(path, "abc")


# saved by older code: it needs a file or a class that the code does not have any more
@pytest.mark.parametrize("gone", [b"crag_fs.index.no_such_file\nThing\n.", b"crag_fs.index.store\nNoSuchClass\n."])
def test_saved_by_older_code(path, gone):
    path.write_bytes(pickle.dumps({"version": store.VERSION, "source": "abc"}) + gone)
    with pytest.raises(ValueError, match="run index"):
        SearchIndex.load(path, "abc")
