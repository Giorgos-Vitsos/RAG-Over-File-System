# the saved vector index (R3.3a, D143): the vectors of the chunks in one file, so a search does not embed them again
# the rule: what is loaded answers exactly as what was saved; vectors of other chunks, of another model,
# of older code or a damaged file are an error that says what to run, never a wrong answer
import pickle
from pathlib import Path

import numpy as np
import pytest

from rag_fs.index import store, vectors
from rag_fs.index.store import SearchIndex, load_labeled, save_labeled
from rag_fs.index.vectors import VectorIndex
from rag_fs.models import Chunk

JINA = "jinaai/jina-embeddings-v5-text-nano|2048|Document: "


def chunk(chunk_id, path="notes.txt", text="text"):
    return Chunk(chunk_id=chunk_id, file_path=Path(path), char_start=0, char_end=len(text), text=text, index_text=text,
                 content_type="narrative", chunk_strategy="content_aware")


CHUNKS = [chunk("a#0", "σχολή/πτυχιακή.docx"), chunk("a#1", "σχολή/πτυχιακή.docx"), chunk("b#0", "src/retriever.py"),
          chunk("c#0", "money.txt")]
VECTORS = [[1, 0, 0], [0.9, 0.1, 0], [0, 1, 0], [0, 0, -3]]
QUESTIONS = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1], [0.5, -0.2, 0.1], [0, 0, 0]]


def answers(index):
    return [index.search(np.array(q, dtype=np.float32), n=10) for q in QUESTIONS]


@pytest.fixture
def index():
    return VectorIndex.build(CHUNKS, VECTORS)


@pytest.fixture
def path(tmp_path):
    return tmp_path / "vectors-content_aware.pkl"


def same(one, other):
    assert one.chunk_ids == other.chunk_ids
    assert one.file_paths == other.file_paths
    assert one.matrix.dtype == other.matrix.dtype == np.float32
    assert np.array_equal(one.matrix, other.matrix)


# --- there and back ---

def test_there_and_back(index, path):
    index.save(path, "abc", JINA)
    loaded = VectorIndex.load(path, "abc", JINA)
    assert isinstance(loaded, VectorIndex)
    same(loaded, index)
    assert answers(loaded) == answers(index)
    assert loaded.search(np.array([1, 0, 0]), 1) == [("a#0", 1.0)]


def test_save_changes_nothing(index, path):
    before = answers(index)
    matrix = index.matrix.copy()
    index.save(path, "abc", JINA)
    assert answers(index) == before
    assert np.array_equal(index.matrix, matrix)


def test_empty_index(path):
    VectorIndex().save(path, "abc", JINA)
    loaded = VectorIndex.load(path, "abc", JINA)
    assert len(loaded) == 0
    assert loaded.search(np.array([1, 0, 0])) == []
    loaded.add(CHUNKS[:1], VECTORS[:1])          # and it can grow like a new one
    assert loaded.search(np.array([1, 0, 0])) == [("a#0", 1.0)]


# the size of the real one: bge-m3 or jina vectors, every number comes back exactly, and as float32
def test_big_index_exactly(path):
    rows = np.random.default_rng(7).normal(size=(3000, 1024)).astype(np.float32)
    big = VectorIndex.build([chunk(f"f{i}#0", f"f{i}.txt") for i in range(3000)], rows)
    big.save(path, "abc", JINA)
    loaded = VectorIndex.load(path, "abc", JINA)
    same(loaded, big)
    question = rows[1234] + 0.01
    assert loaded.search(question, 5) == big.search(question, 5)
    assert path.stat().st_size < 1.5 * rows.nbytes       # the numbers as they are, not as text


# the whole reason to save: loading embeds nothing and normalizes nothing again
def test_load_builds_nothing(index, path, monkeypatch):
    index.save(path, "abc", JINA)
    before = answers(index)

    def no(*args, **kwargs):
        raise AssertionError("built again")
    monkeypatch.setattr(VectorIndex, "add", no)
    monkeypatch.setattr(VectorIndex, "build", no)
    loaded = VectorIndex.load(path, "abc", JINA)
    monkeypatch.undo()
    assert answers(loaded) == before


# a loaded index changes like any other (R3.1), and is saved again
def test_loaded_index_can_change(index, path):
    index.save(path, "abc", JINA)
    loaded = VectorIndex.load(path, "abc", JINA)
    loaded.remove([Path("σχολή")])
    loaded.add([chunk("new#0", "new.txt")], [[0, 0, 1]])
    loaded.save(path, "def", JINA)
    again = VectorIndex.load(path, "def", JINA)
    fresh = VectorIndex.build([CHUNKS[2], CHUNKS[3], chunk("new#0", "new.txt")], [VECTORS[2], VECTORS[3], [0, 0, 1]])
    same(again, fresh)


# --- where it is saved ---

def test_makes_the_folders(index, tmp_path):
    path = tmp_path / "data" / "index" / "vectors.pkl"
    index.save(path, "abc", JINA)
    same(VectorIndex.load(path, "abc", JINA), index)


def test_greek_path_with_spaces(index, tmp_path):
    path = tmp_path / "τα αρχεία μου" / "διανύσματα 1.pkl"
    index.save(path, "abc", JINA)
    same(VectorIndex.load(path, "abc", JINA), index)


def test_save_again_replaces(index, path):
    VectorIndex.build([chunk("old#0")], [[1, 1, 1]]).save(path, "one", JINA)
    index.save(path, "two", JINA)
    same(VectorIndex.load(path, "two", JINA), index)
    with pytest.raises(ValueError):
        VectorIndex.load(path, "one", JINA)


def test_leaves_one_file(index, path):
    index.save(path, "abc", JINA)
    index.save(path, "abc", JINA)
    assert list(path.parent.iterdir()) == [path]


# a save that stops half way leaves the old file as it was (a lambda cannot be saved, so the save fails)
def test_failed_save_keeps_the_old_file(index, path):
    index.save(path, "abc", JINA)
    before = path.read_bytes()
    broken = VectorIndex.build(CHUNKS, VECTORS)
    broken.extra = lambda: 0
    with pytest.raises(Exception):
        broken.save(path, "def", JINA)
    assert path.read_bytes() == before
    same(VectorIndex.load(path, "abc", JINA), index)
    index.save(path, "def", JINA)
    same(VectorIndex.load(path, "def", JINA), index)


# the BM25 index and the vectors live side by side and do not touch each other
def test_next_to_the_bm25_index(index, tmp_path):
    bm25 = SearchIndex.build(CHUNKS)
    bm25.save(tmp_path / "index-content_aware.pkl", "abc")
    index.save(tmp_path / "vectors-content_aware.pkl", "abc", JINA)
    assert isinstance(SearchIndex.load(tmp_path / "index-content_aware.pkl", "abc"), SearchIndex)
    same(VectorIndex.load(tmp_path / "vectors-content_aware.pkl", "abc", JINA), index)


# --- a file that must not be used: an error that says to run embed ---

def test_no_file(path):
    with pytest.raises(FileNotFoundError, match="run embed"):
        VectorIndex.load(path, "abc", JINA)


def test_folder_in_its_place(tmp_path):
    with pytest.raises(FileNotFoundError, match="run embed"):
        VectorIndex.load(tmp_path, "abc", JINA)


# the chunks changed since the vectors were made: source is the sha256 of the chunks file
@pytest.mark.parametrize("source", ["abd", "", "ABC", "abc "])
def test_other_chunks(index, path, source):
    index.save(path, "abc", JINA)
    with pytest.raises(ValueError, match="run embed"):
        VectorIndex.load(path, source, JINA)


# another model in the yaml: its vectors mean other things, even with the same size (the signature of vector_cache)
@pytest.mark.parametrize("model", ["BAAI/bge-m3|2048|", "jinaai/jina-embeddings-v5-text-nano|1024|Document: ",
                                   "jinaai/jina-embeddings-v5-text-nano|2048|Document:",
                                   "jinaai/jina-embeddings-v5-text-nano|2048|", "", "JINAAI/jina-embeddings-v5-text-nano|2048|Document: "])
def test_other_model(index, path, model):
    index.save(path, "abc", JINA)
    with pytest.raises(ValueError, match="run embed"):
        VectorIndex.load(path, "abc", model)


def test_other_version(index, path, monkeypatch):
    monkeypatch.setattr(vectors, "VERSION", vectors.VERSION + 1)
    index.save(path, "abc", JINA)
    monkeypatch.undo()
    with pytest.raises(ValueError, match="run embed"):
        VectorIndex.load(path, "abc", JINA)


# a change in the BM25 code does not throw away 46 minutes of embeddings, and the other way round
def test_versions_are_apart(index, path, tmp_path, monkeypatch):
    monkeypatch.setattr(store, "VERSION", store.VERSION + 1)
    index.save(path, "abc", JINA)
    monkeypatch.undo()
    same(VectorIndex.load(path, "abc", JINA), index)
    monkeypatch.setattr(vectors, "VERSION", vectors.VERSION + 1)
    SearchIndex.build(CHUNKS).save(tmp_path / "bm25.pkl", "abc")
    monkeypatch.undo()
    assert isinstance(SearchIndex.load(tmp_path / "bm25.pkl", "abc"), SearchIndex)


@pytest.mark.parametrize("content", [b"", b"hello", b"\x00" * 100, b"\x80\x05", b'{"version": 1}', "διανύσματα".encode(),
                                     pickle.dumps(None), pickle.dumps([1, 2]), pickle.dumps({"a": 1}),
                                     np.zeros((4, 3), dtype=np.float32).tobytes()])
def test_not_an_index(path, content):
    path.write_bytes(content)
    with pytest.raises(ValueError, match="run embed"):
        VectorIndex.load(path, "abc", JINA)


@pytest.mark.parametrize("part", [0.1, 0.5, 0.9, 0.999])
def test_cut_file(index, path, part):
    index.save(path, "abc", JINA)
    data = path.read_bytes()
    path.write_bytes(data[:int(len(data) * part)])
    with pytest.raises(ValueError, match="run embed"):
        VectorIndex.load(path, "abc", JINA)


def test_cut_by_one_byte(index, path):
    index.save(path, "abc", JINA)
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="run embed"):
        VectorIndex.load(path, "abc", JINA)


def label(source="abc", model=JINA):
    return {"version": vectors.VERSION, "source": source, "model": model}


# the right label, but something else where the vectors should be
@pytest.mark.parametrize("other", [None, [1, 2], "vectors", {"matrix": 1}, np.zeros((4, 3), dtype=np.float32)])
def test_something_else_inside(path, other):
    path.write_bytes(pickle.dumps(label()) + pickle.dumps(other))
    with pytest.raises(ValueError, match="run embed"):
        VectorIndex.load(path, "abc", JINA)


# the BM25 index is not vectors, and vectors are not a BM25 index, even with the same chunks
def test_bm25_file_is_not_vectors(path):
    SearchIndex.build(CHUNKS).save(path, "abc")
    with pytest.raises(ValueError, match="run embed"):
        VectorIndex.load(path, "abc", JINA)


def test_vectors_file_is_not_bm25(index, path):
    index.save(path, "abc", JINA)
    with pytest.raises(ValueError, match="run index"):
        SearchIndex.load(path, "abc")


def test_bm25_inside_with_the_vector_label(path):
    path.write_bytes(pickle.dumps(label()) + pickle.dumps(SearchIndex.build(CHUNKS)))
    with pytest.raises(ValueError, match="run embed"):
        VectorIndex.load(path, "abc", JINA)


@pytest.mark.parametrize("gone", [b"crag_fs.index.no_such_file\nThing\n.", b"crag_fs.index.vectors\nNoSuchClass\n."])
def test_saved_by_older_code(path, gone):
    path.write_bytes(pickle.dumps(label()) + gone)
    with pytest.raises(ValueError, match="run embed"):
        VectorIndex.load(path, "abc", JINA)


# --- the label is read first: a wrong label does not read the big part at all ---

READ = []


def read_the_big_part():
    READ.append(1)
    return None


class Big:
    def __reduce__(self):
        return (read_the_big_part, ())


@pytest.mark.parametrize("source,model,read", [("abc", JINA, 1), ("abd", JINA, 0), ("abc", "BAAI/bge-m3|2048|", 0)])
def test_label_first(path, source, model, read):
    READ.clear()
    path.write_bytes(pickle.dumps(label()) + pickle.dumps(Big()))
    with pytest.raises(ValueError, match="run embed"):
        VectorIndex.load(path, source, model)
    assert len(READ) == read


# --- the two helpers that both indexes use ---

def test_helpers_there_and_back(tmp_path):
    path = tmp_path / "x" / "thing.pkl"
    save_labeled(path, {"kind": "test", "n": 1}, {"ένα": [1, 2]})
    assert load_labeled(path, {"kind": "test", "n": 1}, dict, "make") == {"ένα": [1, 2]}


@pytest.mark.parametrize("wrong", [{"kind": "test", "n": 2}, {"kind": "test"}, {"kind": "test", "n": 1, "more": 0}, {}])
def test_helpers_need_the_same_label(tmp_path, wrong):
    path = tmp_path / "thing.pkl"
    save_labeled(path, {"kind": "test", "n": 1}, {"a": 1})
    with pytest.raises(ValueError, match="run make"):
        load_labeled(path, wrong, dict, "make")


def test_helpers_need_the_kind(tmp_path):
    path = tmp_path / "thing.pkl"
    save_labeled(path, {"n": 1}, [1, 2])
    with pytest.raises(ValueError, match="run make"):
        load_labeled(path, {"n": 1}, dict, "make")


def test_helpers_say_what_to_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="run make"):
        load_labeled(tmp_path / "none.pkl", {"n": 1}, dict, "make")


# the BM25 file keeps its shape (label, then the index): the index of the real corpus need not be made again
def test_bm25_file_is_as_before(path):
    bm25 = SearchIndex.build(CHUNKS)
    path.write_bytes(pickle.dumps({"version": store.VERSION, "source": "abc"}) + pickle.dumps(bm25))
    loaded = SearchIndex.load(path, "abc")
    assert loaded.search("text") == bm25.search("text") != []
    bm25.save(path, "abc")
    with path.open("rb") as f:
        assert pickle.load(f) == {"version": store.VERSION, "source": "abc"}
        assert isinstance(pickle.load(f), SearchIndex)
