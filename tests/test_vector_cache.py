# vectors are kept on the disk as soon as they are made (R3.2d, D138, D140)
# so a stop in the middle loses little work, and a text that is in many files is embedded once
import hashlib
import sqlite3

import numpy as np
import pytest

from rag_fs.index.embedder import Embedder, ModelProfile
from rag_fs.index.vector_cache import VectorCache, embed_all, signature, text_key

JINA = ModelProfile("jinaai/jina-embeddings-v5-text-small-retrieval", "Query: ", "Document: ", 2048, True)


# a vector made from the text, the same every time
def vector_of(text, dimension=8):
    seed = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)
    return np.random.default_rng(seed).normal(size=dimension)


class FakeEmbedder(Embedder):  # the same methods, without a real model
    def __init__(self, profile=JINA, dimension=8, fail_on_call=None):  # no super(): nothing is loaded
        self.profile = profile
        self.dimension = dimension
        self.batch_size = 8
        self.calls = []
        self.fail_on_call = fail_on_call

    def embed_documents(self, texts):
        self.calls.append(list(texts))
        if self.fail_on_call == len(self.calls):
            raise KeyboardInterrupt  # the user pressed ctrl+c
        return np.array([vector_of(t, self.dimension) for t in texts], dtype=np.float32)


@pytest.fixture
def cache(tmp_path):
    cache = VectorCache(tmp_path / "vectors.db")
    yield cache
    cache.close()


def as_float16(vectors):
    return np.asarray(vectors, dtype=np.float16).astype(np.float32)


# --- the key of a text ---

def test_key_is_sha256():
    key = text_key("sig", "κείμενο")
    assert key == hashlib.sha256("sig\0κείμενο".encode("utf-8")).hexdigest()
    assert len(key) == 64 and key == text_key("sig", "κείμενο")


def test_key_changes():
    keys = {text_key("a", "b"), text_key("a", "c"), text_key("x", "b"), text_key("a", "b "), text_key("a", "")}
    assert len(keys) == 5


# the signature and the text cannot be mixed up
def test_key_border():
    assert text_key("a\nb", "c") != text_key("a", "b\nc")
    assert text_key("ab", "c") != text_key("a", "bc")


# what changes the vector of a document changes the signature; the question prefix and fp16 do not
def test_signature():
    base = signature(JINA)
    assert JINA.name in base
    assert signature(ModelProfile("BAAI/bge-m3", "", "", 2048, True)) != base
    assert signature(ModelProfile(JINA.name, "Query: ", "Document: ", 512, True)) != base
    assert signature(ModelProfile(JINA.name, "Query: ", "Doc: ", 2048, True)) != base
    assert signature(ModelProfile(JINA.name, "Q: ", "Document: ", 2048, False)) == base


# --- the cache ---

def test_put_and_get(cache):
    vectors = np.array([[0.5, -1.25, 3.0], [1 / 3, 2 / 3, 1.0]], dtype=np.float32)
    cache.put("s", ["k1", "k2"], vectors)
    found = cache.get(["k2", "k1", "nope"])
    assert set(found) == {"k1", "k2"}
    assert found["k1"].dtype == np.float32 and found["k1"].tolist() == [0.5, -1.25, 3.0]
    assert np.allclose(found["k2"], vectors[1], rtol=1e-3)
    assert len(cache) == 2


# float16 on the disk: half the space, the same direction
def test_float16_keeps_the_direction(cache):
    vectors = np.random.default_rng(0).normal(size=(50, 1024)).astype(np.float32)
    cache.put("s", [f"k{i}" for i in range(50)], vectors)
    found = cache.get([f"k{i}" for i in range(50)])
    for i in range(50):
        a, b = vectors[i], found[f"k{i}"]
        assert a @ b / (np.linalg.norm(a) * np.linalg.norm(b)) > 0.99999
        assert b.tolist() == as_float16(a).tolist()


def test_empty(cache):
    assert cache.get([]) == {} and len(cache) == 0
    cache.put("s", [], np.zeros((0, 4)))
    assert len(cache) == 0


def test_one_vector_per_key(cache):
    with pytest.raises(ValueError):
        cache.put("s", ["a", "b"], np.zeros((1, 4)))


def test_put_again_replaces(cache):
    cache.put("s", ["a"], [[1.0, 2.0]])
    cache.put("s", ["a"], [[3.0, 4.0]])
    assert cache.get(["a"])["a"].tolist() == [3.0, 4.0] and len(cache) == 1


# sqlite has a limit of values in one question: 32.766 in most builds, 999 in old ones, and the corpus has 35.146 chunks
def test_many_keys(cache):
    cache.db.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 999)
    keys = [f"k{i}" for i in range(2500)]
    cache.put("s", keys, np.ones((2500, 2)))
    assert len(cache.get(keys + ["x", "y"])) == 2500


def test_kept_after_closing(tmp_path):
    path = tmp_path / "deep" / "folder" / "vectors.db"
    first = VectorCache(path)
    first.put("s", ["a"], [[1.0, 2.0]])
    first.close()
    second = VectorCache(path)
    assert second.get(["a"])["a"].tolist() == [1.0, 2.0]
    second.close()


# what is put is on the disk at once, also for another reader while this one is open
def test_saved_at_once(tmp_path):
    path = tmp_path / "vectors.db"
    cache = VectorCache(path)
    cache.put("s", ["a", "b"], [[1.0], [2.0]])
    other = sqlite3.connect(path)
    assert other.execute("SELECT COUNT(*) FROM vectors").fetchone()[0] == 2
    other.close()
    cache.close()


# --- one model at a time: how much it keeps, and removing it (L69) ---

def test_signatures(cache):
    assert cache.signatures() == {}
    cache.put("jina", ["a", "b"], np.ones((2, 2)))
    cache.put("qwen", ["c"], np.ones((1, 2)))
    assert cache.signatures() == {"jina": 2, "qwen": 1}


def test_remove_one_model(cache):
    cache.put("jina", ["a", "b"], np.ones((2, 2)))
    cache.put("qwen", ["c"], np.ones((1, 2)))
    assert cache.remove("qwen") == 1
    assert cache.signatures() == {"jina": 2}
    assert set(cache.get(["a", "b", "c"])) == {"a", "b"}
    assert cache.remove("qwen") == 0 and cache.remove("nobody") == 0


# the same key put again by another signature belongs to the last one
def test_put_again_moves_the_key(cache):
    cache.put("old", ["a"], [[1.0]])
    cache.put("new", ["a"], [[2.0]])
    assert cache.signatures() == {"new": 1}


# removing gives the space back to the disk, not only to sqlite
def test_remove_frees_the_disk(tmp_path):
    path = tmp_path / "vectors.db"
    cache = VectorCache(path)
    cache.put("big", [f"k{i}" for i in range(2000)], np.ones((2000, 256)))
    cache.put("small", ["x"], [[1.0]])
    before = path.stat().st_size
    cache.remove("big")
    assert path.stat().st_size < before / 4
    assert cache.get(["x"])["x"].tolist() == [1.0]
    cache.close()


def test_removed_at_once(tmp_path):
    path = tmp_path / "vectors.db"
    cache = VectorCache(path)
    cache.put("a", ["k"], [[1.0]])
    cache.remove("a")
    other = sqlite3.connect(path)
    assert other.execute("SELECT COUNT(*) FROM vectors").fetchone()[0] == 0
    other.close()
    cache.close()


# --- embed_all ---

def test_all_new(cache):
    embedder = FakeEmbedder()
    texts = ["aa", "b", "cccc"]
    vectors = embed_all(embedder, cache, texts)
    assert cache.signatures() == {signature(JINA): 3}
    assert vectors.dtype == np.float32 and vectors.shape == (3, 8)
    for row, text in zip(vectors, texts):
        assert row.tolist() == as_float16(vector_of(text)).tolist()
    assert len(cache) == 3


# the second time everything comes from the cache, and it is exactly the same
def test_second_time_from_the_cache(cache):
    texts = ["aa", "b", "cccc"]
    first = embed_all(FakeEmbedder(), cache, texts)
    embedder = FakeEmbedder()
    second = embed_all(embedder, cache, texts)
    assert embedder.calls == []
    assert second.tolist() == first.tolist()


def test_only_the_new_ones(cache):
    embed_all(FakeEmbedder(), cache, ["a", "b"])
    embedder = FakeEmbedder()
    vectors = embed_all(embedder, cache, ["b", "new", "a"])
    assert embedder.calls == [["new"]]
    assert vectors[1].tolist() == as_float16(vector_of("new")).tolist()


# copies of a file give the same text: it is embedded once
def test_copies_once(cache):
    embedder = FakeEmbedder()
    vectors = embed_all(embedder, cache, ["same", "other", "same", "same"])
    assert sorted(t for call in embedder.calls for t in call) == ["other", "same"]
    assert vectors[0].tolist() == vectors[2].tolist() == vectors[3].tolist()


def test_order_is_kept(cache):
    texts = ["z", "yyyyy", "xx", "wwwwwwww", "v"]
    vectors = embed_all(FakeEmbedder(), cache, texts, save_every=2)
    assert [row.tolist() for row in vectors] == [as_float16(vector_of(t)).tolist() for t in texts]


# groups of save_every, the longest texts first: similar lengths together waste less, and a too big batch fails at once
def test_groups_longest_first(cache):
    embedder = FakeEmbedder()
    embed_all(embedder, cache, ["a", "bbbb", "cc", "ddd", "eeeee"], save_every=2)
    assert embedder.calls == [["eeeee", "bbbb"], ["ddd", "cc"], ["a"]]


def test_same_length_by_key(cache):
    embedder = FakeEmbedder()
    texts = ["ab", "cd", "ef", "gh"]
    embed_all(embedder, cache, texts, save_every=10)
    sign = signature(JINA)
    assert embedder.calls == [sorted(texts, key=lambda t: text_key(sign, t))]


def test_progress(cache):
    seen = []
    embed_all(FakeEmbedder(), cache, ["a", "bb", "ccc", "a", "dddd", "eeeee"], save_every=2,
              progress=lambda done, total: seen.append((done, total)))
    assert seen == [(2, 5), (4, 5), (5, 5)]


def test_no_progress_when_nothing_is_new(cache):
    embed_all(FakeEmbedder(), cache, ["a"])
    seen = []
    embed_all(FakeEmbedder(), cache, ["a"], progress=lambda done, total: seen.append((done, total)))
    assert seen == []


# ctrl+c in the middle: the groups before it are kept, and the next time it goes on from there
def test_stop_and_go_on(tmp_path):
    path = tmp_path / "vectors.db"
    texts = ["a", "bb", "ccc", "dddd", "eeeee", "ffffff"]
    cache = VectorCache(path)
    with pytest.raises(KeyboardInterrupt):
        embed_all(FakeEmbedder(fail_on_call=3), cache, texts, save_every=2)
    reopened = VectorCache(path)
    assert len(reopened) == 4
    embedder = FakeEmbedder()
    vectors = embed_all(embedder, reopened, texts, save_every=2)
    assert embedder.calls == [["bb", "a"]]
    assert reopened.signatures() == {signature(JINA): 6}
    assert [row.tolist() for row in vectors] == [as_float16(vector_of(t)).tolist() for t in texts]
    reopened.close()
    cache.close()


# another model, or other settings, does not take the vectors of the first
def test_other_model_does_not_share(cache):
    embed_all(FakeEmbedder(), cache, ["a", "b"])
    other = FakeEmbedder(profile=ModelProfile("BAAI/bge-m3", "", "", 2048, True))
    embed_all(other, cache, ["a", "b"])
    assert sorted(other.calls[0]) == ["a", "b"]
    shorter = FakeEmbedder(profile=ModelProfile(JINA.name, "Query: ", "Document: ", 512, True))
    embed_all(shorter, cache, ["a"])
    assert shorter.calls == [["a"]]
    assert len(cache) == 5
    assert sorted(cache.signatures().values()) == [1, 2, 2]


# after removing a model its texts are embedded again
def test_after_remove_embedded_again(cache):
    embed_all(FakeEmbedder(), cache, ["a", "b"])
    cache.remove(signature(JINA))
    embedder = FakeEmbedder()
    embed_all(embedder, cache, ["a", "b"])
    assert sorted(embedder.calls[0]) == ["a", "b"]


def test_no_texts(cache):
    embedder = FakeEmbedder(dimension=6)
    vectors = embed_all(embedder, cache, [])
    assert vectors.shape == (0, 6) and vectors.dtype == np.float32 and embedder.calls == []


def test_does_not_change_the_texts(cache):
    texts = ["b", "a", "b"]
    embed_all(FakeEmbedder(), cache, texts)
    assert texts == ["b", "a", "b"]


@pytest.mark.parametrize("save_every", [0, -1])
def test_save_every_must_be_positive(cache, save_every):
    with pytest.raises(ValueError):
        embed_all(FakeEmbedder(), cache, ["a"], save_every=save_every)


def test_save_every_default(cache):
    embedder = FakeEmbedder()
    embed_all(embedder, cache, [f"t{i}" for i in range(600)])
    assert [len(call) for call in embedder.calls] == [256, 256, 88]
