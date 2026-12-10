# the embed command (R3.3b, D143): the vectors of the chunks with the model of the yaml, saved next to the BM25 index
# a fake sentence_transformers: no download, no graphics card, a vector made from the words of each text
# every test runs inside tmp_path, so the default paths (data/...) never touch the real ones
import re
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from rag_fs.cli import main
from rag_fs.config import Config, load_config
from rag_fs.index.embedder import profile_for
from rag_fs.index.vector_cache import VectorCache, signature
from rag_fs.index.vectors import VectorIndex
from rag_fs.ingest.file_scanner import file_sha256
from rag_fs.models import Chunk, save_jsonl

DIM = 8
PROMPTS = {"query": "q: ", "document": "d: "}


def vector_of(text):
    vector = np.zeros(DIM)
    for word in re.findall(r"\w+", text.lower()):
        vector[sum(map(ord, word)) % (DIM - 1)] += 1
    vector[DIM - 1] = 0.5
    return vector


class FakeSentenceTransformer:
    made: list = []
    encoded: list = []
    missing: set = set()
    stop_after = None

    def __init__(self, name, device=None, local_files_only=False):
        if name in FakeSentenceTransformer.missing:
            raise OSError("not in the cache")
        FakeSentenceTransformer.made.append((name, device, local_files_only))
        self.prompts = dict(PROMPTS)
        self.max_seq_length = 512
        self.device = "cpu"

    def half(self):
        return self

    def get_embedding_dimension(self):
        return DIM

    def encode(self, texts, prompt=None, batch_size=32, show_progress_bar=None, **settings):
        if FakeSentenceTransformer.stop_after is not None and len(FakeSentenceTransformer.encoded) >= FakeSentenceTransformer.stop_after:
            raise KeyboardInterrupt
        FakeSentenceTransformer.encoded.append({"texts": list(texts), "prompt": prompt, "batch_size": batch_size})
        return np.array([vector_of(t) for t in texts])


@pytest.fixture
def fake(monkeypatch):
    FakeSentenceTransformer.made = []
    FakeSentenceTransformer.encoded = []
    FakeSentenceTransformer.missing = set()
    FakeSentenceTransformer.stop_after = None
    library = types.ModuleType("sentence_transformers")
    library.SentenceTransformer = FakeSentenceTransformer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", library)
    return FakeSentenceTransformer


def encoded_texts(fake):
    return [text for call in fake.encoded for text in call["texts"]]


# index_text is what the chunker gives: the file, then the text (D32: a file without text is found by its name)
def chunk(chunk_id, text, path="notes.txt"):
    return Chunk(chunk_id=chunk_id, file_path=Path(path), char_start=0, char_end=len(text), text=text,
                 index_text=f"File: {path}\n\n{text}", content_type="narrative", chunk_strategy="content_aware")


CHUNKS = [chunk("σχολή/πτυχιακή.docx#0-20", "Η πτυχιακή μου δουλεύει", "σχολή/πτυχιακή.docx"),
          chunk("src/retriever.py#0-40", "the retriever finds chunks", "src/retriever.py"),
          chunk("my notes.txt#0-30", "notes about the retriever", "my notes.txt"),
          chunk("empty.pdf#0-0", "", "empty.pdf")]
MODELS = "models:\n  embedding: fake/model\n  device: cpu\n  batch_size: 3\n"
SIGN = signature(profile_for("fake/model", PROMPTS))


@pytest.fixture
def here(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


def setup(here, chunks=CHUNKS, strategy="content_aware", models=MODELS, index_more="", name="exp.yaml"):
    folder = here / "out" / "chunks"
    folder.mkdir(parents=True, exist_ok=True)
    save_jsonl(chunks, folder / f"chunks-{strategy}.jsonl")
    yaml_file = here / name
    yaml_file.write_text(f"ingest:\n  workers: 1\nchunking:\n  strategy: {strategy}\n  chunks_dir: \"{folder.as_posix()}\"\n"
                         f"index:\n  folder: \"{(here / 'out' / 'index').as_posix()}\"\n{index_more}{models}", encoding="utf-8")
    return yaml_file


def vectors_file(here, strategy="content_aware"):
    return here / "out" / "index" / f"vectors-{strategy}.pkl"


def chunks_file(here, strategy="content_aware"):
    return here / "out" / "chunks" / f"chunks-{strategy}.jsonl"


def embed(capsys, yaml_file):
    main(["embed", str(yaml_file)])
    return capsys.readouterr()


def load(here, strategy="content_aware", sign=SIGN):
    return VectorIndex.load(vectors_file(here, strategy), file_sha256(chunks_file(here, strategy)), sign)


def expected(chunks):
    rows = np.array([vector_of(c.index_text) for c in chunks]).astype(np.float16).astype(np.float32)
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def summary(out):
    found = re.fullmatch(r"Embedded (\d+) chunks, (\d+) new, with (\S+) \((\w+)\) in \d+\.\d s", out.strip())
    assert found, out
    return int(found[1]), int(found[2]), found[3], found[4]


def fails(capsys, *argv):
    with pytest.raises(SystemExit) as e:
        main([str(a) for a in argv])
    assert e.value.code == 2
    return capsys.readouterr().err


# --- config ---

def test_vector_cache_default():
    assert Config().index.vector_cache == "data/vectors.db"


def test_vector_cache_from_yaml(here):
    yaml_file = setup(here, index_more="  vector_cache: other/v.db\n")
    assert load_config(yaml_file).index.vector_cache == "other/v.db"


# --- what it saves ---

def test_embed_saves(here, fake, capsys):
    embed(capsys, setup(here))
    index = load(here)
    assert index.chunk_ids == [c.chunk_id for c in CHUNKS]
    assert index.file_paths == [str(c.file_path) for c in CHUNKS]
    assert np.allclose(index.matrix, expected(CHUNKS), atol=1e-6)


# the model sees index_text (with the file name), with the document prompt and the batch size of the yaml
def test_embeds_the_index_text(here, fake, capsys):
    embed(capsys, setup(here))
    assert sorted(encoded_texts(fake)) == sorted(c.index_text for c in CHUNKS)
    assert {call["prompt"] for call in fake.encoded} == {"d: "}
    assert {call["batch_size"] for call in fake.encoded} == {3}


# the model of the yaml, on the device of the yaml, and never from the internet
def test_loads_the_model_of_the_yaml(here, fake, capsys):
    embed(capsys, setup(here))
    assert fake.made == [("fake/model", "cpu", True)]


def test_embed_prints(here, fake, capsys):
    out = embed(capsys, setup(here))
    assert summary(out.out) == (4, 4, "fake/model", "content_aware")
    assert "4/4" in out.err
    assert "embedded" not in out.out


def test_a_vector_finds_its_chunk(here, fake, capsys):
    embed(capsys, setup(here))
    index = load(here)
    for c in CHUNKS:
        assert index.search(vector_of(c.index_text), 1)[0][0] == c.chunk_id


# --- the cache: what was embedded once is not embedded again ---

def test_again_uses_the_cache(here, fake, capsys):
    yaml_file = setup(here)
    embed(capsys, yaml_file)
    first = load(here).matrix
    fake.encoded = []
    out = embed(capsys, yaml_file)
    assert summary(out.out)[:2] == (4, 0)
    assert fake.encoded == []
    assert np.array_equal(load(here).matrix, first)


def test_default_cache_place(here, fake, capsys):
    embed(capsys, setup(here))
    assert (here / "data" / "vectors.db").is_file()
    assert len(VectorCache(here / "data" / "vectors.db")) == 4


def test_cache_place_from_yaml(here, fake, capsys):
    embed(capsys, setup(here, index_more="  vector_cache: other/v.db\n"))
    assert len(VectorCache(here / "other" / "v.db")) == 4
    assert not (here / "data").exists()


# the same text twice is embedded once, and both chunks get its vector
def test_same_text_twice(here, fake, capsys):
    chunks = [chunk("a.txt#0", "same words", "a.txt"), chunk("a.txt#1", "same words", "a.txt"), chunk("b.txt#0", "other", "b.txt")]
    out = embed(capsys, setup(here, chunks=chunks))
    assert summary(out.out)[:2] == (3, 2)
    assert len(encoded_texts(fake)) == 2
    matrix = load(here).matrix
    assert np.array_equal(matrix[0], matrix[1])


def test_changed_chunks(here, fake, capsys):
    yaml_file = setup(here)
    embed(capsys, yaml_file)
    old_source = file_sha256(chunks_file(here))
    changed = CHUNKS[:2] + [chunk("my notes.txt#0-30", "notes about the reranker", "my notes.txt"), chunk("new.txt#0", "kiwi", "new.txt")]
    setup(here, chunks=changed)
    fake.encoded = []
    out = embed(capsys, yaml_file)
    assert summary(out.out)[:2] == (4, 2)
    assert sorted(encoded_texts(fake)) == sorted([changed[2].index_text, changed[3].index_text])
    index = load(here)
    assert index.chunk_ids == [c.chunk_id for c in changed]
    assert np.allclose(index.matrix, expected(changed), atol=1e-6)
    with pytest.raises(ValueError):
        VectorIndex.load(vectors_file(here), old_source, SIGN)


# each strategy has its own vectors; the same texts come from the cache
def test_one_per_strategy(here, fake, capsys):
    embed(capsys, setup(here))
    fake.encoded = []
    out = embed(capsys, setup(here, strategy="naive", name="naive.yaml"))
    assert summary(out.out)[:2] == (4, 0)
    assert summary(out.out)[3] == "naive"
    assert load(here, "naive").chunk_ids == load(here).chunk_ids


# another model in the yaml: all new vectors, its own label; the vectors of the first stay in the cache
def test_other_model(here, fake, capsys):
    embed(capsys, setup(here))
    other = MODELS.replace("fake/model", "other/model")
    fake.encoded = []
    out = embed(capsys, setup(here, models=other))
    assert summary(out.out)[:3] == (4, 4, "other/model")
    load(here, sign=signature(profile_for("other/model", PROMPTS)))
    with pytest.raises(ValueError, match="run embed"):
        load(here)
    assert len(VectorCache(here / "data" / "vectors.db")) == 8
    fake.encoded = []
    out = embed(capsys, setup(here))                       # and back: nothing to embed
    assert summary(out.out)[:2] == (4, 0)


def test_no_chunks(here, fake, capsys):
    out = embed(capsys, setup(here, chunks=[]))
    assert summary(out.out)[:2] == (0, 0)
    assert len(load(here)) == 0


# stopped half way (ctrl+c, the laptop sleeps): what was embedded is kept, the next run goes on from there
def test_stopped_half_way(here, fake, capsys):
    many = [chunk(f"f{i}.txt#0", f"word{i} text", f"f{i}.txt") for i in range(600)]
    yaml_file = setup(here, chunks=many)
    fake.stop_after = 1
    with pytest.raises(KeyboardInterrupt):
        main(["embed", str(yaml_file)])
    capsys.readouterr()
    assert not vectors_file(here).exists()
    assert 0 < len(VectorCache(here / "data" / "vectors.db")) < 600
    kept = len(VectorCache(here / "data" / "vectors.db"))
    fake.stop_after = None
    fake.encoded = []
    out = embed(capsys, yaml_file)
    assert summary(out.out)[:2] == (600, 600 - kept)
    assert len(encoded_texts(fake)) == 600 - kept
    assert np.allclose(load(here).matrix, expected(many), atol=1e-6)


# --- errors: a message, not a traceback ---

def test_model_not_downloaded(here, fake, capsys):
    fake.missing = {"fake/model"}
    err = fails(capsys, "embed", setup(here))
    assert "fake/model" in err
    assert "Traceback" not in err
    assert not vectors_file(here).exists()
    assert not (here / "data").exists()


# no chunks: said at once, before the slow loading of the model
def test_no_chunks_file(here, fake, capsys):
    yaml_file = setup(here)
    chunks_file(here).unlink()
    err = fails(capsys, "embed", yaml_file)
    assert "chunk" in err.lower()
    assert fake.made == []
    assert not (here / "data").exists()


# --- embed and index do not touch each other ---

def test_embed_does_not_make_the_bm25_index(here, fake, capsys):
    embed(capsys, setup(here))
    assert not (here / "out" / "index" / "index-content_aware.pkl").exists()


def test_index_does_not_embed(here, fake, capsys):
    main(["index", str(setup(here))])
    assert fake.made == []
    assert not vectors_file(here).exists()


def test_embed_keeps_the_bm25_index(here, fake, capsys):
    yaml_file = setup(here)
    main(["index", str(yaml_file)])
    bm25 = (here / "out" / "index" / "index-content_aware.pkl").read_bytes()
    embed(capsys, yaml_file)
    assert (here / "out" / "index" / "index-content_aware.pkl").read_bytes() == bm25


# --- the model library (torch, seconds to load) only for the command that needs it ---

SLOW = ["sentence_transformers", "torch", "transformers", "rag_fs.index.embedder", "rag_fs.index.vector_cache"]


def slow_after(code, *args):
    code = "import sys\n" + code + f"\nprint([m for m in {SLOW!r} if m in sys.modules], file=sys.stderr)"
    done = subprocess.run([sys.executable, "-c", code, *map(str, args)], capture_output=True, text=True, input="rent\n")
    assert done.returncode == 0, done.stderr
    return done.stderr.strip().splitlines()[-1]


def test_import_does_not_load_the_model_library():
    assert slow_after("import rag_fs.cli") == "[]"


@pytest.mark.parametrize("args", [["index"], ["search", "retriever", "--mode", "bm25"], ["chunk"]])
def test_other_commands_do_not_load_it(here, capsys, args):
    yaml_file = setup(here)
    main(["index", str(yaml_file)])
    code = "from rag_fs.cli import main\nmain([sys.argv[1], sys.argv[-1], *sys.argv[2:-1]])"
    if args == ["chunk"]:
        code = "from rag_fs.cli import main\ntry:\n    main([sys.argv[1], sys.argv[-1]])\nexcept SystemExit:\n    pass"
    assert slow_after(code, *args, yaml_file) == "[]"
