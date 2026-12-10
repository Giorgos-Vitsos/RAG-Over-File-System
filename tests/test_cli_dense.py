# search --mode dense (R3.3c, D143, D139): the question becomes Greek if it was greeklish, then a vector, then the nearest chunks
# the fake model and the helpers come from the tests of the embed command
import io
import re
import sys

import pytest

from rag_fs.cli import main
from rag_fs.index.greeklish import greek_question
from rag_fs.index.store import SearchIndex
from rag_fs.index.vectors import VectorIndex
from rag_fs.ingest.file_scanner import file_sha256
from test_cli_embed import (CHUNKS, MODELS, chunk, chunks_file, fails, fake, here, load, setup, slow_after,  # noqa: F401
                            vector_of)

CODE = "src/retriever.py#0-40"


@pytest.fixture
def ready(here, fake, capsys):
    yaml_file = setup(here)
    main(["index", str(yaml_file)])
    main(["embed", str(yaml_file)])
    capsys.readouterr()
    fake.made = []
    fake.encoded = []
    return yaml_file


def bm25_file(here):
    return here / "out" / "index" / "index-content_aware.pkl"


def lookup(here):
    return SearchIndex.load(bm25_file(here), file_sha256(chunks_file(here))).lookup


# the printed results: (position, score, chunk id)
def results(out):
    found = [re.fullmatch(r"(?:> )*\s*(\d+)\.\s+(-?\d+\.\d+)\s+(.+)", line) for line in out.splitlines()]
    return [(int(m[1]), float(m[2]), m[3]) for m in found if m]


def search(capsys, yaml_file, *more):
    main(["search", str(yaml_file), *more])
    return capsys.readouterr().out


def dense(capsys, yaml_file, question, *more):
    return search(capsys, yaml_file, question, "--mode", "dense", *more)


# what the vector index answers for the text the model was given
def expected(here, text, n=10):
    return [(place, round(score, 3), chunk_id) for place, (chunk_id, score) in enumerate(load(here).search(vector_of(text), n), start=1)]


def questions_to_model(fake):
    return [call["texts"] for call in fake.encoded]


# --- the default stays BM25 (until R4), and BM25 never loads the model ---

def test_default_is_bm25(ready, fake, capsys):
    plain = search(capsys, ready, "retriever")
    named = search(capsys, ready, "retriever", "--mode", "bm25")
    assert results(plain) == results(named) != []
    assert fake.made == [] and fake.encoded == []


def test_bm25_does_not_need_the_vectors(here, fake, capsys):
    yaml_file = setup(here)
    main(["index", str(yaml_file)])
    capsys.readouterr()
    assert results(search(capsys, yaml_file, "retriever", "--mode", "bm25")) != []


@pytest.mark.parametrize("mode", ["", "Dense", "vector", "hybrid"])
def test_wrong_mode(ready, fake, capsys, mode):
    fails(capsys, "search", ready, "retriever", "--mode", mode)
    assert fake.made == []


# --- dense answers ---

@pytest.mark.parametrize("question", ["the retriever finds chunks", "notes", "Η πτυχιακή μου δουλεύει", "empty.pdf"])
def test_dense_answers(ready, here, capsys, question):
    out = dense(capsys, ready, question)
    assert results(out) == expected(here, question)


def test_dense_finds_the_chunk(ready, capsys):
    assert results(dense(capsys, ready, "retriever finds chunks src py"))[0][2] == CODE


# the model of the yaml, with the prompt for questions, one question at a time
def test_dense_asks_the_model(ready, fake, capsys):
    dense(capsys, ready, "the retriever")
    assert fake.made == [("fake/model", "cpu", True)]
    assert questions_to_model(fake) == [["the retriever"]]
    assert fake.encoded[0]["prompt"] == "q: "


# greeklish becomes Greek before the model sees it (D139); Greek and English stay as they are
@pytest.mark.parametrize("question", ["ptyxiakh", "h ptyxiakh mou", "ptyxiakh douleyei", "retriever", "η πτυχιακή μου",
                                      "the ptyxiakh retriever"])
def test_dense_greeklish(ready, here, fake, capsys, question):
    out = dense(capsys, ready, question)
    text = greek_question(question, lookup(here))
    assert questions_to_model(fake) == [[text]]
    assert results(out) == expected(here, text)


def test_greeklish_really_changes(ready, here, fake, capsys):
    dense(capsys, ready, "ptyxiakh")
    assert questions_to_model(fake) != [["ptyxiakh"]]
    assert "πτυχιακ" in questions_to_model(fake)[0][0]


@pytest.mark.parametrize("n,count", [("1", 1), ("2", 2), ("4", 4), ("10", 4)])
def test_dense_n(ready, capsys, n, count):
    assert [r[0] for r in results(dense(capsys, ready, "retriever", "-n", n))] == list(range(1, count + 1))


# the nearest chunks always exist: a question without known words still gets answers
@pytest.mark.parametrize("question", ["zzzzzz", "!!", "kiwi banana"])
def test_dense_always_answers(ready, here, capsys, question):
    out = dense(capsys, ready, question)
    assert len(results(out)) == 4
    assert "No results" not in out


def test_dense_text(ready, capsys):
    out = dense(capsys, ready, "retriever finds chunks src py", "-n", "1", "--text")
    assert CHUNKS[1].index_text in out


def test_dense_times(ready, capsys):
    out = dense(capsys, ready, "retriever")
    assert re.search(r"load \d+ ms", out) and re.search(r"search \d+\.\d ms", out)


# the log keeps what was typed, not the Greek made from it
def test_dense_logs_what_was_typed(ready, here, capsys):
    dense(capsys, ready, "ptyxiakh")
    assert (here / "data" / "queries.txt").read_text(encoding="utf-8").splitlines()[-1] == "ptyxiakh"


# --- the loop: the model loads once, before the first question ---

def ask(capsys, monkeypatch, yaml_file, typed, *more):
    monkeypatch.setattr("sys.stdin", io.StringIO(typed))
    main(["search", str(yaml_file), "--mode", "dense", *more])
    return capsys.readouterr().out


def groups(out):
    found = []
    for place, score, chunk_id in results(out):
        if place == 1:
            found.append([])
        found[-1].append((place, score, chunk_id))
    return found


def test_ask_dense(ready, here, fake, capsys, monkeypatch):
    questions = ["retriever", "ptyxiakh", "notes about", "retriever"]
    out = ask(capsys, monkeypatch, ready, "".join(q + "\n" for q in questions))
    assert groups(out) == [expected(here, greek_question(q, lookup(here))) for q in questions]
    assert len(fake.made) == 1
    assert len(fake.encoded) == 4


def test_ask_dense_loads_once(ready, capsys, monkeypatch):
    calls = []
    real = VectorIndex.load.__func__

    def counted(cls, *args):
        calls.append(args)
        return real(cls, *args)
    monkeypatch.setattr(VectorIndex, "load", classmethod(counted))
    ask(capsys, monkeypatch, ready, "retriever\nnotes\n")
    assert len(calls) == 1


def test_ask_dense_loads_before_the_first_question(ready, fake, capsys, monkeypatch):
    seen = []

    class Keyboard(io.StringIO):
        def readline(self, *args):
            seen.append(len(fake.made))
            return super().readline(*args)
    monkeypatch.setattr("sys.stdin", Keyboard("retriever\n"))
    main(["search", str(ready), "--mode", "dense"])
    assert seen and set(seen) == {1}


# --- errors: a message that says what to run, not a traceback, and said before the slow model when possible ---

def test_dense_without_embed(here, fake, capsys):
    yaml_file = setup(here)
    main(["index", str(yaml_file)])
    capsys.readouterr()
    err = fails(capsys, "search", yaml_file, "retriever", "--mode", "dense")
    assert "run embed" in err
    assert fake.made == []


def test_dense_without_index(here, fake, capsys):
    yaml_file = setup(here)
    main(["embed", str(yaml_file)])
    capsys.readouterr()
    fake.made = []
    err = fails(capsys, "search", yaml_file, "retriever", "--mode", "dense")
    assert "run index" in err
    assert fake.made == []


# the chunks changed: index again was run, embed was not
def test_dense_old_vectors(ready, here, fake, capsys):
    setup(here, chunks=CHUNKS + [chunk("new.txt#0", "kiwi", "new.txt")])
    main(["index", str(ready)])
    capsys.readouterr()
    err = fails(capsys, "search", ready, "retriever", "--mode", "dense")
    assert "run embed" in err
    assert "Traceback" not in err


# another model in the yaml than the one that made the vectors
def test_dense_other_model(ready, here, capsys):
    other = setup(here, models=MODELS.replace("fake/model", "other/model"), name="other.yaml")
    err = fails(capsys, "search", other, "retriever", "--mode", "dense")
    assert "run embed" in err


def test_dense_model_not_downloaded(ready, fake, capsys):
    fake.missing = {"fake/model"}
    err = fails(capsys, "search", ready, "retriever", "--mode", "dense")
    assert "fake/model" in err
    assert "Traceback" not in err


@pytest.mark.parametrize("args", [["", "--mode", "dense"], ["retriever", "--mode", "dense", "-n", "0"]])
def test_dense_wrong_input(ready, fake, capsys, args):
    fails(capsys, "search", ready, *args)
    assert fake.made == []


# --- BM25 search stays fast: the model library only for dense ---

def test_bm25_mode_is_light(here, capsys):
    yaml_file = setup(here)
    main(["index", str(yaml_file)])
    code = "from rag_fs.cli import main\nmain(['search', sys.argv[1], 'retriever', '--mode', 'bm25'])"
    assert slow_after(code, yaml_file) == "[]"
