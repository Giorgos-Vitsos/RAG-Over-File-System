# search through the Retriever (R4γ, D147): the mode comes from the yaml unless --mode says otherwise,
# hybrid shows where each result came from, every mode shows the files and the time of each stage
# the fake model and the helpers come from the tests of the embed command
import io
import re
from dataclasses import replace

import pytest

from rag_fs.cli import main
from rag_fs.config import load_config
from rag_fs.index.embedder import Embedder
from rag_fs.index.greeklish import greek_question
from rag_fs.index.store import SearchIndex
from rag_fs.index.vector_cache import signature
from rag_fs.index.vectors import VectorIndex
from rag_fs.ingest.file_scanner import file_sha256
from rag_fs.retrieve.retriever import rank_files
from rag_fs.retrieve.retriever import Retriever
from test_cli_embed import CHUNKS, chunks_file, fails, fake, here, setup, vectors_file  # noqa: F401

PATH_OF = {c.chunk_id: c.file_path for c in CHUNKS}
LINE = re.compile(r"(?:> )*\s*(\d+)\.\s+(-?\d+\.\d+)\s+(.+?)(?:\s+\[B(\d+|-) D(\d+|-)\])?")


@pytest.fixture
def ready(here, fake, capsys):
    yaml_file = setup(here)
    main(["index", str(yaml_file)])
    main(["embed", str(yaml_file)])
    capsys.readouterr()
    fake.made = []
    fake.encoded = []
    return yaml_file


def with_retrieval(yaml_file, text):
    yaml_file.write_text(yaml_file.read_text(encoding="utf-8") + "retrieval:\n" + text, encoding="utf-8")
    return yaml_file


def search(capsys, yaml_file, *more):
    main(["search", str(yaml_file), *more])
    return capsys.readouterr().out


def results(out):
    """(place, score, chunk id, bm25 place, dense place); the places are None when the line has no [B.. D..]."""
    found = []
    for line in out.splitlines():
        m = LINE.fullmatch(line)
        if m:
            b = None if m[4] is None else (0 if m[4] == "-" else int(m[4]))
            d = None if m[5] is None else (0 if m[5] == "-" else int(m[5]))
            found.append((int(m[1]), float(m[2]), m[3], b, d))
    return found


def has_brackets(out):
    return any(r[3] is not None for r in results(out))


def files_lines(out):
    return [line[len("files: "):].split(", ") for line in out.splitlines() if line.startswith("files: ")]


def search_lines(out):
    return [line for line in out.splitlines() if re.match(r"(?:> )*search ", line)]


def direct(here, yaml_file, question, n=10, mode="hybrid"):
    """What the Retriever gives for the same yaml, built by hand."""
    config = load_config(yaml_file)
    source = file_sha256(chunks_file(here))
    index = SearchIndex.load(here / "out" / "index" / "index-content_aware.pkl", source)
    embedder = Embedder(config.models)
    vectors = VectorIndex.load(vectors_file(here), source, signature(embedder.profile))
    retrieval = replace(config.retrieval, pool_size=max(config.retrieval.pool_size, n), top_k=n)
    return Retriever(retrieval, index, vectors, embedder).search(question, mode)


def lookup(here):
    return SearchIndex.load(here / "out" / "index" / "index-content_aware.pkl", file_sha256(chunks_file(here))).lookup


# --- which mode ---

def test_default_is_hybrid_from_the_yaml(ready, fake, capsys):
    out = search(capsys, ready, "retriever")
    assert has_brackets(out)
    assert results(out) == results(search(capsys, ready, "retriever", "--mode", "hybrid"))
    assert len(fake.made) == 2


def test_yaml_can_make_bm25_the_default(ready, fake, capsys):
    with_retrieval(ready, "  retriever: bm25\n")
    out = search(capsys, ready, "retriever")
    assert results(out) != [] and not has_brackets(out)
    assert fake.made == [] and fake.encoded == []


def test_yaml_can_make_dense_the_default(ready, fake, capsys):
    with_retrieval(ready, "  retriever: dense\n")
    out = search(capsys, ready, "retriever")
    assert not has_brackets(out)
    assert [r[:3] for r in results(out)] == [r[:3] for r in results(search(capsys, ready, "retriever", "--mode", "dense"))]
    assert len(fake.made) == 2


def test_mode_flag_wins_over_the_yaml(ready, fake, capsys):
    with_retrieval(ready, "  retriever: bm25\n")
    assert has_brackets(search(capsys, ready, "retriever", "--mode", "hybrid"))
    assert len(fake.made) == 1


@pytest.mark.parametrize("bad", ["semantic", "BM25", "\"\""])
def test_unknown_mode_in_the_yaml(ready, fake, capsys, bad):
    with_retrieval(ready, f"  retriever: {bad}\n")
    err = fails(capsys, "search", ready, "retriever")
    assert "mode" in err.lower()
    assert fake.made == []


@pytest.mark.parametrize("mode", ["", "Hybrid", "rrf"])
def test_unknown_mode_flag(ready, fake, capsys, mode):
    fails(capsys, "search", ready, "retriever", "--mode", mode)
    assert fake.made == []


# --- what hybrid prints ---

@pytest.mark.parametrize("question", ["retriever", "ptyxiakh", "notes about", "empty.pdf", "zzzzzz"])
def test_hybrid_prints_what_the_retriever_gives(ready, here, capsys, question):
    out = search(capsys, ready, question, "--mode", "hybrid")
    result = direct(here, ready, question)
    assert [(r[0], r[2]) for r in results(out)] == [(p, h.chunk_id) for p, h in enumerate(result.final, start=1)]
    assert [r[1] for r in results(out)] == [pytest.approx(h.score, abs=0.0001) for h in result.final]


def test_hybrid_brackets_are_the_places(ready, here, capsys):
    out = search(capsys, ready, "the retriever finds chunks", "--mode", "hybrid")
    result = direct(here, ready, "the retriever finds chunks")
    assert [(r[3], r[4]) for r in results(out)] == [(h.bm25_rank or 0, h.dense_rank or 0) for h in result.final]


def test_hybrid_shows_a_dash_for_one_side(ready, capsys):
    # the empty pdf has no words for the question, but dense always answers
    out = search(capsys, ready, "the retriever finds chunks", "--mode", "hybrid")
    places = {r[2]: (r[3], r[4]) for r in results(out)}
    assert places["empty.pdf#0-0"][0] == 0 and places["empty.pdf#0-0"][1] > 0
    assert re.search(r"empty\.pdf#0-0\s+\[B- D\d+\]", out)


def test_hybrid_score_has_four_digits(ready, capsys):
    out = search(capsys, ready, "retriever", "--mode", "hybrid")
    assert re.search(r"^1\. 0\.\d{4} ", out, re.M)


@pytest.mark.parametrize("mode", ["bm25", "dense"])
def test_other_modes_print_as_before(ready, capsys, mode):
    out = search(capsys, ready, "retriever", "--mode", mode)
    assert results(out) and not has_brackets(out)
    assert re.search(r"^1\. -?\d+\.\d{3} \S", out, re.M)


@pytest.mark.parametrize("n,count", [("1", 1), ("2", 2), ("4", 4), ("10", 4), ("40", 4)])
def test_hybrid_n(ready, capsys, n, count):
    assert [r[0] for r in results(search(capsys, ready, "retriever", "--mode", "hybrid", "-n", n))] == list(range(1, count + 1))


def test_n_larger_than_pool_size(ready, here, capsys):
    with_retrieval(ready, "  pool_size: 2\n")
    out = search(capsys, ready, "retriever", "--mode", "hybrid", "-n", "3")
    assert len(results(out)) == 3


def test_pool_size_of_the_yaml_is_used(ready, here, capsys):
    with_retrieval(ready, "  pool_size: 2\n")
    out = search(capsys, ready, "the retriever finds chunks", "--mode", "hybrid", "-n", "1")
    result = direct(here, ready, "the retriever finds chunks", n=1)
    assert [r[2] for r in results(out)] == [h.chunk_id for h in result.final]
    assert [r[1] for r in results(out)] == [pytest.approx(h.score, abs=0.0001) for h in result.final]


def test_rrf_k_of_the_yaml_is_used(ready, here, capsys):
    with_retrieval(ready, "  rrf_k: 0\n")
    out = search(capsys, ready, "retriever", "--mode", "hybrid")
    assert results(out)[0][1] >= 0.5          # 1/(0 + 1) and more, not 1/61


def test_hybrid_text(ready, capsys):
    out = search(capsys, ready, "retriever finds chunks", "--mode", "hybrid", "-n", "1", "--text")
    assert CHUNKS[1].index_text in out


def test_hybrid_model_gets_the_greek_question(ready, here, fake, capsys):
    search(capsys, ready, "ptyxiakh", "--mode", "hybrid")
    assert [call["texts"] for call in fake.encoded] == [[greek_question("ptyxiakh", lookup(here))]]


def test_hybrid_logs_what_was_typed(ready, here, capsys):
    search(capsys, ready, "ptyxiakh", "--mode", "hybrid")
    assert (here / "data" / "queries.txt").read_text(encoding="utf-8").splitlines()[-1] == "ptyxiakh"


# --- the files line ---

@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_files_line(ready, capsys, mode):
    out = search(capsys, ready, "retriever", "--mode", mode)
    shown = [r[2] for r in results(out)]
    expected = []
    for chunk_id in shown:
        if PATH_OF[chunk_id].as_posix() not in expected:
            expected.append(PATH_OF[chunk_id].as_posix())
    assert files_lines(out) == [expected]


def test_files_line_comes_after_the_results(ready, capsys):
    out = search(capsys, ready, "retriever", "--mode", "hybrid")
    lines = out.splitlines()
    last_result = max(i for i, line in enumerate(lines) if LINE.fullmatch(line))
    first_files = min(i for i, line in enumerate(lines) if line.startswith("files: "))
    assert first_files > last_result


def test_files_line_is_rank_files(ready, here, capsys):
    out = search(capsys, ready, "notes about the retriever", "--mode", "hybrid", "-n", "3")
    result = direct(here, ready, "notes about the retriever", n=3)
    assert files_lines(out) == [[p.as_posix() for p in rank_files(result.final)]]


def test_no_files_line_without_results(ready, capsys):
    out = search(capsys, ready, "zzzzzz", "--mode", "bm25")
    assert "No results" in out
    assert files_lines(out) == []


# --- the times ---

def test_hybrid_times_every_stage(ready, capsys):
    (line,) = search_lines(search(capsys, ready, "retriever", "--mode", "hybrid"))
    assert re.match(r"search \d+\.\d ms", line)
    for stage in ("bm25", "embed_query", "dense", "fusion"):
        assert re.search(rf"\b{stage} \d+\.\d\b", line), line


@pytest.mark.parametrize("mode,stages,absent", [("bm25", ["bm25"], ["embed_query", "dense", "fusion"]),
                                                ("dense", ["embed_query", "dense"], ["bm25", "fusion"])])
def test_times_only_of_the_stages_that_ran(ready, capsys, mode, stages, absent):
    (line,) = search_lines(search(capsys, ready, "retriever", "--mode", mode))
    for stage in stages:
        assert re.search(rf"\b{stage} \d+\.\d\b", line), line
    for stage in absent:
        assert not re.search(rf"\b{stage}\b", line), line


def test_one_load_and_one_search_time(ready, capsys):
    out = search(capsys, ready, "retriever", "--mode", "hybrid")
    assert len(re.findall(r"\d ?ms\b", out)) == 2


# --- errors before the slow model ---

def test_hybrid_without_embed(here, fake, capsys):
    yaml_file = setup(here)
    main(["index", str(yaml_file)])
    capsys.readouterr()
    for args in (["--mode", "hybrid"], []):          # also when hybrid comes from the yaml
        err = fails(capsys, "search", yaml_file, "retriever", *args)
        assert "run embed" in err
    assert fake.made == []


def test_bm25_from_the_yaml_does_not_need_embed(here, fake, capsys):
    yaml_file = with_retrieval(setup(here), "  retriever: bm25\n")
    main(["index", str(yaml_file)])
    capsys.readouterr()
    assert results(search(capsys, yaml_file, "retriever")) != []
    assert fake.made == []


def test_hybrid_model_not_downloaded(ready, fake, capsys):
    fake.missing = {"fake/model"}
    err = fails(capsys, "search", ready, "retriever", "--mode", "hybrid")
    assert "fake/model" in err and "Traceback" not in err


@pytest.mark.parametrize("args", [["", "--mode", "hybrid"], ["retriever", "--mode", "hybrid", "-n", "0"]])
def test_hybrid_wrong_input(ready, fake, capsys, args):
    fails(capsys, "search", ready, *args)
    assert fake.made == []


# --- the loop: everything loads once ---

def test_ask_hybrid(ready, here, fake, capsys, monkeypatch):
    questions = ["retriever", "ptyxiakh", "notes about"]
    monkeypatch.setattr("sys.stdin", io.StringIO("".join(q + "\n" for q in questions)))
    main(["search", str(ready), "--mode", "hybrid", "-n", "3"])
    out = capsys.readouterr().out
    assert len(fake.made) == 1 and len(fake.encoded) == 3
    assert len(files_lines(out)) == 3 and len(search_lines(out)) == 3
    groups = []
    for r in results(out):
        if r[0] == 1:
            groups.append([])
        groups[-1].append(r[2])
    assert groups == [[h.chunk_id for h in direct(here, ready, q, n=3).final] for q in questions]


def test_search_time_is_the_total(ready, capsys, monkeypatch):
    import time
    real = Embedder.embed_query

    def slow(self, text):
        time.sleep(0.03)
        return real(self, text)
    monkeypatch.setattr(Embedder, "embed_query", slow)
    (line,) = search_lines(search(capsys, ready, "retriever", "--mode", "hybrid"))
    total = float(re.match(r"search (\d+\.\d) ms", line)[1])
    stages = [float(x) for x in re.findall(r"\b\w+ (\d+\.\d)\b", line.split("(", 1)[1])]
    assert total >= 30 and total >= sum(stages) - 0.5
