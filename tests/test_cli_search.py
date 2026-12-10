# the index and search commands (R2.4, D132, D134, D135): from saved chunks to answers in the terminal
# every test runs inside tmp_path, so the default paths (data/...) never touch the real ones
import io
import re
import subprocess
import sys
from pathlib import Path

import pytest

import rag_fs.cli
from rag_fs.cli import main
from rag_fs.config import Config, IndexConfig, load_config
from rag_fs.index.greeklish import expand_query
from rag_fs.index.store import SearchIndex
from rag_fs.index.tokenizer import TokenizerOptions, tokenize
from rag_fs.ingest.file_scanner import file_sha256
from rag_fs.models import Chunk, save_jsonl


def chunk(chunk_id, index_text, path="notes.txt"):
    return Chunk(chunk_id=chunk_id, file_path=Path(path), char_start=0, char_end=len(index_text),
                 text=index_text, index_text=index_text, content_type="narrative", chunk_strategy="content_aware")


CHUNKS = [chunk("σχολή/πτυχιακή.docx#0-20", "Η πτυχιακή μου δουλεύει", "σχολή/πτυχιακή.docx"),
          chunk("src/retriever.py#0-40", "the retriever finds chunks, retriever", "src/retriever.py"),
          chunk("my notes.txt#0-30", "notes about the retriever and other long things of the project", "my notes.txt"),
          chunk("money.txt#0-10", "budget_2024.xlsx\nrent food", "money.txt")]
THESIS, CODE, NOTES, MONEY = [c.chunk_id for c in CHUNKS]


@pytest.fixture
def here(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


# a yaml and the chunks it names, as the chunk command saves them
# these tests are about BM25, so the yaml makes it the default (without it the default is hybrid, D147)
def setup(here, chunks=CHUNKS, more="", strategy="content_aware", name="exp.yaml"):
    folder = here / "out" / "chunks"
    folder.mkdir(parents=True, exist_ok=True)
    save_jsonl(chunks, folder / f"chunks-{strategy}.jsonl")
    yaml_file = here / name
    yaml_file.write_text(f"retrieval:\n  retriever: bm25\ningest:\n  workers: 1\nchunking:\n  strategy: {strategy}\n  chunks_dir: \"{folder.as_posix()}\"\n"
                         f"index:\n  folder: \"{(here / 'out' / 'index').as_posix()}\"\n{more}", encoding="utf-8")
    return yaml_file


def index_file(here, strategy="content_aware"):
    return here / "out" / "index" / f"index-{strategy}.pkl"


def chunks_file(here, strategy="content_aware"):
    return here / "out" / "chunks" / f"chunks-{strategy}.jsonl"


@pytest.fixture
def ready(here, capsys):
    yaml_file = setup(here)
    main(["index", str(yaml_file)])
    capsys.readouterr()
    return yaml_file


# runs a search and gives the results it printed: (position, score, chunk id)
def search(capsys, yaml_file, *more):
    main(["search", str(yaml_file), *more])
    out = capsys.readouterr().out
    found = [re.fullmatch(r"\s*(\d+)\.\s+(\d+\.\d+)\s+(.+)", line) for line in out.splitlines()]
    return [(int(m[1]), float(m[2]), m[3]) for m in found if m], out


# the command stops with the error of argparse (exit 2) and a message for the user, not a traceback
def fails(capsys, *argv):
    with pytest.raises(SystemExit) as e:
        main([str(a) for a in argv])
    assert e.value.code == 2
    return capsys.readouterr().err.lower()


# --- config ---

def test_index_config_defaults():
    assert Config().index == IndexConfig(folder="data/index", query_log="data/queries.txt")


def test_index_config_from_yaml(here):
    yaml_file = here / "exp.yaml"
    yaml_file.write_text("index:\n  folder: other/i\n  query_log: other/q.txt\n")
    assert load_config(yaml_file).index == IndexConfig(folder="other/i", query_log="other/q.txt")
    yaml_file.write_text("seed: 3\n")
    assert load_config(yaml_file).index == IndexConfig()


def test_index_config_typo(here):
    yaml_file = here / "exp.yaml"
    yaml_file.write_text("index:\n  foldr: x\n")
    with pytest.raises(TypeError):
        load_config(yaml_file)


# --- SearchIndex.search: from the words of a question to the chunks ---

QUESTIONS = ["retriever", "ptyxiakh", "πτυχιακι", "retreiver", "budget_2024.xlsx", "the retriever της πτυχιακής", "zzzz", "", "!!"]


@pytest.mark.parametrize("question", QUESTIONS)
def test_search_question(question):
    index = SearchIndex.build(CHUNKS)
    groups = expand_query(tokenize(question), index.lookup, index.typos)
    assert index.search(question) == index.keyword.search(groups)


@pytest.mark.parametrize("question,first", [("Retriever", CODE), ("ptyxiakh", THESIS), ("πτυχιακι", THESIS),
                                            ("retreiver", CODE), ("BUDGET_2024.xlsx", MONEY)])
def test_search_question_first(question, first):
    assert SearchIndex.build(CHUNKS).search(question)[0][0] == first


def test_search_question_n():
    index = SearchIndex.build([chunk(f"c{i:02}", "same words") for i in range(30)])
    assert len(index.search("same")) == 10
    assert [h[0] for h in index.search("same", n=3)] == ["c00", "c01", "c02"]


# the question is tokenized with the options of the index
def test_search_question_options():
    index = SearchIndex.build(CHUNKS, options=TokenizerOptions(stop_words=False))
    assert {h[0] for h in index.search("the")} == {CODE, NOTES}
    assert SearchIndex.build(CHUNKS).search("the") == []


# --- rag-fs index ---

def test_index_saves(here):
    main(["index", str(setup(here))])
    loaded = SearchIndex.load(index_file(here), file_sha256(chunks_file(here)))
    fresh = SearchIndex.build(CHUNKS)
    for question in QUESTIONS:
        assert loaded.search(question) == fresh.search(question)


def test_index_prints(here, capsys):
    main(["index", str(setup(here))])
    out = capsys.readouterr().out
    words = len(SearchIndex.build(CHUNKS).keyword.vocabulary)
    assert "4 chunks" in out and f"{words} words" in out and "content_aware" in out


# every strategy has its own index, so one never answers for the other
def test_index_one_per_strategy(here, capsys):
    main(["index", str(setup(here))])
    naive = setup(here, [chunk("n1", "only kiwi")], strategy="naive", name="naive.yaml")
    main(["index", str(naive)])
    assert index_file(here).is_file() and index_file(here, "naive").is_file()
    capsys.readouterr()
    assert [r[2] for r in search(capsys, naive, "kiwi")[0]] == ["n1"]
    assert search(capsys, here / "exp.yaml", "kiwi")[0] == []


def test_index_again(here, capsys):
    yaml_file = setup(here)
    main(["index", str(yaml_file)])
    setup(here, [chunk("new", "kiwi")])
    main(["index", str(yaml_file)])
    capsys.readouterr()
    assert [r[2] for r in search(capsys, yaml_file, "kiwi")[0]] == ["new"]
    assert search(capsys, yaml_file, "retriever")[0] == []


def test_index_workers(here, capsys):
    yaml_file = setup(here)
    yaml_file.write_text(yaml_file.read_text(encoding="utf-8").replace("workers: 1", "workers: 2"), encoding="utf-8")
    main(["index", str(yaml_file)])
    capsys.readouterr()
    assert search(capsys, yaml_file, "ptyxiakh")[0][0][2] == THESIS


def test_index_passes_the_workers(here, monkeypatch):
    yaml_file = setup(here)
    yaml_file.write_text(yaml_file.read_text(encoding="utf-8").replace("workers: 1", "workers: 7"), encoding="utf-8")
    seen, real = [], SearchIndex.build

    def build(chunks, options=TokenizerOptions(), workers=1):
        seen.append(workers)
        return real(chunks, options)
    monkeypatch.setattr(SearchIndex, "build", build)
    main(["index", str(yaml_file)])
    assert seen == [7]


def test_index_no_chunks(here):
    yaml_file = setup(here, [])
    main(["index", str(yaml_file)])
    assert index_file(here).is_file()


def test_index_no_chunks_file(here, capsys):
    yaml_file = setup(here)
    chunks_file(here).unlink()
    assert "run chunk" in fails(capsys, "index", yaml_file)
    assert not index_file(here).exists()


# an index is not a search: nothing goes in the list of the questions
def test_index_logs_nothing(here):
    main(["index", str(setup(here))])
    assert not (here / "data").exists()


# --- rag-fs search ---

# position, score and chunk, the best first, as SearchIndex gives them
def test_search_prints(ready, capsys):
    results, out = search(capsys, ready, "retriever")
    expected = SearchIndex.build(CHUNKS).search("retriever")
    assert [r[0] for r in results] == [1, 2]
    assert [r[2] for r in results] == [CODE, NOTES] == [h[0] for h in expected]
    assert [r[1] for r in results] == [pytest.approx(h[1], abs=0.001) for h in expected]


def test_search_prints_the_times(ready, capsys):
    assert len(re.findall(r"\d ?ms", search(capsys, ready, "retriever")[1])) == 2


@pytest.mark.parametrize("question,first", [("ptyxiakh", THESIS), ("πτυχιακι", THESIS), ("retreiver", CODE),
                                            ("budget_2024.xlsx", MONEY)])
def test_search_greeklish_and_typos(ready, capsys, question, first):
    assert search(capsys, ready, question)[0][0][2] == first


# many words, with or without quotes
def test_search_without_quotes(ready, capsys):
    quoted = search(capsys, ready, "retriever rent πτυχιακή")[0]
    assert len(quoted) == 4
    assert search(capsys, ready, "retriever", "rent", "πτυχιακή")[0] == quoted


def test_search_n(here, capsys):
    yaml_file = setup(here, [chunk(f"c{i:02}", "same words") for i in range(30)])
    main(["index", str(yaml_file)])
    capsys.readouterr()
    assert len(search(capsys, yaml_file, "same")[0]) == 10
    assert [r[2] for r in search(capsys, yaml_file, "same", "-n", "3")[0]] == ["c00", "c01", "c02"]
    main(["search", "-n", "20", str(yaml_file), "same"])      # not between the yaml and the question: argparse takes the question as empty
    assert len(answers(capsys.readouterr().out)[0]) == 20
    assert len(search(capsys, yaml_file, "same", "-n", "500")[0]) == 30


@pytest.mark.parametrize("question", ["zzzzzz", "!!!", "the"])
def test_search_no_results(ready, capsys, question):
    results, out = search(capsys, ready, question)
    assert results == [] and "no results" in out.lower()


# --text: under each result its text; without it only the ids
def test_search_text(ready, capsys):
    out = search(capsys, ready, "retriever", "--text")[1]
    assert out.index(CODE) < out.index(CHUNKS[1].index_text) < out.index(NOTES) < out.index(CHUNKS[2].index_text)
    assert "πτυχιακή" not in out
    plain = search(capsys, ready, "retriever")[1]
    assert CHUNKS[1].index_text not in plain


def test_search_text_is_index_text(here, capsys):
    c = Chunk(chunk_id="a", file_path=Path("a.txt"), char_start=0, char_end=4, text="kiwi", index_text="File: a.txt\n\nkiwi",
              content_type="narrative", chunk_strategy="content_aware")
    yaml_file = setup(here, [c])
    main(["index", str(yaml_file)])
    capsys.readouterr()
    assert "File: a.txt\n\nkiwi" in search(capsys, yaml_file, "kiwi", "--text")[1]


# a search loads the index, it does not build it
def test_search_does_not_build(ready, capsys, monkeypatch):
    def no(*args, **kwargs):
        raise AssertionError("built again")
    monkeypatch.setattr(SearchIndex, "build", no)
    assert search(capsys, ready, "retriever")[0] != []


# --- what stops a search, with a message that says what to do ---

def test_search_no_index(here, capsys):
    assert "run index" in fails(capsys, "search", setup(here), "retriever")


def test_search_no_chunks_file(ready, here, capsys):
    chunks_file(here).unlink()
    assert "run chunk" in fails(capsys, "search", ready, "retriever")


# the chunks changed after the index was built: even one letter
def test_search_old_index(ready, here, capsys):
    text = chunks_file(here).read_text(encoding="utf-8")
    chunks_file(here).write_text(text.replace("rent", "Rent"), encoding="utf-8")
    assert "run index" in fails(capsys, "search", ready, "retriever")
    main(["index", str(ready)])
    capsys.readouterr()
    assert search(capsys, ready, "retriever")[0] != []


def test_search_damaged_index(ready, here, capsys):
    index_file(here).write_bytes(b"hello")
    assert "run index" in fails(capsys, "search", ready, "retriever")


@pytest.mark.parametrize("n", ["0", "-1", "x"])
def test_search_wrong_n(ready, capsys, n):
    fails(capsys, "search", ready, "retriever", "-n", n)


# an empty question is a mistake; no question at all means the questions come from the keyboard (below)
@pytest.mark.parametrize("question", [[""], ["  "], ["", " "]])
def test_search_empty_question(ready, here, capsys, question):
    fails(capsys, "search", ready, *question)
    assert not (here / "data").exists()


# --- the list of the questions asked (D101): they must not be used in the evaluation ---

def test_log(ready, here, capsys):
    for question in ["retriever", "Πού είναι η πτυχιακή;", "zzzzzz"]:      # also the ones that find nothing
        main(["search", str(ready), question])
    log = here / "data" / "queries.txt"
    assert log.read_text(encoding="utf-8") == "retriever\nΠού είναι η πτυχιακή;\nzzzzzz\n"


def test_log_words_without_quotes(ready, here):
    main(["search", str(ready), "my", "retriever", "-n", "3"])
    assert (here / "data" / "queries.txt").read_text(encoding="utf-8") == "my retriever\n"


# one question is one line
def test_log_one_line(ready, here):
    main(["search", str(ready), " my\nretriever\t notes "])
    assert (here / "data" / "queries.txt").read_text(encoding="utf-8") == "my retriever notes\n"


# it goes where the yaml says, after what is already there, and ~ is the home folder
def test_log_path(here, monkeypatch):
    monkeypatch.setenv("HOME", str(here / "home"))
    old = here / "home" / "scratch" / "q.txt"
    old.parent.mkdir(parents=True)
    old.write_text("παλιά ερώτηση\n", encoding="utf-8")
    yaml_file = setup(here, more="  query_log: ~/scratch/q.txt\n")
    main(["index", str(yaml_file)])
    main(["search", str(yaml_file), "retriever"])
    assert old.read_text(encoding="utf-8") == "παλιά ερώτηση\nretriever\n"
    assert not (here / "data").exists() and not (here / "~").exists()


def test_log_off(here):
    yaml_file = setup(here, more="  query_log: \"\"\n")
    main(["index", str(yaml_file)])
    before = sorted(here.rglob("*"))
    main(["search", str(yaml_file), "retriever"])
    assert sorted(here.rglob("*")) == before


# a search that did not run is not in the list
def test_log_not_on_error(ready, here, capsys):
    fails(capsys, "search", ready, "retriever", "-n", "0")
    index_file(here).unlink()
    fails(capsys, "search", ready, "retriever")
    assert not (here / "data").exists()


# --- search without a question: the index loads once and the questions come from the keyboard (D135) ---

# types these lines and then ctrl+d; gives what was printed
def ask(capsys, monkeypatch, yaml_file, typed, *more):
    monkeypatch.setattr("sys.stdin", io.StringIO(typed))
    main(["search", str(yaml_file), *more])
    return capsys.readouterr().out


# the results of each question: every answer starts again from position 1
def answers(out):
    groups = []
    for line in out.splitlines():
        m = re.fullmatch(r"(?:> )*\s*(\d+)\.\s+(\d+\.\d+)\s+(.+)", line)
        if m:
            if m[1] == "1":
                groups.append([])
            groups[-1].append((int(m[1]), float(m[2]), m[3]))
    return groups


def count_calls(monkeypatch, where, name):
    calls, real = [], getattr(where, name)

    def counted(*args, **kwargs):
        calls.append(args)
        return real(*args, **kwargs)
    monkeypatch.setattr(where, name, counted)
    return calls


def test_ask_same_as_search(ready, capsys, monkeypatch):
    questions = ["retriever", "ptyxiakh", "the rent of budget_2024.xlsx", "retriever"]
    expected = [search(capsys, ready, q)[0] for q in questions]
    out = ask(capsys, monkeypatch, ready, "".join(q + "\n" for q in questions))
    assert answers(out) == expected


def test_ask_loads_once(ready, capsys, monkeypatch):
    calls = count_calls(monkeypatch, SearchIndex, "load")
    out = ask(capsys, monkeypatch, ready, "retriever\nrent\nretriever\n")
    assert len(calls) == 1 and len(answers(out)) == 3


def test_ask_times(ready, capsys, monkeypatch):
    out = ask(capsys, monkeypatch, ready, "retriever\nrent\nzzzzzz\n")
    assert len(re.findall(r"load \d+ ms", out)) == 1
    assert len(re.findall(r"search \d+\.\d ms", out)) == 3


# the wait for the load comes before the first question, not after it
def test_ask_loads_before_the_first_question(ready, capsys, monkeypatch):
    calls = count_calls(monkeypatch, SearchIndex, "load")
    seen = []

    class Keyboard(io.StringIO):
        def readline(self, *args):
            seen.append(len(calls))
            return super().readline(*args)
    monkeypatch.setattr("sys.stdin", Keyboard("retriever\n"))
    main(["search", str(ready)])
    assert seen and set(seen) == {1}


def test_ask_n(here, capsys, monkeypatch):
    yaml_file = setup(here, [chunk(f"c{i:02}", "same words") for i in range(30)])
    main(["index", str(yaml_file)])
    capsys.readouterr()
    assert [len(a) for a in answers(ask(capsys, monkeypatch, yaml_file, "same\nwords\n"))] == [10, 10]
    assert [len(a) for a in answers(ask(capsys, monkeypatch, yaml_file, "same\nwords\n", "-n", "3"))] == [3, 3]


# --text reads the chunks, which is slow: once, for all the questions
def test_ask_text(ready, capsys, monkeypatch):
    calls = count_calls(monkeypatch, rag_fs.cli, "load_jsonl")
    out = ask(capsys, monkeypatch, ready, "πτυχιακή\nrent\n", "--text")
    assert out.index(THESIS) < out.index(CHUNKS[0].index_text) < out.index(MONEY) < out.index(CHUNKS[3].index_text)
    assert len(calls) == 1
    out = ask(capsys, monkeypatch, ready, "πτυχιακή\nrent\n")
    assert CHUNKS[0].index_text not in out and len(calls) == 1


# a question that finds nothing does not stop the next one
def test_ask_no_results(ready, capsys, monkeypatch):
    out = ask(capsys, monkeypatch, ready, "zzzzzz\n!!!\nretriever\n")
    assert out.lower().count("no results") == 2 and len(answers(out)) == 1


# enter alone is not a question and not the end
@pytest.mark.parametrize("empty", ["\n", "   \n", "\t\n \n\n"])
def test_ask_empty_line(ready, here, capsys, monkeypatch, empty):
    out = ask(capsys, monkeypatch, ready, "retriever\n" + empty + "rent\n" + empty)
    assert len(answers(out)) == 2 and "no results" not in out.lower()
    assert (here / "data" / "queries.txt").read_text(encoding="utf-8") == "retriever\nrent\n"


# ctrl+d at once: nothing asked, nothing in the list
def test_ask_nothing(ready, here, capsys, monkeypatch):
    assert answers(ask(capsys, monkeypatch, ready, "")) == []
    assert not (here / "data").exists()


# ctrl+d in the middle of a line
def test_ask_last_line_without_enter(ready, capsys, monkeypatch):
    assert len(answers(ask(capsys, monkeypatch, ready, "rent\nretriever"))) == 2


# ctrl+c is a normal end too: no traceback, and what was asked is in the list
def test_ask_ctrl_c(ready, here, capsys, monkeypatch):
    class Keyboard(io.StringIO):
        def readline(self, *args):
            line = super().readline(*args)
            if not line:
                raise KeyboardInterrupt
            return line
    monkeypatch.setattr("sys.stdin", Keyboard("retriever\n"))
    main(["search", str(ready)])
    assert len(answers(capsys.readouterr().out)) == 1
    assert (here / "data" / "queries.txt").read_text(encoding="utf-8") == "retriever\n"


def test_ask_log(ready, here, capsys, monkeypatch):
    ask(capsys, monkeypatch, ready, "  retriever\t notes \nΠού είναι η πτυχιακή;\nzzzzzz\nzzzzzz\n")
    log = here / "data" / "queries.txt"
    assert log.read_text(encoding="utf-8") == "retriever notes\nΠού είναι η πτυχιακή;\nzzzzzz\nzzzzzz\n"


# each question is saved when it is asked, so a crash later does not lose it
def test_ask_log_at_once(ready, here, monkeypatch):
    log, seen = here / "data" / "queries.txt", []

    class Keyboard(io.StringIO):
        def readline(self, *args):
            seen.append(log.read_text(encoding="utf-8") if log.exists() else "")
            return super().readline(*args)
    monkeypatch.setattr("sys.stdin", Keyboard("retriever\nrent\n"))
    main(["search", str(ready)])
    assert seen == ["", "retriever\n", "retriever\nrent\n"]


# one question in the command: it answers and stops, the keyboard is not read
def test_one_question_does_not_ask(ready, capsys, monkeypatch):
    out = ask(capsys, monkeypatch, ready, "rent\nrent\n", "retriever")
    assert len(answers(out)) == 1 and MONEY not in out


# what stops a search stops it before any question is read
@pytest.mark.parametrize("wrong", ["n", "index", "chunks"])
def test_ask_errors(ready, here, capsys, monkeypatch, wrong):
    class Keyboard(io.StringIO):
        def readline(self, *args):
            raise AssertionError("asked a question")
    monkeypatch.setattr("sys.stdin", Keyboard("retriever\n"))
    if wrong == "index":
        index_file(here).unlink()
    if wrong == "chunks":
        chunks_file(here).unlink()
    fails(capsys, "search", ready, *(["-n", "0"] if wrong == "n" else []))
    assert not (here / "data").exists()


# --- the search starts fast: the libraries that read files are only for the commands that read files (D135) ---

HEAVY = ["pandas", "pytesseract", "PIL", "pymupdf", "openpyxl", "docx", "pptx", "bs4", "libarchive", "tree_sitter",
         "rag_fs.ingest.parsers", "rag_fs.ingest.pipeline", "rag_fs.ingest.chunker"]


# a new python, because here the other tests have already imported everything
def heavy_after(code, *args):
    code = "import sys\n" + code + f"\nprint([m for m in {HEAVY!r} if m in sys.modules], file=sys.stderr)"
    done = subprocess.run([sys.executable, "-c", code, *map(str, args)], capture_output=True, text=True, input="rent\n")
    assert done.returncode == 0, done.stderr
    return done.stderr.strip().splitlines()[-1]


def test_import_is_light():
    assert heavy_after("import rag_fs.cli") == "[]"


@pytest.mark.parametrize("args", [["index"], ["search", "retriever"], ["search"], ["search", "retriever", "--text"]])
def test_commands_are_light(ready, args):
    code = "from rag_fs.cli import main\nmain([sys.argv[1], sys.argv[-1], *sys.argv[2:-1]])"
    assert heavy_after(code, *args, ready) == "[]"


# the list above is right: a command that reads files does load them
def test_heavy_names():
    assert heavy_after("import rag_fs.ingest.pipeline, rag_fs.ingest.chunker") == repr(HEAVY)
