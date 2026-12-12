# the reranker reads the question and each chunk together and gives a score (R5α, D149)
# the tests use a fake model: no download, no graphics card; one test uses the real model if it is downloaded
import copy
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from rag_fs.config import ModelsConfig
from rag_fs.index.embedder import ModelNotDownloaded
from rag_fs.retrieve.rerank import Reranker, load_cross_encoder

QWEN = "Qwen/Qwen3-Reranker-0.6B"


class FakeCrossEncoder:
    """Scores a pair by how many words of the question are in the text."""

    def __init__(self, max_seq_length: object = 8192, device: object = "cuda:0", shape="flat", bad=None, count=None):
        self.max_seq_length = max_seq_length
        self.device = device
        self.shape = shape
        self.bad = bad
        self.count = count
        self.calls = []
        self.halved = 0

    def half(self):
        self.halved += 1
        return self

    def predict(self, pairs, batch_size=32, show_progress_bar=None, **settings):
        pairs = [tuple(p) for p in pairs]
        self.calls.append({"pairs": pairs, "batch_size": batch_size, "show_progress_bar": show_progress_bar, **settings})
        scores = [float(len(set(q.lower().split()) & set(t.lower().split()))) for q, t in pairs]
        if self.count is not None:
            scores = scores[:self.count]
        if self.bad is not None and scores:
            scores[-1] = self.bad
        rows = np.array(scores, dtype=np.float32)
        return rows.reshape(-1, 1) if self.shape == "column" else rows


def make(model=None, **config):
    model = FakeCrossEncoder() if model is None else model
    seen = []

    def loader(name, device):
        seen.append((name, device))
        return model
    values = {"reranker": "fake/reranker", "device": "auto", "batch_size": 4}
    values.update(config)
    return Reranker(ModelsConfig(**values), loader=loader), model, seen


# --- loading ---

def test_loads_the_reranker_of_the_config():
    _, _, seen = make(reranker="some/reranker")
    assert seen == [("some/reranker", None)]


@pytest.mark.parametrize("device,expected", [("auto", None), ("cpu", "cpu"), ("cuda", "cuda"), ("cuda:1", "cuda:1")])
def test_device(device, expected):
    _, _, seen = make(device=device)
    assert seen[0][1] == expected


@pytest.mark.parametrize("name", ["", "   "])
def test_empty_name_is_an_error_before_loading(name):
    seen = []
    with pytest.raises(ValueError):
        Reranker(ModelsConfig(reranker=name), loader=lambda n, d: seen.append(n))
    assert seen == []


def test_keeps_the_name():
    reranker, _, _ = make(reranker="a/b")
    assert reranker.name == "a/b"


# the limit comes from models.reranker_max_tokens (default 1024, more in test_token_limits)
@pytest.mark.parametrize("given,expected", [(8192, 1024), (32768, 1024), (512, 512), (1024, 1024), (None, 1024)])
def test_max_seq_length(given, expected):
    _, model, _ = make(FakeCrossEncoder(max_seq_length=given))
    assert model.max_seq_length == expected


def test_max_tokens_default_is_1024():
    assert ModelsConfig().reranker_max_tokens == 1024


@pytest.mark.parametrize("device,halved", [("cuda:0", 1), ("cuda", 1), ("cpu", 0), ("mps", 0)])
def test_half_only_on_the_graphics_card(device, halved):
    _, model, _ = make(FakeCrossEncoder(device=device))
    assert model.halved == halved


def test_half_with_a_torch_like_device():
    class Device:
        def __str__(self):
            return "cuda:0"
    _, model, _ = make(FakeCrossEncoder(device=Device()))
    assert model.halved == 1


# --- score ---

def test_one_score_per_text_in_order():
    reranker, _, _ = make()
    texts = ["nothing here", "the cat sleeps", "cat"]
    assert reranker.score("the cat", texts) == [0.0, 2.0, 1.0]


def test_pairs_are_question_then_text():
    reranker, model, _ = make()
    reranker.score("q words", ["first text", "second text"])
    assert model.calls[0]["pairs"] == [("q words", "first text"), ("q words", "second text")]


def test_all_texts_in_one_call_with_the_batch_size():
    reranker, model, _ = make(batch_size=3)
    reranker.score("q", [f"t{i}" for i in range(30)])
    assert len(model.calls) == 1
    assert len(model.calls[0]["pairs"]) == 30
    assert model.calls[0]["batch_size"] == 3
    assert model.calls[0]["show_progress_bar"] is False


def test_no_texts_no_model_call():
    reranker, model, _ = make()
    assert reranker.score("q", []) == []
    assert model.calls == []


def test_scores_are_python_floats():
    reranker, _, _ = make()
    scores = reranker.score("a b", ["a", "b c", "z"])
    assert all(type(s) is float for s in scores)


def test_column_output_is_flattened():
    reranker, _, _ = make(FakeCrossEncoder(shape="column"))
    assert reranker.score("the cat", ["the cat", "x"]) == [2.0, 0.0]


def test_wrong_number_of_scores_is_an_error():
    reranker, _, _ = make(FakeCrossEncoder(count=1))
    with pytest.raises(ValueError):
        reranker.score("q", ["a", "b"])


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_broken_numbers_are_an_error(bad):
    reranker, _, _ = make(FakeCrossEncoder(bad=bad))
    with pytest.raises(ValueError):
        reranker.score("q", ["a", "b"])


def test_negative_scores_are_fine():
    class Negative(FakeCrossEncoder):
        def predict(self, pairs, **settings):
            return np.array([-3.5, 0.0, 2.25][:len(pairs)])
    reranker, _, _ = make(Negative())
    assert reranker.score("q", ["a", "b", "c"]) == [-3.5, 0.0, 2.25]


@pytest.mark.parametrize("kind", [list, tuple])
def test_texts_can_be_a_list_or_a_tuple(kind):
    reranker, _, _ = make()
    assert reranker.score("cat", kind(["cat", "dog"])) == [1.0, 0.0]
    assert reranker.score("cat", kind([])) == []


def test_texts_are_not_changed():
    reranker, _, _ = make()
    texts = ["the cat", "a dog"]
    before = copy.deepcopy(texts)
    reranker.score("cat", texts)
    assert texts == before


def test_greek_text_passes_as_it_is():
    reranker, model, _ = make()
    reranker.score("η γάτα", ["Η γάτα κοιμάται"])
    assert model.calls[0]["pairs"] == [("η γάτα", "Η γάτα κοιμάται")]


# --- load_cross_encoder: only from the disk, a clear error when missing ---

class FakeLibrary:
    made: list = []
    missing: set = set()

    class CrossEncoder:
        def __init__(self, name, device=None, local_files_only=False, **settings):
            if name in FakeLibrary.missing:
                raise OSError("not in the cache")
            FakeLibrary.made.append((name, device, local_files_only))


@pytest.fixture
def library(monkeypatch):
    FakeLibrary.made = []
    FakeLibrary.missing = set()
    module = types.ModuleType("sentence_transformers")
    module.CrossEncoder = FakeLibrary.CrossEncoder  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    return FakeLibrary


def test_load_only_from_the_disk(library):
    load_cross_encoder("a/b", "cpu")
    assert library.made == [("a/b", "cpu", True)]


def test_load_missing_model(library):
    library.missing = {"a/b"}
    with pytest.raises(ModelNotDownloaded) as e:
        load_cross_encoder("a/b", None)
    assert "a/b" in str(e.value)
    assert e.value.model == "a/b"


def test_reranker_missing_model(library):
    library.missing = {"x/y"}
    with pytest.raises(ModelNotDownloaded):
        Reranker(ModelsConfig(reranker="x/y"))


# --- the real model, only if it was downloaded (D149) ---

def downloaded(name):
    folder = Path.home() / ".cache" / "huggingface" / "hub" / ("models--" + name.replace("/", "--"))
    return any(folder.glob("snapshots/*/model.safetensors"))


@pytest.mark.skipif(not downloaded(QWEN), reason="the real reranker is not downloaded")
def test_real_reranker_prefers_the_answer():
    reranker = Reranker(ModelsConfig(reranker=QWEN))
    english = reranker.score("how do I make a circle mesh",
                             ["Mesh CreateCircle(int segments, float radius): vertices around the center",
                              "The train leaves at noon from the main station"])
    greek = reranker.score("πώς φτιάχνω mesh για κύκλο",
                           ["Mesh CreateCircle(int segments, float radius): vertices around the center",
                            "Το τρένο φεύγει το μεσημέρι από τον κεντρικό σταθμό"])
    assert english[0] > english[1]
    assert greek[0] > greek[1]
