# the embedder turns texts into vectors with the model of the config (R3.2c, D140)
# the tests use a fake model: no download, no graphics card; one test uses the real jina if it is downloaded
import sys
import types

import numpy as np
import pytest

from rag_fs.config import ModelsConfig
from rag_fs.index.embedder import Embedder, ModelNotDownloaded, load_model

JINA = "jinaai/jina-embeddings-v5-text-small-retrieval"


class FakeModel:
    def __init__(self, prompts=None, max_seq_length=32768, device: object = "cuda:0", dimension=4, bad=None):
        self.prompts = {} if prompts is None else prompts
        self.max_seq_length = max_seq_length
        self.device = device
        self.dimension = dimension
        self.bad = bad
        self.calls = []
        self.halved = 0

    def half(self):
        self.halved += 1
        return self

    def get_embedding_dimension(self):
        return self.dimension

    # a vector from the text, so every text gets its own; float64 like some models give
    def encode(self, inputs, prompt=None, batch_size=32, show_progress_bar=None, **settings):
        self.calls.append({"inputs": list(inputs), "prompt": prompt, "batch_size": batch_size,
                           "show_progress_bar": show_progress_bar, **settings})
        rows = [[float(len(prompt or "") + len(t)), 1.0, float(sum(map(ord, t)) % 7), 2.0] for t in inputs]
        if self.bad is not None:
            rows[-1][0] = self.bad
        return np.array(rows, dtype=np.float64)


def make(model=None, **settings):
    model = model or FakeModel()
    asked = []

    def loader(name, device):
        asked.append((name, device))
        return model

    embedder = Embedder(ModelsConfig(**settings), loader=loader)
    return embedder, model, asked


# --- loading ---

@pytest.mark.parametrize("device,expected", [("auto", None), ("cpu", "cpu"), ("cuda", "cuda")])
def test_loader_gets_name_and_device(device, expected):
    _, _, asked = make(embedding=JINA, device=device)
    assert asked == [(JINA, expected)]


def test_ready_profile():
    embedder, _, _ = make(FakeModel(prompts={"query": "other: "}), embedding=JINA)
    assert (embedder.profile.query_prefix, embedder.profile.document_prefix) == ("Query: ", "Document: ")


# a model without a ready profile uses the prompts it writes itself
def test_unknown_model_uses_its_prompts():
    embedder, _, _ = make(FakeModel(prompts={"query": "q: ", "passage": "p: "}), embedding="someone/model")
    assert (embedder.profile.query_prefix, embedder.profile.document_prefix) == ("q: ", "p: ")


@pytest.mark.parametrize("model_limit,expected", [(32768, 2048), (8192, 2048), (2048, 2048), (512, 512), (None, 2048)])
def test_token_limit(model_limit, expected):
    _, model, _ = make(FakeModel(max_seq_length=model_limit), embedding=JINA)
    assert model.max_seq_length == expected


# fp16 only when the profile says so and the model is on the graphics card: on the cpu it is slow or does not work
@pytest.mark.parametrize("name,device,halved", [(JINA, "cuda:0", 1), (JINA, "cuda", 1), (JINA, "cpu", 0),
                                                ("someone/model", "cuda:0", 0), ("BAAI/bge-m3", "cuda:1", 1)])
def test_fp16(name, device, halved):
    _, model, _ = make(FakeModel(device=device), embedding=name)
    assert model.halved == halved


# the model gives its device as a torch.device, not a string
def test_fp16_with_device_object():
    class Device:
        def __str__(self):
            return "cuda:0"
    _, model, _ = make(FakeModel(device=Device()), embedding=JINA)
    assert model.halved == 1


def test_missing_model_is_not_hidden():
    def loader(name, device):
        raise ModelNotDownloaded(name)
    with pytest.raises(ModelNotDownloaded):
        Embedder(ModelsConfig(embedding=JINA), loader=loader)


# --- documents ---

def test_documents():
    embedder, model, _ = make(embedding=JINA, batch_size=3)
    vectors = embedder.embed_documents(["abc", "de"])
    assert vectors.dtype == np.float32 and vectors.shape == (2, 4)
    assert vectors.tolist() == [[13.0, 1.0, float(sum(map(ord, "abc")) % 7), 2.0],
                                [12.0, 1.0, float(sum(map(ord, "de")) % 7), 2.0]]
    assert model.calls == [{"inputs": ["abc", "de"], "prompt": "Document: ", "batch_size": 3, "show_progress_bar": False}]


# an empty prompt and not None: with None the library would use the default prompt of the model, if it has one
def test_no_prefix_is_an_empty_prompt():
    embedder, model, _ = make(FakeModel(prompts={"query": "q: ", "document": "d: "}), embedding="BAAI/bge-m3")
    embedder.embed_documents(["a"])
    embedder.embed_query("a")
    assert [call["prompt"] for call in model.calls] == ["", ""]


def test_batch_size_from_the_config():
    embedder, model, _ = make(embedding=JINA)
    embedder.embed_documents(["a"])
    assert model.calls[0]["batch_size"] == 8


def test_no_documents():
    embedder, model, _ = make(embedding=JINA)
    vectors = embedder.embed_documents([])
    assert vectors.shape == (0, 4) and vectors.dtype == np.float32
    assert model.calls == []


def test_order_and_copies():
    embedder, _, _ = make(embedding=JINA)
    texts = ["b", "a", "b", "ccc"]
    vectors = embedder.embed_documents(texts)
    assert texts == ["b", "a", "b", "ccc"]
    assert vectors[0].tolist() == vectors[2].tolist() and vectors[0].tolist() != vectors[1].tolist()
    assert vectors[3][0] == len("Document: ccc")


# --- the question ---

def test_query():
    embedder, model, _ = make(embedding=JINA)
    vector = embedder.embed_query("abc")
    assert vector.shape == (4,) and vector.dtype == np.float32
    assert vector[0] == len("Query: abc")
    assert model.calls == [{"inputs": ["abc"], "prompt": "Query: ", "batch_size": 8, "show_progress_bar": False}]


def test_query_and_document_differ():
    embedder, _, _ = make(embedding=JINA)
    assert embedder.embed_query("abc").tolist() != embedder.embed_documents(["abc"])[0].tolist()


# --- broken numbers stop here, not later in the index ---

@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_nan(bad):
    embedder, _, _ = make(FakeModel(bad=bad), embedding=JINA)
    with pytest.raises(ValueError, match="fp16"):
        embedder.embed_documents(["a", "b"])
    with pytest.raises(ValueError):
        embedder.embed_query("a")


# --- the config ---

def test_batch_size_default():
    assert ModelsConfig().batch_size == 8


@pytest.mark.parametrize("batch_size", [0, -1, True, 2.5, "8"])
def test_batch_size_must_be_a_positive_int(batch_size):
    with pytest.raises(ValueError):
        ModelsConfig(batch_size=batch_size)


# --- the real loader, without the real library: it must never download ---

class FakeSentenceTransformer:
    made = []
    missing = False

    def __init__(self, name, **settings):
        if FakeSentenceTransformer.missing:
            raise OSError("not in the cache")
        FakeSentenceTransformer.made.append((name, settings))


@pytest.fixture
def fake_library(monkeypatch):
    FakeSentenceTransformer.made = []
    FakeSentenceTransformer.missing = False
    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=FakeSentenceTransformer))
    return FakeSentenceTransformer


def test_load_only_from_the_disk(fake_library):
    model = load_model(JINA, "cpu")
    assert isinstance(model, FakeSentenceTransformer)
    assert fake_library.made == [(JINA, {"device": "cpu", "local_files_only": True})]


def test_not_downloaded(fake_library):
    fake_library.missing = True
    with pytest.raises(ModelNotDownloaded) as error:
        load_model("someone/model", None)
    assert error.value.model == "someone/model" and "someone/model" in str(error.value)
    assert "hf " not in str(error.value)  # the user is not asked to use a console: the app offers the download (D142)
    assert isinstance(error.value.__cause__, OSError)


# --- the real library ---

def test_real_not_downloaded(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(ModelNotDownloaded):
        load_model("rag-fs-test/no-such-model", "cpu")


def test_real_jina(monkeypatch):
    from huggingface_hub import try_to_load_from_cache
    if not isinstance(try_to_load_from_cache(JINA, "config_sentence_transformers.json"), str):
        pytest.skip("jina not downloaded")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    embedder = Embedder(ModelsConfig(embedding=JINA))
    texts = ["Η γάτα κοιμάται στον καναπέ.", "Ο προϋπολογισμός της εταιρείας για το 2024.", "def add(a, b): return a + b"]
    documents = embedder.embed_documents(texts)
    assert documents.shape == (3, 1024) and documents.dtype == np.float32 and np.isfinite(documents).all()
    query = embedder.embed_query("πού κοιμάται η γάτα;")
    assert query.shape == (1024,)
    scores = (documents / np.linalg.norm(documents, axis=1, keepdims=True)) @ (query / np.linalg.norm(query))
    assert int(np.argmax(scores)) == 0
    assert embedder.model.max_seq_length == 2048
