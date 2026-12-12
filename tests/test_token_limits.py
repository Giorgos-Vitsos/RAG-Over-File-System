# how many tokens the embedder and the reranker read is a setting of the yaml (D149, D150: everything configurable)
# models.embedding_max_tokens (default 2048) and models.reranker_max_tokens (default 1024)
# the embedder's setting changes the vectors, so it is part of their signature: a new value means embed again
import numpy as np
import pytest

from rag_fs.config import ModelsConfig, load_config
from rag_fs.index.embedder import Embedder, ModelProfile, profile_for
from rag_fs.index.vector_cache import signature
from rag_fs.retrieve.rerank import Reranker
from rag_fs.cli import main
from test_cli_embed import (CHUNKS, MODELS, embed, encoded_texts, fails, fake, here, load, setup,  # noqa: F401
                            summary)

JINA = "jinaai/jina-embeddings-v5-text-small-retrieval"
FIELDS = ["embedding_max_tokens", "reranker_max_tokens"]


class FakeModel:
    def __init__(self, max_seq_length: object = 32768, device="cpu"):
        self.max_seq_length = max_seq_length
        self.device = device
        self.prompts = {}

    def half(self):
        return self

    def get_embedding_dimension(self):
        return 4

    def encode(self, texts, prompt=None, batch_size=32, show_progress_bar=None, **settings):
        return np.ones((len(list(texts)), 4))

    def predict(self, pairs, batch_size=32, show_progress_bar=None, **settings):
        return np.zeros(len(pairs))


def embedder(model=None, **settings):
    model = FakeModel() if model is None else model
    return Embedder(ModelsConfig(**settings), loader=lambda name, device: model), model


def reranker(model=None, **settings):
    model = FakeModel() if model is None else model
    return Reranker(ModelsConfig(reranker="fake/reranker", **settings), loader=lambda name, device: model), model


# --- the config ---

def test_defaults():
    config = ModelsConfig()
    assert config.embedding_max_tokens == 2048
    assert config.reranker_max_tokens == 1024


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("value", [1, 16, 512, 4096, 32768])
def test_good_values(field, value):
    assert getattr(ModelsConfig(**{field: value}), field) == value


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("value", [0, -1, -1024, True, False, 2.5, 1024.0, "1024", None, [1024]])
def test_bad_values(field, value):
    with pytest.raises(ValueError):
        ModelsConfig(**{field: value})


def test_the_error_names_the_field():
    with pytest.raises(ValueError, match="reranker_max_tokens"):
        ModelsConfig(reranker_max_tokens=0)
    with pytest.raises(ValueError, match="embedding_max_tokens"):
        ModelsConfig(embedding_max_tokens=0)


def test_batch_size_is_still_checked():
    with pytest.raises(ValueError):
        ModelsConfig(batch_size=0)


def test_from_the_yaml(tmp_path):
    yaml_file = tmp_path / "c.yaml"
    yaml_file.write_text("models:\n  embedding_max_tokens: 512\n  reranker_max_tokens: 256\n", encoding="utf-8")
    config = load_config(yaml_file)
    assert (config.models.embedding_max_tokens, config.models.reranker_max_tokens) == (512, 256)


def test_bad_value_in_the_yaml(tmp_path):
    yaml_file = tmp_path / "c.yaml"
    yaml_file.write_text("models:\n  reranker_max_tokens: 0\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(yaml_file)


# --- the embedder reads at most the setting, and never more than the model can ---

@pytest.mark.parametrize("model_limit,setting,expected", [
    (32768, 2048, 2048), (32768, 512, 512), (32768, 4096, 4096), (1024, 4096, 1024),
    (512, 512, 512), (None, 2048, 2048), (None, 300, 300)])
def test_embedder_limit(model_limit, setting, expected):
    _, model = embedder(FakeModel(max_seq_length=model_limit), embedding=JINA, embedding_max_tokens=setting)
    assert model.max_seq_length == expected


@pytest.mark.parametrize("name", [JINA, "someone/model"])
def test_the_profile_carries_the_setting(name):
    made, _ = embedder(embedding=name, embedding_max_tokens=700)
    assert made.profile.max_tokens == 700


def test_the_setting_keeps_the_rest_of_the_profile():
    made, _ = embedder(embedding=JINA, embedding_max_tokens=700)
    ready = profile_for(JINA)
    assert (made.profile.name, made.profile.query_prefix, made.profile.document_prefix, made.profile.fp16) == \
           (ready.name, ready.query_prefix, ready.document_prefix, ready.fp16)


# the vectors made before this setting existed (2048) stay valid: same signature with the default
def test_default_keeps_the_old_signature():
    made, _ = embedder(embedding=JINA)
    assert signature(made.profile) == signature(profile_for(JINA))


def test_another_setting_another_signature():
    first, _ = embedder(embedding=JINA, embedding_max_tokens=2048)
    second, _ = embedder(embedding=JINA, embedding_max_tokens=1024)
    assert signature(first.profile) != signature(second.profile)


def test_the_reranker_setting_does_not_touch_the_embedder():
    first, model_a = embedder(embedding=JINA)
    second, model_b = embedder(embedding=JINA, reranker_max_tokens=64)
    assert signature(first.profile) == signature(second.profile)
    assert model_a.max_seq_length == model_b.max_seq_length == 2048


# --- the reranker ---

@pytest.mark.parametrize("model_limit,setting,expected", [
    (8192, 1024, 1024), (8192, 512, 512), (8192, 2048, 2048), (512, 1024, 512),
    (1024, 1024, 1024), (None, 1024, 1024), (None, 128, 128)])
def test_reranker_limit(model_limit, setting, expected):
    _, model = reranker(FakeModel(max_seq_length=model_limit), reranker_max_tokens=setting)
    assert model.max_seq_length == expected


def test_reranker_default_is_1024():
    _, model = reranker(FakeModel(max_seq_length=40960))
    assert model.max_seq_length == 1024


def test_the_embedder_setting_does_not_touch_the_reranker():
    _, model = reranker(FakeModel(max_seq_length=40960), embedding_max_tokens=64)
    assert model.max_seq_length == 1024


# --- the commands: a new embedder setting means new vectors ---

def with_limit(models, limit):
    return models + f"  embedding_max_tokens: {limit}\n"


def test_embed_again_with_another_setting(here, fake, capsys):
    embed(capsys, setup(here))
    fake.encoded = []
    out = embed(capsys, setup(here, models=with_limit(MODELS, 256)))
    assert summary(out.out)[:2] == (4, 4)                   # nothing from the cache: other vectors
    assert sorted(encoded_texts(fake)) == sorted(c.index_text for c in CHUNKS)
    load(here, sign=signature(ModelProfile("fake/model", "q: ", "d: ", 256)))
    fake.encoded = []
    out = embed(capsys, setup(here))                        # back to the default: all in the cache
    assert summary(out.out)[:2] == (4, 0)


def test_the_default_written_in_the_yaml_is_the_same(here, fake, capsys):
    embed(capsys, setup(here))
    fake.encoded = []
    out = embed(capsys, setup(here, models=with_limit(MODELS, 2048)))
    assert summary(out.out)[:2] == (4, 0)


def test_search_with_another_setting_says_embed(here, fake, capsys):
    yaml_file = setup(here)
    main(["index", str(yaml_file)])
    embed(capsys, yaml_file)
    other = setup(here, models=with_limit(MODELS, 256), name="other.yaml")
    err = fails(capsys, "search", other, "retriever", "--mode", "dense")
    assert "run embed" in err
    assert "Traceback" not in err


def test_search_after_embed_with_the_new_setting(here, fake, capsys):
    yaml_file = setup(here, models=with_limit(MODELS, 256))
    main(["index", str(yaml_file)])
    embed(capsys, yaml_file)
    main(["search", str(yaml_file), "retriever", "--mode", "dense"])
    assert "1. " in capsys.readouterr().out


def test_bad_setting_stops_the_command(here, fake, capsys):
    yaml_file = setup(here, models=MODELS + "  embedding_max_tokens: 0\n")
    with pytest.raises((ValueError, SystemExit)):
        main(["embed", str(yaml_file)])
    assert fake.made == []
