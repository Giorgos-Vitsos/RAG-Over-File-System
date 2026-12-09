# what differs between embedding models lives in a profile, not in the code (R3.2b, D124, D140)
# a known model has a ready profile; any other model works too, with the prompts written in its own config
import dataclasses
import json
import subprocess
import sys

import pytest

from rag_fs.config import ModelsConfig
from rag_fs.index.embedder import PROFILES, ModelProfile, profile_for

JINA = "jinaai/jina-embeddings-v5-text-small-retrieval"
QWEN = ["Qwen/Qwen3-Embedding-0.6B", "Qwen/Qwen3-Embedding-4B", "Qwen/Qwen3-Embedding-8B"]


# --- the ready profiles ---

def test_jina():
    profile = profile_for(JINA)
    assert profile == ModelProfile(JINA, "Query: ", "Document: ", 2048, True)


def test_bge_m3_has_no_prefixes():
    profile = profile_for("BAAI/bge-m3")
    assert (profile.name, profile.query_prefix, profile.document_prefix, profile.fp16) == ("BAAI/bge-m3", "", "", True)


# qwen3 gives an instruction only to the question, the documents go as they are
@pytest.mark.parametrize("name", QWEN)
def test_qwen3(name):
    profile = profile_for(name)
    assert profile.name == name
    assert profile.query_prefix.startswith("Instruct: ")
    assert profile.query_prefix.endswith(chr(10) + "Query:")
    assert profile.query_prefix.count(chr(10)) == 1
    assert profile.document_prefix == ""


def test_qwen3_sizes_same_prompt():
    assert len({profile_for(name).query_prefix for name in QWEN}) == 1


# the default model of the repo needs a profile, or the default config would not work
def test_default_model_has_a_profile():
    assert ModelsConfig().embedding.lower() in PROFILES


def test_every_ready_profile():
    assert len(PROFILES) >= 5
    for key, profile in PROFILES.items():
        assert key == profile.name.lower()
        assert profile_for(profile.name) == profile
        assert 0 < profile.max_tokens <= 32768
        assert type(profile.query_prefix) is str and type(profile.document_prefix) is str
        assert type(profile.fp16) is bool


# the same tokens for every model, so a comparison between them is fair (thresholds.md)
def test_same_cut_for_all():
    assert {profile.max_tokens for profile in PROFILES.values()} == {2048}


# hub names do not care about capitals
@pytest.mark.parametrize("name", ["baai/bge-m3", "BAAI/BGE-M3", "JINAAI/JINA-EMBEDDINGS-V5-TEXT-SMALL-RETRIEVAL"])
def test_capitals(name):
    profile = profile_for(name)
    assert profile.name.lower() == name.lower()
    assert profile.fp16 is True
    assert profile == PROFILES[name.lower()]


# --- any other model (D124) ---

def test_unknown_model_without_prompts():
    for prompts in (None, {}):
        assert profile_for("someone/model", prompts) == ModelProfile("someone/model", "", "", 2048, False)


# fp32 when we have not checked the model: fp16 can give nan in some models
def test_unknown_model_is_fp32():
    assert profile_for("someone/model", {"query": "q: "}).fp16 is False


def test_unknown_model_takes_its_own_prompts():
    profile = profile_for("someone/model", {"query": "q: ", "document": "d: ", "classification": "c: "})
    assert (profile.query_prefix, profile.document_prefix) == ("q: ", "d: ")


# some models (e5) call the document a passage
def test_passage():
    assert profile_for("intfloat/e5", {"query": "query: ", "passage": "passage: "}).document_prefix == "passage: "
    assert profile_for("intfloat/e5", {"passage": "passage: "}).query_prefix == ""


def test_document_wins_over_passage():
    assert profile_for("x/y", {"document": "d: ", "passage": "p: "}).document_prefix == "d: "
    assert profile_for("x/y", {"document": "", "passage": "p: "}).document_prefix == ""


def test_only_query():
    assert profile_for("x/y", {"query": "q: "}) == ModelProfile("x/y", "q: ", "", 2048, False)


# a ready profile wins over what the model writes
def test_ready_profile_wins():
    assert profile_for(JINA, {"query": "other: ", "document": "other: "}) == PROFILES[JINA]


# a local folder is a name too
def test_local_folder():
    assert profile_for("/home/me/Models/My-Model").name == "/home/me/Models/My-Model"


@pytest.mark.parametrize("name", ["", " ", "\t"])
def test_no_name(name):
    with pytest.raises(ValueError):
        profile_for(name)


def test_does_not_change_the_prompts():
    prompts = {"query": "q: ", "passage": "p: "}
    profile_for("x/y", prompts)
    assert prompts == {"query": "q: ", "passage": "p: "}


# --- profiles do not change ---

def test_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        profile_for(JINA).query_prefix = ""  # type: ignore[misc]
    assert profile_for(JINA).query_prefix == "Query: "


# --- the profile says the same as the model, for the models already downloaded ---

@pytest.mark.parametrize("name", sorted(profile.name for profile in PROFILES.values()))
def test_same_as_the_downloaded_model(name):
    from huggingface_hub import try_to_load_from_cache
    path = try_to_load_from_cache(name, "config_sentence_transformers.json")
    if not isinstance(path, str):
        pytest.skip("model not downloaded")
    with open(path, encoding="utf-8") as file:
        prompts = json.load(file).get("prompts") or {}
    profile = profile_for(name)
    assert prompts.get("query", "") == profile.query_prefix
    assert prompts.get("document", "") == profile.document_prefix


# --- the import stays light (D135): the model library is loaded only when a model is used ---

def test_import_is_light():
    code = ("import sys, rag_fs.index.embedder; "
            "print(sorted(m for m in ('torch', 'sentence_transformers', 'transformers') if m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]"
