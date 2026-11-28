import logging
from pathlib import Path

import pytest

from rag_fs.config import ChunkingConfig, Config, CorpusConfig, IngestConfig, load_config, merge_list


# the defaults live in config.py, so Config() works without any yaml file
def test_defaults_need_no_yaml():
    config = Config()
    assert config.seed == 14
    assert config.chunking.strategy == "content_aware"


# an empty yaml changes nothing
def test_empty_yaml_gives_all_defaults(tmp_path):
    yaml_file = tmp_path / "empty.yaml"
    yaml_file.write_text("")

    assert load_config(yaml_file) == Config()


# the example file in configs/ must always load
def test_example_yaml_is_valid():
    config = load_config("configs/example.yaml")
    assert isinstance(config, Config)


# a yaml only changes the values it lists, everything else keeps its default
def test_override_changes_only_what_it_mentions(tmp_path):
    yaml_file = tmp_path / "exp.yaml"
    yaml_file.write_text("retrieval:\n  top_k: 10\n")

    config = load_config(yaml_file)

    assert config.retrieval.top_k == 10
    assert config.retrieval.rrf_k == Config().retrieval.rrf_k
    assert config.chunking == ChunkingConfig()


# roots come from the yaml as strings and must become Path objects
def test_roots_are_converted_to_path(tmp_path):
    yaml_file = tmp_path / "test.yaml"
    yaml_file.write_text("corpus:\n  roots: [\"~/Documents\"]\n")

    config = load_config(yaml_file)

    assert len(config.corpus.roots) == 1
    assert isinstance(config.corpus.roots[0], Path)


# greek folder names in the yaml must not break (the file is read as utf-8)
def test_yaml_is_read_as_utf8(tmp_path):
    yaml_file = tmp_path / "test.yaml"
    yaml_file.write_text("corpus:\n  roots: [\"/data/Έγγραφα\"]\n", encoding="utf-8")

    config = load_config(yaml_file)

    assert config.corpus.roots == [Path("/data/Έγγραφα")]


# a group missing from the yaml (here chunking) keeps its defaults
def test_missing_group_falls_back_to_defaults(tmp_path):
    yaml_file = tmp_path / "test.yaml"
    yaml_file.write_text("seed: 99\n")

    config = load_config(yaml_file)

    assert config.seed == 99
    assert config.chunking.strategy == "content_aware"


# a typo in a key (top_kk) must fail, not be ignored
def test_unknown_key_raises_error(tmp_path):
    yaml_file = tmp_path / "test.yaml"
    yaml_file.write_text("retrieval:\n  top_kk: 5\n")

    with pytest.raises(TypeError):
        load_config(yaml_file)


# a typo in a group name (chucking) must fail too
def test_unknown_group_raises_error(tmp_path):
    yaml_file = tmp_path / "test.yaml"
    yaml_file.write_text("chucking:\n  overlap: 0.4\n")

    with pytest.raises(ValueError):
        load_config(yaml_file)


# the ignore rules with markers and the sidecar patterns can be set in the yaml
def test_ignore_rules_from_yaml(tmp_path):
    yaml_file = tmp_path / "rules.yaml"
    yaml_file.write_text('corpus:\n  ignore_dirs_with:\n    dist: ["*.whl"]\n  ignore_sidecars: []\n')

    config = load_config(yaml_file)

    assert config.corpus.ignore_dirs_with == {"dist": ["*.whl"]}
    assert config.corpus.ignore_sidecars == []


# the OCR defaults: Greek and English, the best models, 300 dpi, the D30 quality limits
def test_ocr_defaults():
    ocr = Config().ocr
    assert ocr.languages == ["ell", "eng"]
    assert ocr.tessdata_dir == "~/.local/share/tessdata_best"
    assert (ocr.dpi, ocr.min_confidence, ocr.min_chars, ocr.min_image_size) == (300, 60, 20, 300)


# the yaml can change the OCR languages and keep the rest
def test_ocr_settings_from_yaml(tmp_path):
    yaml_file = tmp_path / "ocr.yaml"
    yaml_file.write_text("ocr:\n  languages: [deu, eng]\n  dpi: 200\n")

    ocr = load_config(yaml_file).ocr

    assert ocr.languages == ["deu", "eng"]
    assert ocr.dpi == 200
    assert ocr.min_chars == 20


# the ingest has its own section: 2 worker processes by default, so the computer stays usable (D74)
def test_ingest_workers_default():
    assert Config().ingest == IngestConfig(workers=2)


def test_ingest_workers_from_yaml(tmp_path):
    yaml_file = tmp_path / "exp.yaml"
    yaml_file.write_text("ingest:\n  workers: 8\n")
    assert load_config(yaml_file).ingest.workers == 8


# 0 or fewer workers would read nothing
@pytest.mark.parametrize("workers", [0, -1])
def test_ingest_workers_must_be_positive(workers):
    with pytest.raises(ValueError):
        IngestConfig(workers=workers)


# where the ingest keeps the cache and the documents: data/ by default (it is in .gitignore), or from the yaml
def test_ingest_paths(tmp_path):
    assert (IngestConfig().cache, IngestConfig().documents) == ("data/cache.db", "data/documents.jsonl")
    yaml_file = tmp_path / "exp.yaml"
    yaml_file.write_text("ingest:\n  cache: other/c.db\n  documents: other/d.jsonl\n")
    ingest = load_config(yaml_file).ingest
    assert (ingest.cache, ingest.documents, ingest.workers) == ("other/c.db", "other/d.jsonl", 2)


# the chunker has two strategies: content_aware (the system) and naive (the ablation, D113)
@pytest.mark.parametrize("strategy", ["content_aware", "naive"])
def test_chunking_strategies(strategy, tmp_path):
    assert ChunkingConfig(strategy=strategy).strategy == strategy
    yaml_file = tmp_path / "exp.yaml"
    yaml_file.write_text(f"chunking:\n  strategy: {strategy}\n")
    assert load_config(yaml_file).chunking.strategy == strategy


# any other name is a typo: it must stop the run, not silently chunk with something else
@pytest.mark.parametrize("strategy", ["semantic", "Naive", "content-aware", ""])
def test_chunking_strategy_must_be_known(strategy, tmp_path):
    with pytest.raises(ValueError):
        ChunkingConfig(strategy=strategy)
    yaml_file = tmp_path / "exp.yaml"
    yaml_file.write_text(f"chunking:\n  strategy: '{strategy}'\n")
    with pytest.raises(ValueError):
        load_config(yaml_file)


# the chunk command writes its files in data/chunks/ by default, or where the yaml says (D113)
def test_chunks_dir(tmp_path):
    assert ChunkingConfig().chunks_dir == "data/chunks"
    yaml_file = tmp_path / "exp.yaml"
    yaml_file.write_text("chunking:\n  chunks_dir: other/chunks\n")
    assert load_config(yaml_file).chunking.chunks_dir == "other/chunks"


# --- lists with defaults: a list replaces them, a dict with add/remove changes them (D126) ---

DEFAULTS = ["*.log", "*.tmp", ".env*"]


# a plain list replaces the defaults, as before
def test_merge_list_plain_list_replaces():
    assert merge_list(DEFAULTS, ["*.dic"], "ignore_globs") == ["*.dic"]
    assert merge_list(DEFAULTS, [], "ignore_globs") == []


# add goes after the defaults, and the order of both is kept
def test_merge_list_add_keeps_order():
    result = merge_list(DEFAULTS, {"add": ["*.dic", "*.bak"]}, "ignore_globs")
    assert result == ["*.log", "*.tmp", ".env*", "*.dic", "*.bak"]


# something that is already there (in the defaults or twice in add) goes in once
def test_merge_list_add_no_duplicates():
    result = merge_list(DEFAULTS, {"add": ["*.log", "*.dic", "*.dic"]}, "ignore_globs")
    assert result == ["*.log", "*.tmp", ".env*", "*.dic"]


# an empty item, or only spaces, is not added
def test_merge_list_add_skips_empty():
    result = merge_list(DEFAULTS, {"add": ["", "   ", "*.dic"]}, "ignore_globs")
    assert result == ["*.log", "*.tmp", ".env*", "*.dic"]


# remove takes a default out and keeps the rest in order
def test_merge_list_remove():
    assert merge_list(DEFAULTS, {"remove": ["*.tmp"]}, "ignore_globs") == ["*.log", ".env*"]


# removing something that is not there warns but does not stop (after an update a default may be gone)
def test_merge_list_remove_unknown_warns(caplog):
    with caplog.at_level(logging.WARNING):
        result = merge_list(DEFAULTS, {"remove": ["*.lgo"]}, "ignore_globs")
    assert result == DEFAULTS
    assert "*.lgo" in caplog.text
    assert "ignore_globs" in caplog.text


# add and remove together
def test_merge_list_add_and_remove():
    result = merge_list(DEFAULTS, {"add": ["*.dic"], "remove": ["*.log"]}, "ignore_globs")
    assert result == ["*.tmp", ".env*", "*.dic"]


# the same item in add and in remove is a contradiction
def test_merge_list_same_item_in_add_and_remove():
    with pytest.raises(ValueError):
        merge_list(DEFAULTS, {"add": ["*.dic"], "remove": ["*.dic"]}, "ignore_globs")


# any other key is a typo (added, delete), so it must fail
@pytest.mark.parametrize("value", [{"added": ["*.dic"]}, {"add": ["*.dic"], "delete": ["*.log"]}])
def test_merge_list_unknown_key(value):
    with pytest.raises(ValueError):
        merge_list(DEFAULTS, value, "ignore_globs")


# an empty dict, or "add:" left empty in the yaml (None), changes nothing
@pytest.mark.parametrize("value", [{}, {"add": None}, {"add": None, "remove": None}])
def test_merge_list_empty_changes_nothing(value):
    assert merge_list(DEFAULTS, value, "ignore_globs") == DEFAULTS


# a single string would be read letter by letter, so only a list or a dict is allowed
@pytest.mark.parametrize("value", ["*.dic", 5, {"add": "*.dic"}])
def test_merge_list_wrong_type(value):
    with pytest.raises(ValueError):
        merge_list(DEFAULTS, value, "ignore_globs")


# the defaults are never changed in place
def test_merge_list_does_not_change_defaults():
    defaults = list(DEFAULTS)
    merge_list(defaults, {"add": ["*.dic"], "remove": ["*.log"]}, "ignore_globs")
    assert defaults == DEFAULTS


# through the yaml: add/remove on ignore_globs and ignore_dirs, the rest of the corpus section as before
def test_yaml_add_remove_on_ignore_lists(tmp_path):
    defaults = CorpusConfig()
    yaml_file = tmp_path / "exp.yaml"
    yaml_file.write_text(
        "corpus:\n"
        "  roots: [\"~/corpus\"]\n"
        "  ignore_globs:\n    add: ['*.dic']\n"
        "  ignore_dirs:\n    remove: ['node_modules']\n    add: [build-cache]\n"
    )

    corpus = load_config(yaml_file).corpus

    assert corpus.ignore_globs == defaults.ignore_globs + ["*.dic"]
    assert "node_modules" not in corpus.ignore_dirs
    assert corpus.ignore_dirs == [d for d in defaults.ignore_dirs if d != "node_modules"] + ["build-cache"]
    assert isinstance(corpus.roots[0], Path)
    assert corpus.ignore_dirs_with == defaults.ignore_dirs_with
    assert CorpusConfig().ignore_globs == defaults.ignore_globs


# through the yaml: a plain list still replaces the defaults
def test_yaml_plain_list_still_replaces(tmp_path):
    yaml_file = tmp_path / "exp.yaml"
    yaml_file.write_text("corpus:\n  ignore_globs: ['*.dic']\n")
    assert load_config(yaml_file).corpus.ignore_globs == ["*.dic"]


# through the yaml: a wrong key inside add/remove stops the load
def test_yaml_add_remove_typo_fails(tmp_path):
    yaml_file = tmp_path / "exp.yaml"
    yaml_file.write_text("corpus:\n  ignore_globs:\n    ad: ['*.dic']\n")
    with pytest.raises(ValueError):
        load_config(yaml_file)


# the snapshot of the frozen corpus goes in data/ by default, which is not in git (D127)
def test_snapshot_path(tmp_path):
    assert IngestConfig().snapshot == "data/corpus_manifest.json"
    yaml_file = tmp_path / "exp.yaml"
    yaml_file.write_text("ingest:\n  snapshot: other/s.json\n")
    assert load_config(yaml_file).ingest.snapshot == "other/s.json"
