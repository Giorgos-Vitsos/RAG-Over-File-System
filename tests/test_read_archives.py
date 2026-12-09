# a setting to read archives (zip, tar, 7z, ...) or not (D141): their files are many and slow to embed
# with it off the scanner leaves every archive out, with its own reason, before it reads or hashes it
import io
import zipfile

import pytest

from rag_fs.config import CorpusConfig, load_config
from rag_fs.ingest import file_scanner
from rag_fs.ingest.file_scanner import scan
from rag_fs.ingest.filetypes import ARCHIVE_EXT
from rag_fs.ingest.pipeline import read_files


def zip_bytes(files):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        for name, text in files.items():
            z.writestr(name, text)
    return buffer.getvalue()


# a corpus of {relative path: bytes}
def make(tmp_path, files):
    root = tmp_path / "corpus"
    root.mkdir()
    for name, data in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return root


def kept(result, root):
    return [f.rel_path.as_posix() for f in result.files]


def left_out(result, root):
    return [(path.relative_to(root).as_posix(), reason) for path, reason in result.ignored]


# --- the setting ---

def test_on_by_default():
    assert CorpusConfig().read_archives is True


@pytest.mark.parametrize("text,value", [("false", False), ("true", True), ("False", False)])
def test_from_yaml(tmp_path, text, value):
    yaml_file = tmp_path / "c.yaml"
    yaml_file.write_text(f"corpus:\n  read_archives: {text}\n", encoding="utf-8")
    assert load_config(yaml_file).corpus.read_archives is value


# "false" in quotes is a word, and a word is true in python: it would read the archives the user turned off
@pytest.mark.parametrize("value", ["'false'", '"no"', "0", "1", "", "[]"])
def test_only_true_or_false(tmp_path, value):
    yaml_file = tmp_path / "c.yaml"
    yaml_file.write_text(f"corpus:\n  read_archives: {value}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(yaml_file)


@pytest.mark.parametrize("value", ["false", 0, None])
def test_only_bool_in_code(value):
    with pytest.raises(ValueError):
        CorpusConfig(read_archives=value)


# --- the scanner ---

@pytest.mark.parametrize("ext", sorted(ARCHIVE_EXT))
def test_every_archive_is_left_out(tmp_path, ext):
    root = make(tmp_path, {"notes.txt": b"hello", f"work{ext}": b"x"})
    result = scan(CorpusConfig(roots=[root], read_archives=False))
    assert kept(result, root) == ["notes.txt"]
    assert left_out(result, root) == [(f"work{ext}", "archives_off")]


@pytest.mark.parametrize("ext", sorted(ARCHIVE_EXT))
def test_on_keeps_them(tmp_path, ext):
    root = make(tmp_path, {"notes.txt": b"hello", f"work{ext}": b"x"})
    result = scan(CorpusConfig(roots=[root]))
    assert kept(result, root) == ["notes.txt", f"work{ext}"] and result.ignored == []


def test_capitals_and_folders(tmp_path):
    root = make(tmp_path, {"A/B/WORK.ZIP": b"x", "A/Old.Tar.Gz": b"x", "A/b.txt": b"y"})
    result = scan(CorpusConfig(roots=[root], read_archives=False))
    assert kept(result, root) == ["A/b.txt"]
    assert sorted(left_out(result, root)) == [("A/B/WORK.ZIP", "archives_off"), ("A/Old.Tar.Gz", "archives_off")]


# office files are zips inside, but they are documents, not archives: they stay
@pytest.mark.parametrize("name", ["report.docx", "sheet.xlsx", "slides.pptx", "text.odt", "notes.zip.txt", "zip",
                                  "zip.md", "archive.zipx.bak"])
def test_not_archives_stay(tmp_path, name):
    root = make(tmp_path, {name: zip_bytes({"a.txt": "a"})})
    result = scan(CorpusConfig(roots=[root], read_archives=False))
    assert kept(result, root) == [name] and result.ignored == []


# the user's own rules say first why a file is left out
def test_ignore_rule_comes_first(tmp_path):
    root = make(tmp_path, {"backup.zip": b"x"})
    result = scan(CorpusConfig(roots=[root], read_archives=False, ignore_globs=["backup.*"]))
    assert left_out(result, root) == [("backup.zip", "ignored_file")]


# too large and turned off: the reason is the setting, the size does not matter
def test_off_before_size(tmp_path):
    root = make(tmp_path, {"big.zip": b"x" * (2 * 1024 * 1024)})
    result = scan(CorpusConfig(roots=[root], read_archives=False, max_archive_size_mb=1))
    assert left_out(result, root) == [("big.zip", "archives_off")]


# an archive that is left out is not hashed: archives can be gigabytes
def test_not_hashed(tmp_path, monkeypatch):
    root = make(tmp_path, {"a.zip": b"x", "b.7z": b"x", "c.txt": b"y"})
    hashed = []
    real = file_scanner.file_sha256

    def counting(path):
        hashed.append(path.name)
        return real(path)

    monkeypatch.setattr(file_scanner, "file_sha256", counting)
    scan(CorpusConfig(roots=[root], read_archives=False))
    assert hashed == ["c.txt"]


# a known archive (scanned before, when the setting was on) is left out too
def test_known_archive_is_left_out(tmp_path):
    root = make(tmp_path, {"a.zip": zip_bytes({"in.txt": "inside"}), "c.txt": b"y"})
    before = scan(CorpusConfig(roots=[root]))
    known = {f.abs_path: (f.size, f.mtime, f.sha256) for f in before.files}
    after = scan(CorpusConfig(roots=[root], read_archives=False), known)
    assert kept(after, root) == ["c.txt"]
    assert left_out(after, root) == [("a.zip", "archives_off")]


# --- the whole reading ---

def test_reading_without_archives(tmp_path):
    root = make(tmp_path, {"c.txt": "outside".encode(), "a.zip": zip_bytes({"in.txt": "inside", "deep.zip": zip_bytes({"d.txt": "deep"})})})
    on = CorpusConfig(roots=[root])
    off = CorpusConfig(roots=[root], read_archives=False)
    with_archives = {str(d.file_path) for d in read_files(scan(on).files, on)}
    without = {str(d.file_path) for d in read_files(scan(off).files, off)}
    assert without == {"c.txt"}
    assert {"c.txt", "a.zip/in.txt"} <= with_archives
    assert without == {p for p in with_archives if not p.startswith("a.zip")}
