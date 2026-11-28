# the frozen list of corpus files and their hashes (Step 5, D127): the evaluation refuses to run if a file changed
import hashlib
import json
from pathlib import Path

import pytest

from rag_fs.ingest.file_scanner import ScannedFile
from rag_fs.ingest.snapshot import (
    build_snapshot,
    compare_snapshot,
    read_snapshot,
    snapshot_digest,
    write_snapshot,
)


def f(rel, sha="a" * 64, root="root_0", size=10, mtime=1.0):
    return ScannedFile(root, Path("/corpus") / rel, Path(rel), size, mtime, sha)


FILES = [f("notes/b.md", "b" * 64), f("a.txt", "a" * 64), f("Έγγραφα/γ.pdf", "c" * 64, size=99)]


# one entry per file, sorted by root and path, paths with / and Greek kept as they are
def test_build_snapshot_entries_sorted():
    snap = build_snapshot(FILES)
    assert snap["version"] == 1
    assert snap["count"] == 3
    assert [e["path"] for e in snap["files"]] == ["a.txt", "notes/b.md", "Έγγραφα/γ.pdf"]
    assert snap["files"][2] == {"root_id": "root_0", "path": "Έγγραφα/γ.pdf", "size": 99, "sha256": "c" * 64}


# the order the scanner gives does not change the snapshot or its digest
def test_build_snapshot_order_does_not_matter():
    a = build_snapshot(FILES)
    b = build_snapshot(list(reversed(FILES)))
    assert a["files"] == b["files"]
    assert a["digest"] == b["digest"]


# the digest is the sha256 of the files list as compact json with sorted keys, so anyone can recompute it
def test_digest_formula():
    snap = build_snapshot(FILES)
    text = json.dumps(snap["files"], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    assert snap["digest"] == hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert snapshot_digest(snap["files"]) == snap["digest"]


# the date it was made is not part of the digest: freezing the same files twice gives the same digest
def test_digest_ignores_created_and_mtime():
    a = build_snapshot(FILES)
    b = build_snapshot([f(x.rel_path.as_posix(), x.sha256, size=x.size, mtime=999.0) for x in FILES])
    assert "created" in a
    assert a["digest"] == b["digest"]


# one changed file changes the digest
def test_digest_changes_with_a_file():
    changed = [FILES[0], FILES[1], f("Έγγραφα/γ.pdf", "d" * 64, size=99)]
    assert build_snapshot(changed)["digest"] != build_snapshot(FILES)["digest"]


# two roots can have a file with the same relative path: both are kept, apart
def test_same_path_in_two_roots():
    snap = build_snapshot([f("a.txt", root="root_1"), f("a.txt", root="root_0")])
    assert [(e["root_id"], e["path"]) for e in snap["files"]] == [("root_0", "a.txt"), ("root_1", "a.txt")]


# freezing an empty corpus is a mistake (wrong roots), not a snapshot
def test_build_snapshot_empty_fails():
    with pytest.raises(ValueError):
        build_snapshot([])


# write and read give back the same snapshot; the parent folder is made; utf-8 with Greek as is
def test_write_and_read(tmp_path):
    path = tmp_path / "sub" / "corpus_manifest.json"
    snap = build_snapshot(FILES)
    write_snapshot(snap, path)
    assert read_snapshot(path) == snap
    assert "Έγγραφα" in path.read_text(encoding="utf-8")


# a frozen corpus must not be overwritten by accident; force=True is the only way
def test_write_does_not_overwrite(tmp_path):
    path = tmp_path / "corpus_manifest.json"
    write_snapshot(build_snapshot(FILES), path)
    with pytest.raises(FileExistsError):
        write_snapshot(build_snapshot(FILES[:1]), path)
    assert read_snapshot(path)["count"] == 3
    write_snapshot(build_snapshot(FILES[:1]), path, force=True)
    assert read_snapshot(path)["count"] == 1


# a file that is not json, misses a key, or was edited by hand (the digest no longer matches) is refused
@pytest.mark.parametrize("change", ["not json", "no files", "edited"])
def test_read_refuses_broken(tmp_path, change):
    path = tmp_path / "corpus_manifest.json"
    snap = build_snapshot(FILES)
    if change == "not json":
        path.write_text("{broken", encoding="utf-8")
    elif change == "no files":
        del snap["files"]
        path.write_text(json.dumps(snap), encoding="utf-8")
    else:
        snap["files"][0]["sha256"] = "e" * 64
        path.write_text(json.dumps(snap, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError):
        read_snapshot(path)


# the same files: nothing to report
def test_compare_same():
    diff = compare_snapshot(build_snapshot(FILES), FILES)
    assert (diff.added, diff.removed, diff.changed) == ([], [], [])
    assert diff.ok


# only the modification time changed (copied, touched): the content is the same, so it is not a change
def test_compare_mtime_only_is_not_a_change():
    touched = [f(x.rel_path.as_posix(), x.sha256, size=x.size, mtime=5.0) for x in FILES]
    assert compare_snapshot(build_snapshot(FILES), touched).ok


# new, missing and changed files are reported apart, each as (root_id, path), sorted
def test_compare_reports_differences():
    now = [f("a.txt", "z" * 64), f("Έγγραφα/γ.pdf", "c" * 64, size=99), f("new.md"), f("另.txt")]
    diff = compare_snapshot(build_snapshot(FILES), now)
    assert diff.changed == [("root_0", "a.txt")]
    assert diff.removed == [("root_0", "notes/b.md")]
    assert diff.added == [("root_0", "new.md"), ("root_0", "另.txt")]
    assert not diff.ok


# a renamed file is the old one missing and a new one added
def test_compare_rename():
    renamed = [f("a2.txt", "a" * 64), FILES[0], FILES[2]]
    diff = compare_snapshot(build_snapshot(FILES), renamed)
    assert diff.removed == [("root_0", "a.txt")]
    assert diff.added == [("root_0", "a2.txt")]
    assert diff.changed == []


# paths are always written with / (D11), also when the scan ran on Windows
def test_paths_use_forward_slash():
    from pathlib import PureWindowsPath
    win = ScannedFile("root_0", Path("/corpus/notes/b.md"), PureWindowsPath("notes", "b.md"), 10, 1.0, "b" * 64)  # type: ignore[arg-type]
    snap = build_snapshot([win])
    assert snap["files"][0]["path"] == "notes/b.md"
    assert compare_snapshot(snap, [win]).ok
