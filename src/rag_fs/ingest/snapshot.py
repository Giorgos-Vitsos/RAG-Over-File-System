import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from rag_fs.ingest.file_scanner import ScannedFile

VERSION = 1
KEYS = ("version", "count", "digest", "files")

def snapshot_digest(entries: list[dict]) -> str:
    text = json.dumps(entries, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def build_snapshot(files: list[ScannedFile]) -> dict:
    if not files:
        raise ValueError("no files to freeze, check the corpus roots")
    entries = []
    for f in files:
        entries.append({"root_id": f.root_id, "path": f.rel_path.as_posix(), "size": f.size, "sha256": f.sha256})
    entries.sort(key=lambda e: (e["root_id"], e["path"]))
    return {
        "version": VERSION,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"), 
        "count": len(entries),
        "digest": snapshot_digest(entries),
        "files": entries,
    }

def write_snapshot(snapshot: dict, path: str | Path, force: bool = False) -> None:
    path = Path(path)
    if path.exists() and not force:
        raise FileExistsError(f"{path} already exists, the corpus is already frozen (use force to replace it)")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as out:
        json.dump(snapshot, out, ensure_ascii=False, indent=1)
        out.write("\n")

def read_snapshot(path: str | Path) -> dict:
    path = Path(path)
    try:
        with open(path, encoding="utf-8") as f:
            snapshot = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(f"{path} is not a valid snapshot: {e}") from e
    if not isinstance(snapshot, dict):
        raise ValueError(f"{path} is not a valid snapshot")
    missing = [k for k in KEYS if k not in snapshot]
    if missing:
        raise ValueError(f"{path} is missing {', '.join(missing)}")
    if snapshot_digest(snapshot["files"]) != snapshot["digest"]:
        raise ValueError(f"{path} was changed: its files do not match its digest")
    return snapshot


@dataclass
class SnapshotDiff:
    added: list[tuple[str, str]] = field(default_factory=list)  
    removed: list[tuple[str, str]] = field(default_factory=list) 
    changed: list[tuple[str, str]] = field(default_factory=list) 

    @property
    def ok(self) -> bool:
        return not (self.added or self.removed or self.changed)

def compare_snapshot(snapshot: dict, files: list[ScannedFile]) -> SnapshotDiff:
    frozen = {(e["root_id"], e["path"]): e["sha256"] for e in snapshot["files"]}
    now = {(f.root_id, f.rel_path.as_posix()): f.sha256 for f in files}
    return SnapshotDiff(
        added=sorted(now.keys() - frozen.keys()),
        removed=sorted(frozen.keys() - now.keys()),
        changed=sorted(k for k in now.keys() & frozen.keys() if now[k] != frozen[k]),
    )
