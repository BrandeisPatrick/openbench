"""Run data lives in a private Hugging Face dataset repo; a manifest committed to Git pins
each data folder to an exact data-repo revision plus per-file checksums.

Paths (runs/, manifests/, configs/data.yaml) are relative to the working directory, which
is the repo root, like the rest of openbench."""

import fnmatch
import hashlib
import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from openbench.hub import Hub

MANIFEST_VERSION = 1
MANIFESTS_DIR = Path("manifests")
RUNS_DIR = Path("runs")
DATA_CONFIG = Path("configs/data.yaml")
REPO_ENV = "OPENBENCH_DATA_REPO"

SKIPPED_NAMES = (".DS_Store",)
BLOCKED_NAMES = (".env", ".env.*", "*.pem", "*.key", "id_rsa*")
# The uploader silently drops these folders, so a file inside one would never reach the Hub.
BLOCKED_DIRS = (".git", ".cache")
_CHUNK = 1 << 20
_REVISION = re.compile(r"[0-9a-f]{40}")


class DataError(RuntimeError):
    pass


def _make_real_hub() -> Hub:
    from openbench.hub import HfHub  # keeps huggingface_hub out of every other command

    return HfHub()


make_hub: Callable[[], Hub] = _make_real_hub  # tests replace this with a fake


# --- hashing and scanning ----------------------------------------------------------------


def hash_file(path: Path) -> dict[str, Any]:
    """Size, sha256 and Git blob id of a file, read in chunks."""
    size = path.stat().st_size
    sha256 = hashlib.sha256()
    blob = hashlib.sha1(f"blob {size}\0".encode())
    seen = 0
    with path.open("rb") as f:
        while chunk := f.read(_CHUNK):
            sha256.update(chunk)
            blob.update(chunk)
            seen += len(chunk)
    if seen != size:
        raise DataError(f"{path} changed while it was being hashed")
    return {"bytes": size, "sha256": sha256.hexdigest(), "git_blob_sha1": blob.hexdigest()}


def scan_folder(folder: Path) -> tuple[list[str], list[str]]:
    """Return (data files, blocked files), both relative posix paths, sorted."""
    if not folder.is_dir():
        raise DataError(f"not a folder: {folder}")
    files, blocked = [], []
    for path in sorted(folder.rglob("*")):
        rel = path.relative_to(folder)
        if not path.is_file():
            continue
        if path.name in SKIPPED_NAMES:
            continue
        name_blocked = any(fnmatch.fnmatchcase(path.name, p) for p in BLOCKED_NAMES)
        dir_blocked = any(part in BLOCKED_DIRS for part in rel.parts[:-1])
        (blocked if name_blocked or dir_blocked else files).append(rel.as_posix())
    return sorted(files), sorted(blocked)


def file_entries(folder: Path, paths: list[str]) -> list[dict[str, Any]]:
    return [{"path": p, **hash_file(folder / p)} for p in paths]


# --- manifests ---------------------------------------------------------------------------


def manifest_path(name: str) -> Path:
    return MANIFESTS_DIR / f"{name}.json"


def _display_path(folder: Path) -> str:
    """The folder relative to the working directory when it is inside it, else absolute."""
    absolute = folder.resolve()
    try:
        return absolute.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return absolute.as_posix()


def write_manifest(manifest: dict[str, Any]) -> Path:
    path = manifest_path(manifest["name"])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def read_manifest(path: Path) -> dict[str, Any]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("manifest_version") != MANIFEST_VERSION:
        raise DataError(f"{path}: unsupported manifest_version "
                        f"{manifest.get('manifest_version')!r}")
    return manifest


def all_manifests() -> list[dict[str, Any]]:
    if not MANIFESTS_DIR.is_dir():
        return []
    return [read_manifest(p) for p in sorted(MANIFESTS_DIR.glob("*.json"))]


def find_manifest(name_or_dir: str) -> dict[str, Any]:
    """A manifest by name, or by the local folder it describes."""
    by_name = manifest_path(name_or_dir)
    if "/" not in name_or_dir and by_name.exists():
        return read_manifest(by_name)
    wanted = _display_path(Path(name_or_dir))
    for manifest in all_manifests():
        if manifest["local_path"] == wanted:
            return manifest
    fallback = manifest_path(Path(name_or_dir).name)
    if fallback.exists():
        return read_manifest(fallback)
    raise DataError(f"no manifest for {name_or_dir} in {MANIFESTS_DIR}/")


def _default_dest(local_path: str) -> str:
    if local_path.startswith(f"{RUNS_DIR.as_posix()}/"):
        return local_path
    raise DataError(f"{local_path} is not under {RUNS_DIR}/; give --dest PATH_IN_REPO")


def refresh_manifest(local_dir: Path, name: str | None = None,
                     dest: str | None = None) -> tuple[dict[str, Any], list[str]]:
    """Build the manifest from the local files, keeping the push record only while it still
    describes them. Returns (manifest, notes). Nothing is written."""
    files, blocked = scan_folder(local_dir)
    if blocked:
        raise DataError(f"{local_dir} holds files that look like secrets or junk; move them "
                        "out first:\n  " + "\n  ".join(blocked))
    local_path = _display_path(local_dir)
    name = name or local_dir.resolve().name
    old_path = manifest_path(name)
    old = read_manifest(old_path) if old_path.exists() else None
    if old and old["local_path"] != local_path:
        raise DataError(f"{old_path} describes {old['local_path']}, not {local_path}; "
                        "use --name to pick another manifest name")
    if dest is None:
        dest = old["path_in_repo"] if old else _default_dest(local_path)
    dest = dest.strip("/")
    if not dest:
        raise DataError("--dest must not be empty")
    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "name": name,
        "local_path": local_path,
        "path_in_repo": dest,
        "data_repo": old["data_repo"] if old else None,
        "revision": old["revision"] if old else None,
        "pushed_at": old["pushed_at"] if old else None,
        "files": file_entries(local_dir, files),
    }
    notes = []
    if old and old["revision"] and (old["files"] != manifest["files"]
                                    or old["path_in_repo"] != dest):
        notes.append(f"files changed since the push of {old['revision'][:12]}; revision "
                     "cleared (push again to record a new one)")
        manifest["revision"] = manifest["pushed_at"] = None
    return manifest, notes


# --- checks ------------------------------------------------------------------------------


def local_problems(manifest: dict[str, Any]) -> list[str]:
    """Differences between the local folder and the manifest; empty when they match."""
    folder = Path(manifest["local_path"])
    if not folder.is_dir():
        return [f"local folder {folder} is missing"]
    files, blocked = scan_folder(folder)
    expected = {f["path"]: f for f in manifest["files"]}
    problems = [f"missing: {p}" for p in sorted(set(expected) - set(files))]
    problems += [f"extra: {p}" for p in sorted(set(files) - set(expected))]
    problems += [f"extra (looks like a secret or junk): {p}" for p in blocked]
    for path in sorted(set(files) & set(expected)):
        want = expected[path]
        if (folder / path).stat().st_size != want["bytes"]:
            problems.append(f"size differs: {path}")
        elif hash_file(folder / path)["sha256"] != want["sha256"]:
            problems.append(f"sha256 differs: {path}")
    return problems


def _pinned(manifest: dict[str, Any]) -> tuple[str, str]:
    if not manifest["data_repo"] or not manifest["revision"]:
        raise DataError(f"manifest {manifest['name']} has not been pushed")
    return manifest["data_repo"], manifest["revision"]


def remote_problems(manifest: dict[str, Any], hub: Hub) -> list[str]:
    """Check, without downloading, that the pinned revision holds every manifest file."""
    repo_id, revision = _pinned(manifest)
    remote = {f.path: f for f in hub.list_files(repo_id, revision, manifest["path_in_repo"])}
    problems = []
    for want in manifest["files"]:
        path, got = want["path"], remote.get(want["path"])
        if got is None:
            problems.append(f"missing on remote: {path}")
        elif got.bytes != want["bytes"]:
            problems.append(f"size differs on remote: {path} ({got.bytes} != {want['bytes']})")
        elif got.sha256 is not None:
            if got.sha256 != want["sha256"]:
                problems.append(f"sha256 differs on remote: {path}")
        elif got.git_blob_sha1 is not None:
            if got.git_blob_sha1 != want["git_blob_sha1"]:
                problems.append(f"git blob id differs on remote: {path}")
        else:
            problems.append(f"remote reports no sha256 or blob id for {path}; cannot verify")
    return problems


# --- repo id -----------------------------------------------------------------------------


def resolve_repo(flag: str | None) -> str:
    """--repo, then $OPENBENCH_DATA_REPO, then repo_id in configs/data.yaml."""
    if flag:
        return flag
    if os.environ.get(REPO_ENV):
        return os.environ[REPO_ENV]
    if DATA_CONFIG.exists():
        raw = yaml.safe_load(DATA_CONFIG.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            raise DataError(f"{DATA_CONFIG}: expected a mapping")
        if raw.get("repo_id"):
            return str(raw["repo_id"])
    raise DataError(f"no data repo set: pass --repo, set {REPO_ENV}, "
                    f"or set repo_id in {DATA_CONFIG}")


# --- commands ----------------------------------------------------------------------------


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _check_target(hub: Hub, repo_id: str, create: bool, allow_public: bool) -> list[str]:
    notes = []
    info = hub.repo_info(repo_id)
    if not info.exists:
        if not create:
            raise DataError(f"dataset repo {repo_id} does not exist (or this login cannot "
                            "see it); pass --create to create it as a private repo")
        hub.create_private_dataset(repo_id)
        info = hub.repo_info(repo_id)
        if not info.exists or not info.private:
            raise DataError(f"created {repo_id} but it does not report as private; "
                            "nothing was uploaded, check the repo settings")
        notes.append(f"created private dataset repo {repo_id}")
    elif not info.private:
        if not allow_public:
            raise DataError(f"dataset repo {repo_id} is not private; refusing to upload "
                            "(pass --allow-public if that is intended)")
        notes.append(f"warning: {repo_id} is public; uploading because of --allow-public")
    return notes


def push(local_dir: Path, hub: Hub, repo_id: str, name: str | None = None,
         dest: str | None = None, create: bool = False,
         allow_public: bool = False) -> tuple[dict[str, Any], list[str]]:
    """Upload a folder, record the revision, and confirm the remote holds every file. The
    manifest is written only once the remote check passes."""
    manifest, notes = refresh_manifest(local_dir, name, dest)
    if not manifest["files"]:
        raise DataError(f"{local_dir} has no files to push")
    notes += _check_target(hub, repo_id, create, allow_public)
    revision = hub.upload_folder(repo_id, local_dir, manifest["path_in_repo"],
                                 f"openbench data push {manifest['name']}")
    if not _REVISION.fullmatch(revision or ""):
        raise DataError(f"upload returned {revision!r}, not a 40-character commit id")
    pushed = {**manifest, "data_repo": repo_id, "revision": revision, "pushed_at": _now()}
    problems = remote_problems(pushed, hub)
    if problems:
        raise DataError(f"uploaded {repo_id}@{revision} but the remote check FAILED; the "
                        "manifest keeps no revision and the local copy must be kept:\n  "
                        + "\n  ".join(problems))
    write_manifest(pushed)
    return pushed, notes


def pull(manifest: dict[str, Any], hub: Hub, force: bool = False) -> tuple[int, int]:
    """Download the pinned files into local_path, checking sha256. Returns (downloaded,
    already present)."""
    repo_id, revision = _pinned(manifest)
    folder = Path(manifest["local_path"])
    todo, present, conflicts = [], 0, []
    for want in manifest["files"]:
        target = folder / want["path"]
        if not target.exists():
            todo.append(want)
        elif hash_file(target)["sha256"] == want["sha256"]:
            present += 1
        elif force:
            todo.append(want)
        else:
            conflicts.append(want["path"])
    if conflicts:
        raise DataError("local files differ from the manifest; pass --force to overwrite:\n  "
                        + "\n  ".join(conflicts))
    for want in todo:
        target = folder / want["path"]
        partial = target.with_name(target.name + ".partial")
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            hub.download_file(repo_id, revision, f"{manifest['path_in_repo']}/{want['path']}",
                              partial)
            got = hash_file(partial)
            if got["bytes"] != want["bytes"] or got["sha256"] != want["sha256"]:
                raise DataError(f"downloaded {want['path']} does not match the manifest "
                                "(size or sha256 differs); nothing was overwritten")
            os.replace(partial, target)
        finally:
            partial.unlink(missing_ok=True)
    return len(todo), present


@dataclass
class StatusLine:
    label: str
    name: str | None
    state: str
    remote: str | None = None  # "remote ok" / "remote FAILED: ..." with --remote
    safe: bool = False


def status(hub: Hub | None = None) -> list[StatusLine]:
    """One line per folder directly under runs/ plus every manifest. With a hub, also run the
    remote check; `safe` is then true only for data that is verifiably on the remote."""
    manifests = all_manifests()
    by_local = {m["local_path"]: m for m in manifests}
    lines = []
    folders = sorted(p for p in RUNS_DIR.iterdir() if p.is_dir()) if RUNS_DIR.is_dir() else []
    labels = [_display_path(p) for p in folders]
    labels += sorted({m["local_path"] for m in manifests} - set(labels))
    for label in labels:
        manifest = by_local.get(label)
        if manifest is None:
            lines.append(StatusLine(label, None, "no manifest"))
            continue
        local_exists = Path(label).is_dir()
        if not manifest["revision"]:
            state, matches = "manifest, not pushed", False
        elif not local_exists:
            state, matches = "pushed, no local copy", True
        elif local_problems(manifest):
            state, matches = "pushed, local differs", False
        else:
            state, matches = "pushed, local matches", True
        line = StatusLine(label, manifest["name"], state)
        if hub is not None and manifest["revision"]:
            problems = remote_problems(manifest, hub)
            line.remote = "remote ok" if not problems else f"remote FAILED: {problems[0]}"
            line.safe = matches and not problems
        lines.append(line)
    return lines
