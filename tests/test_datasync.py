import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from openbench import datasync
from openbench.cli import main
from openbench.datasync import DataError
from openbench.hub import RemoteFile, RepoInfo

REPO = "someone/openbench-data"


class FakeHub:
    """In-memory dataset repos. Files at or above `lfs_threshold` bytes are reported by
    sha256 only (like LFS/Xet), smaller ones by Git blob id only."""

    def __init__(self, lfs_threshold: int = 100) -> None:
        self.repos: dict[str, dict[str, Any]] = {}
        self.commits: dict[str, dict[str, bytes]] = {}
        self.lfs_threshold = lfs_threshold
        self.uploads = 0
        self.corrupt_downloads = False

    def add_repo(self, repo_id: str, private: bool = True) -> None:
        self.repos[repo_id] = {"private": private, "head": None}

    def repo_info(self, repo_id: str) -> RepoInfo:
        repo = self.repos.get(repo_id)
        return RepoInfo(exists=repo is not None, private=bool(repo and repo["private"]))

    def create_private_dataset(self, repo_id: str) -> None:
        self.add_repo(repo_id, private=True)

    def upload_folder(self, repo_id: str, local_dir: Path, path_in_repo: str,
                      commit_message: str) -> str:
        self.uploads += 1
        repo = self.repos[repo_id]
        tree = dict(self.commits.get(repo["head"], {}))
        for path in local_dir.rglob("*"):
            if path.is_file() and path.name != ".DS_Store":
                rel = path.relative_to(local_dir).as_posix()
                tree[f"{path_in_repo}/{rel}"] = path.read_bytes()
        revision = hashlib.sha1(f"{repo_id}{self.uploads}".encode()).hexdigest()
        self.commits[revision] = tree
        repo["head"] = revision
        return revision

    def list_files(self, repo_id: str, revision: str, path_in_repo: str) -> list[RemoteFile]:
        prefix = path_in_repo + "/"
        files = []
        for path, data in self.commits[revision].items():
            if not path.startswith(prefix):
                continue
            rel = path[len(prefix):]
            if len(data) >= self.lfs_threshold:
                files.append(RemoteFile(rel, len(data), hashlib.sha256(data).hexdigest(), None))
            else:
                blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
                files.append(RemoteFile(rel, len(data), None, blob))
        return files

    def download_file(self, repo_id: str, revision: str, path_in_repo_file: str,
                      dest: Path) -> None:
        data = self.commits[revision][path_in_repo_file]
        dest.write_bytes(data + b"x" if self.corrupt_downloads else data)


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A workspace with runs/r1 (one small, one large, one nested file)."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(datasync.REPO_ENV, raising=False)
    run = tmp_path / "runs" / "r1"
    (run / "sub").mkdir(parents=True)
    (run / "run.json").write_text('{"run_id": "r1"}\n')
    (run / "records.jsonl").write_text("".join(f'{{"key": "{i}"}}\n' for i in range(20)))
    (run / "sub" / "empty.txt").write_bytes(b"")
    return tmp_path


@pytest.fixture
def hub(monkeypatch: pytest.MonkeyPatch) -> FakeHub:
    fake = FakeHub()
    fake.add_repo(REPO, private=True)
    monkeypatch.setattr(datasync, "make_hub", lambda: fake)
    return fake


def manifest_json(name: str = "r1") -> dict[str, Any]:
    return json.loads(Path(f"manifests/{name}.json").read_text())


def push(*extra: str) -> int:
    return main(["data", "push", "runs/r1", "--repo", REPO, *extra])


# --- manifest ----------------------------------------------------------------------------


def test_git_blob_id_of_empty_file(tmp_path: Path) -> None:
    (tmp_path / "e").write_bytes(b"")
    assert datasync.hash_file(tmp_path / "e")["git_blob_sha1"] == (
        "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391")
    (tmp_path / "h").write_bytes(b"hello\n")  # `echo hello | git hash-object --stdin`
    assert datasync.hash_file(tmp_path / "h")["git_blob_sha1"] == (
        "ce013625030ba8dba906f756967f9e9ca394464a")


def test_manifest_content(ws: Path) -> None:
    assert main(["data", "manifest", "runs/r1"]) == 0
    m = manifest_json()
    assert list(m) == ["manifest_version", "name", "local_path", "path_in_repo", "data_repo",
                       "revision", "pushed_at", "files"]
    assert m["name"] == "r1"
    assert m["local_path"] == m["path_in_repo"] == "runs/r1"
    assert m["data_repo"] is m["revision"] is m["pushed_at"] is None
    assert [f["path"] for f in m["files"]] == ["records.jsonl", "run.json", "sub/empty.txt"]
    data = (ws / "runs/r1/run.json").read_bytes()
    run_json = m["files"][1]
    assert run_json["bytes"] == len(data)
    assert run_json["sha256"] == hashlib.sha256(data).hexdigest()
    assert m["files"][2]["git_blob_sha1"] == "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"


def test_manifest_is_deterministic(ws: Path) -> None:
    main(["data", "manifest", "runs/r1"])
    first = Path("manifests/r1.json").read_bytes()
    main(["data", "manifest", "runs/r1"])
    assert Path("manifests/r1.json").read_bytes() == first
    assert first.endswith(b"}\n") and b'\n  "name": "r1",' in first


def test_manifest_name_and_dest(ws: Path) -> None:
    assert main(["data", "manifest", "runs/r1", "--name", "pilot", "--dest", "x/y/"]) == 0
    m = manifest_json("pilot")
    assert (m["name"], m["path_in_repo"], m["local_path"]) == ("pilot", "x/y", "runs/r1")


def test_dest_required_outside_runs(ws: Path, capsys: pytest.CaptureFixture[str]) -> None:
    shutil.copytree("runs/r1", "other")
    assert main(["data", "manifest", "other"]) == 1
    assert "--dest" in capsys.readouterr().err
    assert main(["data", "manifest", "other", "--dest", "elsewhere/other"]) == 0


def test_manifest_name_clash_with_another_folder(ws: Path) -> None:
    main(["data", "manifest", "runs/r1"])
    shutil.copytree("runs/r1", "runs/r2")
    assert main(["data", "manifest", "runs/r2", "--name", "r1"]) == 1


def test_refresh_after_change_clears_revision(ws: Path, hub: FakeHub,
                                              capsys: pytest.CaptureFixture[str]) -> None:
    assert push() == 0
    assert manifest_json()["revision"]
    main(["data", "manifest", "runs/r1"])
    assert manifest_json()["revision"]  # unchanged files keep the push record
    (ws / "runs/r1/run.json").write_text('{"run_id": "changed"}\n')
    capsys.readouterr()
    assert main(["data", "manifest", "runs/r1"]) == 0
    assert "revision cleared" in capsys.readouterr().out
    m = manifest_json()
    assert m["revision"] is None and m["pushed_at"] is None and m["data_repo"] == REPO


# --- push --------------------------------------------------------------------------------


def test_push_happy_path(ws: Path, hub: FakeHub) -> None:
    assert push() == 0
    m = manifest_json()
    assert m["data_repo"] == REPO
    assert len(m["revision"]) == 40 and m["revision"] == hub.repos[REPO]["head"]
    assert m["pushed_at"].endswith("+00:00")
    assert set(hub.commits[m["revision"]]) == {
        "runs/r1/records.jsonl", "runs/r1/run.json", "runs/r1/sub/empty.txt"}
    assert datasync.remote_problems(m, hub) == []


def test_push_refuses_public_repo(ws: Path, hub: FakeHub,
                                  capsys: pytest.CaptureFixture[str]) -> None:
    hub.repos[REPO]["private"] = False
    assert push() == 1
    assert "not private" in capsys.readouterr().err
    assert hub.uploads == 0
    assert not Path("manifests/r1.json").exists()


def test_allow_public_overrides(ws: Path, hub: FakeHub) -> None:
    hub.repos[REPO]["private"] = False
    assert push("--allow-public") == 0
    assert hub.uploads == 1


def test_push_missing_repo_needs_create(ws: Path, hub: FakeHub,
                                        capsys: pytest.CaptureFixture[str]) -> None:
    del hub.repos[REPO]
    assert push() == 1
    assert "--create" in capsys.readouterr().err
    assert hub.uploads == 0
    assert push("--create") == 0
    assert hub.repos[REPO]["private"] is True


def test_create_that_comes_back_public_stops(ws: Path, hub: FakeHub) -> None:
    del hub.repos[REPO]
    hub.create_private_dataset = lambda repo_id: hub.add_repo(repo_id, private=False)
    assert push("--create") == 1
    assert hub.uploads == 0


@pytest.mark.parametrize("bad", [".env", ".env.local", "sub/server.pem", "k.key", "id_rsa.pub",
                                 ".git/config"])
def test_secret_looking_file_blocks_push(ws: Path, hub: FakeHub, bad: str,
                                         capsys: pytest.CaptureFixture[str]) -> None:
    path = ws / "runs/r1" / bad
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("secret")
    assert push() == 1
    assert bad in capsys.readouterr().err
    assert hub.uploads == 0
    assert not Path("manifests/r1.json").exists()


def test_ds_store_is_skipped(ws: Path, hub: FakeHub) -> None:
    (ws / "runs/r1/.DS_Store").write_bytes(b"junk")
    (ws / "runs/r1/sub/.DS_Store").write_bytes(b"junk")
    assert push() == 0
    assert all(".DS_Store" not in f["path"] for f in manifest_json()["files"])
    assert main(["data", "verify", "r1"]) == 0


def test_push_fails_loudly_when_remote_check_fails(ws: Path, hub: FakeHub,
                                                   capsys: pytest.CaptureFixture[str]) -> None:
    real = hub.upload_folder

    def lossy(repo_id: str, local_dir: Path, path_in_repo: str, msg: str) -> str:
        revision = real(repo_id, local_dir, path_in_repo, msg)
        del hub.commits[revision][f"{path_in_repo}/run.json"]
        return revision

    hub.upload_folder = lossy
    assert push() == 1
    err = capsys.readouterr().err
    assert "remote check FAILED" in err and "missing on remote: run.json" in err
    assert not Path("manifests/r1.json").exists()


def test_push_without_repo_id(ws: Path, hub: FakeHub, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["data", "push", "runs/r1"]) == 1
    assert "no data repo set" in capsys.readouterr().err


# --- repo id resolution ------------------------------------------------------------------


def test_repo_id_resolution_order(ws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(DataError, match="no data repo set"):
        datasync.resolve_repo(None)
    Path("configs").mkdir()
    Path("configs/data.yaml").write_text("# comment\nrepo_id: null\n")
    with pytest.raises(DataError):
        datasync.resolve_repo(None)
    Path("configs/data.yaml").write_text("repo_id: cfg/repo\n")
    assert datasync.resolve_repo(None) == "cfg/repo"
    monkeypatch.setenv(datasync.REPO_ENV, "env/repo")
    assert datasync.resolve_repo(None) == "env/repo"
    assert datasync.resolve_repo("flag/repo") == "flag/repo"


# --- verify ------------------------------------------------------------------------------


def test_verify_local(ws: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["data", "manifest", "runs/r1"])
    assert main(["data", "verify", "r1"]) == 0
    assert main(["data", "verify", "runs/r1"]) == 0  # by folder

    (ws / "runs/r1/new.txt").write_text("extra")
    assert main(["data", "verify", "r1"]) == 1
    assert "extra: new.txt" in capsys.readouterr().out
    (ws / "runs/r1/new.txt").unlink()

    run_json = ws / "runs/r1/run.json"
    original = run_json.read_bytes()
    run_json.write_bytes(original.replace(b"r1", b"r9"))  # same size, different hash
    assert main(["data", "verify", "r1"]) == 1
    assert "sha256 differs: run.json" in capsys.readouterr().out
    run_json.write_bytes(original + b"\n")
    assert main(["data", "verify", "r1"]) == 1
    assert "size differs: run.json" in capsys.readouterr().out

    run_json.unlink()
    assert main(["data", "verify", "r1"]) == 1
    assert "missing: run.json" in capsys.readouterr().out


def test_verify_remote_with_local_folder_deleted(ws: Path, hub: FakeHub) -> None:
    assert push() == 0
    shutil.rmtree(ws / "runs/r1")
    assert main(["data", "verify", "r1", "--remote"]) == 0
    assert main(["data", "verify", "r1"]) == 1  # local check alone fails: folder is gone


def _tamper(hub: FakeHub, path: str, data: bytes | None) -> None:
    tree = hub.commits[manifest_json()["revision"]]
    if data is None:
        del tree[f"runs/r1/{path}"]
    else:
        tree[f"runs/r1/{path}"] = data


@pytest.mark.parametrize(("path", "data", "message"), [
    ("records.jsonl", None, "missing on remote: records.jsonl"),
    ("run.json", b'{"run_id": "r1", "x": 1}\n', "size differs on remote: run.json"),
    ("run.json", b'{"run_id": "r9"}\n', "git blob id differs on remote: run.json"),
])
def test_verify_remote_detects_problems(ws: Path, hub: FakeHub, path: str,
                                        data: bytes | None, message: str,
                                        capsys: pytest.CaptureFixture[str]) -> None:
    assert push() == 0
    _tamper(hub, path, data)
    shutil.rmtree(ws / "runs/r1")
    capsys.readouterr()
    assert main(["data", "verify", "r1", "--remote"]) == 1
    assert message in capsys.readouterr().out


def test_verify_remote_detects_lfs_hash_mismatch(ws: Path, hub: FakeHub,
                                                 capsys: pytest.CaptureFixture[str]) -> None:
    assert push() == 0
    records = (ws / "runs/r1/records.jsonl").read_bytes()
    assert len(records) >= hub.lfs_threshold
    _tamper(hub, "records.jsonl", records.replace(b'"0"', b'"9"'))
    capsys.readouterr()
    assert main(["data", "verify", "r1", "--remote"]) == 1
    assert "sha256 differs on remote: records.jsonl" in capsys.readouterr().out


@pytest.mark.parametrize("threshold", [0, 10**9])
def test_verify_remote_by_sha256_only_or_blob_only(ws: Path, hub: FakeHub,
                                                   threshold: int) -> None:
    hub.lfs_threshold = threshold  # 0: everything "LFS"; huge: everything plain Git
    assert push() == 0
    remote = hub.list_files(REPO, manifest_json()["revision"], "runs/r1")
    if threshold == 0:
        assert all(f.sha256 and f.git_blob_sha1 is None for f in remote)
    else:
        assert all(f.git_blob_sha1 and f.sha256 is None for f in remote)
    assert main(["data", "verify", "r1", "--remote"]) == 0


def test_verify_remote_unverifiable_file_fails(ws: Path, hub: FakeHub) -> None:
    assert push() == 0
    m = manifest_json()
    hub.list_files = lambda *a: [RemoteFile(f["path"], f["bytes"], None, None)
                                 for f in m["files"]]
    assert main(["data", "verify", "r1", "--remote"]) == 1


def test_verify_remote_needs_a_push(ws: Path, hub: FakeHub) -> None:
    main(["data", "manifest", "runs/r1"])
    assert main(["data", "verify", "r1", "--remote"]) == 1


# --- pull --------------------------------------------------------------------------------


def test_pull_restores_files(ws: Path, hub: FakeHub) -> None:
    assert push() == 0
    before = {p: (ws / "runs/r1" / p).read_bytes()
              for p in ("records.jsonl", "run.json", "sub/empty.txt")}
    shutil.rmtree(ws / "runs/r1")
    assert main(["data", "pull", "r1"]) == 0
    for path, data in before.items():
        assert (ws / "runs/r1" / path).read_bytes() == data
    assert main(["data", "verify", "r1"]) == 0
    assert main(["data", "pull", "r1"]) == 0  # second pull: everything already present


def test_pull_detects_corrupted_download(ws: Path, hub: FakeHub,
                                         capsys: pytest.CaptureFixture[str]) -> None:
    assert push() == 0
    (ws / "runs/r1/run.json").unlink()
    hub.corrupt_downloads = True
    assert main(["data", "pull", "r1"]) == 1
    assert "does not match the manifest" in capsys.readouterr().err
    assert not (ws / "runs/r1/run.json").exists()
    assert not list((ws / "runs/r1").glob("*.partial"))


def test_pull_refuses_to_overwrite_without_force(ws: Path, hub: FakeHub,
                                                 capsys: pytest.CaptureFixture[str]) -> None:
    assert push() == 0
    run_json = ws / "runs/r1/run.json"
    original = run_json.read_bytes()
    run_json.write_text("local edit\n")
    assert main(["data", "pull", "r1"]) == 1
    assert "--force" in capsys.readouterr().err
    assert run_json.read_text() == "local edit\n"
    assert main(["data", "pull", "r1", "--force"]) == 0
    assert run_json.read_bytes() == original


# --- status ------------------------------------------------------------------------------


def test_status_lines_and_remote_exit_code(ws: Path, hub: FakeHub,
                                           capsys: pytest.CaptureFixture[str]) -> None:
    for name in ("r2", "r3", "r4", "r5"):
        shutil.copytree("runs/r1", f"runs/{name}")
    main(["data", "manifest", "runs/r2"])
    for name in ("r3", "r4", "r5"):
        assert main(["data", "push", f"runs/{name}", "--repo", REPO]) == 0
    (ws / "runs/r4/run.json").write_text("changed\n")
    shutil.rmtree(ws / "runs/r5")
    capsys.readouterr()

    assert main(["data", "status"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines == [
        "runs/r1  -  no manifest",
        "runs/r2  r2  manifest, not pushed",
        "runs/r3  r3  pushed, local matches",
        "runs/r4  r4  pushed, local differs",
        "runs/r5  r5  pushed, no local copy",
    ]

    assert main(["data", "status", "--remote"]) == 1
    out = capsys.readouterr().out
    assert "runs/r3  r3  pushed, local matches  remote ok" in out
    assert "3 not safely on the remote: runs/r1, runs/r2, runs/r4" in out

    shutil.rmtree(ws / "runs/r1")
    shutil.rmtree(ws / "runs/r2")
    Path("manifests/r2.json").unlink()
    shutil.rmtree(ws / "runs/r4")
    assert main(["data", "status", "--remote"]) == 0
    assert "everything is on the remote" in capsys.readouterr().out

    hub.commits[manifest_json("r5")["revision"]].pop("runs/r5/run.json")
    assert main(["data", "status", "--remote"]) == 1
    assert "remote FAILED: missing on remote: run.json" in capsys.readouterr().out


def test_status_without_hub_does_not_touch_it(ws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom() -> None:
        raise AssertionError("hub used")

    monkeypatch.setattr(datasync, "make_hub", boom)
    assert main(["data", "status"]) == 0
    assert main(["data", "manifest", "runs/r1"]) == 0
    assert main(["data", "verify", "r1"]) == 0
