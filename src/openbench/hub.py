"""The few Hugging Face Hub calls `openbench data` needs, behind a small interface so tests
can use an in-memory fake. `huggingface_hub` is imported only when a real client is made.

Authentication is left to the library (the saved login or HF_TOKEN). No token is ever taken
as an argument, printed or written anywhere by this module."""

import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol


class HubError(RuntimeError):
    pass


@dataclass(frozen=True)
class RepoInfo:
    exists: bool
    private: bool


@dataclass(frozen=True)
class RemoteFile:
    path: str  # relative to the listed folder, posix separators
    bytes: int
    sha256: str | None  # reported for LFS / Xet stored files
    git_blob_sha1: str | None  # reported for small files stored in Git itself


class Hub(Protocol):
    def repo_info(self, repo_id: str) -> RepoInfo: ...

    def create_private_dataset(self, repo_id: str) -> None: ...

    def upload_folder(self, repo_id: str, local_dir: Path, path_in_repo: str,
                      commit_message: str) -> str: ...

    def list_files(self, repo_id: str, revision: str, path_in_repo: str) -> list[RemoteFile]: ...

    def download_file(self, repo_id: str, revision: str, path_in_repo_file: str,
                      dest: Path) -> None: ...


class HfHub:
    """The real client. Every call passes repo_type="dataset"."""

    def __init__(self) -> None:
        try:
            import huggingface_hub
            from huggingface_hub import errors
            from huggingface_hub.hf_api import RepoFile
        except ImportError as exc:
            raise HubError("huggingface_hub is not installed (uv sync)") from exc
        self._repo_file = RepoFile
        self._errors = errors
        self._api = huggingface_hub.HfApi()

    def _fail(self, what: str, exc: Exception) -> HubError:
        # The library's messages name the repo and the HTTP status, never the token.
        return HubError(f"{what}: {exc}")

    def repo_info(self, repo_id: str) -> RepoInfo:
        try:
            info = self._api.repo_info(repo_id, repo_type="dataset")
        except self._errors.RepositoryNotFoundError:
            # The Hub answers "not found" both for a missing repo and for a private repo
            # the current login cannot see.
            return RepoInfo(exists=False, private=False)
        except self._errors.HfHubHTTPError as exc:
            raise self._fail(f"could not read {repo_id}", exc) from exc
        return RepoInfo(exists=True, private=info.private is True)

    def create_private_dataset(self, repo_id: str) -> None:
        try:
            self._api.create_repo(repo_id, repo_type="dataset", private=True)
        except self._errors.HfHubHTTPError as exc:
            raise self._fail(f"could not create {repo_id}", exc) from exc

    def upload_folder(self, repo_id: str, local_dir: Path, path_in_repo: str,
                      commit_message: str) -> str:
        try:
            commit = self._api.upload_folder(
                repo_id=repo_id, repo_type="dataset", folder_path=local_dir,
                path_in_repo=path_in_repo, commit_message=commit_message,
                ignore_patterns=[".DS_Store", "**/.DS_Store"],
            )
        except self._errors.HfHubHTTPError as exc:
            raise self._fail(f"upload to {repo_id} failed", exc) from exc
        return commit.oid

    def list_files(self, repo_id: str, revision: str, path_in_repo: str) -> list[RemoteFile]:
        prefix = path_in_repo.strip("/") + "/"
        try:
            entries: list[Any] = list(self._api.list_repo_tree(
                repo_id, path_in_repo=path_in_repo, recursive=True, revision=revision,
                repo_type="dataset",
            ))
        except self._errors.RemoteEntryNotFoundError:
            return []
        except self._errors.HfHubHTTPError as exc:
            raise self._fail(f"could not list {repo_id}@{revision}", exc) from exc
        files = []
        for entry in entries:
            if not isinstance(entry, self._repo_file):
                continue  # a RepoFolder
            path = entry.path[len(prefix):] if entry.path.startswith(prefix) else entry.path
            if entry.lfs is not None:
                # LFS and Xet stored files: blob_id is the id of the pointer file, not the
                # content, so only the LFS sha256 identifies the bytes.
                files.append(RemoteFile(path, entry.lfs.size, entry.lfs.sha256, None))
            elif entry.xet_hash is not None:
                files.append(RemoteFile(path, entry.size, None, None))  # nothing we can check
            else:
                files.append(RemoteFile(path, entry.size, None, entry.blob_id))
        return files

    def download_file(self, repo_id: str, revision: str, path_in_repo_file: str,
                      dest: Path) -> None:
        # hf_hub_download(local_dir=...) leaves a .cache/huggingface folder beside the file,
        # so download into a scratch folder next to dest and move only the file.
        dest.parent.mkdir(parents=True, exist_ok=True)
        scratch = Path(tempfile.mkdtemp(prefix=".hfdl-", dir=dest.parent))
        try:
            got = self._api.hf_hub_download(
                repo_id, path_in_repo_file, repo_type="dataset", revision=revision,
                local_dir=scratch,
            )
            os.replace(got, dest)
        except self._errors.HfHubHTTPError as exc:
            raise self._fail(f"download of {path_in_repo_file} failed", exc) from exc
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
