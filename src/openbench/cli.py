"""Synchronize OpenBench experiment outputs with private dataset storage."""

import argparse
import sys
from pathlib import Path

from openbench import datasync
from openbench.datasync import DataError
from openbench.hub import HubError


def _data_manifest(args: argparse.Namespace) -> int:
    manifest, notes = datasync.refresh_manifest(Path(args.local_dir), args.name, args.dest)
    for note in notes:
        print(f"note: {note}")
    path = datasync.write_manifest(manifest)
    total = sum(f["bytes"] for f in manifest["files"])
    print(f"{path}: {len(manifest['files'])} files, {total} bytes")
    return 0


def _data_push(args: argparse.Namespace) -> int:
    repo_id = datasync.resolve_repo(args.repo)
    manifest, notes = datasync.push(
        Path(args.local_dir),
        datasync.make_hub(),
        repo_id,
        args.name,
        args.dest,
        args.create,
        args.allow_public,
    )
    for note in notes:
        print(f"note: {note}")
    print(
        f"pushed {len(manifest['files'])} files to {repo_id}/{manifest['path_in_repo']} "
        f"at {manifest['revision']}"
    )
    print(f"remote check passed; commit {datasync.manifest_path(manifest['name'])} to Git")
    return 0


def _data_verify(args: argparse.Namespace) -> int:
    manifest = datasync.find_manifest(args.target)
    ok = True
    if args.remote and not Path(manifest["local_path"]).is_dir():
        print(f"local: {manifest['local_path']} not present (checking the remote only)")
    else:
        problems = datasync.local_problems(manifest)
        for problem in problems:
            print(f"local: {problem}")
        print(f"local: {'matches' if not problems else 'DIFFERS from'} the manifest")
        ok = not problems
    if args.remote:
        problems = datasync.remote_problems(manifest, datasync.make_hub())
        for problem in problems:
            print(f"remote: {problem}")
        print(
            f"remote: {manifest['data_repo']}@{manifest['revision']} "
            f"{'holds every file' if not problems else 'check FAILED'}"
        )
        ok = ok and not problems
    return 0 if ok else 1


def _data_pull(args: argparse.Namespace) -> int:
    manifest = datasync.find_manifest(args.name)
    downloaded, present = datasync.pull(manifest, datasync.make_hub(), args.force)
    print(
        f"{manifest['local_path']}: {downloaded} downloaded, {present} already present, "
        "all sha256 verified"
    )
    return 0


def _data_status(args: argparse.Namespace) -> int:
    lines = datasync.status(datasync.make_hub() if args.remote else None)
    for line in lines:
        parts = [line.label, line.name or "-", line.state]
        if args.remote:
            parts.append(line.remote or "remote not checked")
        print("  ".join(parts))
    if not lines:
        print("no run folders and no manifests")
    if args.remote:
        unsafe = [line.label for line in lines if not line.safe]
        if unsafe:
            print(f"{len(unsafe)} not safely on the remote: {', '.join(unsafe)}")
            return 1
        print("everything is on the remote")
    return 0


def _add_data_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("data", help="sync run data with the private dataset repo")
    data = p.add_subparsers(dest="data_command", required=True)

    p = data.add_parser("manifest", help="write or refresh a folder's manifest (no network)")
    p.add_argument("local_dir")
    p.add_argument("--name", help="manifest name (default: the folder's name)")
    p.add_argument("--dest", help="path in the data repo (default: runs/<name> for runs/)")
    p.set_defaults(func=_data_manifest)

    p = data.add_parser("push", help="upload a folder and pin the revision in its manifest")
    p.add_argument("local_dir")
    p.add_argument("--name", help="manifest name (default: the folder's name)")
    p.add_argument("--dest", help="path in the data repo (default: runs/<name> for runs/)")
    p.add_argument(
        "--repo", help=f"dataset repo id (else ${datasync.REPO_ENV}, else {datasync.DATA_CONFIG})"
    )
    p.add_argument(
        "--create",
        action="store_true",
        help="create the repo as a private dataset if it does not exist",
    )
    p.add_argument("--allow-public", action="store_true", help="upload even if the repo is public")
    p.set_defaults(func=_data_push)

    p = data.add_parser("verify", help="compare local files (and the remote) to a manifest")
    p.add_argument("target", metavar="name-or-local-dir")
    p.add_argument(
        "--remote",
        action="store_true",
        help="also check the pinned revision on the Hub, without downloading",
    )
    p.set_defaults(func=_data_verify)

    p = data.add_parser("pull", help="download a manifest's files at the pinned revision")
    p.add_argument("name")
    p.add_argument("--force", action="store_true", help="overwrite local files that differ")
    p.set_defaults(func=_data_pull)

    p = data.add_parser("status", help="one line per run folder and manifest")
    p.add_argument(
        "--remote",
        action="store_true",
        help="also run the remote check; exit 1 unless everything is safe",
    )
    p.set_defaults(func=_data_status)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="openbench", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    _add_data_parser(sub)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (DataError, HubError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
