"""Upload an assembled release folder to the (private) Hugging Face dataset repo and tag it.

    python upload_hf.py <tables_upload_root> [--mirror <mirror_upload_root>] --tag v1.0.0-rc1

Uses HfApi.upload_large_folder (resumable, multi-commit). Never changes visibility.
After upload, verifies that every path in checksums.sha256 exists remotely with the
expected size (LFS/xet files report their SHA-256 too) and then creates the tag.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi
from huggingface_hub.utils import HfHubHTTPError


def remote_files(api: HfApi, repo: str, revision: str | None = None) -> dict[str, tuple[str | None, int]]:
    out = {}
    for item in api.list_repo_tree(repo, repo_type="dataset", recursive=True, revision=revision):
        if hasattr(item, "size"):
            out[item.path] = (item.lfs.sha256 if getattr(item, "lfs", None) else None, item.size)
    return out


def commit_missing(api: HfApi, repo: str, roots: list[Path], tag: str, max_files: int = 400,
                   max_bytes: int = 1_500_000_000, tables_root: Path | None = None,
                   revision: str | None = None) -> None:
    """Commit every local file that is missing (or differs) remotely, in few large commits.

    The Hub allows 128 commits per hour per repository; upload_large_folder shrinks its
    batches on rate-limit errors and burns commits, so batches here are large and a 429
    waits for the window to reset.
    """

    # mirror files come from the table (no NFS walk of 30k content-addressed files);
    # the tables folder is small and is listed directly
    local: dict[str, Path] = {}
    sizes: dict[str, int] = {}
    always = set()
    for root in roots:
        if (root / "mirror").is_dir() and not (root / "data").is_dir():
            continue
        for path in sorted(root.rglob("*")):
            if path.is_file() and ".cache" not in path.parts and path.name != "success.json":
                rel = path.relative_to(root).as_posix()
                local[rel] = path
                sizes[rel] = path.stat().st_size
                always.add(rel)  # tables/card may change content at equal size
    mirror_roots = [r for r in roots if (r / "mirror").is_dir() and not (r / "data").is_dir()]
    if mirror_roots:
        table = next(r for r in roots + [tables_root] if r is not None and (r / "data" / "mirror_files.parquet").is_file())
        import pyarrow.parquet as pq

        for row in pq.read_table(table / "data" / "mirror_files.parquet", columns=["mirror_path", "size_bytes"]).to_pylist():
            local[row["mirror_path"]] = mirror_roots[0] / row["mirror_path"]
            sizes[row["mirror_path"]] = row["size_bytes"]
    remote = remote_files(api, repo, revision)
    todo = [rel for rel in local if rel in always or rel not in remote or remote[rel][1] != sizes[rel]]
    print(f"local {len(local)} remote {len(remote)} to commit {len(todo)}", flush=True)
    batch: list[str] = []
    size = 0
    batches = []
    for rel in todo:
        n = sizes[rel]
        if batch and (len(batch) >= max_files or size + n > max_bytes):
            batches.append(batch)
            batch, size = [], 0
        batch.append(rel)
        size += n
    if batch:
        batches.append(batch)
    for i, chunk in enumerate(batches, 1):
        ops = [CommitOperationAdd(path_in_repo=rel, path_or_fileobj=str(local[rel])) for rel in chunk]
        while True:
            try:
                api.create_commit(repo_id=repo, repo_type="dataset", operations=ops, revision=revision,
                                  commit_message=f"{tag}: batch {i}/{len(batches)} ({len(chunk)} files)")
                print(f"committed batch {i}/{len(batches)} ({len(chunk)} files)", flush=True)
                break
            except HfHubHTTPError as error:
                if error.response is not None and error.response.status_code == 429:
                    print("rate limited; waiting 10 min", flush=True)
                    time.sleep(600)
                    continue
                raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("upload", type=Path)
    parser.add_argument("--mirror", type=Path, default=None)
    parser.add_argument("--repo", default="imandel/boards-in-the-wild")
    parser.add_argument("--tag", default=None, help="tag to create at the new head (optional)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--skip-upload", action="store_true")
    parser.add_argument("--mirror-only", action="store_true", help="upload the mirror folder and stop")
    parser.add_argument("--allow-public-main", action="store_true",
                        help="deliberately commit to main of a PUBLIC repo (only on an explicit owner go)")
    parser.add_argument("--branch", default=None,
                        help="commit to this Hub branch (created from main if missing); main is untouched")
    args = parser.parse_args()
    if not (args.upload / "success.json").is_file():
        raise SystemExit("upload folder is not promoted")
    api = HfApi()
    info = api.repo_info(args.repo, repo_type="dataset")
    if not info.private and args.branch is None and not args.allow_public_main:
        raise SystemExit("repository is public; uploads to main need an explicit instruction (use --branch)")
    if args.branch is not None:
        branches = {b.name for b in api.list_repo_refs(args.repo, repo_type="dataset").branches}
        if args.branch not in branches:
            api.create_branch(args.repo, repo_type="dataset", branch=args.branch, revision="main")
    if not args.skip_upload:
        roots = []
        if args.mirror is not None:
            if not (args.mirror / "success.json").is_file():
                raise SystemExit("mirror upload folder is not promoted")
            roots.append(args.mirror)
        if not args.mirror_only:
            roots.append(args.upload)
        commit_missing(api, args.repo, roots, args.tag or args.branch or "upload", tables_root=args.upload,
                       revision=args.branch)
        if args.mirror_only:
            print("mirror uploaded")
            return
    expected = {}
    for line in (args.upload / "checksums.sha256").read_text().splitlines():
        digest, rel = line.split("  ", 1)
        local = args.upload / rel
        expected[rel] = (digest, local.stat().st_size if not rel.startswith("mirror/") else None)
    remote = remote_files(api, args.repo, args.branch)
    missing = [p for p in expected if p not in remote]
    size_bad = [p for p, (d, s) in expected.items() if p in remote and s is not None and remote[p][1] != s]
    sha_bad = [p for p, (d, s) in expected.items() if p in remote and remote[p][0] and remote[p][0] != d]
    report = {"expected": len(expected), "remote_files": len(remote), "missing": missing[:50],
              "missing_count": len(missing), "size_mismatch": size_bad[:50], "sha_mismatch": sha_bad[:50]}
    print(json.dumps(report, indent=1))
    if missing or size_bad or sha_bad:
        raise SystemExit("remote verification failed; not tagging")
    head = api.repo_info(args.repo, repo_type="dataset", revision=args.branch).sha
    if args.tag:
        api.create_tag(args.repo, repo_type="dataset", tag=args.tag, revision=head,
                       tag_message=f"Boards in the Wild {args.tag}")
        print(f"tagged {args.tag} at {head}")
    else:
        print(f"verified {args.branch or 'main'} at {head}")


if __name__ == "__main__":
    main()
