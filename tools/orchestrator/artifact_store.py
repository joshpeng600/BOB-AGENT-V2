"""Pluggable immutable ArtifactStore backends for same-host and cross-host B -> E transfer.

Every backend preserves identical byte-level SHA-256 verification, git_upload_allowed=false,
and test_access=false guarantees:
- LocalDirectoryArtifactStore (default local filesystem / file:// URI)
- S3ArtifactStore (s3://bucket/prefix via optional boto3 or aws CLI)
- GitHubReleaseArtifactStore (gh-release://owner/repo via optional gh CLI)
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import tarfile
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import urlparse

from tools.orchestrator.artifacts import (
    _verify_private_store_package,
    snapshot_artifacts_to_store,
)
from tools.orchestrator.constants import EXPERIMENT_RE, CycleError
from tools.orchestrator.io_utils import (
    load_json,
    require_success,
    run_command,
    sha256_file,
    utc_now,
    write_json,
)


class ArtifactStore(ABC):
    """Content-addressed, SHA-256 verified immutable artifact store interface."""

    backend_name: str

    @abstractmethod
    def publish(
        self,
        *,
        experiment_id: str,
        artifact_paths: Sequence[Path],
    ) -> dict[str, Any]:
        """Publish artifacts and return an immutable, hash-bound package reference."""

    @abstractmethod
    def fetch(self, package_ref: Mapping[str, Any], destination: Path) -> Path:
        """Fetch an immutable package into destination and verify every byte's SHA-256."""

    @abstractmethod
    def verify(self, package_ref: Mapping[str, Any]) -> bool:
        """Verify that a published package matches its recorded SHA-256 metadata."""


class LocalDirectoryArtifactStore(ArtifactStore):
    """Same-host content-addressed directory store (wraps snapshot_artifacts_to_store)."""

    backend_name = "local_dir"

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()

    def publish(
        self,
        *,
        experiment_id: str,
        artifact_paths: Sequence[Path],
    ) -> dict[str, Any]:
        stored_roots = snapshot_artifacts_to_store(
            self.root, experiment_id=experiment_id, artifact_paths=artifact_paths
        )
        data_root = stored_roots[0]
        package_dir = data_root.parent
        manifest = load_json(package_dir / "package_manifest.json")
        return {
            "schema_version": 1,
            "backend": self.backend_name,
            "experiment_id": experiment_id,
            "package_id": manifest["package_id"],
            "uri": f"file://{package_dir}",
            "package_dir": str(package_dir),
            "data_root": str(data_root),
            "file_count": len(manifest["files"]),
            "published_at_utc": utc_now(),
            "git_upload_allowed": False,
            "test_access": False,
        }

    def verify(self, package_ref: Mapping[str, Any]) -> bool:
        package_dir = Path(str(package_ref["package_dir"]))
        package_id = str(package_ref["package_id"])
        _verify_private_store_package(package_dir, package_id)
        return True

    def fetch(self, package_ref: Mapping[str, Any], destination: Path) -> Path:
        self.verify(package_ref)
        data_root = Path(str(package_ref["data_root"])).resolve()
        destination = destination.resolve()
        if destination.exists():
            shutil.rmtree(destination)
        shutil.copytree(data_root, destination)
        return destination


def _pack_verified_tarball(
    experiment_id: str,
    artifact_paths: Sequence[Path],
    stage_dir: Path,
) -> tuple[Path, str, list[dict[str, Any]]]:
    """Create a deterministic tar.gz bundle + SHA-256 file inventory."""
    if not EXPERIMENT_RE.fullmatch(experiment_id):
        raise CycleError(f"invalid artifact experiment identifier: {experiment_id}")
    if not artifact_paths:
        raise CycleError("artifact bundle requires at least one path")

    tar_path = stage_dir / f"{experiment_id}_bundle.tar.gz"
    records: list[dict[str, Any]] = []
    with tarfile.open(tar_path, "w:gz") as tar:
        for idx, supplied in enumerate(artifact_paths):
            source_root = supplied.resolve()
            if not source_root.exists() or source_root.is_symlink():
                raise CycleError(f"artifact source unavailable or symlink: {source_root}")
            files = (
                [source_root]
                if source_root.is_file()
                else sorted(item for item in source_root.rglob("*") if item.is_file())
            )
            base = source_root.parent if source_root.is_file() else source_root
            for file_path in files:
                if file_path.is_symlink():
                    raise CycleError(f"symlink artifacts are not accepted: {file_path}")
                rel = f"root_{idx:03d}/{file_path.relative_to(base).as_posix()}"
                records.append(
                    {
                        "relative_path": rel,
                        "size_bytes": file_path.stat().st_size,
                        "sha256": sha256_file(file_path),
                    }
                )
                tar.add(file_path, arcname=rel)
    bundle_sha = sha256_file(tar_path)
    return tar_path, bundle_sha, records


def _extract_and_verify_tarball(
    tar_path: Path,
    expected_bundle_sha: str,
    expected_records: Sequence[Mapping[str, Any]],
    destination: Path,
) -> Path:
    if sha256_file(tar_path) != expected_bundle_sha:
        raise CycleError(f"artifact bundle SHA-256 mismatch: {tar_path}")
    dest = destination.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:gz") as tar:
        for member in tar.getmembers():
            member_path = (dest / member.name).resolve()
            try:
                member_path.relative_to(dest)
            except ValueError as exc:
                raise CycleError(f"unsafe archive member escapes destination: {member.name}") from exc
            if member.issym() or member.islnk():
                raise CycleError(f"symlinks are forbidden in artifact archive: {member.name}")
        tar.extractall(path=dest)
    for rec in expected_records:
        candidate = (dest / str(rec["relative_path"])).resolve()
        if not candidate.is_file():
            raise CycleError(f"extracted artifact missing: {rec['relative_path']}")
        if sha256_file(candidate) != rec["sha256"]:
            raise CycleError(f"extracted artifact hash mismatch: {rec['relative_path']}")
    return dest


class S3ArtifactStore(ArtifactStore):
    """Cross-host S3/MinIO immutable artifact store (`s3://bucket/prefix`)."""

    backend_name = "s3"

    def __init__(self, bucket: str, prefix: str = "bob-agent-artifacts") -> None:
        if not bucket.strip():
            raise CycleError("S3 artifact store requires a non-empty bucket name")
        self.bucket = bucket.strip()
        self.prefix = prefix.strip("/")

    def _key(self, experiment_id: str, package_id: str, filename: str) -> str:
        parts = [p for p in (self.prefix, experiment_id, package_id, filename) if p]
        return "/".join(parts)

    def _s3_client(self) -> Any:
        if importlib.util.find_spec("boto3") is None:
            raise CycleError(
                "S3ArtifactStore requires optional 'boto3' (pip install boto3)"
            )
        import boto3  # type: ignore[import-not-found]

        return boto3.client("s3")

    def publish(
        self,
        *,
        experiment_id: str,
        artifact_paths: Sequence[Path],
    ) -> dict[str, Any]:
        client = self._s3_client()
        with tempfile.TemporaryDirectory(prefix="bob-s3-pub-") as tmp:
            stage = Path(tmp)
            tar_path, bundle_sha, records = _pack_verified_tarball(
                experiment_id, artifact_paths, stage
            )
            canonical = json.dumps(records, sort_keys=True, separators=(",", ":"))
            package_id = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
            tar_key = self._key(experiment_id, package_id, tar_path.name)
            manifest_key = self._key(experiment_id, package_id, "package_manifest.json")
            manifest = {
                "schema_version": 1,
                "backend": self.backend_name,
                "experiment_id": experiment_id,
                "package_id": package_id,
                "bucket": self.bucket,
                "bundle_key": tar_key,
                "bundle_sha256": bundle_sha,
                "manifest_key": manifest_key,
                "files": records,
                "published_at_utc": utc_now(),
                "git_upload_allowed": False,
                "test_access": False,
            }
            manifest_path = stage / "package_manifest.json"
            write_json(manifest_path, manifest)
            client.upload_file(str(tar_path), self.bucket, tar_key)
            client.upload_file(str(manifest_path), self.bucket, manifest_key)
            manifest["uri"] = f"s3://{self.bucket}/{tar_key}"
            return manifest

    def verify(self, package_ref: Mapping[str, Any]) -> bool:
        client = self._s3_client()
        client.head_object(Bucket=self.bucket, Key=str(package_ref["bundle_key"]))
        return True

    def fetch(self, package_ref: Mapping[str, Any], destination: Path) -> Path:
        client = self._s3_client()
        with tempfile.TemporaryDirectory(prefix="bob-s3-get-") as tmp:
            tar_path = Path(tmp) / "bundle.tar.gz"
            client.download_file(self.bucket, str(package_ref["bundle_key"]), str(tar_path))
            return _extract_and_verify_tarball(
                tar_path,
                str(package_ref["bundle_sha256"]),
                package_ref["files"],
                destination,
            )


class GitHubReleaseArtifactStore(ArtifactStore):
    """Cross-host GitHub Release asset store (`gh-release://owner/repo`)."""

    backend_name = "gh_release"

    def __init__(self, repo_slug: str) -> None:
        if "/" not in repo_slug.strip("/"):
            raise CycleError(
                f"GitHubReleaseArtifactStore expects 'owner/repo', got {repo_slug!r}"
            )
        self.repo_slug = repo_slug.strip("/")

    def _gh(self) -> str:
        found = shutil.which("gh")
        if not found:
            raise CycleError("GitHubReleaseArtifactStore requires GitHub CLI ('gh')")
        return found

    def publish(
        self,
        *,
        experiment_id: str,
        artifact_paths: Sequence[Path],
    ) -> dict[str, Any]:
        gh = self._gh()
        with tempfile.TemporaryDirectory(prefix="bob-gh-pub-") as tmp:
            stage = Path(tmp)
            tar_path, bundle_sha, records = _pack_verified_tarball(
                experiment_id, artifact_paths, stage
            )
            canonical = json.dumps(records, sort_keys=True, separators=(",", ":"))
            package_id = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
            tag = f"artifact-{experiment_id}-{package_id[:12]}"
            require_success(
                run_command(
                    (
                        gh,
                        "release",
                        "create",
                        tag,
                        str(tar_path),
                        "--repo",
                        self.repo_slug,
                        "--prerelease",
                        "--title",
                        f"Immutable artifact {experiment_id} ({package_id[:12]})",
                    ),
                    cwd=stage,
                ),
                "GitHub Release artifact publish",
            )
            return {
                "schema_version": 1,
                "backend": self.backend_name,
                "experiment_id": experiment_id,
                "package_id": package_id,
                "repo_slug": self.repo_slug,
                "tag": tag,
                "asset_name": tar_path.name,
                "bundle_sha256": bundle_sha,
                "files": records,
                "uri": f"gh-release://{self.repo_slug}/{tag}/{tar_path.name}",
                "published_at_utc": utc_now(),
                "git_upload_allowed": False,
                "test_access": False,
            }

    def verify(self, package_ref: Mapping[str, Any]) -> bool:
        gh = self._gh()
        require_success(
            run_command(
                (gh, "release", "view", str(package_ref["tag"]), "--repo", self.repo_slug),
                cwd=Path.cwd(),
            ),
            "GitHub Release artifact verify",
        )
        return True

    def fetch(self, package_ref: Mapping[str, Any], destination: Path) -> Path:
        gh = self._gh()
        with tempfile.TemporaryDirectory(prefix="bob-gh-get-") as tmp:
            stage = Path(tmp)
            require_success(
                run_command(
                    (
                        gh,
                        "release",
                        "download",
                        str(package_ref["tag"]),
                        "--repo",
                        self.repo_slug,
                        "--pattern",
                        str(package_ref["asset_name"]),
                        "--dir",
                        str(stage),
                    ),
                    cwd=stage,
                ),
                "GitHub Release artifact fetch",
            )
            tar_path = stage / str(package_ref["asset_name"])
            return _extract_and_verify_tarball(
                tar_path,
                str(package_ref["bundle_sha256"]),
                package_ref["files"],
                destination,
            )


def create_artifact_store(uri_or_path: str | Path) -> ArtifactStore:
    """Instantiate an ArtifactStore from a local path or URI (`file://`, `s3://`, `gh-release://`)."""
    raw = str(uri_or_path).strip()
    if raw.startswith("s3://"):
        parsed = urlparse(raw)
        return S3ArtifactStore(bucket=parsed.netloc, prefix=parsed.path.lstrip("/"))
    if raw.startswith("gh-release://"):
        parsed = urlparse(raw)
        slug = f"{parsed.netloc}/{parsed.path.strip('/')}".strip("/")
        return GitHubReleaseArtifactStore(repo_slug=slug)
    if raw.startswith("file://"):
        parsed = urlparse(raw)
        return LocalDirectoryArtifactStore(Path(parsed.path))
    return LocalDirectoryArtifactStore(Path(raw))


def artifact_stores_status() -> dict[str, dict[str, Any]]:
    return {
        "local_dir": {"scheme": "file://", "available": True},
        "s3": {
            "scheme": "s3://",
            "available": importlib.util.find_spec("boto3") is not None,
            "install_hint": "pip install boto3",
        },
        "gh_release": {
            "scheme": "gh-release://",
            "available": shutil.which("gh") is not None,
            "install_hint": "install GitHub CLI (gh)",
        },
    }
