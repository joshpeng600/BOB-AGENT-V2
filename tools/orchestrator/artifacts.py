"""Private data validation, content-addressed artifact store, and SHA-256 handoff manifests."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from tools.orchestrator.constants import (
    EXPERIMENT_RE,
    ROLES,
    CycleError,
    PrivateRuntimeConfig,
)
from tools.orchestrator.io_utils import (
    _is_within,
    load_json,
    sha256_file,
    utc_now,
    write_json,
)


def validate_campaign_data_dir(supplied: Path | None) -> tuple[Path, str]:
    """Freeze one complete, test-free development dataset for the campaign."""

    if supplied is None:
        raise CycleError("--data-dir is required for a train-valid-only campaign")
    if supplied.is_symlink() or not supplied.is_dir():
        raise CycleError(f"campaign data directory is missing or unsafe: {supplied}")
    data_dir = supplied.resolve()
    manifest_path = data_dir / "dataset_manifest.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise CycleError("campaign data directory has no regular dataset_manifest.json")
    manifest = load_json(manifest_path)
    if manifest.get("max_date") != 20220428:
        raise CycleError("campaign dataset manifest max_date must equal 20220428")
    if manifest.get("test_rows") != 0:
        raise CycleError("campaign dataset manifest must record test_rows=0")
    files = manifest.get("files")
    if not isinstance(files, Mapping) or not files:
        raise CycleError("campaign dataset manifest files must be a non-empty object")
    for relative, metadata in files.items():
        if not isinstance(relative, str) or not isinstance(metadata, Mapping):
            raise CycleError("campaign dataset manifest contains an invalid file entry")
        relative_path = Path(relative)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise CycleError(f"campaign dataset path is not relative: {relative}")
        supplied_candidate = data_dir / relative_path
        if supplied_candidate.is_symlink():
            raise CycleError(f"campaign dataset file is a symlink: {relative}")
        candidate = supplied_candidate.resolve()
        try:
            candidate.relative_to(data_dir)
        except ValueError as exc:
            raise CycleError(
                f"campaign dataset path escapes data directory: {relative}"
            ) from exc
        if not candidate.is_file():
            raise CycleError(f"campaign dataset file is missing or unsafe: {relative}")
        expected = metadata.get("sha256")
        if not isinstance(expected, str) or len(expected) != 64:
            raise CycleError(f"campaign dataset file has no valid SHA-256: {relative}")
        if sha256_file(candidate) != expected.lower():
            raise CycleError(f"campaign dataset file hash mismatch: {relative}")
    return data_dir, sha256_file(manifest_path)


def load_private_runtime_config(
    repo: Path, supplied_path: Path | None
) -> PrivateRuntimeConfig:
    """Load a local-only JSON config and fail if any private path enters Git."""

    selected = supplied_path
    if selected is None:
        from_environment = os.environ.get("BOB_AGENT_LOCAL_CONFIG")
        selected = Path(from_environment) if from_environment else None
    if selected is None:
        raise CycleError(
            "continuous run requires --local-config or BOB_AGENT_LOCAL_CONFIG"
        )
    if not selected.is_absolute():
        raise CycleError("private runtime config path must be absolute")
    config_path = selected.resolve()
    repo = repo.resolve()
    if _is_within(config_path, repo):
        raise CycleError("private runtime config must remain outside the Git checkout")
    payload = load_json(config_path)
    allowed = {"dev_data_dir", "artifact_root"}
    unexpected = sorted(set(payload) - allowed)
    missing = sorted(allowed - set(payload))
    if unexpected or missing:
        detail = []
        if missing:
            detail.append("missing " + ", ".join(missing))
        if unexpected:
            detail.append("unexpected " + ", ".join(unexpected))
        raise CycleError("invalid private runtime config: " + "; ".join(detail))

    resolved: dict[str, Path] = {}
    for field in sorted(allowed):
        value = payload.get(field)
        if not isinstance(value, str) or not value.strip():
            raise CycleError(f"private runtime config {field} must be a path string")
        raw_path = Path(value)
        if not raw_path.is_absolute():
            raise CycleError(f"private runtime config {field} must be absolute")
        resolved[field] = raw_path.resolve()
        if _is_within(resolved[field], repo):
            raise CycleError(
                f"private runtime config {field} must remain outside the Git checkout"
            )

    dev_data_dir = resolved["dev_data_dir"]
    artifact_root = resolved["artifact_root"]
    if not dev_data_dir.is_dir():
        raise CycleError(f"private dev data directory does not exist: {dev_data_dir}")
    artifact_root.mkdir(parents=True, exist_ok=True)
    if not artifact_root.is_dir():
        raise CycleError(f"private artifact root is not a directory: {artifact_root}")
    if _is_within(artifact_root, dev_data_dir) or _is_within(
        dev_data_dir, artifact_root
    ):
        raise CycleError("dev_data_dir and artifact_root must be separate private trees")
    canonical = json.dumps(
        {
            "dev_data_dir": str(dev_data_dir),
            "artifact_root": str(artifact_root),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return PrivateRuntimeConfig(
        config_path=config_path,
        dev_data_dir=dev_data_dir,
        artifact_root=artifact_root,
        fingerprint=hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
    )


def artifact_inventory(paths: Iterable[Path]) -> list[dict[str, Any]]:
    inventory: list[dict[str, Any]] = []
    for supplied in paths:
        path = supplied.resolve()
        if not path.exists():
            raise CycleError(f"artifact path does not exist: {path}")
        files = (
            [path]
            if path.is_file()
            else sorted(item for item in path.rglob("*") if item.is_file())
        )
        base = path.parent if path.is_file() else path
        for file_path in files:
            if file_path.is_symlink():
                raise CycleError(f"symlink artifacts are not accepted: {file_path}")
            inventory.append(
                {
                    "source_root": str(path),
                    "relative_path": file_path.relative_to(base).as_posix(),
                    "size_bytes": file_path.stat().st_size,
                    "sha256": sha256_file(file_path),
                }
            )
    return inventory


def _verify_private_store_package(package: Path, package_id: str) -> Path:
    metadata = load_json(package / "package_manifest.json")
    if metadata.get("package_id") != package_id:
        raise CycleError("private artifact package identity does not match its path")
    if metadata.get("git_upload_allowed") is not False:
        raise CycleError("private artifact package must forbid Git upload")
    if metadata.get("test_access") is not False:
        raise CycleError("private artifact package must preserve test isolation")
    records = metadata.get("files")
    if not isinstance(records, list) or not records:
        raise CycleError("private artifact package contains no file records")
    canonical = json.dumps(records, sort_keys=True, separators=(",", ":"))
    if hashlib.sha256(canonical.encode("utf-8")).hexdigest() != package_id:
        raise CycleError("private artifact package manifest does not match package ID")
    data_root = (package / "data").resolve()
    expected_paths: set[str] = set()
    for record in records:
        if not isinstance(record, Mapping):
            raise CycleError("private artifact package contains an invalid record")
        relative = Path(str(record.get("stored_relative_path", "")))
        if relative.is_absolute() or ".." in relative.parts:
            raise CycleError("private artifact package contains an unsafe path")
        expected_paths.add(relative.as_posix())
        candidate = (data_root / relative).resolve()
        try:
            candidate.relative_to(data_root)
        except ValueError as exc:
            raise CycleError("private artifact package path escapes its root") from exc
        if candidate.is_symlink() or not candidate.is_file():
            raise CycleError(f"private artifact package file is unavailable: {candidate}")
        if candidate.stat().st_size != record.get("size_bytes"):
            raise CycleError(f"private artifact package size changed: {candidate}")
        if sha256_file(candidate) != record.get("sha256"):
            raise CycleError(f"private artifact package hash changed: {candidate}")
    actual_paths = {
        item.relative_to(data_root).as_posix()
        for item in data_root.rglob("*")
        if item.is_file()
    }
    if actual_paths != expected_paths:
        raise CycleError("private artifact package file inventory changed")
    return data_root


def snapshot_artifacts_to_store(
    artifact_root: Path,
    *,
    experiment_id: str,
    artifact_paths: Sequence[Path],
) -> list[Path]:
    """Copy role outputs into a content-addressed local package outside Git."""

    if not EXPERIMENT_RE.fullmatch(experiment_id):
        raise CycleError(f"invalid artifact experiment identifier: {experiment_id}")
    if not artifact_paths:
        raise CycleError("private artifact snapshot requires at least one path")
    store = artifact_root.resolve()
    store.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    sources: list[tuple[Path, Path]] = []
    for root_index, supplied in enumerate(artifact_paths):
        source_root = supplied.resolve()
        if not source_root.exists() or source_root.is_symlink():
            raise CycleError(f"artifact source is unavailable or a symlink: {source_root}")
        files = (
            [source_root]
            if source_root.is_file()
            else sorted(item for item in source_root.rglob("*") if item.is_file())
        )
        if not files:
            raise CycleError(f"artifact source contains no files: {source_root}")
        base = source_root.parent if source_root.is_file() else source_root
        for file_path in files:
            if file_path.is_symlink():
                raise CycleError(f"symlink artifacts are not accepted: {file_path}")
            source_relative = file_path.relative_to(base)
            stored_relative = Path(f"root_{root_index:03d}") / source_relative
            record = {
                "source_label": source_root.name,
                "source_relative_path": source_relative.as_posix(),
                "stored_relative_path": stored_relative.as_posix(),
                "size_bytes": file_path.stat().st_size,
                "sha256": sha256_file(file_path),
            }
            records.append(record)
            sources.append((file_path, stored_relative))
    canonical = json.dumps(records, sort_keys=True, separators=(",", ":"))
    package_id = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    experiment_root = store / experiment_id
    experiment_root.mkdir(parents=True, exist_ok=True)
    package = experiment_root / package_id
    if package.exists():
        return [_verify_private_store_package(package, package_id)]

    stage = Path(tempfile.mkdtemp(prefix=".staging-", dir=experiment_root))
    try:
        data_root = stage / "data"
        for (source, relative), record in zip(sources, records):
            destination = data_root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
            if destination.stat().st_size != record["size_bytes"]:
                raise CycleError(f"artifact changed while copying: {source}")
            if sha256_file(destination) != record["sha256"]:
                raise CycleError(f"artifact hash changed while copying: {source}")
        write_json(
            stage / "package_manifest.json",
            {
                "schema_version": 1,
                "package_id": package_id,
                "experiment_id": experiment_id,
                "git_upload_allowed": False,
                "test_access": False,
                "files": records,
            },
        )
        try:
            stage.replace(package)
        except FileExistsError:
            shutil.rmtree(stage)
        data_root = _verify_private_store_package(package, package_id)
        for file_path in data_root.rglob("*"):
            if file_path.is_file():
                file_path.chmod(0o444)
        (package / "package_manifest.json").chmod(0o444)
        for directory in sorted(
            (item for item in data_root.rglob("*") if item.is_dir()),
            key=lambda item: len(item.parts),
            reverse=True,
        ):
            directory.chmod(0o555)
        data_root.chmod(0o555)
        package.chmod(0o555)
        return [data_root]
    except BaseException:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
        raise


def create_handoff_manifest(
    runtime: Path,
    *,
    experiment_id: str,
    recipient: str,
    artifact_paths: Sequence[Path],
    local_read_only_access: bool = False,
    artifact_store_root: Path | None = None,
) -> Path:
    if recipient not in ROLES:
        raise CycleError(f"invalid recipient role: {recipient}")
    manifest_path = runtime / "handoff" / f"to_{recipient.lower()}.json"
    write_json(
        manifest_path,
        {
            "schema_version": 1,
            "experiment_id": experiment_id,
            "recipient": recipient,
            "manual_private_transfer_required": not local_read_only_access,
            "local_read_only_access": local_read_only_access,
            "artifact_store_root": (
                str(artifact_store_root.resolve()) if artifact_store_root else None
            ),
            "git_upload_allowed": False,
            "created_at_utc": utc_now(),
            "files": artifact_inventory(artifact_paths),
            "test_access": False,
        },
    )
    return manifest_path


def verify_handoff_manifest(
    path: Path,
    *,
    expected_recipient: str,
    expected_artifact_root: Path | None = None,
) -> dict[str, Any]:
    """Re-hash every private artifact immediately before the receiver reads it."""

    payload = load_json(path)
    if payload.get("recipient") != expected_recipient:
        raise CycleError("artifact handoff recipient does not match dispatched role")
    if payload.get("git_upload_allowed") is not False:
        raise CycleError("artifact handoff must explicitly forbid Git upload")
    if payload.get("test_access") is not False:
        raise CycleError("artifact handoff must preserve test isolation")
    verified_store: Path | None = None
    if expected_artifact_root is not None:
        verified_store = expected_artifact_root.resolve()
        if payload.get("artifact_store_root") != str(verified_store):
            raise CycleError("artifact handoff store root does not match runtime config")
        if payload.get("local_read_only_access") is not True:
            raise CycleError("artifact handoff does not permit same-host read-only access")
    files = payload.get("files")
    if not isinstance(files, list) or not files:
        raise CycleError("artifact handoff manifest contains no files")
    for item in files:
        if not isinstance(item, Mapping):
            raise CycleError("artifact handoff contains an invalid file record")
        raw_source_root = Path(str(item.get("source_root", "")))
        if raw_source_root.is_symlink():
            raise CycleError("artifact handoff source root must not be a symlink")
        source_root = raw_source_root.resolve()
        if verified_store is not None and not _is_within(source_root, verified_store):
            raise CycleError("artifact handoff source is outside the private store")
        relative = Path(str(item.get("relative_path", "")))
        if relative.is_absolute() or ".." in relative.parts:
            raise CycleError("artifact handoff contains an unsafe relative path")
        if source_root.is_file():
            if relative.as_posix() != source_root.name:
                raise CycleError("artifact handoff file record does not match source root")
            raw_candidate = raw_source_root
        else:
            raw_candidate = raw_source_root / relative
        if raw_candidate.is_symlink() or not raw_candidate.is_file():
            raise CycleError(f"artifact handoff file is unavailable: {raw_candidate}")
        candidate = raw_candidate.resolve()
        if not source_root.is_file():
            try:
                candidate.relative_to(source_root)
            except ValueError as exc:
                raise CycleError("artifact handoff file escapes its source root") from exc
        if not candidate.is_file():
            raise CycleError(f"artifact handoff file is unavailable: {candidate}")
        expected_size = item.get("size_bytes")
        if candidate.stat().st_size != expected_size:
            raise CycleError(f"artifact handoff size changed: {candidate}")
        if sha256_file(candidate) != item.get("sha256"):
            raise CycleError(f"artifact handoff hash changed: {candidate}")
    return payload
