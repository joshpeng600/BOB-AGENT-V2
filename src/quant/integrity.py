"""SHA-256 integrity verifier for BOB-Quant's protected evaluator and canary auditor."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any


QUANT_PROTECTED_MANIFEST = Path("governance/quant_protected_files.json")


def quant_run_commit(repo_root: Path) -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=True,
        )
        sha = res.stdout.strip()
        if len(sha) == 40:
            return sha
    except (OSError, subprocess.CalledProcessError):
        pass
    return "0" * 40


def _sha256_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def verify_quant_protected_files(repo_root: Path) -> dict[str, Any]:
    """Verify SHA-256 pins for BOB-Quant's immutable Role E evaluator & canary files."""
    repo_root = repo_root.resolve()
    manifest_path = repo_root / QUANT_PROTECTED_MANIFEST
    if not manifest_path.is_file():
        return {
            "all_ok": False,
            "verified_count": 0,
            "total_count": 0,
            "files": [],
            "error": f"missing manifest: {QUANT_PROTECTED_MANIFEST}",
        }
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = doc.get("files") or []
    results: list[dict[str, Any]] = []
    verified = 0
    for item in entries:
        rel = str(item["path"])
        expected = str(item["sha256"]).lower()
        target = (repo_root / rel).resolve()
        try:
            target.relative_to(repo_root)
        except ValueError:
            results.append({"path": rel, "ok": False, "status": "PATH_ESCAPE", "expected_sha256": expected})
            continue
        if not target.is_file():
            results.append({"path": rel, "ok": False, "status": "MISSING", "expected_sha256": expected})
            continue
        actual = _sha256_lf(target)
        ok = actual == expected
        if ok:
            verified += 1
        results.append(
            {
                "path": rel,
                "ok": ok,
                "status": "OK" if ok else "HASH_MISMATCH",
                "expected_sha256": expected,
                "actual_sha256": actual,
            }
        )
    all_ok = bool(entries) and verified == len(entries)
    return {
        "all_ok": all_ok,
        "verified_count": verified,
        "total_count": len(entries),
        "files": results,
    }
