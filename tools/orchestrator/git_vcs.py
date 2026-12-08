"""Git worktree, branch safety, and clean-checkout helpers with injectable command runner."""
from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path
from typing import Callable

from tools.orchestrator.constants import CommandResult, CycleError
from tools.orchestrator.io_utils import _is_within, require_success, run_command

CommandRunner = Callable[..., CommandResult]


def safe_branch_name(role: str, experiment_id: str) -> str:
    return f"{role}/{experiment_id}-auto"


def repository_root(
    start: Path | None = None, *, runner: CommandRunner = run_command
) -> Path:
    start = (start or Path.cwd()).resolve()
    result = runner(("git", "rev-parse", "--show-toplevel"), cwd=start)
    return Path(require_success(result, "git repository lookup")).resolve()


def require_clean_worktree(
    repo: Path, *, runner: CommandRunner = run_command
) -> str:
    status = require_success(
        runner(("git", "status", "--porcelain"), cwd=repo),
        "git status",
    )
    if status:
        raise CycleError("worktree is not clean; refusing role execution")
    return require_success(
        runner(("git", "rev-parse", "HEAD"), cwd=repo), "git HEAD"
    )


def git_common_dir(
    worktree: Path, *, runner: CommandRunner = run_command
) -> Path:
    """Return the exact writable Git metadata tree for a linked worktree."""

    value = require_success(
        runner(
            ("git", "rev-parse", "--path-format=absolute", "--git-common-dir"),
            cwd=worktree,
        ),
        "git common-dir lookup",
    )
    common_dir = Path(value).resolve()
    if not common_dir.is_dir():
        raise CycleError(f"Git common-dir is missing: {common_dir}")
    return common_dir


def git_worktree_dir(
    worktree: Path, common_dir: Path, *, runner: CommandRunner = run_command
) -> Path:
    """Return and constrain the linked worktree's writable Git directory."""

    value = require_success(
        runner(
            ("git", "rev-parse", "--path-format=absolute", "--git-dir"),
            cwd=worktree,
        ),
        "git worktree-dir lookup",
    )
    worktree_dir = Path(value).resolve()
    if not worktree_dir.is_dir() or not _is_within(worktree_dir, common_dir):
        raise CycleError(f"Git worktree-dir is missing or unsafe: {worktree_dir}")
    return worktree_dir


def fast_forward_to_origin_main(
    worktree: Path,
    *,
    label: str,
    runner: CommandRunner = run_command,
    clean_checker: Callable[[Path], str] | None = None,
) -> str:
    """Refresh a clean checkout without rebasing, resetting, or rewriting history."""

    check_clean = clean_checker or (lambda p: require_clean_worktree(p, runner=runner))
    check_clean(worktree)
    head = require_success(
        runner(("git", "rev-parse", "HEAD"), cwd=worktree), f"{label} HEAD"
    )
    origin_main = require_success(
        runner(("git", "rev-parse", "origin/main"), cwd=worktree),
        f"{label} origin/main",
    )
    if head == origin_main:
        return head
    ancestor = runner(
        ("git", "merge-base", "--is-ancestor", head, origin_main), cwd=worktree
    )
    if ancestor.returncode != 0:
        raise CycleError(
            f"{label} cannot fast-forward to origin/main; refusing rebase or reset"
        )
    require_success(
        runner(("git", "merge", "--ff-only", "origin/main"), cwd=worktree),
        f"{label} fast-forward",
    )
    return check_clean(worktree)


def sync_main_checkout(
    repo: Path,
    *,
    runner: CommandRunner = run_command,
    clean_checker: Callable[[Path], str] | None = None,
) -> str:
    branch = require_success(
        runner(("git", "branch", "--show-current"), cwd=repo),
        "current branch lookup",
    )
    if branch != "main":
        raise CycleError("continuous run must be launched from the clean main checkout")
    require_success(runner(("git", "fetch", "origin", "main"), cwd=repo), "git fetch")
    return fast_forward_to_origin_main(
        repo, label="main checkout", runner=runner, clean_checker=clean_checker
    )


def prepare_role_worktree(
    repo: Path,
    *,
    role: str,
    experiment_id: str,
    worktree_root: Path | None,
    runner: CommandRunner = run_command,
    clean_checker: Callable[[Path], str] | None = None,
) -> Path:
    require_success(runner(("git", "fetch", "origin", "main"), cwd=repo), "git fetch")
    root = worktree_root or (
        Path(tempfile.gettempdir())
        / "bob-agent-cycle"
        / hashlib.sha256(str(repo).encode("utf-8")).hexdigest()[:12]
    )
    path = (root / experiment_id / role.lower()).resolve()
    branch = safe_branch_name(role, experiment_id)
    if path.exists():
        try:
            actual = repository_root(path, runner=runner)
        except CycleError as exc:
            raise CycleError(f"existing role worktree is invalid: {path}") from exc
        if actual != path:
            raise CycleError(f"existing role worktree resolves unexpectedly: {actual}")
        fast_forward_to_origin_main(
            path,
            label=f"existing {role} role worktree",
            runner=runner,
            clean_checker=clean_checker,
        )
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    branch_exists = (
        runner(
            ("git", "show-ref", "--verify", "--quiet", f"refs/heads/{branch}"), cwd=repo
        ).returncode
        == 0
    )
    if branch_exists:
        raise CycleError(
            f"local branch {branch} exists without its recorded worktree; inspect manually"
        )
    require_success(
        runner(
            ("git", "worktree", "add", "-b", branch, str(path), "origin/main"),
            cwd=repo,
        ),
        "role worktree creation",
    )
    return path
