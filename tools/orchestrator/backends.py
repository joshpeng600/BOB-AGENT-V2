"""Pluggable AgentBackend abstraction decoupling BOB-Agent from Codex CLI.

Supports per-role backend routing (e.g., A/E on Claude or Gemini, B/C/D on Codex)
while preserving exact backwards compatibility with CodexCLIBackend as default.
"""
from __future__ import annotations

import json
import os
import shutil
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Mapping, Sequence

from tools.orchestrator.constants import ROLES, CycleError
from tools.orchestrator.prompts import build_codex_command, extract_session_id
from tools.orchestrator.telemetry import extract_token_usage


class AgentBackend(ABC):
    """Contract for an asynchronous role-execution agent backend."""

    name: str

    @abstractmethod
    def find_executable(self) -> str:
        """Locate the backend CLI or transport binary; raise CycleError if absent."""

    @abstractmethod
    def build_command(
        self,
        *,
        executable: str,
        worktree: Path,
        schema: Path,
        last_message: Path,
        session_id: str | None = None,
        git_metadata_dir: Path | None = None,
        additional_writable_dirs: Sequence[Path] = (),
    ) -> list[str]:
        """Construct the non-interactive subprocess command for one role step."""

    def extract_session_id(self, events_text: str) -> str | None:
        return extract_session_id(events_text)

    def extract_token_usage(self, events_text: str) -> dict[str, int]:
        return extract_token_usage(events_text)

    def is_available(self) -> bool:
        try:
            self.find_executable()
            return True
        except CycleError:
            return False


class CodexCLIBackend(AgentBackend):
    """Default OpenAI Codex CLI backend."""

    name = "codex"

    def find_executable(self) -> str:
        candidates = ["codex.cmd", "codex"] if os.name == "nt" else ["codex"]
        for candidate in candidates:
            found = shutil.which(candidate)
            if found:
                return found
        raise CycleError("Codex CLI was not found on PATH")

    def build_command(
        self,
        *,
        executable: str,
        worktree: Path,
        schema: Path,
        last_message: Path,
        session_id: str | None = None,
        git_metadata_dir: Path | None = None,
        additional_writable_dirs: Sequence[Path] = (),
    ) -> list[str]:
        return build_codex_command(
            executable=executable,
            worktree=worktree,
            schema=schema,
            last_message=last_message,
            session_id=session_id,
            git_metadata_dir=git_metadata_dir,
            additional_writable_dirs=additional_writable_dirs,
        )


class ClaudeCodeBackend(AgentBackend):
    """Anthropic Claude Code CLI backend (`claude -p`)."""

    name = "claude"

    def find_executable(self) -> str:
        found = shutil.which("claude")
        if found:
            return found
        raise CycleError("Claude Code CLI ('claude') was not found on PATH")

    def build_command(
        self,
        *,
        executable: str,
        worktree: Path,
        schema: Path,
        last_message: Path,
        session_id: str | None = None,
        git_metadata_dir: Path | None = None,
        additional_writable_dirs: Sequence[Path] = (),
    ) -> list[str]:
        cmd = [executable, "-p", "--output-format", "stream-json"]
        if session_id:
            cmd.extend(["--resume", session_id])
        if schema.is_file():
            cmd.extend(["--json-schema", schema.read_text(encoding="utf-8")])
        for directory in (
            ([git_metadata_dir] if git_metadata_dir is not None else [])
            + list(additional_writable_dirs)
        ):
            cmd.extend(["--add-dir", str(directory)])
        return cmd

    def extract_session_id(self, events_text: str) -> str | None:
        for line in events_text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict):
                sid = event.get("session_id") or event.get("thread_id")
                if isinstance(sid, str) and sid:
                    return sid
        return None


class GeminiCLIBackend(AgentBackend):
    """Google Gemini CLI backend (`gemini`)."""

    name = "gemini"

    def find_executable(self) -> str:
        found = shutil.which("gemini")
        if found:
            return found
        raise CycleError("Gemini CLI ('gemini') was not found on PATH")

    def build_command(
        self,
        *,
        executable: str,
        worktree: Path,
        schema: Path,
        last_message: Path,
        session_id: str | None = None,
        git_metadata_dir: Path | None = None,
        additional_writable_dirs: Sequence[Path] = (),
    ) -> list[str]:
        cmd = [executable, "--output-format", "stream-json"]
        if session_id:
            cmd.extend(["--resume", session_id])
        return cmd

    def extract_session_id(self, events_text: str) -> str | None:
        for line in events_text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict):
                sid = event.get("session_id") or event.get("thread_id")
                if isinstance(sid, str) and sid:
                    return sid
        return None


class OpenAICompatibleBackend(AgentBackend):
    """Lightweight env-configured HTTP API backend descriptor (OpenAI / Gemini / vLLM)."""

    name = "http_api"

    def find_executable(self) -> str:
        endpoint = os.environ.get("BOB_AGENT_API_BASE_URL", "").strip()
        if not endpoint:
            raise CycleError(
                "http_api backend requires BOB_AGENT_API_BASE_URL to be configured"
            )
        return endpoint

    def build_command(
        self,
        *,
        executable: str,
        worktree: Path,
        schema: Path,
        last_message: Path,
        session_id: str | None = None,
        git_metadata_dir: Path | None = None,
        additional_writable_dirs: Sequence[Path] = (),
    ) -> list[str]:
        model = os.environ.get("BOB_AGENT_API_MODEL", "gpt-4.1")
        return [
            "http-api-dispatch",
            "--base-url",
            executable,
            "--model",
            model,
            "--worktree",
            str(worktree),
            "--schema",
            str(schema),
            "--output",
            str(last_message),
        ]


_BACKENDS: dict[str, AgentBackend] = {}


def register_agent_backend(backend: AgentBackend) -> None:
    if not getattr(backend, "name", "").strip():
        raise CycleError("agent backend must declare a non-empty name")
    _BACKENDS[backend.name] = backend


def list_agent_backends() -> tuple[str, ...]:
    return tuple(sorted(_BACKENDS))


def get_agent_backend(name: str = "codex") -> AgentBackend:
    key = str(name).strip().lower()
    backend = _BACKENDS.get(key)
    if backend is None:
        raise CycleError(
            f"unsupported agent backend {name!r}; registered: {list(list_agent_backends())}"
        )
    return backend


def parse_role_backends(raw: str | Mapping[str, str] | None) -> dict[str, str]:
    """Parse per-role backend overrides such as 'A=claude,B=codex,E=gemini'."""
    if raw is None:
        return {}
    mapping: dict[str, str] = {}
    if isinstance(raw, Mapping):
        items = list(raw.items())
    else:
        items = []
        for token in str(raw).split(","):
            token = token.strip()
            if not token:
                continue
            if "=" not in token:
                raise CycleError(f"invalid role-backend mapping {token!r} (expected ROLE=BACKEND)")
            r_key, b_val = token.split("=", 1)
            items.append((r_key.strip(), b_val.strip()))
    for role_raw, backend_raw in items:
        role = str(role_raw).strip().upper()
        if role not in ROLES:
            raise CycleError(f"unsupported role in role-backends: {role!r}")
        backend = get_agent_backend(str(backend_raw))
        mapping[role] = backend.name
    return mapping


def resolve_role_backend(
    role: str,
    *,
    default_backend: str = "codex",
    role_backends: Mapping[str, str] | None = None,
) -> AgentBackend:
    normalized_role = str(role).strip().upper()
    if normalized_role not in ROLES:
        raise CycleError(f"unsupported role: {role!r}")
    chosen = (role_backends or {}).get(normalized_role, default_backend)
    return get_agent_backend(chosen)


def agent_backends_status() -> dict[str, dict[str, Any]]:
    return {
        name: {"name": name, "available": backend.is_available()}
        for name, backend in sorted(_BACKENDS.items())
    }


register_agent_backend(CodexCLIBackend())
register_agent_backend(ClaudeCodeBackend())
register_agent_backend(GeminiCLIBackend())
register_agent_backend(OpenAICompatibleBackend())
