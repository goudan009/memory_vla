#!/usr/bin/env python3
"""Bootstrap the protected CloudCLI JWT used by the MemoryVLA MCP service."""

from __future__ import annotations

import getpass
import http.client
import json
import os
import uuid
from pathlib import Path
from typing import Any


DEFAULT_HOST = "100.100.2.20"
DEFAULT_PORT = 3010
DEFAULT_JWT_FILE = Path.home() / ".config" / "memory-vla-mcp" / "cloudcli.jwt"


def login(host: str, port: int, username: str, password: str) -> dict[str, Any]:
    connection = http.client.HTTPConnection(host, port, timeout=15)
    try:
        connection.request(
            "POST",
            "/api/auth/login",
            body=json.dumps({"username": username, "password": password}),
            headers={"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        raw = response.read()
    finally:
        connection.close()

    try:
        payload = json.loads(raw)
    except ValueError as exc:
        raise SystemExit(
            f"CloudCLI login failed with HTTP {response.status}: invalid JSON"
        ) from exc
    if not isinstance(payload, dict):
        raise SystemExit(
            f"CloudCLI login failed with HTTP {response.status}: invalid response"
        )
    if response.status != 200 or not isinstance(payload.get("token"), str):
        error = payload.get("code") or payload.get("error") or "unknown error"
        raise SystemExit(f"CloudCLI login failed with HTTP {response.status}: {error}")
    return payload


def write_jwt(target: Path, token: str) -> None:
    token = token.strip()
    if not token or any(character.isspace() for character in token):
        raise SystemExit("CloudCLI returned an invalid JWT")

    target = target.expanduser()
    temporary = target.with_name(
        f".{target.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    )
    try:
        target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(target.parent, 0o700)
        descriptor = os.open(
            temporary,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            0o600,
        )
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(token)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, 0o600)
        os.replace(temporary, target)
        os.chmod(target, 0o600)
    finally:
        try:
            temporary.unlink()
        except OSError:
            pass


def main() -> None:
    host = os.environ.get("MEMORY_VLA_CLOUDCLI_HOST", DEFAULT_HOST)
    port = int(os.environ.get("MEMORY_VLA_CLOUDCLI_PORT", str(DEFAULT_PORT)))
    target = Path(
        os.environ.get("CLOUDCLI_JWT_FILE", str(DEFAULT_JWT_FILE))
    ).expanduser()

    username = input("CloudCLI username: ").strip()
    password = getpass.getpass("CloudCLI password: ")
    payload = login(host, port, username, password)
    write_jwt(target, payload["token"])
    print(f"CloudCLI JWT written to {target}")


if __name__ == "__main__":
    main()
