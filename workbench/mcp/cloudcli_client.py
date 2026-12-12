from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import re
import stat
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import httpx
import websockets


PROJECT_PATH = "/nvme3/projects/memory_vla"
# Project-level dispatch preference. Do not copy the global Codex model over
# the user's selected model on every local task.
DEFAULT_AGENT_MODEL = "deepseek-v4.1-flash"
DEFAULT_JWT_REFRESH_THRESHOLD_SECONDS = 3 * 24 * 60 * 60
DEFAULT_JWT_KEEPALIVE_SECONDS = 6 * 60 * 60
SESSION_ID_PATTERN = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)

logger = logging.getLogger(__name__)


class CloudCLIError(RuntimeError):
    def __init__(
        self,
        code: str,
        message: str,
        *,
        status: int | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status = status

    def as_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "source": "cloudcli",
            "code": self.code,
            "message": str(self),
        }
        if self.status is not None:
            payload["http_status"] = self.status
        return payload


class CloudCLIAuthUnavailable(CloudCLIError):
    pass


class CloudCLIAccessDenied(CloudCLIError):
    pass


@dataclass(frozen=True)
class CodexModelSettings:
    model: str
    effort: str | None


def read_codex_model_settings(config_path: Path) -> CodexModelSettings:
    try:
        import tomli
    except ImportError as exc:
        raise CloudCLIError(
            "codex_config_dependency_missing",
            "The MCP environment is missing the tomli dependency.",
        ) from exc

    try:
        with config_path.open("rb") as handle:
            config = tomli.load(handle)
    except (OSError, ValueError) as exc:
        raise CloudCLIError(
            "codex_config_unavailable",
            f"Could not read the Codex model configuration: {type(exc).__name__}.",
        ) from exc

    profile_name = config.get("profile")
    profile = {}
    if isinstance(profile_name, str) and profile_name:
        profiles = config.get("profiles")
        if isinstance(profiles, dict):
            candidate = profiles.get(profile_name)
            if isinstance(candidate, dict):
                profile = candidate

    model = profile.get("model") or config.get("model")
    effort = (
        profile.get("model_reasoning_effort")
        or config.get("model_reasoning_effort")
    )
    if not isinstance(model, str) or not model.strip():
        raise CloudCLIError(
            "codex_model_unconfigured",
            "The local Codex configuration does not define a model.",
        )
    if effort is not None and not isinstance(effort, str):
        effort = None
    return CodexModelSettings(model=model.strip(), effort=effort)


def _message_text(content: Any, limit: int = 12000) -> Any:
    if isinstance(content, str):
        return content if len(content) <= limit else f"{content[: limit - 3]}..."
    if content is None or isinstance(content, (int, float, bool)):
        return content
    try:
        text = json.dumps(content, ensure_ascii=False, separators=(",", ":"))
    except (TypeError, ValueError):
        text = str(content)
    return text if len(text) <= limit else f"{text[: limit - 3]}..."


def _normalise_message(message: dict[str, Any]) -> dict[str, Any]:
    result = {
        "id": message.get("id"),
        "role": message.get("role"),
        "kind": message.get("kind"),
        "timestamp": message.get("timestamp"),
        "content": _message_text(message.get("content")),
    }
    for key in (
        "toolName",
        "tool_name",
        "status",
        "command",
        "title",
        "success",
        "error",
    ):
        if key in message:
            value = message[key]
            if isinstance(value, str) and len(value) > 2000:
                value = f"{value[:1997]}..."
            result[key] = value
    return result


def _sanitize_websocket_error(exc: BaseException) -> str:
    text = str(exc)
    text = re.sub(r"([?&]token=)[^&\s]+", r"\1<redacted>", text)
    text = re.sub(r"(Bearer\s+)[^\s]+", r"\1<redacted>", text, flags=re.I)
    return text[:1000]


class CloudCLIClient:
    def __init__(
        self,
        base_url: str,
        *,
        jwt_file: Path,
        codex_config: Path,
        project_path: str = PROJECT_PATH,
        provider: str = "codex",
        timeout: float = 20.0,
        refresh_threshold_seconds: float = DEFAULT_JWT_REFRESH_THRESHOLD_SECONDS,
        keepalive_seconds: float = DEFAULT_JWT_KEEPALIVE_SECONDS,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.ws_url = (
            "ws" + self.base_url[len("http") :]
            if self.base_url.startswith(("http://", "https://"))
            else self.base_url
        )
        self.jwt_file = jwt_file.expanduser()
        self.codex_config = codex_config.expanduser()
        self.project_path = project_path
        self.provider = provider
        self.timeout = timeout
        self.refresh_threshold_seconds = max(60.0, float(refresh_threshold_seconds))
        self.keepalive_seconds = max(60.0, float(keepalive_seconds))
        self._jwt_refresh_lock = asyncio.Lock()
        self._session_locks: dict[str, asyncio.Lock] = {}
        self._run_tasks: set[asyncio.Task[Any]] = set()

    def validate_session_id(self, session_id: str) -> str:
        value = session_id.strip()
        if not SESSION_ID_PATTERN.fullmatch(value):
            raise CloudCLIError(
                "invalid_session_id",
                "session_id must be a CloudCLI application session UUID.",
            )
        return value

    def _read_jwt(self) -> str:
        try:
            file_stat = self.jwt_file.stat()
        except OSError as exc:
            raise CloudCLIAuthUnavailable(
                "cloudcli_auth_unavailable",
                "CloudCLI JWT file is not configured.",
            ) from exc
        if stat.S_IMODE(file_stat.st_mode) & 0o077:
            raise CloudCLIAuthUnavailable(
                "cloudcli_auth_insecure",
                "CloudCLI JWT file permissions must be 600 or stricter.",
            )
        try:
            token = self.jwt_file.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise CloudCLIAuthUnavailable(
                "cloudcli_auth_unavailable",
                "CloudCLI JWT file could not be read.",
            ) from exc
        if not token:
            raise CloudCLIAuthUnavailable(
                "cloudcli_auth_unavailable",
                "CloudCLI JWT file is empty.",
            )
        return token

    @staticmethod
    def _decode_jwt_claims(token: str) -> dict[str, Any]:
        parts = token.split(".")
        if len(parts) != 3:
            raise ValueError("JWT must contain three segments")
        payload = parts[1] + "=" * (-len(parts[1]) % 4)
        claims = json.loads(base64.urlsafe_b64decode(payload))
        if not isinstance(claims, dict):
            raise ValueError("JWT payload must be an object")
        return claims

    def _jwt_expires_at(self, token: str) -> float | None:
        try:
            expiry = self._decode_jwt_claims(token).get("exp")
        except (TypeError, ValueError):
            return None
        if isinstance(expiry, bool) or not isinstance(expiry, (int, float)):
            return None
        return float(expiry)

    def _jwt_needs_refresh(self, token: str) -> bool:
        expiry = self._jwt_expires_at(token)
        if expiry is None:
            return True
        remaining = expiry - time.time()
        return 0 < remaining <= self.refresh_threshold_seconds

    def _write_jwt(self, token: str) -> None:
        token = token.strip()
        if not token or any(character.isspace() for character in token):
            raise CloudCLIAuthUnavailable(
                "cloudcli_auth_unavailable",
                "CloudCLI returned an invalid JWT.",
            )

        temporary = self.jwt_file.with_name(
            f".{self.jwt_file.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        )
        try:
            self.jwt_file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            os.chmod(self.jwt_file.parent, 0o700)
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
            os.replace(temporary, self.jwt_file)
            os.chmod(self.jwt_file, 0o600)
        except OSError as exc:
            raise CloudCLIAuthUnavailable(
                "cloudcli_auth_unavailable",
                "CloudCLI JWT file could not be updated.",
            ) from exc
        finally:
            try:
                temporary.unlink()
            except OSError:
                pass

    @staticmethod
    def _response_error(
        response: httpx.Response,
        payload: Any,
    ) -> CloudCLIError:
        error = payload.get("error") if isinstance(payload, dict) else None
        code = "cloudcli_http_error"
        message = f"CloudCLI returned HTTP {response.status_code}."
        if isinstance(error, dict):
            code = str(error.get("code") or code)
            message = str(error.get("message") or message)
        elif isinstance(error, str):
            message = error
        if response.status_code in {401, 403}:
            code = "cloudcli_auth_invalid"
        return CloudCLIError(code, message, status=response.status_code)

    async def _send(
        self,
        method: str,
        path: str,
        *,
        token: str,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> httpx.Response:
        headers = {"Authorization": f"Bearer {token}"}
        try:
            async with httpx.AsyncClient(
                base_url=self.base_url,
                timeout=self.timeout,
                trust_env=False,
            ) as client:
                return await client.request(
                    method,
                    path,
                    params=params,
                    json=json_body,
                    headers=headers,
                )
        except httpx.HTTPError as exc:
            raise CloudCLIError(
                "cloudcli_unreachable",
                f"CloudCLI request failed: {type(exc).__name__}.",
            ) from exc

    async def _refresh_jwt_locked(self, token: str) -> str:
        expiry = self._jwt_expires_at(token)
        if expiry is not None and expiry <= time.time():
            raise CloudCLIAuthUnavailable(
                "cloudcli_auth_expired",
                "CloudCLI JWT has expired; log in once to restart automatic renewal.",
            )

        response = await self._send("POST", "/api/auth/refresh", token=token)
        try:
            payload = response.json()
        except ValueError:
            payload = None
        if response.status_code >= 400:
            raise self._response_error(response, payload)

        candidate = payload.get("token") if isinstance(payload, dict) else None
        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(candidate, str) and isinstance(data, dict):
            candidate = data.get("token")
        if not isinstance(candidate, str) or not candidate.strip():
            candidate = response.headers.get("X-Refreshed-Token")
        if not isinstance(candidate, str) or not candidate.strip():
            raise CloudCLIError(
                "cloudcli_invalid_response",
                "CloudCLI refresh response did not return a JWT.",
                status=response.status_code,
            )
        self._write_jwt(candidate)
        return candidate.strip()

    async def refresh_jwt_if_needed(self, *, force: bool = False) -> bool:
        async with self._jwt_refresh_lock:
            token = self._read_jwt()
            if not force and not self._jwt_needs_refresh(token):
                expiry = self._jwt_expires_at(token)
                if expiry is not None and expiry <= time.time():
                    raise CloudCLIAuthUnavailable(
                        "cloudcli_auth_expired",
                        "CloudCLI JWT has expired; log in once to restart automatic renewal.",
                    )
                return False
            await self._refresh_jwt_locked(token)
            return True

    async def keep_jwt_fresh(self) -> None:
        while True:
            try:
                await self.refresh_jwt_if_needed()
            except asyncio.CancelledError:
                raise
            except CloudCLIError as exc:
                logger.warning(
                    "CloudCLI JWT keepalive failed: %s",
                    exc.code,
                )
            except Exception as exc:
                logger.warning(
                    "CloudCLI JWT keepalive failed: %s",
                    type(exc).__name__,
                )
            await asyncio.sleep(self.keepalive_seconds)

    async def _fresh_jwt(self) -> str:
        token = self._read_jwt()
        if not self._jwt_needs_refresh(token):
            return token
        async with self._jwt_refresh_lock:
            token = self._read_jwt()
            if not self._jwt_needs_refresh(token):
                return token
            return await self._refresh_jwt_locked(token)

    async def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> Any:
        token = await self._fresh_jwt()
        response = await self._send(
            method,
            path,
            token=token,
            params=params,
            json_body=json_body,
        )

        try:
            payload = response.json()
        except ValueError:
            payload = None

        refreshed = response.headers.get("X-Refreshed-Token")
        if isinstance(refreshed, str) and refreshed.strip():
            self._write_jwt(refreshed)

        if response.status_code >= 400:
            raise self._response_error(response, payload)

        if not isinstance(payload, dict) or payload.get("success") is not True:
            raise CloudCLIError(
                "cloudcli_invalid_response",
                "CloudCLI returned an invalid success envelope.",
                status=response.status_code,
            )
        return payload.get("data")

    async def _running_sessions(self) -> list[dict[str, Any]]:
        data = await self._request("GET", "/api/providers/sessions/running")
        sessions = data.get("sessions") if isinstance(data, dict) else None
        if not isinstance(sessions, list):
            raise CloudCLIError(
                "cloudcli_invalid_response",
                "CloudCLI running-session response did not return a sessions list.",
            )
        return [session for session in sessions if isinstance(session, dict)]

    async def _session_details(self, session_id: str) -> dict[str, Any]:
        data = await self._request(
            "GET",
            f"/api/providers/sessions/{session_id}",
        )
        if not isinstance(data, dict):
            raise CloudCLIError(
                "cloudcli_invalid_response",
                "CloudCLI session details were not an object.",
            )
        return data

    async def _assert_owned(self, session_id: str) -> dict[str, Any]:
        details = await self._session_details(session_id)
        project = details.get("project")
        full_path = project.get("fullPath") if isinstance(project, dict) else None
        if full_path != self.project_path:
            raise CloudCLIAccessDenied(
                "session_outside_project",
                "The requested CloudCLI session does not belong to memory_vla.",
            )
        return details

    async def _active_model(self, session_id: str) -> dict[str, Any]:
        data = await self._request(
            "GET",
            f"/api/providers/{self.provider}/sessions/{session_id}/active-model",
        )
        return data if isinstance(data, dict) else {}

    async def list_agents(self, *, limit: int = 50) -> dict[str, Any]:
        limit = max(1, min(int(limit), 100))
        running, recent = await asyncio.gather(
            self._running_sessions(),
            self._request(
                "GET",
                "/api/providers/sessions/recent",
                params={"limit": 100, "offset": 0},
            ),
        )
        conversations = recent.get("conversations") if isinstance(recent, dict) else None
        if not isinstance(conversations, list):
            raise CloudCLIError(
                "cloudcli_invalid_response",
                "CloudCLI recent-session response did not return conversations.",
            )

        running_by_id = {
            str(item.get("sessionId")): item
            for item in running
            if item.get("sessionId")
        }
        ordered_ids: list[str] = []
        for item in conversations + running:
            session_id = item.get("sessionId") if isinstance(item, dict) else None
            if isinstance(session_id, str) and session_id not in ordered_ids:
                ordered_ids.append(session_id)

        semaphore = asyncio.Semaphore(8)
        read_errors: list[dict[str, Any]] = []

        async def build(session_id: str) -> dict[str, Any] | None:
            async with semaphore:
                try:
                    details = await self._session_details(session_id)
                except CloudCLIError as exc:
                    read_errors.append(exc.as_dict())
                    return None
            project = details.get("project")
            full_path = project.get("fullPath") if isinstance(project, dict) else None
            if full_path != self.project_path:
                return None

            running_entry = running_by_id.get(session_id)
            return {
                "id": session_id,
                "name": details.get("summary") or "Untitled Session",
                "provider": details.get("provider"),
                "model": None,
                "model_error": None,
                "status": (
                    "running"
                    if running_entry is not None
                    else "archived"
                    if details.get("isArchived")
                    else "idle"
                ),
                "can_interrupt": (
                    running_entry.get("canInterrupt")
                    if isinstance(running_entry, dict)
                    else None
                ),
                "last_activity": details.get("lastActivity"),
            }

        agents = await asyncio.gather(*(build(session_id) for session_id in ordered_ids))
        owned = [agent for agent in agents if agent is not None]
        owned.sort(
            key=lambda agent: str(agent.get("last_activity") or ""),
            reverse=True,
        )
        owned.sort(key=lambda agent: 0 if agent.get("status") == "running" else 1)
        selected=owned[:limit]
        async def attach_model(row):
            if row.get("provider")!=self.provider:
                return
            async with semaphore:
                try:
                    active=await self._active_model(row["id"])
                    value=active.get("model")
                    row["model"]=value if isinstance(value,str) else None
                except CloudCLIError as exc:
                    row["model_error"]=exc.code
        await asyncio.gather(*(attach_model(row) for row in selected))
        resolved = len(ordered_ids) - len(read_errors)
        return {
            "ok": not ordered_ids or resolved > 0,
            "status": (
                "ok"
                if not read_errors
                else "partial"
                if resolved > 0
                else "error"
            ),
            "project_path": self.project_path,
            "agents": selected,
            "total": len(owned),
            "inventory_scope":"recent_100_plus_running",
            "recent_has_more":recent.get("hasMore") if isinstance(recent.get("hasMore"),bool) else None,
            "returned":len(selected),
            "read_errors": read_errors,
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        }

    async def list_running_agents(self, *, limit: int = 50) -> dict[str, Any]:
        """Read current project sessions only, without historical/model scans."""
        limit = max(1, min(int(limit), 100))
        running = await self._running_sessions()
        ids = list(dict.fromkeys(str(row["sessionId"]) for row in running if row.get("sessionId")))
        semaphore = asyncio.Semaphore(8)
        errors = []

        async def describe(session_id):
            async with semaphore:
                try:
                    details = await self._session_details(session_id)
                except CloudCLIError as exc:
                    errors.append(exc.as_dict())
                    return None
            project = details.get("project")
            if not isinstance(project, dict) or project.get("fullPath") != self.project_path:
                return None
            return dict(id=session_id, name=details.get("summary") or "Untitled Session",
                        status="running", last_activity=details.get("lastActivity"))

        rows = [row for row in await asyncio.gather(*(describe(i) for i in ids)) if row is not None]
        rows.sort(key=lambda row: str(row.get("last_activity") or ""), reverse=True)
        return dict(ok=not ids or len(errors)<len(ids),
                    status="partial" if errors else "ok", agents=rows[:limit],
                    total=len(rows), read_errors=errors)

    async def get_agent_messages(
        self,
        session_id: str,
        *,
        limit: int = 20,
    ) -> dict[str, Any]:
        session_id = self.validate_session_id(session_id)
        limit = max(1, min(int(limit), 100))
        details = await self._assert_owned(session_id)
        data = await self._request(
            "GET",
            f"/api/providers/sessions/{session_id}/messages",
            params={"limit": limit, "offset": 0},
        )
        messages = data.get("messages") if isinstance(data, dict) else None
        if not isinstance(messages, list):
            raise CloudCLIError(
                "cloudcli_invalid_response",
                "CloudCLI message response did not return a messages list.",
            )
        result = {
            "ok": True,
            "session_id": session_id,
            "name": details.get("summary") or "Untitled Session",
            "project_path": self.project_path,
            "provider":details.get("provider"),
            "archived":bool(details.get("isArchived")),
            "messages": [
                _normalise_message(message)
                for message in messages
                if isinstance(message, dict)
            ],
            "has_more": bool(data.get("hasMore")),
            "total": data.get("total"),
        }
        from workbench.mcp.agent_context import context_snapshot
        result["dispatch_context"]=context_snapshot(result)
        return result

    async def _connect_chat(self) -> Any:
        token = await self._fresh_jwt()
        query = urlencode({"token": token})
        try:
            return await websockets.connect(
                f"{self.ws_url}/ws?{query}",
                open_timeout=10,
                ping_interval=20,
                ping_timeout=20,
                close_timeout=5,
                max_size=4 * 1024 * 1024,
            )
        except Exception as exc:
            raise CloudCLIError(
                "cloudcli_websocket_auth_failed",
                f"CloudCLI WebSocket connection failed: {_sanitize_websocket_error(exc)}",
            ) from exc

    async def _receive_json(self, websocket: Any) -> dict[str, Any]:
        raw = await websocket.recv()
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", errors="replace")
        try:
            payload = json.loads(raw)
        except (TypeError, ValueError) as exc:
            raise CloudCLIError(
                "cloudcli_invalid_websocket_frame",
                "CloudCLI sent a non-JSON WebSocket frame.",
            ) from exc
        if not isinstance(payload, dict):
            raise CloudCLIError(
                "cloudcli_invalid_websocket_frame",
                "CloudCLI sent a non-object WebSocket frame.",
            )
        return payload

    async def _is_running(self, session_id: str) -> bool:
        sessions = await self._running_sessions()
        return any(item.get("sessionId") == session_id for item in sessions)

    def _retain_until_complete(self, websocket: Any, session_id: str) -> None:
        task = asyncio.create_task(
            self._drain_until_complete(websocket, session_id)
        )
        self._run_tasks.add(task)

        def remove(completed: asyncio.Task[Any]) -> None:
            self._run_tasks.discard(completed)
            try:
                completed.exception()
            except (asyncio.CancelledError, Exception):
                pass

        task.add_done_callback(remove)

    async def _drain_until_complete(
        self,
        websocket: Any,
        session_id: str,
    ) -> None:
        idle_observations=0
        try:
            while True:
                try:
                    event = await asyncio.wait_for(websocket.recv(), timeout=60)
                except asyncio.TimeoutError:
                    try:
                        idle_observations=0 if await self._is_running(session_id) else idle_observations+1
                        if idle_observations>=2:
                            break
                    except CloudCLIError:
                        idle_observations=0
                    continue
                if isinstance(event, bytes):
                    event = event.decode("utf-8", errors="replace")
                try:
                    payload = json.loads(event)
                except (TypeError, ValueError):
                    continue
                if not isinstance(payload, dict):
                    continue
                if payload.get("sessionId") != session_id:
                    continue
                idle_observations=0
                if payload.get("kind") == "complete":
                    break
        except Exception:
            pass
        finally:
            try:
                await websocket.close()
            except Exception:
                pass

    async def _submit_chat_frame(
        self,
        frame: dict[str, Any],
        session_id: str,
        *,
        expected_ack: str | None = None,
        wait_seconds: float = 2.0,
    ) -> tuple[bool, dict[str, Any] | None]:
        # Snapshot existing user message identities before dispatch. A welcome,
        # heartbeat, unrelated frame or pre-existing message is not acceptance.
        content = frame.get("content", "")
        def matches(message):
            return (message.get("role") == "user" and
                    message.get("content") == _message_text(content) and
                    isinstance(message.get("id"),str) and bool(message["id"]))
        try:
            before = await self.get_agent_messages(session_id,limit=100)
            prior_ids = {m["id"] for m in before["messages"] if matches(m)}
        except (CloudCLIError, KeyError, TypeError):
            # Without the baseline, a repeated identical message cannot
            # establish that this attempt was accepted.
            prior_ids = None
        websocket = await self._connect_chat()
        accepted = False
        sent = False
        try:
            # A transport exception during send may still mean delivery.
            sent = True
            await websocket.send(
                json.dumps(frame, ensure_ascii=False, separators=(",", ":"))
            )
            deadline = asyncio.get_running_loop().time() + max(2.0,wait_seconds)
            while asyncio.get_running_loop().time() < deadline:
                remaining = deadline - asyncio.get_running_loop().time()
                try:
                    event = await asyncio.wait_for(
                        self._receive_json(websocket),
                        timeout=min(0.5,max(0.05,remaining)),
                    )
                except asyncio.TimeoutError:
                    event = {}
                if event.get("sessionId") == session_id:
                    if event.get("kind") == "protocol_error":
                        # Do not expose arbitrary event payloads.
                        return False, {"kind":"protocol_error","code":"CLOUDCLI_REJECTED","sessionId":session_id}
                    if expected_ack and event.get("kind") == expected_ack and (
                            not event.get("messageId") or event.get("messageId")==frame.get("messageId")):
                        accepted = True
                        break
                if prior_ids is not None:
                    try:
                        history = await asyncio.wait_for(self.get_agent_messages(session_id,limit=100),
                                                        timeout=max(0.05,deadline-asyncio.get_running_loop().time()))
                        if any(matches(m) and m["id"] not in prior_ids for m in history["messages"]):
                            accepted = True
                            break
                    except (CloudCLIError, asyncio.TimeoutError, KeyError, TypeError):
                        pass
            if accepted:
                self._retain_until_complete(websocket, session_id)
                websocket = None
                return True, None
            # Keep the socket alive for an in-flight turn, but do not assert
            # delivery based solely on process liveness.
            self._retain_until_complete(websocket,session_id)
            websocket = None
            return False, {"kind":"submission_uncertain","code":"SUBMISSION_UNCONFIRMED","sessionId":session_id}
        except Exception:
            if sent:
                return False, {"kind":"submission_uncertain","code":"SUBMISSION_UNCONFIRMED","sessionId":session_id}
            raise
        finally:
            if websocket is not None:
                try:
                    await websocket.close()
                except Exception:
                    pass

    def _chat_options(self) -> tuple[CodexModelSettings, dict[str, Any]]:
        settings = read_codex_model_settings(self.codex_config)
        preferred = os.environ.get("MEMORY_VLA_AGENT_MODEL", DEFAULT_AGENT_MODEL).strip()
        if preferred and preferred != settings.model:
            # A different provider/model must not inherit GPT reasoning effort.
            settings = CodexModelSettings(model=preferred, effort=None)
        options: dict[str, Any] = {
            "model": settings.model,
            "permissionMode": "acceptEdits",
        }
        if settings.effort:
            options["effort"] = settings.effort
        return settings, options

    async def create_agent(self, task: str, *, display_name: str | None = None) -> dict[str, Any]:
        task = task.strip()
        if not task:
            raise CloudCLIError("task_required", "task must not be empty.")
        if len(task) > 20000:
            raise CloudCLIError(
                "task_too_long",
                "task must be 20000 characters or fewer.",
            )

        settings, options = self._chat_options()
        data = await self._request(
            "POST",
            "/api/providers/sessions",
            json_body={
                "provider": self.provider,
                "projectPath": self.project_path,
                "initialMessage": f"{display_name} | {task}" if display_name else task,
            },
        )
        if not isinstance(data, dict):
            raise CloudCLIError(
                "cloudcli_invalid_response",
                "CloudCLI session allocation response was invalid.",
            )
        session_id = data.get("sessionId")
        if not isinstance(session_id, str):
            raise CloudCLIError(
                "cloudcli_invalid_response",
                "CloudCLI did not return a session ID.",
            )
        session_id = self.validate_session_id(session_id)
        if data.get("projectPath") != self.project_path:
            raise CloudCLIAccessDenied(
                "session_outside_project",
                "CloudCLI allocated the session outside memory_vla.",
            )

        frame = {
            "type": "chat.send",
            "sessionId": session_id,
            "content": task,
            "options": options,
        }
        try:
            submitted, error = await self._submit_chat_frame(frame, session_id)
        except CloudCLIError as exc:
            return {
                "ok": False,
                "session_id": session_id,
                "project_path": self.project_path,
                "provider": self.provider,
                "model": settings.model,
                "effort": settings.effort,
                "permission_mode": "acceptEdits",
                "submitted": False,
                "status": "not_submitted",
                "error": exc.as_dict(),
            }
        return {
            "ok": submitted,
            "session_id": session_id,
            "project_path": self.project_path,
            "provider": self.provider,
            "model": settings.model,
            "effort": settings.effort,
            "permission_mode": "acceptEdits",
            "submitted": submitted if not (error or {}).get("kind") == "submission_uncertain" else None,
            "status": "submitted" if submitted else "submission_unknown" if (error or {}).get("kind") == "submission_uncertain" else "not_submitted",
            "error": error,
        }

    async def send_message(self, session_id: str, message: str, *, dispatch: dict[str,str] | None=None) -> dict[str, Any]:
        session_id = self.validate_session_id(session_id)
        message = message.strip()
        if not message:
            raise CloudCLIError("message_required", "message must not be empty.")
        if len(message) > 20000:
            raise CloudCLIError(
                "message_too_long",
                "message must be 20000 characters or fewer.",
            )
        details=await self._assert_owned(session_id)
        settings, options = self._chat_options()
        lock = self._session_locks.setdefault(session_id, asyncio.Lock())
        async with lock:
            if dispatch is not None:
                from workbench.mcp.agent_context import check_dispatch
                history=await self.get_agent_messages(session_id,limit=100)
                context=history["dispatch_context"]
                issue=check_dispatch(dispatch,context)
                if details.get("isArchived") or history.get("archived"):
                    issue="context_archived"
                if details.get("provider")!=self.provider:
                    issue="context_provider_mismatch"
                if issue:
                    return {"ok":False,"status":issue,"session_id":session_id,"submitted":False,
                            "dispatch_context":context,"next_action":"read_exact_session_and_review_scope"}
                if dispatch["衔接"]=="handoff" and await self._is_running(session_id):
                    return {"ok":False,"status":"context_running_handoff","session_id":session_id,
                            "submitted":False,"dispatch_context":context,"next_action":"finish_current_task_before_handoff"}
                # Preserve the actual existing session model, instead of
                # silently applying the default for newly created sessions.
                active=await self._active_model(session_id)
                model=active.get("model")
                if not isinstance(model,str) or not model.strip():
                    return {"ok":False,"status":"context_model_unavailable","session_id":session_id,
                            "submitted":False,"next_action":"verify_existing_session_model"}
                if model!=settings.model:
                    settings=CodexModelSettings(model=model,effort=None)
                    options={"model":model,"permissionMode":"acceptEdits"}
            if await self._is_running(session_id):
                capabilities = await self._request(
                    "GET",
                    f"/api/providers/{self.provider}/capabilities",
                )
                if not isinstance(capabilities, dict) or not capabilities.get(
                    "supportsSteering"
                ):
                    return {
                        "ok": False,
                        "session_id": session_id,
                        "submitted": False,
                        "status": "running_unsupported",
                        "message": (
                            "The session is running and this Codex provider does "
                            "not support native in-run steering. No message was "
                            "submitted and no new session was created."
                        ),
                    }
                frame = {
                    "type": "chat.steer",
                    "sessionId": session_id,
                    "messageId": str(uuid.uuid4()),
                    "content": message,
                    # Steering an existing turn must not change its model.
                    "options": {"permissionMode": options["permissionMode"]},
                }
                submitted, error = await self._submit_chat_frame(
                    frame,
                    session_id,
                    expected_ack="chat_steer_accepted",
                )
                return {
                    "ok": submitted,
                    "session_id": session_id,
                    "submitted": submitted if not (error or {}).get("kind") == "submission_uncertain" else None,
                    "status": "steered" if submitted else "submission_unknown" if (error or {}).get("kind") == "submission_uncertain" else "not_submitted",
                    "error": error,
                }

            frame = {
                "type": "chat.send",
                "sessionId": session_id,
                "content": message,
                "options": options,
            }
            submitted, error = await self._submit_chat_frame(frame, session_id)
            return {
                "ok": submitted,
                "session_id": session_id,
                **({"task_scope":dispatch["范围"],"context_mode":dispatch["衔接"],"context_sha256":dispatch["上下文"]} if dispatch else {}),
                "model": settings.model,
                "effort": settings.effort,
                "permission_mode": "acceptEdits",
                "submitted": submitted if not (error or {}).get("kind") == "submission_uncertain" else None,
                "status": "submitted" if submitted else "submission_unknown" if (error or {}).get("kind") == "submission_uncertain" else "not_submitted",
                "error": error,
            }

    async def wait_agent_result(
        self, session_id: str, request_id: str, *, timeout_seconds: float = 20.0,
    ) -> dict[str, Any]:
        """Bounded read-only wait for one explicitly marked, submitted message.

        Never equate an idle session or an older reply with task success.
        The marker must be the first line of a user message. A later user
        message supersedes this wait. A stable idle state with a new assistant
        reply indicates conversation completion, not scientific/test success.
        No task is created, repeated, interrupted or modified.
        """
        session_id = self.validate_session_id(session_id)
        if not isinstance(request_id, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9._:-]{7,127}", request_id
        ):
            raise CloudCLIError("invalid_request_id", "Invalid tracked request_id.")
        if not isinstance(timeout_seconds, (int, float)) or isinstance(timeout_seconds, bool) or not 0 <= timeout_seconds <= 25:
            raise CloudCLIError("invalid_timeout", "timeout_seconds must be between 0 and 25.")
        marker = f"[MemoryVLA request_id={request_id}]"
        loop = asyncio.get_running_loop()
        start = loop.time()
        deadline = start + timeout_seconds
        idle_signature = None
        latest = {"ok": True, "status": "pending", "session_id": session_id,
                  "request_id": request_id, "finished": False}
        async def snapshot():
            history = await self.get_agent_messages(session_id, limit=100)
            running = await self._is_running(session_id)
            return history, running
        while True:
            # Each network snapshot is also bounded. A slow upstream cannot
            # silently extend the requested wait by its own HTTP timeout.
            remaining = deadline - loop.time()
            try:
                history, running = await asyncio.wait_for(
                    snapshot(), timeout=max(0.1, remaining) if timeout_seconds else 2.0
                )
            except asyncio.TimeoutError:
                latest["status"] = "timeout"
                break
            messages = history["messages"]
            matches = [
                i for i, m in enumerate(messages)
                if m.get("role") == "user" and isinstance(m.get("content"), str)
                and m["content"].split("\n", 1)[0] == marker
            ]
            latest["running"] = running
            latest["history_total"] = history.get("total")
            latest["history_visible"] = len(messages)
            if len(matches) > 1:
                return {**latest, "ok": False, "status": "ambiguous_request"}
            if not matches:
                latest["status"] = "request_not_visible"
                latest["observation"] = "empty_history" if not messages else "marker_not_in_visible_page"
                idle_signature = None
            else:
                index = matches[0]
                message_id = messages[index].get("id")
                tail = messages[index + 1:]
                latest["user_message_id"] = message_id
                if any(m.get("role") == "user" for m in tail):
                    return {**latest, "ok": False, "status": "superseded"}
                replies = [m for m in tail if m.get("role") == "assistant"
                           and m.get("kind") == "text" and isinstance(m.get("content"), str)
                           and m["content"].strip()]
                if replies:
                    latest["latest_reply"] = replies[-1]["content"]
                    latest["reply_id"] = replies[-1].get("id")
                latest["status"] = "running" if running else "awaiting_final_reply"
                # Require the final visible event to be assistant text: a
                # trailing tool call or partial transcript is not final proof.
                final_text = bool(replies and tail and tail[-1] == replies[-1])
                signature = (message_id, latest.get("reply_id"), history.get("total"))
                if not running and final_text and message_id and latest.get("reply_id"):
                    if signature == idle_signature:
                        return {**latest, "status": "finished", "finished": True,
                                "completion_evidence": "tracked_user_message_and_stable_idle_reply",
                                "task_success": None, "elapsed_seconds": round(loop.time()-start, 3)}
                    idle_signature = signature
                else:
                    idle_signature = None
            remaining = deadline - loop.time()
            if remaining <= 0 or timeout_seconds == 0:
                break
            await asyncio.sleep(min(1.0, remaining))
        return {**latest, "finished": False, "elapsed_seconds": round(loop.time()-start, 3),
                "retry_safe": True}

    async def stop_agent(self, session_id: str) -> dict[str, Any]:
        session_id = self.validate_session_id(session_id)
        await self._assert_owned(session_id)
        lock = self._session_locks.setdefault(session_id, asyncio.Lock())
        async with lock:
            if not await self._is_running(session_id):
                return {
                    "ok": True,
                    "session_id": session_id,
                    "stopped": False,
                    "status": "not_running",
                }
            websocket = await self._connect_chat()
            try:
                await websocket.send(
                    json.dumps(
                        {"type": "chat.abort", "sessionId": session_id},
                        separators=(",", ":"),
                    )
                )
                deadline = asyncio.get_running_loop().time() + 5.0
                terminal: dict[str, Any] | None = None
                while asyncio.get_running_loop().time() < deadline:
                    remaining = deadline - asyncio.get_running_loop().time()
                    try:
                        event = await asyncio.wait_for(
                            self._receive_json(websocket),
                            timeout=max(0.05, remaining),
                        )
                    except asyncio.TimeoutError:
                        break
                    if event.get("sessionId") not in {None, session_id}:
                        continue
                    if event.get("kind") == "protocol_error":
                        return {
                            "ok": False,
                            "session_id": session_id,
                            "stopped": False,
                            "status": "not_stopped",
                            "error": event,
                        }
                    if event.get("kind") == "complete":
                        terminal = event
                        break
                running = await self._is_running(session_id)
                stopped = not running
                return {
                    "ok": stopped,
                    "session_id": session_id,
                    "stopped": stopped,
                    "status": "stopped" if stopped else "not_stopped",
                    "aborted": (
                        terminal.get("aborted") if isinstance(terminal, dict) else None
                    ),
                    "error": (
                        None
                        if stopped
                        else {
                            "kind": "protocol_error",
                            "code": "ABORT_UNCONFIRMED",
                            "sessionId": session_id,
                        }
                    ),
                }
            finally:
                try:
                    await websocket.close()
                except Exception:
                    pass
