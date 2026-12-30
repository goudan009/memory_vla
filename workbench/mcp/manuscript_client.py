"""Loopback-only client for the Workbench shared manuscript API.

The Workbench endpoint remains the sole storage owner. This module only sends
bounded requests and verifies reads after accepted writes.
"""
from __future__ import annotations

import ipaddress
import json
from typing import Any
from urllib.parse import urlencode, urlsplit

import httpx

from .workbench_client import WorkbenchError


ROUTE = "/api/paper-manuscripts"
MAX_RESPONSE_BYTES = 2 * 1024 * 1024
MAX_REQUEST_BYTES = 768 * 1024


def _base_url(base_url: str) -> str:
    try:
        parsed = urlsplit(base_url)
        host = parsed.hostname
        port = parsed.port
    except (TypeError, ValueError) as exc:
        raise WorkbenchError("manuscript_unavailable", "Workbench URL is invalid.") from exc
    loopback = host == "localhost"
    if not loopback and host:
        try:
            loopback = ipaddress.ip_address(host).is_loopback
        except ValueError:
            loopback = False
    if (
        parsed.scheme not in ("http", "https")
        or not loopback
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in ("", "/")
        or parsed.query
        or parsed.fragment
        or (port is not None and not 1 <= port <= 65535)
    ):
        raise WorkbenchError(
            "manuscript_unavailable",
            "Shared manuscripts require a loopback Workbench endpoint.",
        )
    return f"{parsed.scheme}://{parsed.netloc}"


def _get_params(params: dict[str, Any] | None) -> dict[str, str]:
    if not params:
        return {}
    out: dict[str, str] = {}
    for key, value in params.items():
        if value is None:
            continue
        if key in ("section", "section_path"):
            if isinstance(value, str):
                out[key] = value
            elif isinstance(value, (list, tuple)):
                out[key] = json.dumps(list(value), ensure_ascii=False, separators=(",", ":"))
            else:
                raise WorkbenchError("invalid_manuscript_request", "section must be a path list.")
        elif isinstance(value, bool):
            out[key] = "true" if value else "false"
        else:
            out[key] = str(value)
    return out


def _decode_response(response: httpx.Response) -> dict[str, Any]:
    if response.status_code >= 400:
        try:
            payload = response.json()
        except ValueError:
            payload = None
        message = (
            str(payload.get("error") or payload.get("message"))
            if isinstance(payload, dict)
            else f"Workbench returned HTTP {response.status_code}."
        )
        if response.status_code == 409:
            code = "manuscript_conflict"
        elif response.status_code == 400:
            code = "invalid_manuscript_request"
        elif response.status_code == 403:
            code = "manuscript_forbidden"
        elif response.status_code == 404:
            code = "manuscript_not_found"
        else:
            code = "manuscript_unavailable"
        raise WorkbenchError(code, message, status=response.status_code)
    content_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if content_type != "application/json":
        raise WorkbenchError(
            "manuscript_invalid_response",
            "Workbench returned a non-JSON manuscript response.",
            status=response.status_code,
        )
    if len(response.content) > MAX_RESPONSE_BYTES:
        raise WorkbenchError(
            "manuscript_response_too_large",
            "Workbench manuscript response exceeded the bounded page.",
            status=response.status_code,
        )
    try:
        value = response.json()
    except ValueError as exc:
        raise WorkbenchError(
            "manuscript_invalid_response",
            "Workbench returned invalid manuscript JSON.",
            status=response.status_code,
        ) from exc
    if not isinstance(value, dict):
        raise WorkbenchError(
            "manuscript_invalid_response",
            "Workbench manuscript response must be a JSON object.",
            status=response.status_code,
        )
    return value


async def _request(
    base_url: str,
    method: str,
    path: str,
    *,
    params: dict[str, Any] | None = None,
    payload: dict[str, Any] | None = None,
    intent: str | None = None,
) -> dict[str, Any]:
    base = _base_url(base_url)
    if method not in ("GET", "POST"):
        raise WorkbenchError("invalid_manuscript_request", "Unsupported manuscript method.")
    if path != ROUTE and not path.startswith(ROUTE + "/"):
        raise WorkbenchError("invalid_manuscript_request", "Invalid manuscript route.")
    query = _get_params(params)
    if method == "POST":
        if payload is None or not intent:
            raise WorkbenchError(
                "invalid_manuscript_request",
                "Manuscript writes require a JSON payload and intent.",
            )
        try:
            body = json.dumps(
                payload,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise WorkbenchError(
                "invalid_manuscript_request",
                "Manuscript write payload is not JSON.",
            ) from exc
        if not 1 <= len(body) <= MAX_REQUEST_BYTES:
            raise WorkbenchError(
                "invalid_manuscript_request",
                "Manuscript write payload exceeds the request limit.",
            )
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Accept-Encoding": "identity",
            "X-MemoryVLA-Paper-Intent": intent,
        }
    else:
        body = None
        headers = {"Accept": "application/json", "Accept-Encoding": "identity"}
    url = base + path
    if query:
        url += "?" + urlencode(query)
    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(30, connect=5),
            trust_env=False,
            follow_redirects=False,
        ) as client:
            response = await client.request(
                method,
                url,
                content=body,
                headers=headers,
            )
    except httpx.HTTPError as exc:
        # Writes are never retried here. The caller keeps the request_id so
        # an uncertain result can be reconciled against the ledger.
        code = "manuscript_unconfirmed" if method == "POST" else "manuscript_unavailable"
        raise WorkbenchError(
            code,
            f"Workbench manuscript request failed: {type(exc).__name__}",
        ) from None
    return _decode_response(response)


async def list_manuscripts(base_url: str) -> dict[str, Any]:
    return await _request(base_url, "GET", ROUTE)


async def get_manuscript(
    base_url: str,
    paper_id: str,
    section: list[str] | None = None,
) -> dict[str, Any]:
    return await _request(
        base_url,
        "GET",
        ROUTE + "/content",
        params={"paper_id": paper_id, "section": section},
    )


async def get_manuscript_history(
    base_url: str,
    paper_id: str,
    section: list[str] | None = None,
    offset: int = 0,
    limit: int = 30,
    include_text: bool = False,
) -> dict[str, Any]:
    return await _request(
        base_url,
        "GET",
        ROUTE + "/history",
        params={
            "paper_id": paper_id,
            "section_path": section,
            "offset": offset,
            "limit": limit,
            "include_text": include_text,
        },
    )


async def create_manuscript(
    base_url: str, request_payload: dict[str, Any], *, preview: bool,
) -> dict[str, Any]:
    result = await _request(base_url, "POST", ROUTE + "/create",
                            payload=request_payload, intent="manuscript-create")
    if preview or result.get("status") != "created":
        return result
    readback = await get_manuscript(base_url, request_payload["paper_id"])
    verified = (
        readback.get("paper_id") == request_payload["paper_id"]
        and readback.get("source_kind") == "local_draft"
        and readback.get("frozen") is False
        and readback.get("title") == request_payload["title"].strip()
        and readback.get("revision_id") == result.get("revision_id")
        and readback.get("paper_revision") == result.get("paper_revision")
        and readback.get("manuscript_sha256") == result.get("manuscript_sha256")
        and readback.get("working_sha256") == result.get("working_sha256")
    )
    if not verified:
        raise WorkbenchError("manuscript_readback_mismatch",
                             "Created manuscript could not be verified by readback.")
    result["readback"] = {"verified": True,
                          "working_sha256": readback["working_sha256"],
                          "source": ROUTE + "/content"}
    return result


async def update_manuscript(
    base_url: str,
    request_payload: dict[str, Any],
    *,
    preview: bool,
) -> dict[str, Any]:
    result = await _request(
        base_url,
        "POST",
        ROUTE + "/update",
        payload=request_payload,
        intent="manuscript-update",
    )
    if preview or result.get("status") != "committed":
        return result
    readback = await get_manuscript(base_url, request_payload["paper_id"])
    section_path = result.get("section_path")
    section = None
    if isinstance(section_path, list):
        for chapter in readback.get("chapters", []):
            if chapter.get("path") == section_path:
                section = chapter
                break
    verified = (
        readback.get("paper_id") == request_payload["paper_id"]
        and readback.get("working_sha256") == result.get("working_sha256")
        and section is not None
        and section.get("sha256") == result.get("after_sha256")
    )
    result["readback"] = {
        **(result.get("readback") if isinstance(result.get("readback"), dict) else {}),
        "verified": verified,
        "working_sha256": readback.get("working_sha256"),
        "section_sha256": section.get("sha256") if section else None,
        "source": ROUTE + "/content",
    }
    if not verified:
        raise WorkbenchError(
            "manuscript_readback_mismatch",
            "Committed manuscript write could not be verified by readback.",
        )
    return result


async def write_comment(
    base_url: str,
    request_payload: dict[str, Any],
) -> dict[str, Any]:
    result = await _request(
        base_url,
        "POST",
        ROUTE + "/comments",
        payload=request_payload,
        intent="manuscript-comments",
    )
    readback = await get_manuscript(
        base_url,
        request_payload["paper_id"],
        request_payload.get("section_path"),
    )
    action = request_payload.get("action", "create")
    comment_id = (
        result.get("comment", {}).get("comment_id")
        if isinstance(result.get("comment"), dict)
        else request_payload.get("comment_id")
    )
    comments = readback.get("comments", [])
    matched = next(
        (
            item
            for item in comments
            if isinstance(item, dict) and item.get("comment_id") == comment_id
        ),
        None,
    )
    found = isinstance(matched, dict)
    verified = (
        readback.get("paper_id") == request_payload["paper_id"]
        and (not found if action == "delete" else (
            found
            and matched.get("body") == request_payload.get("body")
            and matched.get("anchor_quote") == request_payload.get("anchor_quote")
        ))
    )
    result["readback"] = {
        "verified": verified,
        "comment_id": comment_id,
        "comments_on_section": len(comments),
        "source": ROUTE + "/content",
    }
    if not verified:
        raise WorkbenchError(
            "manuscript_readback_mismatch",
            "Accepted manuscript comment write could not be verified by readback.",
        )
    return result
