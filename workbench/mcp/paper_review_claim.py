"""Exact one-time paper review grant redemption for the existing MCP tool.

No enumeration, arbitrary URL/path, request-ledger record or retry. The
capability is held only long enough to send it to the native loopback endpoint.
"""
from __future__ import annotations

import json
import re

import httpx

from .workbench_client import WorkbenchError

SECTION = "paper_review_handoff"
JOB_MARKER = "paper-review-handoff"
ORIGINS = frozenset(("http://127.0.0.1:8765", "http://[::1]:8765"))
CLAIM_PATH = "/api/paper-review-handoff/claim"
SCHEMA = "memoryvla.paper-review.handoff.v1"
MAX_RESPONSE_BYTES = 128 * 1024
_READ_TOKEN = re.compile(r"pra_[A-Za-z0-9_-]{43}")
_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
_SHA = re.compile(r"[a-f0-9]{40}")


def _unconfirmed():
    return WorkbenchError(
        "paper_claim_unconfirmed",
        "Paper review read was not confirmed. Do not retry this code; ask the author for a fresh one if needed.",
    )


def _valid_packet(packet):
    if not isinstance(packet, dict) or packet.get("schema") != SCHEMA:
        return False
    if set(packet) - {"schema", "paper_id", "base_revision", "comparison", "comments"}:
        return False
    revision = packet.get("base_revision")
    comments = packet.get("comments")
    return (
        isinstance(packet.get("paper_id"), str)
        and _ID.fullmatch(packet["paper_id"]) is not None
        and isinstance(revision, dict)
        and isinstance(revision.get("id"), str)
        and _ID.fullmatch(revision["id"]) is not None
        and isinstance(revision.get("sha"), str)
        and _SHA.fullmatch(revision["sha"]) is not None
        and isinstance(comments, list)
        and bool(comments)
        and all(isinstance(row, dict) for row in comments)
    )


async def redeem(base_url, job_id, episode_key, field, offset, limit):
    """Consume an author-issued read code. No non-loopback transport is allowed."""
    if (
        job_id != JOB_MARKER
        or episode_key is not None
        or type(offset) is not int
        or offset != 0
        or type(limit) is not int
        or limit not in (30, 50)
        or not isinstance(field, str)
        or _READ_TOKEN.fullmatch(field) is None
    ):
        raise WorkbenchError(
            "invalid_paper_claim",
            "Use the documented paper review selector and one exact one-time read code.",
        )
    if base_url not in ORIGINS:
        raise WorkbenchError(
            "paper_claim_unavailable", "Paper review read requires the native loopback workbench."
        )
    try:
        async with httpx.AsyncClient(
            base_url=base_url,
            timeout=httpx.Timeout(10, connect=2.5),
            trust_env=False,
            follow_redirects=False,
        ) as client:
            async with client.stream(
                "POST",
                CLAIM_PATH,
                headers={
                    "Authorization": "Bearer " + field,
                    "X-MemoryVLA-Paper-Intent": "handoff-claim",
                    "Accept": "application/json",
                    "Accept-Encoding": "identity",
                },
                json={},
            ) as response:
                if response.status_code == 404:
                    # Do not distinguish invalid, expired, revoked, spent or
                    # unavailable grants, or display the backend's error text.
                    raise WorkbenchError(
                        "paper_claim_unavailable",
                        "Paper review code is unavailable, expired, revoked or already used.",
                    )
                if response.status_code != 200:
                    raise _unconfirmed()
                content_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
                encoding = response.headers.get("content-encoding", "identity").strip().lower()
                if content_type != "application/json" or encoding != "identity":
                    raise _unconfirmed()
                data = bytearray()
                async for chunk in response.aiter_raw():
                    if len(data) + len(chunk) > MAX_RESPONSE_BYTES:
                        raise _unconfirmed()
                    data.extend(chunk)
        if field.encode("ascii") in data:
            raise _unconfirmed()
        envelope = json.loads(data.decode("utf-8"))
        if field in json.dumps(envelope, ensure_ascii=False):
            raise _unconfirmed()
    except (httpx.HTTPError, RecursionError, ValueError):
        # The response can be lost after atomic consumption. Never retry or
        # include raw exception text, request headers or response fragments.
        raise _unconfirmed() from None
    if (
        not isinstance(envelope, dict)
        or set(envelope) != {"state", "handoff"}
        or envelope.get("state") != "claimed"
        or not _valid_packet(envelope["handoff"])
    ):
        raise _unconfirmed()
    return dict(ok=True, status="claimed", handoff=envelope["handoff"])
