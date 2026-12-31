"""Read or preview/commit the display overlay through one fixed Workbench endpoint."""
import re

import httpx

from workbench.experiments.display_archive import ROUTE, parse
from .workbench_client import WorkbenchError


async def listing(workbench, offset, limit):
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 100:
        raise WorkbenchError("invalid_request", "offset >= 0 and 1 <= limit <= 100 required")
    result = await workbench._request(ROUTE)
    if (not isinstance(result, dict) or not isinstance(result.get("entries"), list)
            or result.get("total") != len(result["entries"])):
        raise WorkbenchError("invalid_response", "Invalid display archive listing")
    return dict(ok=True, status="ok", total=result["total"], offset=offset,
                entries=result["entries"][offset:offset+limit])


def prepare(operation, params, preview, token):
    if (operation not in ("display_archive", "display_unarchive") or not isinstance(params, dict)
            or set(params) - {"job_ids", "reason"} or type(preview) is not bool):
        raise WorkbenchError("invalid_request", "Only explicit job_ids and an archive reason are accepted")
    try:
        op, ids, reason = parse(dict(params, operation=operation.removeprefix("display_")))
    except ValueError as exc:
        raise WorkbenchError("invalid_request", str(exc)) from exc
    payload = dict(operation=op, job_ids=ids, reason=reason, preview=preview)
    if not preview:
        if not isinstance(token, str) or not re.fullmatch(r"[a-f0-9]{64}", token):
            raise WorkbenchError("preview_required", "Obtain a matching preview_sha256 before submitting")
        payload["preview_sha256"] = token
    return payload


async def call(workbench, payload):
    preview = payload["preview"]
    try:
        async with httpx.AsyncClient(base_url=workbench.base_url, timeout=workbench.timeout,
                                     trust_env=False, follow_redirects=False) as client:
            response = await client.post(ROUTE, json=payload)
        if response.status_code == 409:
            raise WorkbenchError("preview_mismatch", "State or request changed; preview again")
        if 400 <= response.status_code < 500:
            raise WorkbenchError("native_rejected", f"Display archive returned HTTP {response.status_code}")
        response.raise_for_status()
        result = response.json()
        if (not isinstance(result, dict) or result.get("operation") != payload["operation"]
                or not isinstance(result.get("changed"), list) or not isinstance(result.get("skipped"), dict)
                or (preview and (result.get("preview") is not True
                                 or not re.fullmatch(r"[0-9a-f]{64}", str(result.get("preview_sha256")))))
                or (not preview and (type(result.get("total")) is not int or result.get("preview")))):
            raise ValueError("invalid archive receipt")
    except (httpx.HTTPError, ValueError) as exc:
        raise WorkbenchError("workbench_unavailable" if preview else "submission_unknown",
                             "Display archive receipt unavailable; list before retrying") from exc
    return dict(result, ok=True, status="preview" if preview else "applied")
