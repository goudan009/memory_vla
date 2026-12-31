"""Fixed-repository GitHub Issue and comment access with a protected service credential.

No caller-controlled endpoint or command is accepted. Dedicated credentials
are read only by this service and sent only to GitHub's fixed HTTPS API.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import threading

import httpx

from .workbench_client import WorkbenchError

REPO = "goudan009/memory_vla"
ENDPOINT = f"repos/{REPO}/issues"
MAX_BODY = 60 * 1024
_change_lock = threading.Lock()


def normalize(request):
    if not isinstance(request, dict) or set(request) - {"op", "title", "body"}:
        raise WorkbenchError("invalid_github_issue", "Only op=create, title and body are accepted.")
    if request.get("op") != "create":
        raise WorkbenchError("invalid_github_issue", "Explicit op=create is required.")
    title, body = request.get("title"), request.get("body", "")
    if (not isinstance(title, str) or not title.strip() or len(title) > 256
            or any(ord(c) < 32 or ord(c) == 127 for c in title)):
        raise WorkbenchError("invalid_github_issue", "Issue title must be a single nonempty line (max 256 characters).")
    if (not isinstance(body, str) or "\x00" in body
            or len(body.encode("utf-8")) > MAX_BODY):
        raise WorkbenchError("invalid_github_issue", "Issue body must be Markdown text (max 60 KiB).")
    return {"title": title.strip(), "body": body}


def _digest(payload):
    data = json.dumps({"op":"create", "repository":REPO, **payload},
                      ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _read_token():
    configured = os.environ.get("MEMORY_VLA_GITHUB_ISSUES_TOKEN_FILE")
    path = Path(configured) if configured else Path.home()/".config"/"memory-vla-mcp"/"github-issues.token"
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        if configured:
            raise WorkbenchError("github_auth_or_permission", "Configured GitHub Issues token file is missing.") from None
        # Reuse an existing service GitHub credential if present; never print it.
        value = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
        return _validate_token(value) if value else None
    except OSError:
        raise WorkbenchError("github_auth_or_permission", "GitHub Issues token file cannot be opened safely.") from None
    try:
        st = os.fstat(fd)
        if (not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid()
                or st.st_mode & 0o077 or st.st_nlink != 1 or not 0 < st.st_size <= 4096):
            raise WorkbenchError("github_auth_or_permission", "GitHub Issues token file must be a private regular file owned by the service account.")
        with os.fdopen(fd, "rb", closefd=False) as handle:
            raw = handle.read(4097)
        if len(raw) > 4096:
            raise WorkbenchError("github_auth_or_permission", "GitHub Issues credential is invalid.")
        try:
            return _validate_token(raw.decode("ascii").strip())
        except UnicodeError:
            raise WorkbenchError("github_auth_or_permission", "GitHub Issues credential is invalid.") from None
    finally:
        os.close(fd)


def _validate_token(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_]{8,4096}", value):
        raise WorkbenchError("github_auth_or_permission", "GitHub Issues credential is invalid.")
    return value


def _status_error(method, status):
    if method != "GET" and status not in (400, 401, 403, 404, 410, 422, 429, 451):
        raise WorkbenchError("submission_unknown", "GitHub write was not confirmed; inspect the repository and request receipt before retrying.", status=status)
    code = "github_auth_or_permission" if status in (401,403,404) or (method=="GET" and status is None) else "github_request_rejected"
    raise WorkbenchError(code, "GitHub authentication, permission or request validation failed.", status=status)


def _rest_api(method, endpoint, payload, token):
    # _api validated the endpoint before any credential is read. No redirects
    # or environment proxies; the authorization header never leaves GitHub.
    try:
        headers = {"Authorization":f"Bearer {token}", "Accept":"application/vnd.github+json",
                   "X-GitHub-Api-Version":"2022-11-28"}
        with httpx.Client(timeout=20, trust_env=False, follow_redirects=False) as client:
            response = client.request(method, "https://api.github.com/" + endpoint,
                                      headers=headers, **({"json":payload} if payload is not None else {}))
    except (httpx.HTTPError, OSError, UnicodeError):
        code = "submission_unknown" if method != "GET" else "github_unavailable"
        raise WorkbenchError(code, "GitHub request could not be confirmed; do not automatically retry a write.") from None
    expected = 201 if method=="POST" else 200
    if response.status_code != expected:
        _status_error(method, response.status_code)
    try:
        value = response.json()
        if not isinstance(value, _response_type(endpoint)):
            raise ValueError
    except (ValueError, TypeError):
        code = "submission_unknown" if method != "GET" else "github_unavailable"
        raise WorkbenchError(code, "GitHub did not return a valid response; never automatically retry a write.") from None
    return value


def _github_cli():
    """Resolve gh in PATH or a trusted same-user standard installation."""
    found = shutil.which("gh")
    if found:
        return found
    home = Path.home()
    candidate = home / ".local" / "bin" / "gh"
    try:
        resolved = candidate.resolve(strict=True)
        # Only the fixed standard user install is considered. Require secured
        # installation directories and executable, never a caller path.
        anchor = home.resolve(strict=True)
        trusted_paths = [home, home/".local", candidate.parent, resolved]
        if resolved.is_relative_to(anchor):
            trusted_paths.extend(p for p in resolved.parents if p.is_relative_to(anchor))
        else:
            trusted_paths.extend(resolved.parents)
        for path in trusted_paths:
            info = path.stat()
            if info.st_uid not in (0, os.getuid()) or info.st_mode & 0o022:
                raise OSError("untrusted GitHub CLI installation")
        if not stat.S_ISREG(resolved.stat().st_mode) or not os.access(resolved, os.X_OK):
            raise OSError("GitHub CLI is not executable")
        return str(resolved)
    except (OSError, RuntimeError):
        raise WorkbenchError("github_auth_or_permission",
            "No trusted GitHub CLI or Issues credential is configured.") from None


def _response_type(endpoint):
    return list if "/comments?" in endpoint else dict


def _api(method, endpoint, payload=None):
    # Only positive decimal identifiers and internally built pagination.
    prefix = re.escape(ENDPOINT)
    issue = re.fullmatch(prefix + r"/[1-9][0-9]*", endpoint)
    comment = re.fullmatch(prefix + r"/comments/[1-9][0-9]*", endpoint)
    collection = prefix + r"/[1-9][0-9]*/comments"
    if method == "GET" and payload is None:
        allowed = (endpoint in ("user", f"repos/{REPO}") or issue or comment or
                   re.fullmatch(collection + r"\?per_page=([1-9]|10)&page=[1-9][0-9]*", endpoint))
    elif method == "POST" and isinstance(payload, dict):
        allowed = (endpoint == ENDPOINT and set(payload) == {"title", "body"} or
                   re.fullmatch(collection, endpoint) and set(payload) == {"body"})
    else:
        allowed = (method == "PATCH" and (issue or comment)
                   and isinstance(payload, dict) and set(payload) == {"body"})
    if not allowed:
        raise WorkbenchError("invalid_github_issue", "Unregistered GitHub operation.")
    token = _read_token()
    if token is not None:
        return _rest_api(method, endpoint, payload, token)
    command = [_github_cli(), "api", "--hostname", "github.com", "--method", method,
               "-H", "Accept: application/vnd.github+json", endpoint]
    kwargs = {}
    if payload is not None:
        command += ["--input", "-"]
        kwargs["input"] = json.dumps(payload, ensure_ascii=False)
    else:
        kwargs["stdin"] = subprocess.DEVNULL
    env = dict(os.environ, GH_PROMPT_DISABLED="1", GH_NO_UPDATE_NOTIFIER="1",
               GH_NO_EXTENSION_UPDATE_NOTIFIER="1", GIT_TERMINAL_PROMPT="0")
    env.pop("GH_DEBUG", None)
    try:
        result = subprocess.run(command, **kwargs, env=env, capture_output=True,
                                text=True, encoding="utf-8", timeout=20, check=False)
    except FileNotFoundError:
        raise WorkbenchError("github_auth_or_permission", "No GitHub Issues credential is configured. Configure the private service token file or an authenticated GitHub CLI.") from None
    except (OSError, subprocess.TimeoutExpired, UnicodeError):
        code = "submission_unknown" if method != "GET" else "github_unavailable"
        raise WorkbenchError(code, "GitHub request could not be confirmed; do not automatically retry a write.") from None
    if result.returncode:
        # Only parse the HTTP status. Never return CLI stdout/stderr or credentials.
        match = re.search(r"\(HTTP (\d{3})\)", result.stderr)
        status = int(match.group(1)) if match else None
        _status_error(method, status)
    try:
        data = json.loads(result.stdout)
        if not isinstance(data, _response_type(endpoint)):
            raise ValueError
    except (ValueError, TypeError):
        code = "submission_unknown" if method != "GET" else "github_unavailable"
        raise WorkbenchError(code, "GitHub did not return a valid response; never automatically retry a write.") from None
    return data


def _check_access():
    # Reading a public repository alone cannot establish authentication.
    user = _api("GET", "user")
    repo = _api("GET", f"repos/{REPO}")
    if not isinstance(user.get("login"), str) or not user["login"]:
        raise WorkbenchError("github_auth_or_permission", "GitHub CLI authentication is unavailable.")
    if repo.get("full_name") != REPO or repo.get("has_issues") is not True or repo.get("archived") is True:
        raise WorkbenchError("github_request_rejected", "The fixed repository is unavailable, archived or has Issues disabled.")
    return {"authenticated":True, "issues_enabled":True,
            "visibility":("private" if repo.get("private") is True else
                          "public" if repo.get("private") is False else "unknown"),
            "write_permission":"not_proven_by_read_only_check"}


def _positive(value):
    if type(value) is not int or not 0 < value < 2**63:
        raise WorkbenchError("invalid_github_issue", "Expected a positive integer ID or page.")
    return value


def _issue(number):
    row = _api("GET", f"{ENDPOINT}/{number}")
    if row.get("number") != number or "pull_request" in row or (
            row.get("repository_url") != f"https://api.github.com/repos/{REPO}"
            or row.get("html_url") != f"https://github.com/{REPO}/issues/{number}"):
        raise WorkbenchError("invalid_github_issue", "Expected an Issue in the fixed repository.")
    return row


def _content(row):
    return {"author": (row.get("user") or {}).get("login"), "body": row.get("body") or "",
            "url": row.get("html_url"), "created_at": row.get("created_at"),
            "updated_at": row.get("updated_at")}


def _comment(row, number, ident):
    if (type(ident) is not int or ident <= 0 or row.get("id") != ident
            or row.get("issue_url") != f"https://api.github.com/{ENDPOINT}/{number}"):
        raise WorkbenchError("invalid_github_issue", "Comment does not belong to this Issue.")
    return {"comment_id": ident, **_content(row)}


def read(request):
    if set(request) - {"op", "number", "page", "per_page"} or request.get("op") != "read":
        raise WorkbenchError("invalid_github_issue", "Expected read, number and optional page/per_page.")
    number = _positive(request.get("number"))
    page = _positive(request.get("page", 1))
    size = _positive(request.get("per_page", 5))
    if size > 10:
        raise WorkbenchError("invalid_github_issue", "per_page must be 1..10.")
    row = _issue(number)
    rows = _api("GET", f"{ENDPOINT}/{number}/comments?per_page={size}&page={page}")
    return {"ok": True, "repository": REPO,
            "issue": {"number": number, "title": row["title"], "state": row["state"], **_content(row)},
            "comments": [_comment(item, number, item.get("id")) for item in rows],
            "page": page, "per_page": size, "total_comments": row["comments"],
            "next_page": page + 1 if page * size < row["comments"] else None}


def _change(request):
    op = request["op"]
    keys = {"op", "number", "body"}
    if op == "edit_comment":
        keys.add("comment_id")
    if set(request) != keys:
        raise WorkbenchError("invalid_github_issue", "Incorrect fields for this Issue operation.")
    number = _positive(request["number"])
    body = request["body"]
    if not isinstance(body, str) or not body.strip() or "\x00" in body or len(body.encode()) > MAX_BODY:
        raise WorkbenchError("invalid_github_issue", "Expected nonempty Markdown up to 60 KiB.")
    if op == "edit_comment":
        ident = _positive(request["comment_id"])
    issue = _issue(number)
    path = f"{ENDPOINT}/{number}"
    current = None
    if op == "edit":
        current = _content(issue)
    elif op == "edit_comment":
        path = f"{ENDPOINT}/comments/{ident}"
        current = _comment(_api("GET", path), number, ident)
        if not current["author"] or current["author"] != _api("GET", "user").get("login"):
            raise WorkbenchError("github_auth_or_permission", "Only own comments can be edited.")
    else:
        path += "/comments"
    snapshot = {"repository": REPO, "request": request, "current": current}
    digest = hashlib.sha256(json.dumps(snapshot, sort_keys=True).encode()).hexdigest()
    return path, {**snapshot, "ok": True, "status": "preview", "preview_sha256": digest,
                  "requires_explicit_submission": True}


def _write_change(request, digest):
    path, preview = _change(request)
    if preview["preview_sha256"] != digest:
        raise WorkbenchError("preview_mismatch", "Request or original content changed. Preview again.")
    op = request["op"]
    number = request["number"]
    method = "POST" if op == "comment" else "PATCH"
    row = _api(method, path, {"body": request["body"]})
    result = {"op": op, "number": number, "automatic_retry": False}
    try:
        if op == "edit":
            if _identity(row)["number"] != number:
                raise WorkbenchError("submission_unknown", "Unexpected Issue in response.")
            check = _content(_issue(number))
        else:
            ident = request.get("comment_id", row.get("id"))
            _comment(row, number, ident)
            result["comment_id"] = ident
            check = _comment(_api("GET", f"{ENDPOINT}/comments/{ident}"), number, ident)
        result["url"] = check["url"]
        verified = check["body"] == request["body"]
    except WorkbenchError:
        verified = False
    return {**result, "ok": verified, "readback_verified": verified,
            "status": "verified" if verified else "write_unverified"}


def prepare(request):
    if isinstance(request, dict):
        if request.get("op") == "read":
            return read(request)
        if request.get("op") in ("edit", "comment", "edit_comment"):
            return _change(request)[1]
    payload = normalize(request)
    access = _check_access()
    return {"ok":True, "status":"preview", "repository":REPO, "request":payload,
            "preview_sha256":_digest(payload), "access":access,
            "requires_explicit_submission":True, "created":False}


def _identity(row):
    number = row.get("number")
    if (type(number) is not int or number <= 0 or "pull_request" in row
            or row.get("html_url") != f"https://github.com/{REPO}/issues/{number}"
            or row.get("repository_url") != f"https://api.github.com/repos/{REPO}"):
        raise WorkbenchError("submission_unknown", "GitHub returned an unexpected Issue identity; inspect the repository before retrying.")
    return {"number":number, "url":row["html_url"]}


def execute(request, preview_sha256):
    if isinstance(request, dict) and request.get("op") in ("edit", "comment", "edit_comment"):
        with _change_lock:
            return _write_change(request, preview_sha256)
    payload = normalize(request)
    if preview_sha256 != _digest(payload):
        raise WorkbenchError("preview_mismatch", "Issue title or body changed; preview again.")
    _check_access()
    row = _api("POST", ENDPOINT, payload)
    identity = _identity(row)
    # POST has been accepted; return known identity even if readback fails.
    try:
        check = _api("GET", f"{ENDPOINT}/{identity['number']}")
        verified = (_identity(check) == identity and check.get("title") == payload["title"]
                    and (check.get("body") or "") == payload["body"])
    except WorkbenchError:
        verified = False
    return {"ok":verified, "status":"created" if verified else "created_unverified",
            "repository":REPO, "issue":identity, "created":True, "readback_verified":verified,
            "automatic_retry":False}
