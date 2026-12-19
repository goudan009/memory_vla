"""Opt-in, one-use sharing of selected frozen-manuscript review comments.

This is not an editor, browser identity or shared inbox. The caller explicitly
selects notes and holds independent read/revoke capabilities. Never log a
packet, code or raw exception; no capabilities appear in paths or storage.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import hmac
import ipaddress
import json
import os
from pathlib import Path
import re
import secrets
import stat
import threading
import time
from urllib.parse import urljoin, urlsplit

from workbench.paper_traceability import ID, UnknownDraft, _exact, traceability

SCHEMA = "memoryvla.paper-review.handoff.v1"
ROUTE_PREFIX = "/api/paper-review-handoff/"
ACTIONS = frozenset(("create", "claim", "revoke"))
ROUTES = frozenset(ROUTE_PREFIX + action for action in ACTIONS)
MAX_BODY = 96 * 1024  # Leave headroom for the fixed claim envelope and encoding.
MAX_NOTES = 24
TTL = 900
MAX_OPEN = 32
MAX_SCAN = 96
_CONTEXT = 80
_TOKEN = {"claim": r"pra_[A-Za-z0-9_-]{43}", "revoke": r"prv_[A-Za-z0-9_-]{43}"}
_RECORD = re.compile(r"handoff-([0-9a-f]{64})\.json")
_SCRATCH = re.compile(r"\.staging-[0-9a-f]{32}")
_STAMP = r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,3})?(?:Z|[+-]\d{2}:\d{2})"
_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_LIST = re.compile(r"^\s*(?:(\d+)[.)]|[-*+])\s+(.*)$")
_FENCE = re.compile(r"^\s*(\x60{3,}|~{3,})")
_RULE = re.compile(r"^\s*(?:-{3,}|\*{3,}|_{3,})\s*$")
_QUOTE = re.compile(r"^\s*>")
_PIPE = r"(?<!\\)\|"
_FIGURE = re.compile(
    r"^(?:图\s*([1-9]\d{0,3}[a-z]?)\s*[:：]|(?:Fig\.|Figure)\s+"
    r"([1-9]\d{0,3}[a-z]?)\s*(?:[:：]|\.(?=\s)))(?=\s*\S)", re.I)
_INLINE = re.compile(
    r"(!?)\[([^\]\n]+)\]\(([^ ()\n]+)\)|\*\*([^*\n]+)\*\*|\x60([^\x60\n]+)\x60"
    r"|\$([^$\n]+)\$|(?<!\*)\*([^*\n]+)\*(?!\*)")


class HandoffInvalid(ValueError):
    pass


class HandoffFull(ValueError):
    pass


def _shape(value, required, optional=()):
    if not isinstance(value, dict) or not set(required) <= value.keys() or value.keys() - set(required) - set(optional):
        raise HandoffInvalid
    return value


def _utf16(value):
    return value.encode("utf-16-le")


def _text(value, limit, empty=False):
    if (not isinstance(value, str) or len(value) > limit or (not empty and not value.strip())
            or re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", value)):
        raise HandoffInvalid
    try:
        if len(_utf16(value)) // 2 > limit:
            raise HandoffInvalid
    except UnicodeError:
        raise HandoffInvalid from None
    return value


def _id(value):
    if not _exact(ID, value):
        raise HandoffInvalid
    return value


def _digest(code):
    return hashlib.sha256(code.encode("ascii")).hexdigest()


def _timestamp(value):
    if not _exact(_STAMP, value):
        raise HandoffInvalid
    try:
        datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise HandoffInvalid from None
    return value


def _cells(line):
    line = re.sub(r"^\|", "", line.strip())
    line = re.sub(r"(?<!\\)\|$", "", line)
    return [x.strip().replace(r"\|", "|") for x in re.split(_PIPE, line)]


def _table(lines, i):
    return ("|" in lines[i] and i + 1 < len(lines)
            and bool(re.match(r"^\s*\|?\s*:?-{3,}", lines[i+1]))
            and all(re.fullmatch(r":?-{3,}:?", c) for c in _cells(lines[i+1])))


def _math(line):
    return line.strip() == "$$"


def _inline(source, base):
    """Conservative text projection of the reader's allowlisted inline Markdown.

    Inline TeX may have a different native MathML text run in the browser;
    a note spanning such a run is not guessed. Portable export remains available.
    """
    def replace(m):
        image, label, link, bold, code, math, italic = m.groups()
        if link:
            if re.match(r"^[\x00-\x20/\\]", link) or "\\" in link:
                return m[0]
            try:
                u = urlsplit(urljoin(base, link))
                if u.scheme != "https" or u.username or u.password:
                    return m[0]
            except ValueError:
                return m[0]
            return ("图：" if image else "") + label
        return bold if bold is not None else code if code is not None else math if math is not None else italic
    return _INLINE.sub(replace, source)


def _frozen_targets(source, base):
    """Match the reader's structural numbering, not line numbers or guesses."""
    lines = source.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    if len(lines) > 10000:
        raise HandoffInvalid
    skipped = 2  # The reader removes the first two top-level title nodes.
    heading_n = block_n = 0
    location = ("paper-opening", "稿件开头")
    blocks = {}
    index = 0
    while index < len(lines):
        at = index
        line = lines[index]
        index += 1
        if not line.strip():
            continue
        if (h := _HEADING.match(line)):
            if h[1] == "#" and skipped:
                skipped -= 1
                continue
            heading_n += 1
            location = (f"chapter-{heading_n}", h[2])
            continue
        block_n += 1
        key = f"paper-block-{block_n}"
        if _math(line) or (fence := _FENCE.match(line)):
            delim = "$$" if _math(line) else fence[1]
            while index < len(lines):
                following = lines[index].strip()
                index += 1
                if (following == "$$" if delim == "$$" else following.startswith(delim)):
                    break
            continue
        if _RULE.match(line):
            continue
        if _QUOTE.match(line):
            while index < len(lines) and _QUOTE.match(lines[index]):
                index += 1
            continue
        if _table(lines, at):
            header = _cells(line)
            index += 1
            rows = []
            while index < len(lines) and "|" in lines[index] and len(values := _cells(lines[index])) == len(header):
                rows.append(values)
                index += 1
            blocks[key] = (location, "table", header, rows)
            continue
        if (item := _LIST.match(line)):
            while (index < len(lines) and (nxt := _LIST.match(lines[index]))
                   and bool(item[1]) == bool(nxt[1])):
                index += 1
            continue
        while (index < len(lines) and lines[index].strip() and not
               (_HEADING.match(lines[index]) or _LIST.match(lines[index]) or _FENCE.match(lines[index])
                or _math(lines[index]) or _RULE.match(lines[index]) or _QUOTE.match(lines[index])
                or _table(lines, index))):
            index += 1
        blocks[key] = (location, "paragraph", _inline(" ".join(lines[at:index]), base))
    return blocks


def _figure_number(text):
    if m := _FIGURE.match(text.lstrip()):
        num = (m[1] or m[2]).lower()
        return (num, ("图 " if m[1] else "Fig. ") + num)
    return None


def _blank(text):
    return " ".join(text.split())


def _one_based(value, max_value):
    if type(value) is not int or not 1 <= value <= max_value:
        raise HandoffInvalid
    return value


def _validate_anchor(raw, kind, blocks, base):
    needed = ("heading_id", "heading", "paragraph_id", "quote", "prefix", "suffix", "start", "end")
    extra = ()
    if kind in ("table_row", "table_cell"):
        extra = ("table_row", "table_header", "table_row_label")
        if kind == "table_cell":
            extra += ("table_column",)
    elif kind == "figure_caption":
        extra = ("figure_id",)
    elif kind != "paragraph":
        raise HandoffInvalid
    a = _shape(raw, (*needed, *extra))
    target_id, heading_id = _id(a["paragraph_id"]), _id(a["heading_id"])
    heading = _text(a["heading"], 240)
    if target_id not in blocks:
        raise HandoffInvalid
    location, actual_kind, *values = blocks[target_id]
    if location != (heading_id, heading):
        raise HandoffInvalid
    if kind in ("table_row", "table_cell"):
        if actual_kind != "table":
            raise HandoffInvalid
        header, rows = values
        row = rows[_one_based(a["table_row"], len(rows)) - 1]
        labels = [_blank(_inline(c, base)) for c in row]
        wanted_header = " | ".join(_blank(_inline(c, base)) for c in header)
        if (_text(a["table_header"], 600) != wanted_header
                or _text(a["table_row_label"], 200, empty=True) != labels[0]):
            raise HandoffInvalid
        exact = labels[_one_based(a["table_column"], len(labels)) - 1] if kind == "table_cell" else " | ".join(labels)
    else:
        if actual_kind != "paragraph":
            raise HandoffInvalid
        exact = values[0]
        if kind == "figure_caption":
            known = _figure_number(exact)
            if not known or _text(a["figure_id"], 32) != known[1]:
                raise HandoffInvalid
            matches = sum(1 for _, bk, *v in blocks.values()
                          if bk == "paragraph" and (fig := _figure_number(v[0])) and fig[0] == known[0])
            if matches != 1:
                raise HandoffInvalid
    quote = _text(a["quote"], 768)
    prefix, suffix = _text(a["prefix"], _CONTEXT, empty=True), _text(a["suffix"], _CONTEXT, empty=True)
    start, end = a["start"], a["end"]
    source = _utf16(exact)
    if (type(start) is not int or type(end) is not int or not 0 <= start < end <= len(source) // 2
            or source[2*start:2*end] != _utf16(quote)
            or source[2*max(0, start-_CONTEXT):2*start] != _utf16(prefix)
            or source[2*end:2*(end+_CONTEXT)] != _utf16(suffix)):
        raise HandoffInvalid
    return dict(a)


def _zero_read(_):
    raise HandoffInvalid  # Reader and frozen draft routes must remain no-evidence.


def validate_packet(project, value):
    packet = _shape(value, ("schema", "paper_id", "base_revision", "comments"), ("comparison",))
    if packet["schema"] != SCHEMA:
        raise HandoffInvalid
    paper_id = _id(packet["paper_id"])
    base = _shape(packet["base_revision"], ("id", "sha"), ("source_url",))
    try:
        catalogue = traceability(project, _zero_read, _zero_read, view="reader")["papers"]
        paper = next(p for p in catalogue if p["paper_id"] == paper_id)
        records = {r["id"]: r for r in paper["revisions"]}
    except (StopIteration, ValueError, KeyError, OSError, TypeError):
        raise HandoffInvalid from None

    def revision(value):
        ident = _id(value["id"])
        r = records.get(ident)
        if not r or value["sha"] != r["revision"]:
            raise HandoffInvalid
        return dict(id=ident, sha=r["revision"])

    confirmed = revision(base)
    url = records[confirmed["id"]]["url"]
    if base.get("source_url") not in (None, "", url):
        raise HandoffInvalid
    try:
        draft = traceability(project, _zero_read, _zero_read, draft_id=paper_id,
                             revision_id=confirmed["id"])["manuscript"]
    except (UnknownDraft, KeyError, OSError, ValueError, TypeError):
        raise HandoffInvalid from None
    if draft["state"] != "verified_snapshot":
        raise HandoffInvalid
    blocks = _frozen_targets(draft["text"], url)
    if not isinstance(comments := packet["comments"], list) or not 1 <= len(comments) <= MAX_NOTES:
        raise HandoffInvalid
    out = dict(schema=SCHEMA, paper_id=paper_id, base_revision={**confirmed, "source_url": url}, comments=[])
    if "comparison" in packet:
        compare = _shape(packet["comparison"], ("from", "to"))
        before, after = (revision(_shape(compare[side], ("id", "sha"))) for side in ("from", "to"))
        if after != confirmed or before["id"] == after["id"] or before["sha"] == after["sha"]:
            raise HandoffInvalid
        out["comparison"] = {"from": before, "to": after}
    seen = set()
    for note in comments:
        n = _shape(note, ("comment_id", "note_updated_at", "target_type", "anchor", "body"))
        ident = _id(n["comment_id"])
        if ident in seen:
            raise HandoffInvalid
        seen.add(ident)
        out["comments"].append(dict(comment_id=ident, note_updated_at=_timestamp(n["note_updated_at"]),
                                    target_type=n["target_type"], body=_text(n["body"], 4000),
                                    anchor=_validate_anchor(n["anchor"], n["target_type"], blocks, url)))
    if len(_encode(out)) > MAX_BODY:
        raise HandoffInvalid
    return out


def _encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _entries_pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise HandoffInvalid
        out[key] = value
    return out


def _json_bytes(raw):
    return json.loads(raw.decode("utf-8", errors="strict"), object_pairs_hook=_entries_pairs,
                      parse_constant=lambda _: (_ for _ in ()).throw(HandoffInvalid()))


def _private(info):
    return info.st_uid == os.getuid() and not info.st_mode & 0o077


class HandoffStore:
    """Short-lived host-private scratch, no token lookup/list exposed via HTTP."""

    def __init__(self, root, clock=time.time, ttl=TTL, max_open=MAX_OPEN):
        self.root = Path(root)
        self.clock = clock
        self.ttl = min(TTL, ttl)
        self.max_open = min(MAX_OPEN, max_open)

    @contextmanager
    def _locked(self):
        self.root.mkdir(mode=0o700, exist_ok=True)
        directory = os.open(self.root, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            if not _private(os.fstat(directory)):
                raise OSError("paper review store not private")
            lock = os.open(".lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600,
                           dir_fd=directory)
            try:
                info = os.fstat(lock)
                if not (_private(info) and stat.S_ISREG(info.st_mode) and info.st_nlink == 1):
                    raise OSError("paper review lock not private")
                fcntl.flock(lock, fcntl.LOCK_EX)
                yield directory
            finally:
                os.close(lock)
        finally:
            os.close(directory)

    def _read(self, fd, name):
        handle = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK, dir_fd=fd)
        with os.fdopen(handle, "rb") as stream:
            st = os.fstat(stream.fileno())
            if not (_private(st) and stat.S_ISREG(st.st_mode) and st.st_nlink == 1):
                raise OSError("paper review record not private")
            if st.st_size > MAX_BODY + 512:
                raise HandoffInvalid
            return _json_bytes(stream.read(MAX_BODY + 513))

    def _cleanup(self, fd, now):
        names = os.listdir(fd)
        if len(names) > MAX_SCAN:
            raise HandoffFull
        live, dirty = {}, False
        for name in names:
            if not (_RECORD.fullmatch(name) or _SCRATCH.fullmatch(name)):
                continue
            if _SCRATCH.fullmatch(name):
                os.unlink(name, dir_fd=fd)  # Our lock means no staging writer is active.
                dirty = True
                continue
            try:
                entry = self._read(fd, name)
                if (not isinstance(entry, dict) or type(entry.get("until")) not in (int, float)
                        or not now < entry["until"] <= now + TTL + 1
                        or not _exact(r"[0-9a-f]{64}", entry.get("revoke_digest"))
                        or not isinstance(entry.get("payload"), dict)):
                    raise HandoffInvalid
                if entry["until"] > now:
                    live[name] = entry
                    continue
            except (HandoffInvalid, OSError, ValueError, RecursionError):
                pass
            os.unlink(name, dir_fd=fd)
            dirty = True
        if dirty:
            os.fsync(fd)
        return live

    def cleanup(self):
        with self._locked() as fd:
            self._cleanup(fd, self.clock())

    def create(self, packet):
        with self._locked() as fd:
            now = self.clock()
            if len(self._cleanup(fd, now)) >= self.max_open:
                raise HandoffFull
            claim, revoke = "pra_" + secrets.token_urlsafe(32), "prv_" + secrets.token_urlsafe(32)
            name = "handoff-" + _digest(claim) + ".json"
            staged = ".staging-" + secrets.token_hex(16)
            until = now + self.ttl
            encoded = _encode(dict(until=until, revoke_digest=_digest(revoke), payload=packet))
            if len(encoded) > MAX_BODY + 512:
                raise HandoffInvalid
            handle = os.open(staged, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
                             0o600, dir_fd=fd)
            try:
                with os.fdopen(handle, "wb") as stream:
                    stream.write(encoded)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.link(staged, name, src_dir_fd=fd, dst_dir_fd=fd, follow_symlinks=False)
            finally:
                os.unlink(staged, dir_fd=fd)
            os.fsync(fd)
            return dict(claim_token=claim, revoke_token=revoke, note_count=len(packet["comments"]),
                        expires_at=datetime.fromtimestamp(until, timezone.utc).isoformat().replace("+00:00", "Z"))

    def use(self, code, *, revoke=False):
        check = _TOKEN["revoke" if revoke else "claim"]
        if not _exact(check, code):
            return None
        digest = _digest(code)
        with self._locked() as fd:
            entries = self._cleanup(fd, self.clock())
            if revoke:
                filename = next((name for name, v in entries.items()
                                 if hmac.compare_digest(digest, v["revoke_digest"])), None)
            else:
                filename = "handoff-" + digest + ".json"
            if filename not in entries:
                return None
            result = {"state": "revoked"} if revoke else {"state": "claimed", "handoff": entries[filename]["payload"]}
            # A read grant can never be replayed, even if the HTTP delivery fails.
            os.unlink(filename, dir_fd=fd)
            os.fsync(fd)
            return result


_DEFAULT_LOCK = threading.Lock()
_DEFAULT = None


def default_store():
    global _DEFAULT
    with _DEFAULT_LOCK:
        if _DEFAULT is None:
            runtime = Path(os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}")
            if (not runtime.is_absolute() or not runtime.is_dir()
                    or runtime.is_symlink() or not _private(runtime.stat())):
                raise OSError("private review runtime unavailable")
            _DEFAULT = HandoffStore(runtime / "memoryvla-paper-handoff")
            threading.Thread(target=_sweep, args=(_DEFAULT,), name="paper-handoff-expiry", daemon=True).start()
        return _DEFAULT


def _sweep(store):
    while True:
        try:
            store.cleanup()
        except (OSError, ValueError, RecursionError):
            pass  # Never log paths or details; all routes fail closed on access.
        time.sleep(30)


def _unique_header(handler, name):
    headers = handler.headers.get_all(name, [])
    if len(headers) > 1:
        raise HandoffInvalid
    return headers[0] if headers else None


def _loopback(value):
    try:
        return value == "localhost" or ipaddress.ip_address(value).is_loopback
    except ValueError:
        return False


def _request_origin(handler, action):
    """Origin check for browsers, a loopback-only no-Origin claim for MCP."""
    origin, host = (_unique_header(handler, h) for h in ("Origin", "Host"))
    site = _unique_header(handler, "Sec-Fetch-Site")
    if not host or site not in (None, "same-origin"):
        return False
    try:
        if origin is None:
            u = urlsplit("http://" + host)
            return (action == "claim" and site is None
                    and u.netloc == host and not (u.username or u.password)
                    and _loopback(u.hostname or "") and _loopback(handler.client_address[0]))
        u = urlsplit(origin)
        return (u.netloc.lower() == host.lower() and not (u.username or u.password or u.path or u.query or u.fragment)
                and (u.scheme == "https" or u.scheme == "http" and _loopback(u.hostname or "")))
    except (AttributeError, ValueError, IndexError):
        return False


def handle_post(handler, project, path):
    action = path[len(ROUTE_PREFIX):]
    status, out = 400, {"error": "交接请求无效，或原文位置不能核实。可缩小原文选区或离线导出。"}
    try:
        if (handler.path != path or action not in ACTIONS or not _request_origin(handler, action)
                or _unique_header(handler, "X-MemoryVLA-Paper-Intent") != "handoff-" + action):
            handler.close_connection = True
            handler._json({"error": "只允许工作台确认的批注交接"}, 403)
            return
        media = (_unique_header(handler, "Content-Type") or "").lower().replace(" ", "")
        length = _unique_header(handler, "Content-Length")
        if (media not in ("application/json", "application/json;charset=utf-8")
                or _unique_header(handler, "Transfer-Encoding") is not None
                or _unique_header(handler, "Content-Encoding") is not None
                or not _exact(r"[0-9]{1,6}", length)
                or not 1 <= int(length) <= (MAX_BODY if action == "create" else 64)):
            raise HandoffInvalid
        payload = _json_bytes(handler.rfile.read(int(length)))
        store = getattr(handler, "paper_handoff_store", None)
        if action == "create":
            if _unique_header(handler, "Authorization") is not None:
                raise HandoffInvalid
            packet = validate_packet(project, payload)
            out = (store or default_store()).create(packet)
            status = 201
        else:
            if payload != {}:
                raise HandoffInvalid
            authorization = _unique_header(handler, "Authorization") or ""
            code = authorization.removeprefix("Bearer ") if authorization.startswith("Bearer ") else ""
            out = (store or default_store()).use(code, revoke=action == "revoke") if _exact(_TOKEN[action], code) else None
            if out is None:
                out, status = {"error": "交接码不可用、已撤销、已过期或已使用"}, 404
            else:
                status = 200
    except HandoffFull:
        out, status = {"error": "交接暂满，稍后再试或离线导出"}, 429
    except (OSError, TimeoutError):
        out, status = {"error": "安全交接暂不可用，请离线导出"}, 503
    except (TypeError, ValueError, KeyError, RecursionError):
        pass
    if status >= 400:
        handler.close_connection = True
    handler._json(out, status)
