"""Test Workbench's real legacy-paper redirect and static mount source."""

from http.server import ThreadingHTTPServer
from threading import Thread
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit
from urllib.request import HTTPRedirectHandler, build_opener

import pytest

from workbench.api.server import Handler


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


@pytest.fixture
def base_url():
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join(timeout=5)


def get(base_url, path):
    try:
        response = build_opener(NoRedirect()).open(base_url + path, timeout=5)
    except HTTPError as error:
        response = error
    with response:
        return response.status, response.headers, response.read()


def test_old_bookmark_stays_on_origin_and_preserves_known_query(base_url):
    status, headers, body = get(
        base_url, "/paper/?paper=paper3&revision=p3-v03&mode=compare&baseline=p3-v04&section=other&next=%2F%2Fexample.com"
    )
    assert status == 302 and body == b""
    target = urlsplit(headers["Location"])
    assert not target.netloc and not target.scheme and not target.fragment
    assert target.path == "/workbench"
    assert parse_qs(target.query) == {
        "section": ["paper"], "paper": ["paper3"],
        "revision": ["p3-v03"], "mode": ["compare"], "baseline": ["p3-v04"],
    }
    assert headers["Cache-Control"] == "no-store"


def test_document_source_uses_exact_fragment_selector(base_url):
    status, headers, body = get(base_url, "/paper?fragment=1")
    assert status == 200 and headers["Content-Type"].startswith("text/html")
    assert b'<article id="manuscript"' in body
    assert get(base_url, "/paper?fragment=1&paper=paper3")[0] == 302


def test_excess_or_ambiguous_legacy_values_do_not_override_scope(base_url):
    for query in ("paper=one&paper=two", "&".join(f"x{k}=1" for k in range(33))):
        status, headers, _ = get(base_url, "/paper?" + query)
        assert status == 302 and headers["Location"] == "/workbench?section=paper"
