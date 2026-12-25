"""Offline Chromium checks for the exact experiment-to-paper bridge."""
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from playwright.sync_api import expect, sync_playwright

from paper_reader_browser import ReaderHarness, connect
from test_experiment_paper_evidence import (
    EVAL_ID, FIXTURE_CLAIM_ID, FIXTURE_PAPER_ID, FIXTURE_REV_ID, ROUTE, WEIGHT,
    NativeSnapshotFixture, populate_fixture_root,
)
from workbench.api import server as api_server
from workbench.api.server import Handler as ActualHandler


class EvidenceHarness(ReaderHarness):
    launch_manager = NativeSnapshotFixture()

    def do_GET(self):
        route = urlsplit(self.path).path
        if route == ROUTE:
            return ActualHandler.do_GET(self)
        if route == "/evidence-component-test":
            markup = f"""<!doctype html><html lang="zh"><meta charset="utf-8">
            <section id="host" aria-label="评估论文证据"></section>
            <script src="/workbench_paper_evidence.js"></script>
            <script>WorkbenchPaperEvidence.mount(document.getElementById('host'), {{
                evaluationId:{json.dumps(EVAL_ID)}
            }});</script></html>""".encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(markup)))
            self.end_headers()
            self.wfile.write(markup)
            return
        return super().do_GET()

    def log_message(self, *_):
        pass


@contextmanager
def listen():
    with TemporaryDirectory() as tmp:
        fixture_root = populate_fixture_root(Path(tmp))
        with patch.object(api_server, "PROJECT_ROOT", fixture_root):
            with ThreadingHTTPServer(("127.0.0.1", 0), EvidenceHarness) as server:
                thread = Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    yield f"http://127.0.0.1:{server.server_port}", fixture_root
                finally:
                    server.shutdown()
                    thread.join(timeout=5)


def main():
    with listen() as (origin, fixture_root), sync_playwright() as playwright:
        browser = connect(playwright)
        page = browser.new_page(accept_downloads=True, viewport={"width": 1200, "height": 820})
        requests = []
        page.on("request", lambda req: requests.append((req.method, req.url)))
        page.goto(origin + "/evidence-component-test", wait_until="domcontentloaded")
        panel = page.locator("[data-paper-evidence-lookup]")
        expect(panel.locator("summary")).to_have_text("论文证据")
        assert not EvidenceHarness.launch_manager.lookups
        panel.locator("summary").click()
        link = panel.locator("[data-paper-evidence-paper-link]")
        expect(link).to_be_visible()
        expect(panel).to_contain_text("10/10")
        assert EvidenceHarness.launch_manager.lookups == [(EVAL_ID, "b1k2026_websocket", True)]
        with page.expect_download() as pending:
            panel.locator("[data-paper-evidence-download]").click()
        download = pending.value
        contents = Path(download.path()).read_text()
        assert WEIGHT in contents and EVAL_ID in contents and "10/10" in contents
        assert f"]({origin}/workbench?benchmark=b1k2026&node=" in contents
        assert download.suggested_filename.endswith(".md")

        href = link.get_attribute("href")
        assert href.endswith("#paper-claim-" + FIXTURE_CLAIM_ID)
        page.goto(origin + href, wait_until="domcontentloaded")
        expect(page.locator('#paper-editor-text')).to_have_count(0)
        expect(page.locator(f"details[data-claim={FIXTURE_CLAIM_ID}]")).to_have_attribute("open", "")
        registry = json.loads((fixture_root / "paper/traceability/manifest.json").read_text())
        active = next(p for p in registry["papers"] if p["paper_id"] == FIXTURE_PAPER_ID)
        expect(page.locator("#paper-revision")).to_have_value(FIXTURE_REV_ID)
        expect(page.locator("#paper-evidence-rail")).to_contain_text("10/10")
        evidence_reads = [parse_qs(urlsplit(u).query) for _, u in requests if urlsplit(u).path=="/api/paper-traceability"
                          and parse_qs(urlsplit(u).query).get("view")==["evidence"]]
        assert evidence_reads and all(r.get("revision")==[active["current_revision"]["id"]] and
            r.get("paper_commit")==[active["paper_revision"]] for r in evidence_reads), evidence_reads

        page.goto(origin + f"/workbench?section=paper&paper={FIXTURE_PAPER_ID}&revision=p3-v03#paper-claim-{FIXTURE_CLAIM_ID}",
                  wait_until="domcontentloaded")
        expect(page.locator("#paper-status")).to_contain_text("未登记")
        expect(page.locator("#manuscript")).to_be_hidden()
        expect(page.locator(f"details[data-claim={FIXTURE_CLAIM_ID}]")).to_have_count(0)
        assert all(method == "GET" for method, _ in requests)
        browser.close()
    print("PASS: native Handler lazy evidence, same-origin Markdown, pinned exact claim and old-revision exclusion")


if __name__ == "__main__":
    main()
