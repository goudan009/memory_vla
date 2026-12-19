"""Serve the real history API and asset against isolated archive/queue fixtures."""
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import threading
from urllib.error import HTTPError
from urllib.request import urlopen

from playwright.sync_api import sync_playwright

from workbench.api import server
from workbench.experiments.research_graph import ResearchGraph

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'Output/B1k2026/engineering/graph_defaults.json'
JOB = "3c7ab21e8da0"
GROUP = 'cmp-history-07'
RUN = 'b1k2026__v0__v02__train005'


class Queue:
    def snapshot(self):
        return {'plans': [{'run': RUN, 'items': {'20000': {
            'step': 20000, 'state': 'failed', 'evaluation_id': JOB
        }}}]}


class Handler(server.Handler):
    auto_evaluation = Queue()

    def log_message(self, *_):
        pass


def main(chromium_path=None):
    with TemporaryDirectory() as scratch:
        old = server.RESEARCH_GRAPH
        server.RESEARCH_GRAPH = ResearchGraph(Path(scratch) / 'graph.json', ARCHIVE)
        try:
            with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as http:
                t = threading.Thread(target=http.serve_forever, daemon=True)
                t.start()
                origin = f'http://127.0.0.1:{http.server_port}'
                try:
                    with urlopen(origin+'/api/research-graph/history?group='+GROUP) as response:
                        data = json.load(response)
                    assert data['group'] == GROUP and '0/10' not in json.dumps(data)
                    for query, expected in (('group=cmp-does-not-exist', 404), ('group=x&group=y', 400)):
                        try:
                            urlopen(origin+'/api/research-graph/history?'+query)
                        except HTTPError as e:
                            assert e.code == expected
                        else:
                            raise AssertionError(query)
                    with sync_playwright() as p:
                        options = dict(args=['--no-sandbox', '--disable-gpu'])
                        if chromium_path:
                            options['executable_path'] = chromium_path
                        browser = p.chromium.launch(**options)
                        page = browser.new_page(viewport={'width':390,'height':850})
                        # Use the production asset, same-origin route, and the same projection
                        # hooks as the experiment group view; no application mutations.
                        page.goto(origin+'/research_graph_history.js')
                        page.set_content("""
                        <div id="history">
                          <small data-graph-historical-record></small>
                          <dd data-graph-archive-conclusion>
                            <span data-graph-original-conclusion hidden>旧统计 0/10</span>
                            <span data-graph-conclusion-message>待核对</span>
                          </dd>
                        </div>""")
                        page.add_script_tag(url=origin+'/research_graph_history.js')
                        page.eval_on_selector('[data-graph-historical-record]',
                            "(node,id) => node.dataset.graphHistoricalRecord = JSON.stringify(['eval','b1k2026',id])", JOB)
                        page.evaluate("(group) => window.WorkbenchExperimentHistory.show(document.querySelector('#history'),group)", GROUP)
                        assert '调度记录为失败' in page.locator('[data-graph-historical-record]').inner_text()
                        assert '尚未核实的历史引用' in page.locator('[data-graph-conclusion-message]').inner_text()
                        assert not page.locator('[data-graph-original-conclusion]').is_visible()
                        browser.close()
                    assert not server.RESEARCH_GRAPH.path.exists()
                    print('actual history GET, GET rejection, production asset at phone width, zero writes: passed')
                finally:
                    http.shutdown()
                    t.join()
        finally:
            server.RESEARCH_GRAPH = old


if __name__ == '__main__':
    import sys
    main(sys.argv[1] if len(sys.argv)>1 else None)
