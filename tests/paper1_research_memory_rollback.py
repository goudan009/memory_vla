"""Actual old Workbench modules must load the new paper metadata on rollback."""
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from types import ModuleType
from unittest.mock import patch
import os
import subprocess
import sys

import httpx

from workbench.api import server
from workbench.experiments.research_graph import ResearchGraph
from workbench.experiments.research_line_memory import append
from test_paper1_research_memory import CURRENT, TOPIC

BASE = "d6020888c4611bc7f64c02c3bd38e9f6a20f9a6a"
OLD_ID = "rg-existing-wb-control"
OLD_TOPIC = dict(TOPIC, id=OLD_ID, parent='["version","V0.1"]', title="旧线原样")
OLD_SCHEME = dict(OLD_TOPIC, id="rg-existing-wb-scheme", kind="scheme", parent=OLD_ID)
OLD_LINK = dict(scope="b1k2026", scheme=OLD_SCHEME["id"], record='["engineering_run","b1k2026","eng008"]')
OLD_MEMBER = dict(record=OLD_LINK["record"], role="原工程正控", note="")
OLD_COMPARISON = dict(id="cmp-paper-rollback-keep", scope="b1k2026", title="原有工程对照",
                      kind="engineering", purpose="", variable="", protocol="", metrics="", conclusion="",
                      members=[OLD_MEMBER])
OLD_MEMORY = dict(objective="旧目标", next_step="保留", verified="", hypotheses="", sources="原证据")


class Handler(server.Handler):
    def log_message(self, *_):
        pass


@contextmanager
def old_modules():
    names = ["research_graph", "research_line_memory"]
    modules = {f"workbench.experiments.{name}": ModuleType(f"workbench.experiments.{name}") for name in names}
    with patch.dict(sys.modules, modules):
        for key, module in modules.items():
            module.__package__ = "workbench.experiments"
            path = key.replace(".", "/") + ".py"
            data = subprocess.check_output(["git", "show", f"{BASE}:{path}"], cwd=Path(__file__).resolve().parents[1])
            exec(compile(data, f"legacy-{path}", "exec"), module.__dict__)
        yield modules["workbench.experiments.research_graph"]


def main():
    with TemporaryDirectory() as scratch:
        path = Path(scratch) / "graph.json"
        current = ResearchGraph(path)
        current.save(dict(revision=0, items=[OLD_TOPIC,OLD_SCHEME], links=[OLD_LINK],
                          styles=[], comparisons=[OLD_COMPARISON]))

        @contextmanager
        def actual_http(graph):
            with patch.object(server, "RESEARCH_GRAPH", graph):
                with ThreadingHTTPServer(("127.0.0.1",0),Handler) as host:
                    t=Thread(target=host.serve_forever,daemon=True)
                    t.start()
                    try:
                        with httpx.Client(base_url=f"http://127.0.0.1:{host.server_port}",trust_env=False) as cli:
                            yield cli
                    finally:
                        host.shutdown()
                        t.join()

        def get(cli, endpoint):
            r = cli.get(endpoint)
            assert r.status_code==200,(endpoint,r.status_code,r.text)
            return r.json()

        def counts(cli):
            data=get(cli,"/api/engineering-catalog")
            graph=get(cli,"/api/research-graph")
            jobs = [r["eng_id"] for r in data["jobs"]]
            assert jobs and TOPIC["id"] not in jobs
            return (len(jobs), jobs,
                    graph.get("links",[]), graph.get("comparisons",[]))

        def save(graph, line, memory, rev):
            return append(graph, dict(line=line,expected_revision=rev,expected_scope="b1k2026",
                                      expected_kind="topic",memory=memory))

        save(current,OLD_ID,OLD_MEMORY,0)
        with actual_http(current) as cli:
            before = counts(cli)
        current.save(dict(current.read(), items=[OLD_TOPIC,OLD_SCHEME,TOPIC]))
        save(current,TOPIC["id"],CURRENT,0)
        save(current,TOPIC["id"],dict(CURRENT,next_step="本次修订仅检查同动作正控。"),1)
        after_files = {p.name:p.read_bytes() for p in Path(scratch).glob("*") if p.is_file()}
        with old_modules() as legacy:
            old = legacy.ResearchGraph(path)
            with actual_http(old) as cli:
                data=get(cli, "/api/research-graph")
                assert [n["id"] for n in data["items"]]==[OLD_ID,OLD_SCHEME["id"],TOPIC["id"]]
                assert counts(cli)==before
                assert get(cli,"/api/research-line-memory?line="+OLD_ID)["current"]["sources"] == OLD_MEMORY["sources"]
                memory=get(cli,"/api/research-line-memory?line="+TOPIC["id"])
                assert memory["revision"]==2 and memory["history"][0]["revision"]==1
                assert len(memory["current"]["verified"].splitlines())==6
        assert {p.name:p.read_bytes() for p in Path(scratch).glob("*") if p.is_file()}==after_files
        print("exact legacy graph/HTTP: both lines + revisions readable; engineering counts/links unchanged; no database bytes changed")


if __name__=="__main__":
    main()
