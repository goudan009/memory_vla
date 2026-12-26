"""No downloads, accelerator, dataset fork or production workbench required."""
import fcntl
import http.client
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from benchmarks.b1k2026.data.audit import modality_metadata
from benchmarks.b1k2026.relative_quantile import effective_statistics, GROUPS, TAG
from workbench.resources.distribution_audit import Audit, Busy, compact
from workbench.resources.distribution_math import compute, configure
from workbench.api import server


def dump(path, val):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(val))


def make_fixture(path, native=True):
    aw,sw = (23,61) if native else (2,2)
    meta = path/"meta"
    (path/"data/chunk-0").mkdir(parents=True)
    dump(meta/"info.json",dict(features={"action":{"shape":[aw]},"observation.state":{"shape":[sw]}}))
    modality = modality_metadata() if native else {"action":{"grip":{"start":0,"end":1},
            "wrist":{"start":1,"end":2,"state_key":"wrist","unit":"deg","representation":"relative_joint","horizon":2}},
            "state":{"wrist":{"start":1,"end":2}}}
    dump(meta/"modality.json",modality)
    # Deliberately skewed, degenerate and one-sided bounds.
    absolute = {"action":{"q01":[1.,-.2]+[-1.]*(aw-2),"q99":[1.,.2]+[1.]*(aw-2)}}
    dump(meta/"stats.json",absolute)
    if native:
        rs = {name:{"q01":np.full((16,d),-.01).tolist(),
                    "q99":np.full((16,d),.01).tolist()} for name,d in GROUPS.items()}
        rs["torso"]["q01"][0],rs["torso"]["q99"][0] = [0,-.001,-.025,.05],[0,.05,.025,.2]
        rs["__fingerprints__"] = {"torso":"arbitrary-hash"}
        dump(meta/"relative_stats.json",rs)
    else:
        rs = {}
    frames,episodes,actions,states = [],[],[],[]
    for ep,rows,base in [(4,16,0.),(250,17,100.),(300,3,-3.)]:
        values = (base+np.arange(rows,dtype=np.float32)*.005).astype(np.float32)
        for t in range(rows):
            a = np.full(aw,values[min(t+1,rows-1)],np.float32)
            q = np.full(sw,values[t],np.float32)
            a[0] = 2  # absolute zero-width bounds -> native outputs zero, not clipped
            frames.append(t);episodes.append(ep);actions.append(a);states.append(q)
    tab = pa.table({"frame_index":frames,"episode_index":episodes,
        "action":pa.array(np.stack(actions).tolist(),type=pa.list_(pa.float32(),aw)),
        "observation.state":pa.array(np.stack(states).tolist(),type=pa.list_(pa.float32()))})
    # Split one episode over two parquet shards.
    for i,t in enumerate((tab.slice(0,20),tab.slice(20))):
        pq.write_table(t,path/f"data/chunk-0/file-{i}.parquet")
    return rs


class AuditTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        p = Path(temp.name)
        self.project,self.root,self.cache=p/"project",p/"data",p/"cache"
        self.project.mkdir()
        self.rows = [{"kind":"dataset","host":"4090","path":str(self.root),"registered":True,
                      "id":"resource:"+"a"*20,"name":"fixture"}]
        self.key = "resource-"+"a"*20
        self.rs = make_fixture(self.root)

    def service(self):
        return Audit(self.project,self.rows,self.cache)

    def test_native_parenthesis_boundaries_and_zero(self):
        svc=self.service()
        self.assertEqual(svc.options()["datasets"],[{"id":self.key,"label":"fixture"}])
        self.assertEqual(svc.get(self.key)["status"],"missing")
        self.assertFalse(self.cache.exists())  # GET does not even create the cache directory.
        result=svc.refresh(self.key)
        report=result["report"]
        self.assertEqual((report["frame_count"],report["episode_count"],len(report["channels"])),(36,3,23))
        by={c["id"]:c for c in report["channels"]}
        self.assertEqual(by["base.0"]["steps"][0]["count"],36)
        self.assertEqual(by["base.0"]["steps"][0]["clip_fraction"],0)
        self.assertIsNone(by["base.0"]["steps"][0]["still_fraction"])
        self.assertEqual(by["base.0"]["steps"][0]["zero_normalized"],0)
        self.assertEqual(by["base.0"]["steps"][0]["normalized_hist"]["counts"][24],36)
        s=by["torso.1"]["steps"][0]
        self.assertAlmostEqual(s["zero_normalized_raw"],2*.001/.051-1,places=6)
        self.assertAlmostEqual(s["range_ratio"],50.)
        self.assertIn("range_imbalance",s["flags"])
        self.assertIn("zero_wall",s["flags"])
        self.assertEqual(s["count"],3)
        # 3 anchors start at 0, 0, 1; qnext terminal holds; last-step offsets 15,16,15 deltas.
        last=by["torso.0"]["steps"][15]
        self.assertEqual(last["clip_fraction"],1.)
        self.assertEqual(last["count"],3)
        self.assertAlmostEqual(last["physical_hist"]["edges"][-1],.080,places=5)
        self.assertEqual(sum(last["normalized_hist"]["counts"]),3)
        self.assertEqual(last["normalized_hist"]["counts"][-1],3)
        self.assertEqual(s["still_fraction"],0.)
        self.assertEqual(by["torso.3"]["steps"][0]["zero_normalized"],-1.)
        self.assertTrue(by["torso.3"]["steps"][0]["one_sided"])
        self.assertIsNone(by["torso.3"]["steps"][0]["range_ratio"])
        native=effective_statistics({TAG:{"relative_action":self.rs}})[TAG]["relative_action"]["torso"]
        for i in range(4):
            for k,s in enumerate(by[f"torso.{i}"]["steps"]):
                self.assertEqual(s["effective_min"],native["min"][k][i])
                self.assertEqual(s["effective_max"],native["max"][k][i])
        self.assertEqual(len(compact(result)["torso"]),16)
        with patch("workbench.resources.distribution_math.episodes",side_effect=AssertionError("rescanned")):
            self.assertEqual(svc.get(self.key),result)
        json.dumps(result,allow_nan=False)

    def test_generic_missing_bounds_exact_empirical_and_absolute_global(self):
        target=self.root.parent/"other"
        make_fixture(target,native=False)
        self.rows[0]["path"]=str(target)
        r=self.service().refresh(self.key)["report"]
        self.assertEqual(r["horizon"],2)
        wrist=r["channels"][1]
        self.assertEqual(wrist["bounds_source"],"empirical_view")
        self.assertEqual(wrist["unit"],"deg")
        self.assertEqual(wrist["steps"][0]["count"],33)
        self.assertEqual(wrist["steps"][1]["still_fraction"],1.)
        self.assertAlmostEqual(wrist["steps"][0]["q99"],.005,places=4)
        self.assertEqual(r["channels"][0]["steps"][0]["count"],36)
        self.assertTrue(r["warnings"])
        self.assertFalse(list(self.cache.glob("distribution-quantiles-*")))

    def test_nonfinite_and_reversed_bounds_rejected(self):
        rs=self.rs
        for bad in (float("nan"),1.):
            rs["right_arm"]["q01"][0][0]=bad
            dump(self.root/"meta/relative_stats.json",rs)
            with self.assertRaisesRegex(ValueError,"Q01/Q99"):
                self.service().refresh(self.key)
            self.assertFalse(list(self.cache.glob("*.json")))

    def test_stale_content_parquet_and_registration_identity(self):
        svc=self.service()
        old=svc.refresh(self.key)
        p=self.root/"meta/stats.json"
        p.write_text(p.read_text()+" ")
        self.assertEqual(svc.get(self.key)["status"],"stale")
        new=svc.refresh(self.key)
        self.assertNotEqual(old["fingerprint"],new["fingerprint"])
        shard=next((self.root/"data").rglob("*.parquet"))
        shard.touch()
        self.assertEqual(svc.get(self.key)["status"],"stale")
        with self.assertRaisesRegex(ValueError,"Unknown"):
            Audit(self.project,[],self.cache).get(self.key)
        with self.assertRaises(ValueError):
            svc.get("../"+self.key)
        with self.assertRaises(ValueError):
            svc.get(str(self.root))

    def test_failed_scan_keeps_existing_cache_no_partial(self):
        svc=self.service()
        svc.refresh(self.key)
        p=next(self.cache.glob("*.json"))
        old=p.read_bytes()
        shard=sorted((self.root/"data").rglob("*.parquet"))[1]
        table=pq.read_table(shard)
        table=table.set_column(table.schema.get_field_index("frame_index"),"frame_index",
                               pa.array([0]*len(table)))
        pq.write_table(table,shard)
        with self.assertRaisesRegex(ValueError,"ordering"):
            svc.refresh(self.key)
        self.assertEqual(p.read_bytes(),old)
        self.assertEqual(svc.get(self.key)["status"],"stale")
        self.assertFalse(list(self.cache.glob(".pending-*")))

    def test_lock_and_redirect_and_split_selection(self):
        svc=self.service()
        self.cache.mkdir()
        with (self.cache/".refresh.lock").open("w") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            with self.assertRaises(Busy):
                svc.refresh(self.key)
        (self.root/"data/redirect").symlink_to(self.project,target_is_directory=True)
        with self.assertRaisesRegex(ValueError,"Redirected"):
            svc.refresh(self.key)
        (self.root/"data/redirect").unlink()
        root=self.root.parent/"collection"
        root.mkdir()
        target=root/"train"
        self.root.rename(target)
        dump(root/"data_manifest.json",{"views":{"train":{"path":str(target)},"bad":{"path":"/tmp"}}})
        self.rows[0]["path"]=str(root)
        opts=self.service().options()["datasets"]
        self.assertEqual([r["id"] for r in opts],[self.key+"/train"])

    def test_r1pro_no_relative_metadata_uses_joint_offsets_not_absolute(self):
        (self.root/"meta/relative_stats.json").unlink()
        r=self.service().refresh(self.key)["report"]
        ch=next(c for c in r["channels"] if c["id"]=="torso.1")
        self.assertEqual((ch["mode"],ch["bounds_source"],ch["steps"][0]["count"]),
                         ("relative","empirical_view",3))
        self.assertAlmostEqual(ch["steps"][0]["q01"],.005,places=4)

    def test_short_episodes_no_reference_bounds_finite_and_empty(self):
        (self.root/"meta/relative_stats.json").unlink()
        first,*rest=sorted((self.root/"data").rglob("*.parquet"))
        table=pq.read_table(first).slice(0,4)
        pq.write_table(table,first)
        for shard in rest:
            shard.unlink()
        rep=self.service().refresh(self.key)["report"]
        self.assertEqual(rep["frame_count"],4)
        row=next(c for c in rep["channels"] if c["id"]=="torso.0")["steps"][7]
        self.assertEqual(row["count"],0)
        self.assertIsNone(row["q01"])
        self.assertIsNone(row["still_fraction"])
        self.assertIsNone(row["clip_fraction"])
        self.assertEqual(sum(row["physical_hist"]["counts"]),0)
        json.dumps(rep,allow_nan=False)

    def test_meta_episodes_is_verified_and_invalidates_cache(self):
        src=self.root/"meta/episodes/chunk-000/file-000.parquet"
        src.parent.mkdir(parents=True)
        pq.write_table(pa.table({"episode_index":[4,250,300],"length":[16,17,3]}),src)
        svc=self.service()
        self.assertEqual(svc.refresh(self.key)["report"]["coverage"],"verified episode IDs and lengths")
        pq.write_table(pa.table({"episode_index":[4,250,300],"length":[16,17,4]}),src)
        self.assertEqual(svc.get(self.key)["status"],"stale")
        with self.assertRaisesRegex(ValueError,"Physical episode"):
            svc.refresh(self.key)

    def test_native_processor_precision_for_clipping_not_rounded_endpoint(self):
        from workbench.resources.distribution_math import _encode, Group
        # Native JointPose receives f32 inputs and promotes BOTH operands to
        # f64 before subtracting. A f32 subtraction prematurely erases 2^-25.
        delta=2.**-25
        v=Group("joint",0,1,state_start=0).values(
            np.array([[1.]],np.float32),np.array([[-delta]],np.float32))
        self.assertEqual(v.dtype,np.float64)
        self.assertEqual(v[0,0,0],1+delta)
        low,high=np.array([[-1.]]),np.array([[1.]])
        self.assertGreater(_encode(v,low,high).item(),1.)
        self.assertEqual(_encode(v.astype(np.float32),low,high).item(),1.)
        # Native np.isclose(max,min) -> zero for every absolute value, even far outside.
        self.assertEqual(_encode(np.array([[7.]],np.float32),
            np.array([[5.]]),np.array([[5.000001]])).item(),0.)

    def test_generic_integer_vectors_do_not_quantize_coordinates(self):
        target=self.root.parent/"integer"
        (target/"data").mkdir(parents=True)
        dump(target/"meta/info.json",{"features":{"action":{"shape":[1]}}})
        dump(target/"meta/stats.json",{"action":{"q01":[0],"q99":[4]}})
        pq.write_table(pa.table({"frame_index":[0,1],"episode_index":[2,2],
            "action":pa.array([[1],[3]],type=pa.list_(pa.int32(),1))}),target/"data/a.parquet")
        self.rows[0]["path"]=str(target)
        row=self.service().refresh(self.key)["report"]["channels"][0]["steps"][0]
        self.assertEqual(row["normalized_hist"]["counts"][12],1)  # -0.5
        self.assertEqual(row["normalized_hist"]["counts"][36],1)  # +0.5

    def test_generic_float64_empirical_does_not_round_before_quantiles(self):
        target=self.root.parent/"generic64"
        (target/"data").mkdir(parents=True)
        dump(target/"meta/info.json",{"features":{"action":{"shape":[1]}}})
        vals=[1.000000014,1.000000023]
        pq.write_table(pa.table({"frame_index":[0,1],"episode_index":[2,2],
            "action":pa.array([[v] for v in vals],type=pa.list_(pa.float64(),1))}),target/"data/a.parquet")
        self.rows[0]["path"]=str(target)
        row=self.service().refresh(self.key)["report"]["channels"][0]["steps"][0]
        self.assertEqual(row["q01"],np.quantile(vals,.01))
        self.assertEqual(row["q99"],np.quantile(vals,.99))

    def test_handle_full_http_lifecycle(self):
        rows=self.rows
        class FixtureHandler(server.Handler):
            def _storage(self):
                from types import SimpleNamespace
                return SimpleNamespace(registered=lambda: rows)
            def log_message(self,*_):
                pass
        with patch.object(server,"PROJECT_ROOT",self.project):
            server_instance=ThreadingHTTPServer(("127.0.0.1",0),FixtureHandler)
            worker=threading.Thread(target=server_instance.serve_forever,daemon=True)
            worker.start()
            try:
                def req(method,path,body=None,headers=None):
                    c=http.client.HTTPConnection("127.0.0.1",server_instance.server_port,timeout=10)
                    try:
                        c.request(method,path,body=json.dumps(body) if body is not None else None,
                                  headers=headers or {"Content-Type":"application/json"})
                        response=c.getresponse()
                        return response.status,json.loads(response.read())
                    finally:
                        c.close()
                u="/api/data/distribution"
                self.assertEqual(req("GET",u+"/datasets")[1]["datasets"][0]["id"],self.key)
                self.assertEqual(req("GET",u+"?dataset_id="+self.key)[1]["status"],"missing")
                for path in ("?dataset_id=../x","?dataset_id=x&force=1","?path=/tmp",
                             "?dataset_id=x&dataset_id=y"):
                    self.assertEqual(req("GET",u+path)[0],400)
                for payload in ({"path":"/tmp"},{"dataset_id":self.key,"cmd":"ignored"}):
                    self.assertEqual(req("POST",u+"/refresh",payload)[0],400)
                self.assertEqual(req("POST",u+"/refresh",{"dataset_id":self.key},
                    {"Content-Type":"application/json","Origin":"https://unrelated.invalid"})[0],400)
                self.assertEqual(req("POST",u+"/refresh",{"dataset_id":self.key})[1]["status"],"ready")
                self.assertEqual(req("GET",u+"?dataset_id="+self.key)[1]["report"]["frame_count"],36)
            finally:
                server_instance.shutdown();worker.join();server_instance.server_close()
