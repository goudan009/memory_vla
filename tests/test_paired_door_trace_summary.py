"""CPU-only tests for a fixed, read-only benchmark result view."""
import asyncio
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
import tempfile
from unittest.mock import patch

from scipy.optimize import linprog
from workbench.artifacts import paired_door_focus_core as core
from workbench.artifacts import paired_door_trace_summary as summary
from workbench.mcp.operations import Operations

def synthetic_job():
    # Entirely synthetic, testing only the public schema and fixed identities.
    result={"protocol":summary.PROTOCOL,"passed":True,
            "episode":summary.EPISODE,"official_probe_mode":summary.MODE,
            "native_returncodes":{summary.MODE:0},
            "source_sha256":{"benchmarks/b1k2026/simulation/paired_door_speed.py":summary.PAIRED_CODE_SHA},
            "paired_door_diagnostic":{
                "phase":"complete","actual_physics":True,"control_steps":summary.STEPCOUNT,
                "trace_sha256":summary.TRACE_SHA,"snapshot_sha256":summary.SNAPSHOT_SHA,
                "reference":{"capture_job":summary.CAPTURE_JOB,"measured_two_tcp_reference_sha256":summary.REFERENCE_SHA},
                "pair":{"pull_window":[100,200],"matched_door_link_contact_and_timing":False}}}
    return dict(id=summary.FIXED_JOB,kind="benchmark",mode=summary.MODE,
        benchmark_kind="b1k2026_stage_restore",device="local",state="complete",active=False,
        config=dict(mode=summary.MODE,capture_job=summary.CAPTURE_JOB,episode=summary.EPISODE,
            seed=summary.SEED,max_actions=summary.STEPCOUNT),reports=[{"data":result}])

def synthetic_trace():
    return [dict(phase=phase,tick=i,q=[0.]*21,tcp=[[0,0,0,0,0,0,1]]*2,
        joint_velocity=[0.1]*18,base_velocity=[0.2,0.,0.],door_contact=None,door_rad=0.,open=False,
        finger_targets=[0.,-1.],error_m=0.,error_rad=0.)
        for phase,n in summary.LAYOUT for i in range(n)]

def encode(rows):
    return "".join(json.dumps(r)+"\n" for r in rows).encode()

class FixedSummaryTest(unittest.TestCase):
    def test_service_scipy_is_working(self):
        result=linprog([1.],bounds=[(1.,2.)],method="highs")
        self.assertTrue(result.success)
        self.assertAlmostEqual(result.x[0],1.)
        self.assertEqual(core.JOB,summary.FIXED_JOB)

    def test_completed_science_mismatch_remains_readable(self):
        self.assertFalse(summary._terminal(synthetic_job())["pair"]["matched_door_link_contact_and_timing"])

    def test_fixed_job_capture_seed_and_report_scope(self):
        job=synthetic_job()
        for bad in (job|dict(id="other"),job|dict(state="failed"),job|dict(active=True),
                    job|dict(config=job["config"]|dict(seed=-1)),
                    job|dict(config=job["config"]|dict(capture_job="other"))):
            with self.assertRaises(ValueError):
                summary._terminal(bad)
        for name,value in (("trace_sha256","0"*64),("control_steps",2),("phase","alternate_pull")):
            bad=synthetic_job()
            bad["reports"][0]["data"]["paired_door_diagnostic"][name]=value
            with self.assertRaises(ValueError):
                summary._terminal(bad)

    def test_closed_sequence_and_nonfinite(self):
        rows=synthetic_trace()
        groups=summary.parse_bytes(encode(rows))
        self.assertTrue(all(len(groups[p])==n for p,n in summary.LAYOUT))
        self.assertEqual(groups["expert"][0]["finger_targets"],[0.,-1.])
        for bad in (encode(rows[:-1]),encode(rows)[:-1]):
            with self.assertRaises(ValueError):
                summary.parse_bytes(bad)
        rows[23]["q"][0]=float("nan")
        with self.assertRaisesRegex(ValueError,"nonfinite"):
            summary.parse_bytes(encode(rows))

    def test_secure_open_and_exact_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"outputs"/"benchmarks"/"web"/summary.FIXED_JOB
            p.mkdir(parents=True)
            f=p/summary.TRACE
            b=b"synthetic file identity only\n"
            f.write_bytes(b)
            with patch.object(summary,"TRACE_SHA",hashlib.sha256(b).hexdigest()):
                self.assertEqual(summary.read_exact(tmp),b)
                f.write_bytes(b+b"modified")
                with self.assertRaisesRegex(ValueError,"trace_integrity"):
                    summary.read_exact(tmp)
                f.unlink()
                sibling=p/"outside";sibling.write_bytes(b);f.symlink_to(sibling)
                with self.assertRaises(OSError):
                    summary.read_exact(tmp)

    def test_summary_projection_never_unlocks_execution(self):
        data=dict(state="kinematic_candidate_only",release=False,
                  reason="needs independent collision and physical evidence",rows=["private"],
                  candidate_fd_focus=dict(all_peak=.1,all_peak_channel="body_vy",q=[1,2,3]),
                  spline=dict(max_offset_m=.02,six_interior_knot_offsets_m=[1,2,3]))
        value=summary._public_focus(data,("body_vx","body_vy"))
        self.assertTrue(value["candidate_found"])
        self.assertFalse(value["collision_evidence"] or value["authorize_simulation_followup"])
        for forbidden in ('"rows"','"q"','six_interior'):
            self.assertNotIn(forbidden,json.dumps(value))
        with self.assertRaises(ValueError):
            summary._public_focus(data|dict(release=True),("body_vx","body_vy"))

    def test_actual_operations_async_route_closed_to_path_and_other_jobs(self):
        class Jobs:
            async def detail(self,kind,job_id):
                return {"job":synthetic_job()}
        service=SimpleNamespace(root=Path("/unread-synthetic"),jobs=Jobs())
        async def query():
            with patch.object(summary,"read_paired_door_summary",
                    return_value={"source_bytes_sha256_verified":True,"candidate_found":False}) as read:
                result=await Operations.artifact(service,"benchmark",summary.FIXED_JOB,"task40_paired_door_summary")
                assert result["ok"] and result["value"]["source_bytes_sha256_verified"]
                for key,kw in (("other",{}),(summary.FIXED_JOB,dict(field="any_path")),
                               (summary.FIXED_JOB,dict(offset=1))):
                    with self.assertRaisesRegex(Exception,"exact job ID"):
                        await Operations.artifact(service,"benchmark",key,"task40_paired_door_summary",**kw)
                read.assert_called_once()
        asyncio.run(query())


    def test_bounded_producer_error_stages_do_not_disclose_value(self):
        stages=("receipt_identity","trace_open","trace_schema","r1pro_asset","receipt_consistency")
        for stage in stages:
            def bad():
                raise OSError("unused-private-synthetic-path")
            with self.assertRaises(summary.SummaryUnavailable) as exc:
                summary._checked(stage,bad)
            self.assertEqual(str(exc.exception),stage)
        def wrapped():
            raise summary.SummaryUnavailable("trace_integrity")
        with self.assertRaisesRegex(summary.SummaryUnavailable,"trace_integrity"):
            summary._checked("trace_open",wrapped)


    def test_standard_library_measurement_phase_and_exact_p95(self):
        self.assertAlmostEqual(summary._p95([0,1,2,3]),2.85)
        rows=summary.parse_bytes(encode(synthetic_trace()))
        bits=summary._phase_numbers(rows["primary"],rows["expert"],[100,200],[1.]*21)
        self.assertEqual(bits["max_rated_21"],.2)
        self.assertEqual(bits["max_rated_21_channel"],0)
        self.assertEqual(bits["max_rated_21_tick"],100)
        self.assertEqual(bits["max_rated_joints"],.1)
        self.assertEqual(bits["max_rated_joints_channel"],3)
        self.assertEqual(bits["hands"]["left"]["full_peak_mm"],0.)

    def test_exact_hashed_xml_keeps_fixed_joint_order(self):
        with tempfile.TemporaryDirectory() as d:
            urdf=Path(d)/"synthetic.urdf"
            rows=[f'<joint name="{n}" type="revolute"><limit velocity="{i+1}"/></joint>'
                  for i,n in enumerate(summary.JOINT_NAMES)]
            data=("<robot>"+"".join(reversed(rows))+"</robot>").encode()
            urdf.write_bytes(data)
            with patch.object(summary,"URDF",urdf),patch.object(summary,"URDF_SHA",hashlib.sha256(data).hexdigest()):
                rates=summary._rated_asset()
                self.assertEqual(rates, (.75,.75,1.,*map(float,range(1,19))))
                urdf.write_bytes(data+b" ")
                with self.assertRaisesRegex(ValueError,"URDF identity changed"):
                    summary._rated_asset()
