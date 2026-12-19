import hashlib
from pathlib import Path
import builtins
import inspect
import runpy
import unittest
from unittest.mock import Mock, patch

import numpy as np

from benchmarks.b1k2026.simulation import expert_door_se3 as x


def rotation_y(theta):
    return np.array([[np.cos(theta),0,np.sin(theta)],[0,1,0],[-np.sin(theta),0,np.cos(theta)]])


class Model:
    def fk(self,state):
        yaw=state[2]
        r=np.array([[np.cos(yaw),-np.sin(yaw),0],[np.sin(yaw),np.cos(yaw),0],[0,0,1.]])
        local=np.array([[.25,.30,.66],[.25,-.30,.66]])
        return np.r_[state[:2],0.]+local@r.T, np.tile(r,(2,1,1)), None


class ExpertContract(unittest.TestCase):
    def test_run_reduces_rows_without_any_raw_file(self):
        run=inspect.getsource(x.run)
        self.assertNotIn('open(',run)
        self.assertNotIn('trace.jsonl',run)
        self.assertIn('readback_hash.update(',run)
        self.assertIn('raw_trace_retained=False',run)

    def test_module_import_for_preview_does_not_require_numpy(self):
        importer=builtins.__import__
        def without_numpy(name,*args,**kwargs):
            if name.split('.')[0]=='numpy':
                raise ImportError('control-plane NumPy unavailable')
            return importer(name,*args,**kwargs)
        with patch('builtins.__import__',side_effect=without_numpy):
            self.assertEqual(runpy.run_path(x.__file__)['MODE'],x.MODE)

    def test_same_sample_only_full_base_component_is_replaced(self):
        state=np.zeros(21)
        state[:2]=[1.,2.]
        tilt=.034
        b=np.r_[state[:2],.02,0,np.sin(tilt/2),0,np.cos(tilt/2)]
        r=rotation_y(tilt)
        p=Model().fk(state)[0] - np.r_[state[:2],0.]
        measured=np.column_stack((p@r.T+b[:3],np.tile([0,np.sin((tilt+np.pi)/2),0,np.cos((tilt+np.pi)/2)],(2,1))))
        pe,re=x.reconstructed(Model(),state,b,measured)
        self.assertGreater(pe[0,0],.015)
        np.testing.assert_array_equal(pe[0],pe[1])
        np.testing.assert_allclose(pe[2],0,atol=1e-13)
        self.assertGreater(re[0,0],3)
        self.assertAlmostEqual(re[1,0],tilt)
        np.testing.assert_allclose(re[2],0,atol=1e-13)

    def test_nonzero_world_yaw_and_base_roll(self):
        s=np.r_[-4.,5.,1.2,np.zeros(18)]
        h,g=s[2]/2,-.04/2
        q=np.array([np.cos(h)*np.sin(g),np.sin(h)*np.sin(g),
                    np.sin(h)*np.cos(g),np.cos(h)*np.cos(g)])
        base=np.r_[s[:2],-.011,q]
        r=x.quat_rot(q)
        coords=np.array([[.25,.30,.66],[.25,-.30,.66]])
        # exact quaternion product q * [0,1,0,0]
        native=np.r_[-q[2],q[3],q[0],-q[1]]
        actual=np.c_[base[:3]+coords@r.T,np.tile(native,(2,1))]
        p,angle=x.reconstructed(Model(),s,base,actual)
        np.testing.assert_allclose(p[2],0,atol=1e-13)
        np.testing.assert_allclose(angle[2],0,atol=1e-13)

    def test_wrong_root_is_never_fit(self):
        st=np.zeros(21); b=np.r_[.001,0,0,0,0,0,1]
        with self.assertRaisesRegex(ValueError,'specific base_link'):
            x.reconstructed(Model(),st,b,np.zeros((2,7)))

    def test_full_budget_422_qualifies_or_rejects_individual_hands(self):
        rows=[(np.zeros((3,2)),np.zeros((3,2))) for _ in range(430)]
        rows[0][0][:]=.5  # pre-action evidence is separately compared
        rows[423][0][2,1]=.017
        rows[222][1][2,0]=.075
        data=x.summarize(rows)['se3_fixed_eef_axes']
        self.assertFalse(data['both_hands_pass'])
        self.assertTrue(data['left']['passes_unchanged_gate'])
        self.assertEqual(data['left']['restored_position_m'],.5)
        self.assertEqual(data['right']['full_peak_position_tick'],422)
        self.assertEqual(data['right']['fixed_old_pull_window']['peak_position_m'],0.)
        with self.assertRaisesRegex(ValueError,'429'):
            x.summarize(rows[:-1])

    def test_digest_matches_old_little_endian_with_same_quaternion_sign(self):
        sample=np.arange(430*2*7,dtype=float).reshape(430,2,7)
        self.assertEqual(x.tcp_digest(sample),hashlib.sha256(sample.astype('<f8').tobytes(order='C')).hexdigest())
        altered=sample.copy()
        altered[0,0,3:]*=-1
        self.assertNotEqual(x.tcp_digest(sample),x.tcp_digest(altered))
        with self.assertRaisesRegex(ValueError,'429'):
            x.tcp_digest(sample[1:])

    def test_unsafe_modes_and_gpu_are_rejected_before_all_calls(self):
        for req in ({},{'mode':x.MODE,'gpu':1},{'mode':x.paired.MODE,'gpu':0}):
            with self.assertRaisesRegex(ValueError,'expert-only'):
                x.prepare(Mock(),req)

    def test_archived_native_receipt_links_actions_and_complete_existing_physics(self):
        from benchmarks.b1k2026.simulation.stage_states import IDENTITY_FIELDS
        identity={k:'pinned' for k in IDENTITY_FIELDS}
        registry=Mock(sha256='r'*64)
        source=dict(raw_sha256='0'*64,raw_group='demo_1',source_episode_id=8180,
                    stage_id='door',start_action_index=780,end_action_index_exclusive=1209,
                    source_action_sha256='1'*64)
        historical={'official_capture_job':x.p1.CAPTURE,'source_episode_id':8180,'identity':identity,
            'certified':[dict(occurrence_id='skill_1',stage_id='door')],'entries':{'skill_1':dict(
              state_sha256=x.p1.SNAPSHOT,identity=identity,source=source,restore_verified=True,
              verification=dict(initial_precondition_true=True,initial_goal_false=True,remainder_success=True))}}
        direct=dict(sha256='4'*64,bundle=dict(entries=historical['entries'],raw_request=source))
        src={k:'a'*64 for k in x.REPLAY_SOURCES}
        ref=dict(measured_two_tcp_reference_sha256=x.REFERENCE_SHA,first_closed_finger_door_contact_tick=197,
                 first_target_angle_tick=394,contact_known=True,terminal_hold=True)
        conf=dict(mode=x.paired.MODE,capture_job=x.p1.CAPTURE,episode=8180,seed=42,gpu=0)
        plan=dict(id=x.ORIGINAL_EXPERT_JOB,config=conf,stages=[dict(spec=dict(
            certificate=dict(sha256='4'*64),snapshot_sha256=x.p1.SNAPSHOT,
            max_actions=x.paired.MAX_STEPS,modes=[x.paired.MODE],protocol=x.paired.PROTOCOL,
            registry_sha256=registry.sha256,requests=dict(requests=[source]),source_sha256=src))])
        aggregate=dict(passed=True,official_probe_mode=x.paired.MODE,native_returncodes={x.paired.MODE:0},
            attempts=[dict(mode=x.paired.MODE,child_report='restore.task40_paired_door_speed.json',outcome='probe_passed')],
            source_sha256=src,paired_door_diagnostic=dict(reference=ref))
        child=dict(protocol=x.paired.PROTOCOL,mode=x.paired.MODE,phase='complete',passed=True,
            actual_physics=True,execution_verified=True,episode=8180,seed=42,frame_interval=[780,1209],
            snapshot_sha256=x.p1.SNAPSHOT,control_steps=x.paired.MAX_STEPS,urdf_sha256=x.R1PRO_URDF_SHA,
            reference=ref,source_sha256=src,action_sha256='1'*64,identity=identity)
        rows={(x.ORIGINAL_EXPERT_JOB,'state.json'):(dict(status='complete'),'2'*64),
              (x.ORIGINAL_EXPERT_JOB,'plan.json'):(plan,'2'*64),
              (x.ORIGINAL_EXPERT_JOB,'restore.json'):(aggregate,'2'*64),
              (x.ORIGINAL_EXPERT_JOB,'restore.task40_paired_door_speed.json'):(child,'6'*64),
              (x.EXPERT_CERT,'state.json'):(dict(status='complete'),'2'*64),
              (x.EXPERT_CERT,'restore.json'):(dict(passed=True,bundle_sha256='3'*64),'2'*64),
              (x.EXPERT_CERT,'stage_bundle.json'):(historical,'3'*64)}
        root=Path('.')
        with patch.object(x,'_read_receipt',side_effect=lambda _,job,path: rows[job,path]), \
             patch('benchmarks.b1k2026.data.manifest.digest',return_value='a'*64) as dig:
            self.assertEqual(x.certificate_actions(root,registry,direct,'3'*64),('1'*64,'3'*64,identity,'6'*64))
            with self.assertRaisesRegex(ValueError,'historical physical provenance'):
                x.certificate_actions(root,registry,direct,'9'*64)
            for key,wrong in (('phase','expert_pull'),('snapshot_sha256','8'*64),('action_sha256','9'*64),
                              ('reference',dict(ref,contact_known=False)),('control_steps',429),
                              ('execution_verified',False)):
                original=child[key]
                child[key]=wrong
                with self.assertRaises(ValueError, msg=key):
                    x.certificate_actions(root,registry,direct)
                child[key]=original
            dig.return_value='b'*64
            with self.assertRaisesRegex(ValueError,'executed physical'):
                x.certificate_actions(root,registry,direct)

    def test_raw_path_and_unknown_job_are_rejected_without_read(self):
        for job,filename in ((x.ORIGINAL_EXPERT_JOB,'../trace'),('other','restore.json')):
            with self.assertRaisesRegex(ValueError,'unknown fixed'):
                x._read_receipt(Path('.'),job,filename)


if __name__=='__main__':
    unittest.main()
