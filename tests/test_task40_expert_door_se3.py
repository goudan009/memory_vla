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

    def test_engineering_gate_fixed_sources(self):
        from benchmarks.b1k2026.simulation.stage_states import IDENTITY_FIELDS
        identity={k:'pinned' for k in IDENTITY_FIELDS}
        cert={'official_capture_job':x.p1.CAPTURE,'source_episode_id':8180,'identity':identity,'entries':{'skill_1':dict(
            state_sha256=x.p1.SNAPSHOT,identity=identity,source=dict(raw_sha256='0'*64,raw_group='demo_1',
            source_episode_id=8180,stage_id='door',start_action_index=780,end_action_index_exclusive=1209,
            source_action_sha256='1'*64))}}
        root=Path('.')
        direct={'bundle':{'entries':cert['entries']}}
        with patch('benchmarks.b1k2026.evaluation.stage_bundle.load_bundle',return_value={
            'bundle':cert,'certified':{'skill_1':{}},'sha256':'3'*64}) as m:
            self.assertEqual(x.certificate_actions(root,None,direct,'3'*64),('1'*64,'3'*64,identity))
            m.assert_called_once_with(root,None,x.EXPERT_CERT,expected_sha='3'*64,verify_files=False)
            with self.assertRaisesRegex(ValueError,'certification'):
                x.certificate_actions(root,None,{'bundle':{'entries':{'skill_1':dict(
                    state_sha256='9'*64,source=dict(cert['entries']['skill_1']['source'],raw_group='wrong'))}}})
            cert['entries']['skill_1']['identity']=dict(identity,controller_sha256='other')
            with self.assertRaisesRegex(ValueError,'identity'):
                x.certificate_actions(root,None,direct)


if __name__=='__main__':
    unittest.main()
