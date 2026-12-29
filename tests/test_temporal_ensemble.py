"""CPU-only unit, connection and official preview/snapshot contracts for #100."""
import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from benchmarks.b1k2026.inference.temporal_ensemble import DEFAULT_DECAY, aligned_output, install, settings


class Cache:
    """CPU cache at the pinned native method's return boundary, with advanced cursors."""
    control_mode = 'temporal_ensemble'
    temporal_ensemble_max = 5
    gripper_indices = (14, 22)

    def __init__(self, batch=1):
        self.action_buffer = np.zeros((batch, 5, 16, 23), dtype=np.float32)
        self.sequence_indices = np.zeros((batch, 5), dtype=np.int64)
        self.sequence_lengths = np.zeros((batch, 5), dtype=np.int64)
        self.num_active_sequences = np.zeros(batch, dtype=np.int64)
        self.calls = 0

    def reset(self):
        self.num_active_sequences[:] = 0

    def act_temporal_ensemble(self, obs=None):
        self.calls += 1
        out = []
        for b in range(len(self.num_active_sequences)):
            n = int(self.num_active_sequences[b])
            if n == 5:
                self.action_buffer[b,:4] = self.action_buffer[b,1:]
                self.sequence_indices[b,:4] = self.sequence_indices[b,1:]
            else:
                n += 1
            self.num_active_sequences[b] = n
            self.action_buffer[b,n-1] = self.calls + b + np.arange(16)[:,None] * .25
            self.sequence_indices[b,n-1] = 0
            self.sequence_lengths[b,:n] = 16
            vs = self.action_buffer[b,np.arange(n),self.sequence_indices[b,:n]]
            weights = np.exp(DEFAULT_DECAY * np.arange(n))
            result = np.sum(vs * (weights / sum(weights))[:,None], axis=0)
            result[[14,22]] = [self.calls + 1.e-10, self.calls - 3.e-10]
            out.append(result)
            self.sequence_indices[b,:n] += 1
        self.last = torch.from_numpy(np.stack(out))
        return self.last


@pytest.mark.parametrize('value', [{}, True, {'typo':1}, {'decay':-1}, {'decay':np.nan},
    {'decay':float('inf')}, {'decay':101}, {'decay':True}, {'latest_only':1},
    {'diagnostics':'yes'}, {'latest_only':True,'decay':.5}])
def test_preview_invalid(value):
    from workbench.mcp.job_control import _request_config
    from workbench.mcp.workbench_client import WorkbenchError
    for kind in ('evaluation', 'inference'):
        with pytest.raises(WorkbenchError):
            _request_config(kind, dict(temporal_ensemble=value))


@pytest.mark.parametrize('value', [None, {'decay':.005}, {'diagnostics':False}])
def test_default_no_cli_no_behavior(value):
    assert settings(value) is None


@pytest.mark.parametrize('k', [0.,.005,.5,1.,2.,'latest'])
def test_overlap_uses_same_future_tick_and_preserves_native_grippers(k):
    ref, actual = Cache(2), Cache(2)
    rows = []
    config = settings(dict(diagnostics=True, **({'latest_only':True} if k=='latest' else {'decay':k})))
    install(actual, config, rows.append)
    for t in range(8):
        baseline = ref.act_temporal_ensemble()
        result = actual.act_temporal_ensemble()
        assert actual.calls == t+1
        if k == .005:
            assert result is actual.last
            assert result.numpy().tobytes() == baseline.numpy().tobytes()
        np.testing.assert_array_equal(result[:,[14,22]], baseline[:,[14,22]])
        row = rows[-2]; n = min(t+1,5)
        assert row['policy_tick']==t and row['active_slots']==n
        assert row['slot_offsets']==list(reversed(range(n)))
        assert len(row['adjacent_overlap'])==n-1
        for a in row['adjacent_overlap']:
            assert a['ticks']==16-row['slot_offsets'][a['older_slot']]
            assert a['arm_max_deg']==pytest.approx(np.rad2deg(.75))
        aligned = t+1-.75*np.arange(n)[::-1]
        expected_weights = (np.eye(n)[-1] if k=='latest' else np.exp(k*np.arange(n)))
        expected_weights /= expected_weights.sum()
        expected = aligned @ expected_weights
        assert row['slot_weights']==pytest.approx(expected_weights)
        assert float(result[0,7])==pytest.approx(expected)
        assert row['latest_vs_te_arm_max_deg']==pytest.approx(np.rad2deg(t+1-expected),abs=1.e-10)
        assert row['latest_vs_te_base_xy_max_m_s']==pytest.approx(.75*(t+1-expected),abs=1.e-10)
        assert row['latest_vs_te_base_yaw_rad_s']==pytest.approx(t+1-expected,abs=1.e-10)
    actual.reset(); actual.act_temporal_ensemble()
    assert rows[-1]['reset_sequence']==1 and rows[-1]['policy_tick']==0 and rows[-1]['active_slots']==1


def test_independent_connections_and_corrupt_cache():
    a,b=Cache(),Cache()
    install(a,settings({'latest_only':True}))
    rows=[]
    install(b,settings({'diagnostics':True}),rows.append)
    for i in range(6):
        a.act_temporal_ensemble()
    b.act_temporal_ensemble()
    assert len(rows)==1 and rows[0]['active_slots']==1
    b.sequence_indices[0,0]=99
    with pytest.raises(ValueError,match='expired'):
        aligned_output(b,b.last,settings({'latest_only':True}))


from test_native_inference_launch import setup  # existing registered CPU launch fixture


def test_formal_evaluation_persists_to_disk_without_launching_gpu(setup, monkeypatch):
    import native_inference_launch as native
    from workbench.mcp.job_control import JobControl
    from workbench.mcp.workbench_client import WorkbenchError
    from benchmarks.b1k2026.evaluation.runner import policy_command
    launch, req = setup
    opts = settings({'decay':1.0, 'diagnostics':True})
    req = dict(req, temporal_ensemble=opts, rollouts=1, seed=42)
    spec = launch._v12_prepare(req, policy_only=True)
    assert not Path(spec['te_trace_dir']).exists()
    argv=policy_command(spec)
    assert json.loads(argv[argv.index('--te-options')+1])==opts
    observed = dict(spec, serve_spec=spec, state='ready', pid=os.getpid(),
                    start_ticks=native.process_ticks(os.getpid()))
    launch.policy_resolver=lambda host,port:observed
    control=JobControl(SimpleNamespace())
    async def rows(kind): return [observed]
    async def post(kind, op, config, **kw):
        return launch.prepare({k:v for k,v in config.items() if k!='device'})
    control._rows,control._post=rows,post
    req['use_existing_policy']=True
    preview=asyncio.run(control.preview('evaluation',req))
    assert preview['native_preview']['plan']['temporal_ensemble']==opts
    with pytest.raises(WorkbenchError,match='TE settings'):
        asyncio.run(control.preview('evaluation',dict(req,temporal_ensemble={'latest_only':True})))
    req['use_existing_policy']=False
    launch.log_root=launch.root/'cpu-logs'
    prepared=launch.prepare(req); plan=prepared['plan']
    def spawn(*a,**kw):
        output=Path(plan['output'])
        assert json.loads((output/'evaluation.json').read_text())['evaluation_data']['temporal_ensemble']==opts
        assert json.loads((output/'job.json').read_text())['policy_identity']['temporal_ensemble']==opts
        return SimpleNamespace(pid=999999,poll=lambda:0)
    monkeypatch.setattr('groot_web_launch.subprocess.Popen',spawn)
    monkeypatch.setattr(launch,'_status',lambda job:{'id':job['id']})
    assert launch._start_prepared(prepared,plan,'te-cpu',{'1'},False)=={'id':'te-cpu'}


def test_session_trace_files_real_server_lifecycle_four_distinct_journals(tmp_path):
    from benchmarks.b1k2026.inference.server import session_server_class
    sessions = []
    gate = asyncio.Event()
    class Wrapper(Cache):
        def __init__(self, **kwargs):
            super().__init__()
        def act(self, obs):
            return self.act_temporal_ensemble(obs)

    class Endpoint:
        def __init__(self, policy, host='127.0.0.1', port=0, metadata=None):
            self._policy, self._host, self._port, self._metadata = policy, host, port, metadata
        async def _handler(self, ws):
            sessions.append(self._metadata)
            if len(sessions)==4:
                gate.set()
            await gate.wait()
            for i in range(6):
                self._policy.act({})
            self._policy.reset()
            self._policy.act({})

    template = SimpleNamespace(policy=SimpleNamespace(embodiment_tag='r1pro'),modality_config={},
        text_prompt=None,control_mode='temporal_ensemble',obs_size=(8,8),action_horizon=16)
    options=settings({'diagnostics':True})
    server=session_server_class(Endpoint,Wrapper,te=(options,tmp_path))(template)
    async def run():
        await asyncio.gather(*(server._handler(object()) for _ in range(4)))
    asyncio.run(run())
    assert server._connections==0
    assert len({s['te_trace']['connection_id'] for s in sessions})==4
    for meta in sessions:
        path=Path(meta['te_trace']['path'])
        lines=[json.loads(x) for x in path.read_text().splitlines()]
        assert lines[0]['settings']==options
        assert lines[0]['connection_id']==meta['te_trace']['connection_id']
        assert [r['active_slots'] for r in lines[1:]]==[1,2,3,4,5,5,1]
        assert [(r['reset_sequence'],r['policy_tick']) for r in lines[1:]]==[(0,t) for t in range(6)]+[(1,0)]
        assert all('epoch_ns' in r for r in lines[1:])


def test_mcp_inference_and_workbench_do_not_silently_reuse_changed_service(setup,monkeypatch):
    import native_inference_launch as native
    from workbench.mcp.job_control import _request_config
    from workbench.mcp.workbench_client import WorkbenchError
    launch,_=setup
    manager=native.NativeInferenceManager(launch)
    cfg=launch._v12_config()
    req=dict(checkpoint=str(cfg['checkpoint']),gpu_index=1,port=8033,
        source_dir=str(cfg['upstream']),python_path=str(cfg['python']),
        task='turning_on_radio',language_mode='official_default')
    monkeypatch.setattr(manager,'_gpus',lambda:[{'index':1}])
    default=manager.prepare(req,check_port=False)
    assert manager.prepare(dict(req,temporal_ensemble={'decay':.005}),check_port=False)==default
    te=settings({'latest_only':True})
    prepared=manager.prepare(dict(req,temporal_ensemble=te),check_port=False)
    assert '--te-options' in prepared['argv'] and '--te-trace-dir' not in prepared['argv']
    assert _request_config('inference',dict(req,temporal_ensemble=te))['temporal_ensemble']==te
    with pytest.raises(WorkbenchError,match='chunk'):
        _request_config('inference',dict(req,temporal_ensemble=te,execution_steps=3))
    with pytest.raises(ValueError,match='mismatch'):
        manager.start_for_evaluation(dict(request=dict(req,temporal_ensemble=te),evaluation={}))
    disabled=[]
    monkeypatch.setattr(manager,'start',lambda r,evaluation:disabled.append(r.copy()))
    manager.start_for_evaluation(dict(request=req,evaluation={'temporal_ensemble':te}))
    assert disabled[0]['temporal_ensemble']==te
