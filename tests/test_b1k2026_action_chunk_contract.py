import ast
from pathlib import Path
import pytest
from benchmarks.b1k2026.inference.action_chunk import (ChunkCursor, execution_identity, validate_execution_steps,
    gripper_te_identity, install_gripper_te)


@pytest.mark.parametrize("steps",[1,4,8,16])
def test_exact_replan_schedule(steps):
    cursor = ChunkCursor(steps)
    replans = []
    for tick in range(4857):
        if cursor.needs_plan:
            replans.append(tick)
            cursor.planned()
        assert cursor.index == tick % steps
        cursor.advance()
    assert replans == list(range(0,4857,steps))


def test_reset_and_isolation():
    a, b = ChunkCursor(8), ChunkCursor(8)
    a.planned()
    a.advance()
    assert b.needs_plan
    with pytest.raises(RuntimeError):
        a.planned()
    a.reset()
    assert a.needs_plan
    with pytest.raises(RuntimeError):
        a.advance()
    a.planned()
    assert a.index == 0


@pytest.mark.parametrize("value",[0,17,True,8.0,"8",None])
def test_reject_bad_execution_steps(value):
    with pytest.raises(ValueError):
        validate_execution_steps(value)


def test_legacy_identity_and_chunk_do_not_mix():
    old = execution_identity({})
    assert old == execution_identity({"control_mode":"temporal_ensemble"})
    assert old != execution_identity({"control_mode":"receeding_horizon","execution_steps":8})
    assert execution_identity({"control_mode":"receeding_horizon","execution_steps":8}) != execution_identity({"control_mode":"receeding_horizon","execution_steps":4})


@pytest.mark.parametrize("path",[
    "benchmarks/b1k2026/inference/action_chunk.py",
    "benchmarks/b1k2026/inference/server.py",
    "benchmarks/b1k2026/inference/workbench.py",
    "benchmarks/b1k2026/evaluation/runner.py",
    "benchmarks/b1k2026/evaluation/workbench.py",
    "workbench/mcp/job_control.py",
])
def test_changed_source_parses(path):
    ast.parse(Path(path).read_text(encoding="utf8"))


@pytest.mark.parametrize('mode', ['latest-v1', 'aligned-v1'])
def test_gripper_te_same_target_identity(mode):
    assert gripper_te_identity({}) is None
    assert gripper_te_identity({'gripper_te_mode': mode}) == mode
    with pytest.raises(ValueError):
        gripper_te_identity({'gripper_te_mode': True})
    with pytest.raises(ValueError):
        gripper_te_identity({'gripper_te_mode': 'other'})


def test_gripper_te_same_target_slots_and_only_right_changes():
    import numpy as np

    class Tensor:
        def __init__(self, array): self.array = array
        def detach(self): return self
        def cpu(self): return self
        def numpy(self): return self.array

    class Native:
        control_mode = 'temporal_ensemble'
        temporal_ensemble_max = 5
        robot_obs = {'name': 'robot'}
        def __init__(self):
            self.gripper_indices = [14,22]
            self.reset()
        def reset(self):
            self.tick = 0
            self.action_buffer = np.zeros((1,5,50,23), dtype=np.float32)
            self.sequence_indices = np.zeros((1,5), dtype=np.int32)
            self.sequence_lengths = np.zeros((1,5), dtype=np.int32)
            self.num_active_sequences = np.zeros(1, dtype=np.int32)
        def act(self, obs):
            # Fixture of the frozen upstream five-slot TE algorithm: each
            # native call predicts a fresh H16 block and increments all indices.
            # Encode absolute target tick and prediction origin differently so
            # confusion of just-consumed and next-tick indices is observable.
            h=np.arange(16, dtype=np.float32)[:,None]
            c=np.arange(23, dtype=np.float32)[None,:]
            target=(h+self.tick)*.01+c*.001+self.tick*.0001
            target[:,14] = .9 if self.tick%2 else .8
            target[:,22] = np.where((h[:,0]+self.tick)%5>=2, .9, -.9)
            target[0,22] = -target[0,22] if self.tick%2 else target[0,22]
            if getattr(self,'constant_right',None) is not None:
                target[:,22]=self.constant_right
            n=int(self.num_active_sequences[0])
            if n == 5:
                for a in (self.action_buffer, self.sequence_indices, self.sequence_lengths):
                    a[:, :-1] = a[:,1:].copy()
                i=4
            else:
                i=n
                self.num_active_sequences += 1
            self.action_buffer[0,i,:16]=target
            self.sequence_indices[0,i]=0
            self.sequence_lengths[0,i]=16
            n=int(self.num_active_sequences[0])
            values=self.action_buffer[0,np.arange(n),self.sequence_indices[0,:n]]
            w=np.exp(.005*np.arange(n)); w/=w.sum()
            result=(values*w[:,None]).sum(axis=0)
            for j in self.gripper_indices:
                result[j]=target[0,j]
            self.sequence_indices+=1
            self.tick+=1
            return Tensor(result)

    baseline=Native(); control=Native(); treatment=Native()
    c_rows=[]; t_rows=[]
    install_gripper_te(control,'latest-v1',c_rows.append)
    install_gripper_te(treatment,'aligned-v1',t_rows.append)
    obs={'robot::proprio':np.zeros(61, dtype=np.float32)}
    mask=np.arange(23)!=22
    changed=0
    for i in range(10):
        b=baseline.act(obs).numpy()
        c=control.act(obs).numpy()
        t=treatment.act(obs).numpy()
        np.testing.assert_array_equal(c,b)
        np.testing.assert_array_equal(t[mask],b[mask])
        assert control.gripper_indices==treatment.gripper_indices==[14,22]
        assert c_rows[-1]['consumed_indices']==t_rows[-1]['consumed_indices']==list(range(min(i,4),-1,-1))
        assert c_rows[-1]['same_target_candidates']==t_rows[-1]['same_target_candidates']
        assert t_rows[-1]['returned'][1]==pytest.approx(t_rows[-1]['aligned'][1])
        assert c_rows[-1]['returned'][1]==pytest.approx(c_rows[-1]['latest_buffer_h0'][1])
        assert t_rows[-1]['returned'][0]==c_rows[-1]['returned'][0]
        assert -1 <= t[22] <= 1
        changed+=int(t[22]!=b[22])
    assert changed>0
    treatment.reset()
    treatment.act(obs)
    assert t_rows[-1]['tick']==0 and t_rows[-1]['epoch']==1
    assert t_rows[-1]['consumed_indices']==[0]
    assert c_rows[-1]['tick']==9 and c_rows[-1]['epoch']==0
    # With a single fresh chunk both modes choose the same raw right action.
    assert t_rows[-1]['returned'][1]==pytest.approx(t_rows[-1]['latest_buffer_h0'][1])
    # In assisted position-control, true full-open endpoint matters; when
    # every candidate requests it, casting to evaluator float32 stays +1.
    for constant in (-1.,1.):
        treatment.reset()
        treatment.constant_right=constant
        for _ in range(7):
            assert np.float32(treatment.act(obs).numpy()[22])==constant


def test_gripper_te_rejects_wrong_wrapper_or_restores_override_on_error():
    from types import SimpleNamespace
    import numpy as np
    def fail(_obs): raise RuntimeError('upstream inference failed')
    wrapper=SimpleNamespace(control_mode='temporal_ensemble',temporal_ensemble_max=5,
        gripper_indices=[14,22], robot_obs={'name':'robot'}, reset=lambda:None, act=fail)
    install_gripper_te(wrapper,'aligned-v1',lambda _:None)
    with pytest.raises(RuntimeError,match='upstream'):
        wrapper.act({'robot::proprio':np.zeros(61)})
    assert wrapper.gripper_indices==[14,22]
    wrapper.temporal_ensemble_max=3
    with pytest.raises(ValueError,match='pinned'):
        install_gripper_te(wrapper,'latest-v1',lambda _:None)



def test_stage_chunk_cursor_advances_only_on_ack():
    from benchmarks.b1k2026.inference.stage_chunk_ack import StageChunkAck
    ack = StageChunkAck(16)
    cursor = ChunkCursor(16)
    cursor.planned()
    ack.prepare(cursor.index, cursor.advance)
    identity = {key:ack.pending[key] for key in ("connection_id","epoch","tick","chunk_index")}
    with pytest.raises(ValueError, match="acknowledgement"):
        ack.commit(identity)
    assert cursor.index==0
    ack.sent = True
    with pytest.raises(ValueError, match="acknowledgement"):
        ack.commit(dict(identity,tick=True))
    assert cursor.index==0
    ack.commit(identity)
    assert cursor.index==1
    with pytest.raises(ValueError, match="acknowledgement"):
        ack.commit(identity)
    assert cursor.index==1
    ack.reset()
    cursor.reset()
    assert cursor.needs_plan and ack.tick==1 and ack.epoch==1


@pytest.mark.parametrize('bind_unit',[False,True])
def test_stage_chunk_client_no_replay_ack_after_apply(tmp_path, monkeypatch,bind_unit):
    import json
    import msgpack
    import torch
    from types import SimpleNamespace
    import sys
    from benchmarks.b1k2026.inference.stage_chunk_ack import install_stage_chunk_ack_client
    events = []
    unit = dict(unit_id="u",source_episode_id=8180,state_ref="native-state:cpu",seed=28,attempt=1)
    state = {"tick":0,"epoch":0,"index":0}
    class Socket:
        queue = []
        def recv(self):
            return self.queue.pop(0)
        def send(self, raw):
            events.append("ack")
            wire = self.last
            assert state["tick"]==wire["tick"]
            assert msgpack.unpackb(raw,raw=False)=={"stage_chunk_applied":{k:wire[k] for k in ("connection_id","epoch","tick","chunk_index")}}
            self.queue.append(msgpack.packb({"stage_chunk_committed":dict(wire,dispatch_status="client_application_acknowledged")}))
    class Client:
        def __init__(self):
            self._server_metadata = dict(stage_chunk_ack_required=True,execution_steps=16)
            self._ws = Socket()
            self._packer = SimpleNamespace(pack=msgpack.packb)
        def act(self, request):
            assert request["stage_chunk_per_step"] is True
            assert self._chunk_requests_supported is False and self._action_chunk_size==0
            wire = dict(connection_id="c",tick=state["tick"]+1,
                epoch=state["epoch"],chunk_index=state["index"],
                execution_steps=16,a_final=[0.125]*23)
            self._ws.socket.last=wire
            self._ws.socket.queue.append(msgpack.packb({"action":[0.125]*23,"stage_chunk":wire}))
            self._ws.recv()
            events.append("infer")
            return torch.full((23,),0.125)
    monkeypatch.setattr(sys.modules[Client.__module__],"unpackb",lambda payload:msgpack.unpackb(payload,raw=False),raising=False)
    class Policy:
        policy=Client()
        def reset(self):
            state["epoch"]+=1
            state["index"]=0
    def apply(actions,indices):
        state["tick"]+=1
        state["index"]=(state["index"]+1)%16
        events.append("apply")
        return "done"
    evaluator=SimpleNamespace(policy=Policy(),_apply_actions=apply)
    terminal=install_stage_chunk_ack_client(evaluator,tmp_path,lambda:unit,lambda:state["tick"]-1,bind_unit=bind_unit)
    assert terminal(unit)["ack_count"] is None
    for _ in range(18):
        command=evaluator.policy.forward({"need_new_action":False})
        with pytest.raises(RuntimeError,match="registered"):
            evaluator.policy.forward({})
        with pytest.raises(RuntimeError,match="differs"):
            evaluator._apply_actions(command.unsqueeze(0)+1,[0])
        assert evaluator._apply_actions(command.unsqueeze(0),[0])=="done"
    from hashlib import sha256
    state["tick"]+=1 # terminal callback observes completed physical step
    evidence=terminal(unit)
    assert evidence==dict(native_applied_count=18,ack_count=18,cache_epochs=[0],
                          journal_sha256=sha256((tmp_path/"stage_chunk_applied/u.jsonl").read_bytes()).hexdigest(),
                          complete=True)
    if bind_unit:
        assert terminal(dict(unit,source_episode_id=8181))['complete'] is False
        assert terminal(dict(unit,state_ref='different snapshot'))['complete'] is False
    # Read back the observed unit through the deployed results API implementation.
    import asyncio
    from test_mcp_operations import FakeJobs, FakeWorkbench
    from workbench.mcp.operations import Operations
    from benchmarks.b1k2026.inference.stage_chunk_ack import compact_stage_chunk_records
    jobs=FakeJobs()
    jobs.row={"id":"cpu","stage_chunk_ack":True,"stage_chunk_receipts":
              compact_stage_chunk_records([dict(unit_id="u",seed=28,steps=18,valid=True,stage_chunk_receipt=evidence)])}
    ops=Operations(FakeWorkbench(),jobs,tmp_path)
    shown=asyncio.run(ops.artifact("evaluation","cpu","episodes"))
    assert shown["research_denominator_eligible"] is False and shown["items"][0]["stage_chunk_receipt"]==evidence
    jobs.row["stage_chunk_receipts"][0]["stage_chunk_receipt"]=None
    assert asyncio.run(ops.artifact("evaluation","cpu","stage_chunk_receipts"))["available"] is False
    state["tick"]-=1
    evaluator.policy.reset()
    command=evaluator.policy.forward({})
    evaluator._apply_actions(command.unsqueeze(0),[0])
    rows=[json.loads(line) for line in (tmp_path/"stage_chunk_applied/u.jsonl").read_text().splitlines()]
    assert events==["infer","apply","ack"]*19
    assert [row["chunk_index"] for row in rows]==list(range(16))+[0,1,0]
    assert [row["control_tick"] for row in rows]==list(range(1,20))
    assert all(r["a_applied"]==[0.125]*23 for r in rows)

    # A native step may change physical state before raising.  The old, matching
    # receipts alone must never certify completeness of the interrupted unit.
    unit["unit_id"]="interrupted"
    state.update(tick=0,epoch=0,index=0)
    def faulty_apply(actions, indices):
        if state["tick"]==1:
            state["tick"]+=1
            raise RuntimeError("native step interrupted")
        return apply(actions,indices)
    policy=Policy()
    policy.policy=Client()
    evaluator=SimpleNamespace(policy=policy,_apply_actions=faulty_apply)
    terminal=install_stage_chunk_ack_client(evaluator,tmp_path,lambda:unit,lambda:state["tick"]-1)
    action=policy.forward({})
    evaluator._apply_actions(action.unsqueeze(0),[0])
    action=policy.forward({})
    with pytest.raises(RuntimeError,match="native step interrupted"):
        evaluator._apply_actions(action.unsqueeze(0),[0])
    evidence=terminal(unit)
    assert evidence["ack_count"]==evidence["native_applied_count"]==1
    assert evidence["complete"] is False
