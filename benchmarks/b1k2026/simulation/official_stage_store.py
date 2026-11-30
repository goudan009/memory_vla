"""Restore native scene JSON captured by official playback, not old vectors.

Design reference: RLC 2026 practice snapshots, Apache-2.0, commit 68c7f91.
Use existing OG save/restore, pose inventory and physical predicates.
"""
import json
from pathlib import Path
from .official_replay import restore_bindings,pose_inventory,pose_errors
from .semantic_trace import physical_observation
from .stage_states import compare_state
from benchmarks.b1k2026.data.manifest import digest
from benchmarks.b1k2026.evaluation.stage_runner import InvalidStageState

PROTOCOL='task040-official-playback-native-v1'
FORMAT='native-scene-json-v1'


def state_fields(scene_json,robot_name):
    state=scene_json['state']
    registry=state.get('registry',state)
    objects=registry['object_registry']
    robot=objects[robot_name]
    for key in ('controller_groups','ag_obj_constraint_params'):
        if key not in robot:
            raise InvalidStageState('native robot snapshot missing '+key)
    return dict(controller_groups=robot['controller_groups'],
        ag_obj_constraint_params=robot['ag_obj_constraint_params'],
        system_registry=registry['system_registry'],
        objects={name:{k:row[k] for k in ('joint_pos','joint_vel','non_kin') if k in row}
                 for name,row in objects.items()})


def within_pose(errors,atol):
    return bool(errors) and all(0<=v<=atol for v in errors.values())


class OfficialSceneStore:
    def __init__(self,root,sim,env,robot,identity):
        self.root=Path(root).resolve(strict=True)
        self.sim,self.env,self.robot,self.identity=sim,env,robot,identity
        if len(sim.scenes)!=1:
            raise InvalidStageState('single native scene required')

    def snapshot_path(self,entry):
        sha=entry['state_sha256']
        if (len(sha)!=64 or any(c not in '0123456789abcdef' for c in sha)
                or entry['state_ref']!='native-state:'+sha
                or entry.get('snapshot_format')!=FORMAT or entry['identity']!=self.identity):
            raise InvalidStageState('official snapshot identity mismatch')
        path=self.root/(sha+'.scene.json')
        if path.is_symlink() or digest(path)!=sha:
            raise InvalidStageState('official snapshot bytes changed')
        return path

    def refresh_predicates(self,predicates):
        from benchmarks.b1k2026.evaluation.task40_predicates import Task40Predicates
        return Task40Predicates(self.env.scene,self.robot,predicates.goals)

    def observe(self,entry):
        return physical_observation(self.env,entry['source']['start_action_index'])['truth']

    def probe_restore(self,entry,*,propagation_steps,roundtrip_atol,stability_atol):
        path=self.snapshot_path(entry)
        if type(propagation_steps) is not int or propagation_steps<1:
            raise ValueError('positive propagation budget required')
        expected=state_fields(json.loads(path.read_text()),self.robot.name)
        # env.reset loads the initial scene's empty particles but leaves the
        # native macro-particle allocator at its previous next ID. Use its
        # public reset lifecycle before scene.restore recreates the particles;
        # the complete saved registry must still pass exact discrete readback.
        for system in tuple(self.env.scene.active_systems.values()):
            system.reset()
        self.sim.restore([str(path)])
        restore_bindings(self.env.scene,self.env.task,entry['bindings'])
        if self.env.robots[0][0] is not self.robot:
            raise InvalidStageState('native restore replaced evaluator robot handle')
        current=pose_inventory(self.env.scene,self.robot)
        truth=self.observe(entry)
        errors=pose_errors(entry['pose_inventory'],current)
        saved=self.sim.save()
        if not saved or len(saved)!=1:
            raise InvalidStageState('native roundtrip save unavailable')
        fields=compare_state(expected,state_fields(json.loads(saved[0]),self.robot.name),
            atol=roundtrip_atol)
        # Native Simulator.load_state documents that derived spatial relations
        # need a physics step. Preserve their immediate readout as evidence,
        # but verify all six truths against the capture after propagation.
        immediate_keys=('open','toggled_on','held','grasp_unknown')
        roundtrip=dict(passed=within_pose(errors,roundtrip_atol) and fields['passed']
            and all(truth[k]==entry['truth'][k] for k in immediate_keys)
            and not truth['grasp_unknown'],pose_errors=errors,state_fields=fields,
            truth=truth,expected_truth=entry['truth'],deferred_truth_fields=['inside','on_bar'])
        # Physics-only ticks, no zero-action command and no reset after restore.
        for _ in range(propagation_steps):
            self.sim.step_physics()
        # A bare physics tick refreshes native tensorized relation mirrors;
        # discard per-object memoized values read before that refresh.
        for obj in self.env.scene.objects:
            obj.clear_states_cache()
        stable_truth=self.observe(entry)
        drift=pose_errors(current,pose_inventory(self.env.scene,self.robot))
        stability=dict(passed=within_pose(drift,stability_atol) and stable_truth==entry['truth']
            and not stable_truth['grasp_unknown'],pose_errors=drift,truth=stable_truth,
            expected_truth=entry['truth'])
        return dict(roundtrip=roundtrip,stability=stability,propagation_steps=propagation_steps,
            roundtrip_atol=roundtrip_atol,stability_atol=stability_atol)

    def restore(self,entry):
        proof=entry.get('verification',{})
        if (entry.get('restore_verified') is not True or
                any(proof.get(k) is not True for k in ('initial_precondition_true','initial_goal_false','remainder_success'))):
            raise InvalidStageState('official stage not physically certified')
        result=self.probe_restore(entry,propagation_steps=proof['propagation_steps'],
            roundtrip_atol=proof['roundtrip_atol'],stability_atol=proof['stability_atol'])
        if not result['roundtrip']['passed'] or not result['stability']['passed']:
            raise InvalidStageState('official stage restore or stability failed')
        return result
