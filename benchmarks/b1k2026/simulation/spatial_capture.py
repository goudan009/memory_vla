"""Zero-action certified native restore and one real diagnostic request."""
import json
from pathlib import Path
import shlex

MODE = 'native_spatial_capture'
SOURCE = 'benchmarks/b1k2026/simulation/spatial_capture.py'


def resolve(project, job, episode):
    from benchmarks.b1k2026.stages.registry import StageRegistry
    from benchmarks.b1k2026.evaluation.stage_bundle import load_bundle, catalog_root
    from .official_stage_store import PROTOCOL
    from .geometry_capture import GRAB_STAGE
    registry=StageRegistry.load(catalog_root(project)/'task040.json')
    resolved=load_bundle(project,registry,job)
    bundle=resolved['bundle']
    if bundle['protocol']!=PROTOCOL or bundle['source_episode_id']!=episode:
        raise ValueError('exact original physical certification required')
    rows=[r for r in resolved['certified'].values() if r['stage_id']==GRAB_STAGE]
    if len(rows)!=1:
        raise ValueError('one certified grasp required')
    return registry,resolved,rows[0]


def prepare(manager,request,sources):
    from workbench.jobs.benchmarks import local_gpus
    from benchmarks.b1k2026.evaluation.workbench import B1K2026EvaluationMixin
    from benchmarks.b1k2026.data.manifest import digest
    if set(request)-{'observation_job'}!={'kind','mode','gpu','episode','capture_job','notes','host','port','unit_id','checkpoint_sha256'}:
        raise ValueError('explicit bounded spatial request required')
    if request['episode'] not in (8187,8182,8188) or request['gpu']!=1 or request['host']!='172.28.62.17' or request['port']!=5585:
        raise ValueError('diagnostic resources differ from authorized fixed plan')
    if request['checkpoint_sha256']!='925ffae399e3e129a3485d18ad9b5fe5f3bd58f96fe7a23c3016d3b7851bd1da':
        raise ValueError('fixed trained 20k identity required')
    registry,resolved,row=resolve(manager.root,request['capture_job'],request['episode'])
    if request.get('observation_job'):
        prior=manager._directory(request['observation_job'])
        receipt=json.loads((prior/'restore.native_spatial_capture.json').read_text())
        old=json.loads((prior/'restore-spec.json').read_text())['spatial_capture']
        if (old['episode']!=request['episode'] or old['capture_job']!=request['capture_job'] or
            not receipt['restore']['roundtrip']['passed'] or not receipt['restore']['stability']['passed'] or
            digest(prior/'raw_observation.npz')!=receipt['observation_sha256']):
            raise ValueError('real restored observation provenance changed')
    native=B1K2026EvaluationMixin._v12_config()
    files=sorted(set(sources)|{SOURCE,'benchmarks/b1k2026/simulation/geometry_capture.py'})
    frozen=json.loads((resolved['root']/'restore-spec.json').read_text())
    spec=dict(protocol='eng028-native-spatial-first-decision-v1',requests=frozen['requests'],
        registry_sha256=registry.sha256,behavior_revision=resolved['bundle']['identity']['behavior_revision'],
        behavior_root=str(native['behavior_root']),python=str(native['behavior_python']),gpu=1,max_actions=1,
        modes=[MODE],source_sha256={name:digest(manager.root/name) for name in files},
        spatial_capture=dict(request,bundle_sha256=resolved['sha256'],state_ref=row['state_ref']))
    gpu=next(g for g in local_gpus() if g['index']==1)
    argv=['python3','-m','benchmarks.b1k2026.simulation.restore_probe','--spec','{run}/restore-spec.json','--output','{run}/restore.json']
    return dict(config=dict(request,benchmark='b1k2026',category='engineering_test'),title='ENG028 real spatial decision',
        gpu=gpu,required_free_mb=16000,ready=gpu['free_mb']>=16000,source_files=files,commands=[shlex.join(argv)],
        stages=[dict(name='Certified observation and bounded native decision',argv=argv,report='restore.json',spec=spec,spec_file='restore-spec.json')])


def run(spec,output,write):
    import numpy as np
    import omnigibson as og
    from omnigibson.eval.utils.eval_utils import seed_everything
    from omnigibson.eval.policies import WebsocketPolicy
    from .stage_scene import load_raw_scene
    from .official_stage_store import OfficialSceneStore
    from .geometry_capture import capture_observation,GRAB_STAGE
    from benchmarks.b1k2026.evaluation.task40_predicates import Task40Predicates
    from benchmarks.b1k2026.data.manifest import digest
    r=spec['spatial_capture']
    registry,resolved,row=resolve(Path(__file__).resolve().parents[3],r['capture_job'],r['episode'])
    if resolved['sha256']!=r['bundle_sha256'] or row['state_ref']!=r['state_ref']:
        raise ValueError('physical source changed')
    b=resolved['bundle'];entry=b['entries'][row['occurrence_id']]
    if r.get('observation_job'):
        prior=output.parent.parent/r['observation_job']
        receipt=json.loads((prior/'restore.native_spatial_capture.json').read_text())
        if digest(prior/'raw_observation.npz')!=receipt['observation_sha256']:
            raise ValueError('actual observation bytes changed')
        with np.load(prior/'raw_observation.npz') as data:
            obs={k:data[k].copy() for k in data.files}
        cal=json.loads((prior/'camera_calibration.json').read_text())
        restored=receipt['restore']
    else:
        seed_everything(b['settings']['seed'])
        env,robot,identity,_,roles=load_raw_scene(b['raw_request'],spec['behavior_root'],registry.sha256,b['identity']['behavior_revision'])
        if identity!=b['identity']:
            raise ValueError('native scene/controller identity changed')
        env.reset()
        store=OfficialSceneStore(resolved['root']/'snapshots',og.sim,env,robot,identity)
        restored=store.restore(entry)
        predicates=Task40Predicates(env.scene,robot,b['goals'])
        if not predicates.precondition(dict(stage_id=GRAB_STAGE,goal_ref=row['goal_ref'])) or predicates.goal(row['goal_ref']):
            raise ValueError('certified grasp start not valid')
        obs,cal=capture_observation(env,robot,roles,og.sim.render)
    path=output.parent/'raw_observation.npz'
    np.savez_compressed(path,**obs)
    write(output.parent/'camera_calibration.json',cal)
    write(output,dict(passed=False,control_actions=0,restore=restored,phase='requesting-real-policy',observation_sha256=digest(path)))
    policy=WebsocketPolicy(host=r['host'],port=r['port'],allow_reconnect=False)
    request=dict(obs,__spatial_diagnostic__=dict(unit_id=r['unit_id'],source_episode_id=r['episode'],
        state_ref=row['state_ref'],bundle_sha256=resolved['sha256'],capture_job=output.parent.name,
        decision_id='restore-first'))
    action=policy.forward(request).numpy()
    if action.shape[-1]!=23 or not np.isfinite(action).all():
        raise ValueError('invalid native physically decoded action')
    np.save(output.parent/'physical_action.npy',action)
    write(output,dict(passed=True,control_actions=0,restore=restored,action_shape=list(action.shape),
        source_episode_id=r['episode'],unit_id=r['unit_id'],checkpoint_sha256=r['checkpoint_sha256'],
        observation_sha256=digest(path),phase='real-native-decision-complete'))
    return 0
