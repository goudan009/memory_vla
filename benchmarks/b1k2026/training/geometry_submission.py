"""V0.1-only integration of genuine geometry acceptance into the existing worker."""
import copy
import hashlib
import json
from pathlib import Path

VERSION = 'V_0_1'
CODE = 'v01'
SOURCE_FILES = (
    'benchmarks/b1k2026/kinematic_spatial_residual.py',
    'benchmarks/b1k2026/kinematic_camera_geometry.py',
    'benchmarks/b1k2026/kinematic_geometry_inputs.py',
    'benchmarks/b1k2026/kinematic_geometry_overlay.py',
    'benchmarks/b1k2026/kinematic_spatial_overlay.py',
    'benchmarks/b1k2026/kinematic_pixel_trace.py',
    'benchmarks/b1k2026/offline_processor.py',
    'benchmarks/b1k2026/training/geometry_submission.py',
)


def read_verified(record):
    if not isinstance(record, dict) or set(record) != {'path','sha256'}:
        raise ValueError('hash-pinned actual geometry receipt required')
    p=Path(record['path']).resolve(strict=True)
    if hashlib.sha256(p.read_bytes()).hexdigest()!=record['sha256']:
        raise ValueError('geometry receipt SHA256 mismatch: '+str(p))
    return json.loads(p.read_text())


def validate_recipe(request):
    ft=request['finetune']; tr=request['training']
    if request.get('sampling_mode','native_shards') not in ('native_shards','global_random'):
        raise ValueError('unknown V0.1 sampling mode')
    locked=dict(tune_llm=False,tune_visual=False,tune_projector=True,tune_diffusion_model=True,
        state_dropout_prob=.2,global_batch_size=16,gradient_accumulation_steps=4,
        dataloader_num_workers=0,learning_rate=1e-5,weight_decay=1e-5,warmup_ratio=0,
        max_steps=20000,save_steps=2000,shard_size=1024,episode_sampling_rate=.1,num_shards_per_epoch=100000)
    expected=dict(optim='adamw_torch_fused',lr_scheduler_type='constant',max_grad_norm=1,
        bf16=True,tf32=True,fp16=False,logging_steps=10,save_total_limit=0,
        save_only_model=False,eval_strategy='no',use_ddp=True)
    if ft!=locked or tr!=expected:
        raise ValueError('V0.1 must retain approved Train008 LR/freeze/optimizer/precision/sampling recipe')
    if (request.get('gpus')!=[2,3] or request.get('microbatch')!=8
            or request.get('effective_batch')!=64 or request.get('seed')!=42
            or request.get('observation_stride')!=1 or request.get('sampling_phase',0)!=0
            or request.get('video_backend')!='torchcodec' or request.get('decode_only_used_frames') is not True
            or request.get('gradient_checkpointing') is not True
            or request.get('checkpoint_steps')!=[4000,6000,12000,20000]):
        raise ValueError('V0.1 requires approved 2x8x4 batch64 seed42 and save4/6/12/20k')
    if request.get('engineering_only'):
        if (request.get('preflight_only') is not True or request.get('stop_after_steps')!=4
                or request.get('pause_after_steps')!=2):
            raise ValueError('V0.1 engineering route is exactly four steps with strict pause at two')
    elif request.get('stop_after_steps') is not None or request.get('pause_after_steps') is not None:
        raise ValueError('V0.1 formal training retains complete20k budget')


def verify_geometry(plan, *, starting=False):
    """Re-read real evidence; never turn a client boolean into acceptance."""
    request=plan['request']; evidence=request['geometry_acceptance']
    if set(evidence)!={'inputs','model','train_job','runtime_source'}:
        raise ValueError('V0.1 needs actual inputs/model/original Train008/source receipts')
    inputs=read_verified(evidence['inputs']); model=read_verified(evidence['model'])
    original=read_verified(evidence['train_job'])
    reference=request['kinematic_geometry']['reference']
    if (not inputs.get('passed') or inputs.get('mode')!='inputs'
            or not model.get('passed') or model.get('mode')!='model'
            or inputs['identity']!=model['identity'] or inputs['identity']['reference']!=reference
            or inputs['identity']['train_job_sha256']!=evidence['train_job']['sha256']):
        raise ValueError('same actual Train008 geometry inputs/model acceptance required')
    result=model['model']
    if (result.get('zero_residual_final_action_max_abs')!=0 or result.get('decoded_actions_exact') is not True
            or result.get('reload_final_action_max_abs')!=0 or result.get('reload_decoded_actions_exact') is not True
            or result.get('reload_adapter_exact') is not True or len(result.get('gradient_checks',[]))!=2
            or not all(g.get('native_nonzero') for g in result['gradient_checks'])
            or result['base_checkpoint']!=request['base_checkpoint'] or result['base_sha256']!=request['base_sha256']):
        raise ValueError('real zero-residual/gradient/reload/generic-base acceptance incomplete')
    source=Path(evidence['runtime_source']).resolve(strict=True)
    manifest=json.loads((source/'web_source_manifest.json').read_text())
    for name in SOURCE_FILES[:-1]:
        expected=manifest['files'].get(name)
        if not expected or hashlib.sha256((source/name).read_bytes()).hexdigest()!=expected:
            raise ValueError('accepted geometry source mismatch: '+name)
        if hashlib.sha256((Path(plan['adapter_root'])/name).read_bytes()).hexdigest()!=expected:
            raise ValueError('geometry execution differs from real v088 acceptance: '+name)
    if (original['run_id']!='b1k2026__v0__v00__train008'
            or original['data_manifest_sha256']!=plan['data_manifest_sha256']
            or original['stage_binding']!=plan['stage_binding']
            or original['request']['stage_selection']!=request['stage_selection']):
        raise ValueError('V0.1 must retain original Train008 exact stage and split')
    # The accepted original stage gate predates later same-run continuation
    # recipes. Verify its retained original formal proof, not a new recipe.
    from .stage_acceptance import verify_stage_acceptance
    accepted_path=Path(evidence['train_job']['path']).parent/'job-before-step006000.json'
    accepted=json.loads(accepted_path.read_text())
    if accepted['stage_binding']!=original['stage_binding'] or accepted['stage_acceptance']!=original['stage_acceptance']:
        raise ValueError('original stage acceptance changed across continuation')
    verify_stage_acceptance(accepted)
    from .stage_binding import _validate_binding
    _validate_binding(request,json.loads(Path(request['data_manifest']).read_text()),
                      plan['data_manifest_sha256'],plan['stage_binding'])
    calibration=read_verified(reference)
    historical=calibration.get('capture_provenance',{}).get('historical_dataset_calibration_verified')
    # Actual v083 schema stores the explicit evidence level at top-level provenance.
    if historical is None:
        historical=calibration.get('historical_dataset_calibration_verified',False)
    decision=None
    if request.get('calibration_decision') is not None:
        decision=read_verified(request['calibration_decision'])
        if (decision.get('decision')!='approve_reconstructed_official_replay_calibration'
                or decision.get('manifest_sha256')!=reference['sha256']
                or decision.get('historical_dataset_calibration_verified') is not False
                or decision.get('run_id')!=request['run_id']
                or not decision.get('user_authorization_quote') or not decision.get('authorized_at')):
            raise ValueError('explicit user scientific calibration decision record required')
    if starting and not request['engineering_only'] and historical is not True and decision is None:
        raise ValueError('historical_K_scientific_decision_required: measured official replay profile is not historical dataset calibration proof')
    if starting and not request['engineering_only']:
        from .acceptance import accepted_preflight
        from benchmarks.b1k2026.artifact_paths import project_root_from_output
        accepted_preflight(plan,project_root_from_output(plan['output'])/'training/b1k2026')
    return dict(protocol='v01-real-geometry-acceptance-v1',historical_calibration_verified=historical is True,
                scientific_decision_required=historical is not True and decision is None,
                inputs=evidence['inputs'],model=evidence['model'])


def bind_geometry(plan):
    proof=verify_geometry(plan)
    plan['geometry_acceptance']=proof
    return proof


def validate_geometry_stage(plan):
    from .stage_submission import STAGE_TRAINING_PROTOCOL
    if plan.get('training_protocol')!=STAGE_TRAINING_PROTOCOL:
        raise ValueError('V0.1 must use existing stage worker protocol')
    return verify_geometry(plan)
