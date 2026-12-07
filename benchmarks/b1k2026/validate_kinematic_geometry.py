"""Isolated real-input / full-model acceptance. Never submits a training job.

Reads the exact Train008 split and an actual raw simulator observation
capture. Writes receipts and (model phase only) an isolated HF checkpoint.
No fabricated input fallback. See docs/v1_2/kinematic-geometry-acceptance.md.
"""
import argparse
import copy
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import sys

import numpy as np

from .kinematic_geometry_inputs import (
    load_reference, verify_usd_mounts, verify_intrinsic_evidence,
    verify_recorded_conventions, training_metadata, qwen_parameters,
    batch_evidence, attach_fresh_adapter,
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False))


def seed_all(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_native_transform(transform, seed):
    """Reset immediately before each sample; support native 1.x and 2.x RNGs."""
    seed_all(seed)
    setter = getattr(transform, "set_random_seed", None)
    if callable(setter):
        setter(seed)
        return
    import albumentations as A
    # 1.4.18 ReplayCompose uses global Python/numpy RNGs, unlike v2.
    # The subsequent assert_native_batch still verifies exact native encoding.
    if A.__version__ != "1.4.18" or not isinstance(transform, A.ReplayCompose):
        raise ValueError("unverified native augmentation RNG API: " + A.__version__)
    state_setter = getattr(transform, "set_random_state", None)
    if callable(state_setter):
        state_setter(np.random.default_rng(seed), random.Random(seed))


def receipt_identity(args):
    return dict(reference={"path":str(Path(args.manifest).resolve()),"sha256":args.manifest_sha256},
                train_job_sha256=sha(args.train_job) if args.train_job else None,
                observation_sha256=sha(args.obs_npz) if args.obs_npz else None)


def read_observation(args):
    path = Path(args.obs_npz)
    receipt = json.loads(Path(args.obs_receipt).read_text())
    if receipt.get("sha256") != sha(path) or not receipt.get("snapshot_sha256") or not receipt.get("source_job"):
        raise ValueError("real observation capture provenance missing/mismatched")
    if receipt.get("source") != "native_simulator_observation":
        raise ValueError("inference receipt must be an actual simulator observation")
    with np.load(path,allow_pickle=False) as npz:
        obs = {k:npz[k] for k in npz.files}
    return obs,receipt


def prepare(args, ref):
    from .training.worker import native_config, prepare_geometry_source
    from .data.manifest import verify_manifest, digest
    from .training.stage_binding import stage_dataset_factory
    from .training.stage_submission import validate_stage_training_plan
    # Original job.json is read-only. The clone below is only used to
    # construct the native config; neither train() nor experiment.run() is called.
    original = json.loads(Path(args.train_job).read_text())
    if original["request"].get("run_id","").split("__")[-1] != "train008":
        raise ValueError("real acceptance requires the approved Train008 data recipe")
    if not original.get("stage_binding"):
        raise ValueError("Train008 exact grasp-stage binding missing")
    request = original["request"]
    manifest = verify_manifest(request["data_manifest"])
    if digest(request["data_manifest"]) != original["data_manifest_sha256"]:
        raise ValueError("Train008 dataset manifest changed")
    validate_stage_training_plan(original,manifest)
    if Path(original["upstream"]).resolve() != Path(args.source_root).resolve():
        raise ValueError("Train008 native source does not match provided pin")
    plan = copy.deepcopy(original)
    plan["version"] = "V_0_1"
    plan["request"]["kinematic_geometry"] = dict(reference=ref,overlay=str(Path(args.overlay).resolve()))
    config,ft = native_config(Path(args.output),plan,manifest)
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor
    from gr00t.data.types import MessageType
    from gr00t.policy.gr00t_policy import Gr00tPolicy
    from gr00t.eval.eval_b1k_wrapper import B1KPolicyWrapper
    processor = Gr00tN1d7Processor.from_pretrained(args.processor_checkpoint,
        modality_configs=config.data.modality_configs,kinematic_geometry_spec=ref,
        transformers_loading_kwargs={"trust_remote_code":True,"local_files_only":True},
        local_files_only=True)
    baseline = Gr00tN1d7Processor.from_pretrained(args.processor_checkpoint,
        modality_configs=config.data.modality_configs,
        transformers_loading_kwargs={"trust_remote_code":True,"local_files_only":True},
        local_files_only=True)
    if baseline.geometry_provider is not None:
        raise ValueError("baseline processor must be original native configuration")
    tag = EmbodimentTag.NEW_EMBODIMENT
    modality = config.data.modality_configs[tag.value]
    if list(modality["video"].delta_indices)!=[0] or list(modality["state"].delta_indices)!=[0]:
        raise ValueError("unexpected original decision state/video offsets")
    make_dataset=stage_dataset_factory(request,manifest,original["data_manifest_sha256"],
                                       binding=original["stage_binding"],execution_verified=True)
    dataset = make_dataset(dataset_path=manifest["views"]["train"]["path"],
        embodiment_tag=tag,modality_configs=modality,video_backend=config.data.video_backend,
        shard_size=config.data.shard_size,episode_sampling_rate=config.data.episode_sampling_rate,
        seed=config.data.seed,allow_padding=config.data.allow_padding,decode_only_used_frames=True)
    dataset.processor=processor
    provider=processor.geometry_provider
    qwen=qwen_parameters(processor.collator.processor,provider)
    image_order=list(modality["video"].modality_keys)
    loader=dataset.episode_loader
    # Three or more distinct observed configurations from legitimate grasp
    # anchors, with exact episode-local association. Decode just one actual
    # image per view for the end-to-end training check.
    anchors=[(i,int(a[len(a)//2])) for i,a in sorted(dataset._stage_anchors.items()) if len(a)]
    if len(anchors)<3:
        raise ValueError("not enough actual grab-stage episodes")
    chosen=[anchors[j] for j in np.linspace(0,len(anchors)-1,min(8,len(anchors)),dtype=int)]
    metadata=[]
    for i,frame in chosen:
        eid=int(loader.episodes_metadata[i]["episode_index"])
        frame_table=loader._load_parquet_data(eid)
        metadata.append(training_metadata(frame_table.iloc[frame]))
    convention_report=verify_recorded_conventions(provider,metadata)
    i,frame=chosen[0]
    eid=int(loader.episodes_metadata[i]["episode_index"])
    df=loader.load_episode(i,needed_video_indices=[frame])
    processor.train()
    baseline.train()
    seed_native_transform(processor.train_image_transform,42)
    sample=dataset.get_datapoint(df,frame)
    dataset.processor=baseline
    seed_native_transform(baseline.train_image_transform,42)
    native_sample=dataset.get_datapoint(df,frame)
    dataset.processor=processor
    train_batch=processor.collator([sample])
    native_train_batch=baseline.collator([native_sample])
    assert_native_batch(train_batch,native_train_batch)
    training_report=dict(source_episode_id=eid,frame_index=frame,
        image_order=image_order,counts=batch_evidence(train_batch,image_order,qwen["merge_size"]),
        recorded_fk_errors=sample["kinematic_sample"]["recorded_fk_errors"],
        image_traces={k:dict(original_hw=v.original_hw,augmented_hw=v.augmented_hw,
                            original_from_augmented=v.original_from_augmented.tolist())
                      for k,v in sample["kinematic_sample"]["views"].items()},
        native_encoding_exact=True,
        actual_patch_order=verify_actual_patch_order(processor,sample,train_batch,image_order,qwen))
    if not bool(train_batch["inputs"]["kinematic_geometry"]["body_valid"].all()):
        raise ValueError("chosen real training sample was natively dropped; choose another seed/real anchor for gradient acceptance")

    # Actual native serving wrapper and native Gr00tPolicy data methods,
    # with the same processor/checkpoint stats. No robot action is executed.
    obs,obs_receipt=read_observation(args)
    processor.eval()
    baseline.eval()
    def policy_for(p):
        policy=Gr00tPolicy.__new__(Gr00tPolicy)
        policy.processor=p
        policy.embodiment_tag=tag
        policy.modality_configs={k:v for k,v in p.get_modality_configs()[tag.value].items() if k!="rl_info"}
        policy.language_key=policy.modality_configs["language"].modality_keys[0]
        policy.collate_fn=p.collator
        return policy
    serving_modality=json.loads(Path(args.modality_config).read_text())
    prompt=args.prompt
    def observation_batch(p):
        policy=policy_for(p)
        wrapper=B1KPolicyWrapper(policy=policy,embodiment_tag=tag,modality_config=serving_modality,
                                 text_prompt=prompt,obs_size=tuple(args.obs_size))
        processed,b=wrapper.process_input(obs)
        if b!=1:
            raise ValueError("real preflight expects one captured decision")
        policy.check_observation(processed)
        samples=[]
        for unbatched in policy._unbatch_observation(processed):
            step=policy._to_vla_step_data(unbatched)
            samples.append(p([{"type":MessageType.EPISODE_STEP.value,"content":step}]))
        return policy,processed,samples,p.collator(samples)
    policy,processed,obs_samples,obs_batch=observation_batch(processor)
    baseline_policy,baseline_processed,_,native_obs_batch=observation_batch(baseline)
    assert_native_batch(obs_batch,native_obs_batch)
    inference_report=dict(provenance=obs_receipt,image_order=image_order,
        counts=batch_evidence(obs_batch,image_order,qwen["merge_size"]),
        image_traces={k:dict(original_hw=v.original_hw,augmented_hw=v.augmented_hw,
                            original_from_augmented=v.original_from_augmented.tolist())
                      for k,v in obs_samples[0]["kinematic_sample"]["views"].items()},
        native_encoding_exact=True,
        actual_patch_order=verify_actual_patch_order(processor,obs_samples[0],obs_batch,image_order,qwen))
    report=dict(training=training_report,inference=inference_report,pose_conventions=convention_report,
                qwen=qwen,source_revision=original["source_revision"])
    return report,(config,original,processor,policy,processed,train_batch,obs_batch,native_obs_batch,baseline_policy,baseline_processed)


def verify_actual_patch_order(processor, sample, batch, image_order, qwen):
    """Numerically check actual Qwen merged-cell ordering on real RGB pixels.

    Capture the real resize output of the installed image processor; then
    process all actual merged-cell crops without a second resize. Compare
    their concatenated pixel_values to the native complete image. This also
    compares the actual per-image output to the native collated stream.
    No synthetic images, guessed square grids, or assumed transpose order.
    """
    import torch
    ip=processor.collator.processor.image_processor
    images=sample["vlm_content"]["images"]
    packed=batch["inputs"]
    grids=packed["image_grid_thw"].cpu()
    actual_pixels=packed["pixel_values"].cpu()
    if len(images)!=len(image_order) or len(grids)!=len(images):
        raise ValueError("actual per-image pixel/token order count mismatch")
    merge,patch=qwen["merge_size"],qwen["patch_size"]
    cell=merge*patch
    report=[]
    offset=0
    for i,(key,img) in enumerate(zip(image_order,images)):
        captured=[]
        original_resize=ip.resize
        had_instance="resize" in vars(ip)
        previous=vars(ip).get("resize")
        def capture(*args,**kwargs):
            result=original_resize(*args,**kwargs)
            if not isinstance(result,torch.Tensor):
                raise ValueError("unverified installed Qwen resize output type")
            captured.append(result.detach().cpu().clone())
            return result
        ip.resize=capture
        try:
            whole=ip(images=[img],return_tensors="pt")
        finally:
            if had_instance:
                ip.resize=previous
            else:
                del ip.resize
        t,h,w=map(int,grids[i].tolist())
        if t!=1 or h%merge or w%merge or len(captured)!=1:
            raise ValueError(f"unverified single-frame resize/grid for {key}")
        resized=captured[0]
        if resized.ndim==4 and resized.shape[0]==1:
            resized=resized[0]
        if resized.ndim!=3 or tuple(resized.shape)!=(3,h*patch,w*patch):
            raise ValueError(f"actual Qwen resize shape does not match grid: {key} {tuple(resized.shape)}")
        if whole["image_grid_thw"].cpu().tolist()!=[[t,h,w]]:
            raise ValueError("single-image and collated actual grids differ")
        n=t*h*w
        full=whole["pixel_values"].cpu()
        torch.testing.assert_close(full,actual_pixels[offset:offset+n],rtol=0,atol=0)
        offset+=n
        crops=[resized[:,y:y+cell,x:x+cell].contiguous()
               for y in range(0,h*patch,cell) for x in range(0,w*patch,cell)]
        actual_cells=ip(images=crops,do_resize=False,return_tensors="pt")
        if actual_cells["image_grid_thw"].cpu().tolist()!=[[1,merge,merge]]*len(crops):
            raise ValueError("Qwen cell probe did not preserve actual cell sizes")
        cells=actual_cells["pixel_values"].cpu()
        torch.testing.assert_close(cells,full,rtol=0,atol=0,
                                   msg=f"native merged-cell row-major pixel order differs: {key}")
        report.append(dict(view=key,actual_resized_hw=list(resized.shape[-2:]),
                           grid=[t,h,w],checked_merged_cells=len(crops),max_abs_error=0.0))
    if offset!=len(actual_pixels):
        raise ValueError("unused native image patches")
    return report


def assert_native_batch(candidate, baseline):
    import torch
    a,b=candidate["inputs"],baseline["inputs"]
    extra={"kinematic_geometry","kinematic_image_mask"}
    if set(a)-extra!=set(b) or set(a)&extra!=extra:
        raise ValueError("native tensor key set changed")
    for k in b:
        torch.testing.assert_close(a[k],b[k],rtol=0,atol=0,msg=f"native encoding changed: {k}")


def model_acceptance(args,ref,prepared):
    import torch
    # Engineering comparisons require deterministic kernels; repeated calls
    # on this same model otherwise differ before any save/reload occurs.
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    from transformers import AutoModel,AutoProcessor
    from .contracts import checkpoint_digest
    config,original,processor,policy,processed,train_batch,obs_batch,native_obs_batch,baseline_policy,baseline_processed=prepared
    base=Path(original["request"]["base_checkpoint"])
    if checkpoint_digest(base)!=original["request"]["base_sha256"]:
        raise ValueError("original N1.7 base weight identity mismatch")
    if torch.device(args.device).type!="cuda":
        raise ValueError("real full-model acceptance requires explicitly assigned free CUDA device")

    def load_base():
        seed_all(42)
        model,info=AutoModel.from_pretrained(base,
            tune_llm=config.model.tune_llm,tune_visual=config.model.tune_visual,
            tune_projector=config.model.tune_projector,tune_diffusion_model=config.model.tune_diffusion_model,
            tune_vlln=config.model.tune_vlln,state_dropout_prob=config.model.state_dropout_prob,
            backbone_trainable_params_fp32=config.model.backbone_trainable_params_fp32,
            load_bf16=config.model.load_bf16,
            transformers_loading_kwargs={"trust_remote_code":True,"local_files_only":True},
            output_loading_info=True,local_files_only=True)
        missing=info.get("missing_keys",[])
        if any("mask_token" not in k for k in missing) or info.get("unexpected_keys") or info.get("mismatched_keys"):
            raise ValueError(f"original native weight load mismatch: {info}")
        if any("mask_token" in k for k in missing) and model.action_head.mask_token is not None:
            with torch.no_grad():
                model.action_head.mask_token.data.copy_(.02*torch.randn_like(model.action_head.mask_token))
        if model.action_head.kinematic_spatial is not None:
            raise ValueError("base checkpoint unexpectedly contains candidate weights")
        return model

    def actions(m,batch):
        m.eval()
        seed_all(1234)
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            return m.get_action(**batch)["action_pred"].float().cpu()

    def serving_actions(m,p,raw_processed):
        # This is the real native Gr00tPolicy collation, BF16 conversion,
        # full flow integration and physical action decoding path.
        p.model=m
        try:
            m.eval()
            seed_all(1234)
            return p._get_action(raw_processed)[0]
        finally:
            del p.model

    def attach(m):
        native={k:(id(p),p.requires_grad) for k,p in m.named_parameters()}
        attach_fresh_adapter(m,ref)
        for k,p in m.named_parameters():
            if k in native and (id(p),p.requires_grad)!=native[k]:
                raise ValueError("native parameter identity/trainable flag changed")
        if torch.count_nonzero(m.action_head.kinematic_spatial.out.weight).item()!=0:
            raise ValueError("candidate output not zero at initialization")
        return native

    # Native serving precision. Re-load the original base for gradient
    # testing afterwards; never cast the training weights to BF16 and back.
    model=load_base().to(device=args.device,dtype=torch.bfloat16).eval()
    before=actions(model,native_obs_batch)
    decoded_before=serving_actions(model,baseline_policy,baseline_processed)
    attach(model)
    after=actions(model,obs_batch)
    torch.testing.assert_close(before,after,rtol=0,atol=0)
    decoded_after=serving_actions(model,policy,processed)
    if set(decoded_before)!=set(decoded_after):
        raise ValueError("native decoded action groups changed")
    for k in decoded_before:
        np.testing.assert_array_equal(decoded_before[k],decoded_after[k])
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # Fresh original base in native training precision. Real native
    # dropout and native FM labels/masks are retained.
    model=load_base().to(args.device)
    native_parameters=attach(model)
    adapter=model.action_head.kinematic_spatial
    initial_training_actions=actions(model,obs_batch)
    model.train()
    opt=torch.optim.AdamW(adapter.parameters(),lr=float(config.training.learning_rate))
    grad_report=[]
    for n in range(2):
        model.zero_grad(set_to_none=True)
        seed_all(42+n)
        # Match the original BF16 Trainer autocast without casting the
        # native FP32 trainable weights or changing optimizer precision.
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            result=model(**train_batch)
        loss=result["loss"]
        if not torch.isfinite(loss).all():
            raise ValueError("nonfinite real flow loss")
        loss.backward()
        grad={}
        for name,p in adapter.named_parameters():
            if p.grad is not None:
                if not torch.isfinite(p.grad).all():
                    raise ValueError("nonfinite adapter gradient: "+name)
                grad[name]=float(p.grad.float().norm())
        native_nonzero=False
        for k,p in model.named_parameters():
            if k in native_parameters and p.requires_grad and p.grad is not None:
                if not torch.isfinite(p.grad).all():
                    raise ValueError("nonfinite native gradient: "+k)
                native_nonzero |= bool(p.grad.detach().abs().max()>0)
        if not native_nonzero or not grad.get("out.weight",0):
            raise ValueError("no actual nonzero native/adapter gradient (check both native dropout masks)")
        if n==1 and not all(any(v>0 for k,v in grad.items() if k.startswith(prefix))
                            for prefix in ("geometry.","body_tree.","fused_tree.","k.","v.")):
            raise ValueError("real spatial branch did not receive second-step gradients")
        grad_report.append(dict(loss=float(loss.detach()),adapter_grad_norms=grad,native_nonzero=native_nonzero))
        opt.step()
    model.zero_grad(set_to_none=True)
    updated=actions(model,obs_batch)
    repeated=actions(model,obs_batch)
    torch.testing.assert_close(updated,repeated,rtol=0,atol=0)
    original_dtypes={k:str(v.dtype) for k,v in model.state_dict().items()}
    write(Path(args.output)/"gradient-evidence.json", dict(gradient_checks=grad_report,
          repeated_actions_exact=True, parameter_dtypes=original_dtypes))
    if torch.equal(updated,initial_training_actions):
        raise ValueError("adapter update produced no changed final action")
    checkpoint=Path(args.output)/"isolated-reload-checkpoint"
    if checkpoint.exists():
        raise ValueError("refusing to overwrite isolated checkpoint")
    model.save_pretrained(checkpoint)
    processor.save_pretrained(checkpoint)
    saved_adapter={k:v.detach().cpu().clone() for k,v in adapter.state_dict().items()}
    # Capture the actual serving output before unloading the saved model.
    # Casting now does not change the saved native training-precision weights.
    model.to(dtype=torch.bfloat16)
    updated_serving=serving_actions(model,policy,processed)
    # The loop variables may retain references to GPU parameters.
    del opt,adapter,model,result,loss,p
    gc.collect()
    torch.cuda.empty_cache()
    reloaded,info=AutoModel.from_pretrained(checkpoint,output_loading_info=True,local_files_only=True,
        transformers_loading_kwargs={"trust_remote_code":True,"local_files_only":True})
    if any(info.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys")):
        raise ValueError(f"candidate reload weight mismatch: {info}")
    reloaded.to(args.device).eval()
    dtype_changes={k:[original_dtypes[k],str(v.dtype)] for k,v in reloaded.state_dict().items()
                   if original_dtypes[k]!=str(v.dtype)}
    print("RELOAD_DTYPE_CHANGES",json.dumps(dtype_changes),flush=True)
    # Compare all saved native/candidate values before evaluating the action.
    from safetensors import safe_open
    saved_mismatches=[]
    actual_state=reloaded.state_dict()
    for shard in sorted(checkpoint.glob("*.safetensors")):
        with safe_open(shard,framework="pt",device="cpu") as saved:
            for name in saved.keys():
                expected=saved.get_tensor(name)
                actual=actual_state[name].detach().cpu()
                if not torch.equal(expected,actual):
                    saved_mismatches.append(name)
    write(Path(args.output)/"reload-evidence.json",dict(dtype_changes=dtype_changes,
          saved_value_mismatches=saved_mismatches))
    if saved_mismatches:
        raise ValueError("reload changed saved parameter values: "+repr(saved_mismatches[:10]))
    reloaded_processor=AutoProcessor.from_pretrained(checkpoint,local_files_only=True,
        transformers_loading_kwargs={"trust_remote_code":True,"local_files_only":True})
    reloaded_processor.eval()
    if (reloaded.config.kinematic_geometry_spec!=ref or
            reloaded_processor.kinematic_geometry_spec!=ref or
            reloaded.config.kinematic_spatial_config!=reloaded_processor.geometry_provider.model_spec()):
        raise ValueError("reload changed verified geometry schema")
    actual_adapter=reloaded.action_head.kinematic_spatial.state_dict()
    if set(actual_adapter)!=set(saved_adapter):
        raise ValueError("candidate reload state keys changed")
    for k,v in saved_adapter.items():
        torch.testing.assert_close(v,actual_adapter[k].cpu(),rtol=0,atol=0)
    policy.processor=reloaded_processor
    policy.collate_fn=reloaded_processor.collator
    from gr00t.data.types import MessageType
    reload_samples=[reloaded_processor([{"type":MessageType.EPISODE_STEP.value,
                                        "content":policy._to_vla_step_data(o)}])
                    for o in policy._unbatch_observation(processed)]
    reload_batch=reloaded_processor.collator(reload_samples)
    for k,v in obs_batch["inputs"].items():
        if k=="kinematic_geometry":
            for field,tensor in v.items():
                torch.testing.assert_close(tensor,reload_batch["inputs"][k][field],rtol=0,atol=0)
        else:
            torch.testing.assert_close(v,reload_batch["inputs"][k],rtol=0,atol=0)
    reload_actions=actions(reloaded,reload_batch)
    torch.testing.assert_close(updated,reload_actions,rtol=0,atol=0)
    reloaded.to(dtype=torch.bfloat16)
    reload_serving=serving_actions(reloaded,policy,processed)
    for k in updated_serving:
        np.testing.assert_array_equal(updated_serving[k],reload_serving[k])
    return dict(base_checkpoint=str(base),base_sha256=original["request"]["base_sha256"],
                zero_residual_final_action_max_abs=float((before-after).abs().max()),
                decoded_actions_exact=True,serving_precision="bfloat16",
                gradient_checks=grad_report,reload_adapter_exact=True,
                reload_final_action_max_abs=float((updated-reload_actions).abs().max()),
                reload_decoded_actions_exact=True,
                checkpoint=str(checkpoint),formal_training_started=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=["assets","inputs","model"],required=True)
    parser.add_argument("--manifest",required=True)
    parser.add_argument("--manifest-sha256",required=True)
    parser.add_argument("--source-root")
    parser.add_argument("--overlay")
    parser.add_argument("--train-job")
    parser.add_argument("--processor-checkpoint")
    parser.add_argument("--obs-npz")
    parser.add_argument("--obs-receipt")
    parser.add_argument("--modality-config")
    parser.add_argument("--prompt")
    parser.add_argument("--obs-size",nargs=2,type=int,default=[224,224])
    parser.add_argument("--asset-receipt")
    parser.add_argument("--input-receipt")
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--output",required=True)
    args=parser.parse_args()
    out=Path(args.output)
    if out.exists():
        raise ValueError("acceptance output must be a new isolated directory")
    out.mkdir(parents=True)
    identity=receipt_identity(args)
    ref=identity["reference"]
    provider=load_reference(ref)
    report=dict(mode=args.mode,identity=identity,passed=False)
    try:
        if args.mode=="assets":
            report.update(usd_mounts=verify_usd_mounts(provider),
                          intrinsics=verify_intrinsic_evidence(provider))
        else:
            required=("source_root","overlay","train_job","processor_checkpoint","obs_npz",
                      "obs_receipt","modality_config","prompt","asset_receipt")
            if any(not getattr(args,k) for k in required):
                raise ValueError("real input acceptance needs all actual source/data/observation/asset receipts")
            asset=json.loads(Path(args.asset_receipt).read_text())
            if not asset.get("passed") or asset.get("mode")!="assets" or asset["identity"]["reference"]["sha256"]!=ref["sha256"]:
                raise ValueError("real USD/intrinsic acceptance receipt missing")
            report["intrinsics"]=verify_intrinsic_evidence(provider)
            if args.mode=="model":
                previous=json.loads(Path(args.input_receipt).read_text()) if args.input_receipt else {}
                if not previous.get("passed") or previous.get("mode")!="inputs" or previous["identity"]!=identity:
                    raise ValueError("same real inputs must pass first")
            actual,prepared=prepare(args,ref)
            report.update(actual)
            if args.mode=="model":
                report["model"]=model_acceptance(args,ref,prepared)
        report["passed"]=True
    except Exception as e:
        report["error"]=repr(e)
        write(out/"receipt.json",report)
        raise
    write(out/"receipt.json",report)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
