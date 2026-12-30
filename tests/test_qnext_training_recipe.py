import pytest
from benchmarks.b1k2026.training.quantile_baseline import QNEXT_RECIPE, BASE, BASE_SHA, validate_recipe, selected
from benchmarks.b1k2026.data.realized_a100 import MANIFEST,PARENT

def request():
    return dict(version='V_0_0',run_id='b1k2026__v0__v00__train024',engineering_only=False,formal_training_number=24,
        paired_baseline=QNEXT_RECIPE,data_manifest=str(MANIFEST),base_checkpoint=BASE,base_sha256=BASE_SHA,
        enqueue=True,depends_on=['b1k2026__v0__v00__train011'],gpus=[0],microbatch=32,effective_batch=64,minimum_free_mib=44000,
        seed=42,gradient_checkpointing=True,sampling_mode='global_random',observation_stride=1,sampling_phase=0,
        video_backend='torchcodec',decode_only_used_frames=True,data_preparation_workers=2,data_prefetch_shards=3,
        checkpoint_steps=[2000,5000,10000,15000,20000],stop_after_steps=20000,
        finetune=dict(tune_llm=False,tune_visual=False,tune_projector=True,tune_diffusion_model=True,state_dropout_prob=.2,
          global_batch_size=32,gradient_accumulation_steps=2,dataloader_num_workers=0,learning_rate=1e-4,
          weight_decay=1e-5,warmup_ratio=.05,max_steps=20000,save_steps=2000,shard_size=1024,episode_sampling_rate=.1,num_shards_per_epoch=100000),
        training=dict(optim='adamw_torch_fused',lr_scheduler_type='cosine',max_grad_norm=1.,bf16=True,tf32=True,fp16=False,logging_steps=10,
          save_total_limit=5,save_only_model=False,eval_strategy='no',use_ddp=False))

def test_recipe():
    q=request()
    assert selected(q)
    validate_recipe(q)
    with pytest.raises(ValueError):validate_recipe(dict(q,data_manifest=str(PARENT)))
    with pytest.raises(ValueError):validate_recipe(dict(q,finetune=dict(q['finetune'],state_dropout_prob=.5)))
    with pytest.raises(ValueError):validate_recipe(dict(q,whole_body_fk=True))


from pathlib import Path
import json
import hashlib
import numpy as np
from benchmarks.b1k2026.training import quantile_baseline as baseline
from benchmarks.b1k2026.contracts import STATE_GROUPS_2026, ACTION_GROUPS


def command_request():
    q = request()
    q.update(paired_baseline=baseline.COMMAND_RECIPE, data_manifest=str(baseline.COMMAND_MANIFEST),
             depends_on=[baseline.COMMAND_DEPENDENCY], gpus=[3],
             checkpoint_steps=[10000, 15000, 20000])
    q["finetune"].update(save_steps=5000)
    q["training"].update(save_total_limit=3)
    return q


def test_command_recipe_independent_and_old_gate_unchanged():
    for gpu in (0, 1, 2, 3):
        q = command_request()
        q["gpus"] = [gpu]
        assert selected(q)
        validate_recipe(q)
    q = command_request()
    for change in ({"gpus":[True]}, {"gpus":[4]}, {"gpus":[2,3]},
                   {"minimum_free_mib":43999}, {"data_manifest":str(MANIFEST)},
                   {"depends_on":["b1k2026__v0__v00__train011"]},
                   {"checkpoint_steps":[2000,5000,10000,15000,20000]},
                   {"paired_baseline":QNEXT_RECIPE}, {"seed":43}, {"whole_body_fk":{}},
                   {"gpu_sharing_group":"not-a-formal-control"}, {"video_decode_threads":1}):
        with pytest.raises(ValueError):
            validate_recipe(dict(q, **change))
    with pytest.raises(ValueError):
        validate_recipe(dict(q, finetune=dict(q["finetune"], state_dropout_prob=.5)))
    with pytest.raises(ValueError):
        validate_recipe(dict(request(), gpus=[2]))


def test_command_gate_with_authenticated_train_stats(tmp_path, monkeypatch):
    def write(path, data):
        path.write_text(json.dumps(data))
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def group_stats(width):
        shape = (width,) if type(width) is int else width
        return {name: np.full(shape, v).tolist() for name, v in (
            ("q01", -.1), ("q99", .1), ("min", -.2), ("max", .2),
            ("mean", 0.), ("std", .05))}

    train = tmp_path/"train"
    (train/"meta").mkdir(parents=True)
    raw = {"observation.state":group_stats(61), "action":group_stats(23)}
    relative = {k:group_stats((16,d)) for k,d in baseline.GROUPS.items()}
    files = {"meta/stats.json":write(train/"meta/stats.json", raw),
             "meta/relative_stats.json":write(train/"meta/relative_stats.json", relative)}
    manifest = tmp_path/"data_manifest.json"
    manifest_sha = write(manifest, {
        "statistics_scope":"each split independently; training uses train statistics only",
        "views":{"train":{"tasks":[40], "episodes":list(range(8000,8180)),
                          "path":str(train), "files":files},
                 "validation":{"episodes":list(range(8180,8200))}}})
    ref = {}
    for modality, source, slices in (("state","observation.state",STATE_GROUPS_2026),
                                      ("action","action",ACTION_GROUPS)):
        ref[modality] = {k:{field:values[a:b] for field,values in raw[source].items()}
                         for k,(a,b) in slices.items()}
    ref["relative_action"] = relative
    reference = tmp_path/"statistics.json"
    reference_sha = write(reference, {baseline.TAG:ref})
    for name,value in (("COMMAND_MANIFEST",manifest),("DATA_SHA",manifest_sha),
                       ("REFERENCE",reference),("REFERENCE_SHA",reference_sha)):
        monkeypatch.setattr(baseline, name, value)
    plan = {"request":command_request(), "data_manifest_sha256":manifest_sha}
    result = baseline.verify_plan(plan)
    assert result["comparison"] == "Train012"
    assert result["dataset_version"] == "task40-original-control-command-v1"
    assert result["reference_sha256"] == reference_sha
    assert result["effective_bounds_sha256"]
    # Native serializer stores Enum.name (uppercase), not Enum.value. Verify
    # the exact save/reload contract before publishing a 20K checkpoint.
    checkpoint = tmp_path/"checkpoint"
    checkpoint.mkdir()
    write(checkpoint/"statistics.json", baseline.effective_statistics({baseline.TAG:ref}))
    reps = ["ABSOLUTE","RELATIVE","RELATIVE","ABSOLUTE","RELATIVE","ABSOLUTE"]
    anchors = [None,"torso","left_arm",None,"right_arm",None]
    cfg = {"processor_kwargs":{"use_relative_action":True,"use_percentiles":True,
        "clip_outliers":True,"modality_configs":{baseline.TAG:{
            "state":{"mean_std_embedding_keys":None},
            "action":{"mean_std_embedding_keys":None,"delta_indices":list(range(16)),
                      "modality_keys":["base","torso","left_arm","left_gripper","right_arm","right_gripper"],
                      "action_configs":[{"rep":rep,"state_key":anchor} for rep,anchor in zip(reps,anchors)]}}}}}
    write(checkpoint/"processor_config.json", cfg)
    assert baseline.verify_saved(checkpoint, plan["request"])["effective_bounds_sha256"] == result["effective_bounds_sha256"]
    action_cfg = cfg["processor_kwargs"]["modality_configs"][baseline.TAG]["action"]
    for field, invalid in (("rep","relative"),("state_key","left_arm")):
        original = action_cfg["action_configs"][1][field]
        action_cfg["action_configs"][1][field] = invalid
        write(checkpoint/"processor_config.json", cfg)
        with pytest.raises(ValueError, match="serialized native quantile/H16 contract changed"):
            baseline.verify_saved(checkpoint, plan["request"])
        action_cfg["action_configs"][1][field] = original
    cfg["processor_kwargs"]["clip_outliers"] = False
    write(checkpoint/"processor_config.json", cfg)
    with pytest.raises(ValueError, match="serialized native quantile/H16 contract changed"):
        baseline.verify_saved(checkpoint, plan["request"])
    with pytest.raises(ValueError):
        baseline.verify_plan(dict(plan, data_manifest_sha256="unexpected"))
    # Even an explicitly re-pinned but incorrect reference must fail against
    # the immutable train-side quantile records.
    ref["action"]["base"]["q01"][0] = -.3
    monkeypatch.setattr(baseline, "REFERENCE_SHA", write(reference, {baseline.TAG:ref}))
    with pytest.raises(ValueError, match="train-only quantile mismatch"):
        baseline.verify_plan(plan)
    ref["action"]["base"]["q01"][0] = -.1
    monkeypatch.setattr(baseline, "REFERENCE_SHA", write(reference, {baseline.TAG:ref}))
    raw["action"]["q01"][0] = -.4
    write(train/"meta/stats.json", raw)
    with pytest.raises(ValueError, match="statistics identity changed"):
        baseline.verify_plan(plan)


def test_command_mcp_shape_and_registered_plan():
    from workbench.mcp.job_control import _request_config
    from workbench.experiments.catalog import workflow_plans
    q = command_request()
    q.update(initiator="agent", device="a100", benchmark="b1k2026",
             notes="Issue 117 C command-label control", agent_plan={"version":"v209","node":"command-train"})
    cfg = _request_config("training", q)
    validate_recipe(cfg)
    root = Path(__file__).resolve().parents[1]/"Output/B1k2026/v0/v00"
    plan = workflow_plans(root)["versions"][-1]
    assert plan["version"] == "v210"
    assert {"command-train","zscore-train"} <= {node["id"] for node in plan["nodes"]}

def test_zscore_recipe_retains_t012_and_c():
    from benchmarks.b1k2026.training import action_zscore as z
    q = command_request()
    q.update(paired_baseline=z.RECIPE,data_manifest=str(MANIFEST),gpus=[2])
    assert selected(q)
    validate_recipe(q)
    for change in ({"data_manifest":str(PARENT)}, {"gpus":[True]}, {"gpus":[2,3]},
                   {"depends_on":["b1k2026__v0__v00__train011"]}, {"seed":43},
                   {"whole_body_fk":{}}, {"action_normalization":{"clip":True}}):
        with pytest.raises(ValueError):
            validate_recipe(dict(q,**change))
    from workbench.mcp.job_control import _request_config
    q.update(initiator="agent",device="a100",benchmark="b1k2026",
             notes="Issue 117 B",agent_plan={"version":"v210","node":"zscore-train"})
    validate_recipe(_request_config("training",q))


def test_zscore_serialization_contract():
    from benchmarks.b1k2026.training import action_zscore as z
    from copy import deepcopy
    def values(shape):
        return {k:np.full(shape,v).tolist() for k,v in (("min",-3.),("max",3.),
                     ("mean",.2),("std",.5),("q01",-2.),("q99",2.))}
    stats={z.TAG:{"state":{k:values(d) for k,d in z.STATE_DIMS.items()},
                  "action":{k:values(d) for k,d in z.ACTION_DIMS.items()},
                  "relative_action":{k:values((16,z.ACTION_DIMS[k])) for k in z.RELATIVE}}}
    cfg={"use_mean_std":True,"clip_outliers":True,"use_relative_action":True,"use_percentiles":True,
         "modality_configs":{z.TAG:{"state":{"modality_keys":list(z.STATE_DIMS),"delta_indices":[0]},
         "action":{"modality_keys":list(z.ACTION_DIMS),"delta_indices":list(range(16)),
                   "mean_std_embedding_keys":list(z.ACTION_DIMS),"action_configs":[
                   {"rep":"RELATIVE" if k in z.RELATIVE else "ABSOLUTE","state_key":k if k in z.RELATIVE else None}
                   for k in z.ACTION_DIMS]}}}}
    expected=z.receipt(stats,raw_reference=True)
    assert z.verify_serialized(cfg,stats)==expected
    assert expected["action_clip_outliers"] is False
    assert expected["state_clip_outliers"] is True
    for field in ("use_mean_std","clip_outliers","use_percentiles","use_relative_action"):
        with pytest.raises(ValueError):
            z.verify_serialized(dict(cfg,**{field:False}),stats)
    bad=deepcopy(cfg);bad["modality_configs"][z.TAG]["state"]["mean_std_embedding_keys"]=["torso"]
    with pytest.raises(ValueError):z.verify_serialized(bad,stats)
    bad=deepcopy(stats);bad[z.TAG]["relative_action"]["torso"]["std"][0][0]=0.
    with pytest.raises(ValueError):z.receipt(bad,raw_reference=True)
    bad[z.TAG]["relative_action"]["torso"]["std"][0][0]=-1.
    with pytest.raises(ValueError):z.receipt(bad)
