"""Registered gr00t_cpu actual-native processor contract, no model or GPU."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from types import SimpleNamespace
import numpy as np
from gr00t.data.state_action.state_action_processor import StateActionProcessor
from gr00t.data.types import ModalityConfig
from gr00t.data.utils import to_json_serializable
from benchmarks.b1k2026.training import action_zscore as z
from benchmarks.b1k2026.training.quantile_baseline import install_processor

def values(shape):
    return {k:np.full(shape,v).tolist() for k,v in (("min",-3.),("max",3.),
                  ("mean",.2),("std",.5),("q01",-2.),("q99",2.))}

stats={z.TAG:{"state":{k:values(d) for k,d in z.STATE_DIMS.items()},
              "action":{k:values(d) for k,d in z.ACTION_DIMS.items()},
              "relative_action":{k:values((16,z.ACTION_DIMS[k])) for k in z.RELATIVE}}}
# Task40's constant left gripper is handled by native zero-variance convention.
stats[z.TAG]["action"]["left_gripper"]={k:[0. if k=="std" else 1.] for k in ("min","max","mean","std","q01","q99")}
modes={z.TAG:{"state":ModalityConfig([0],list(z.STATE_DIMS)),
        "action":ModalityConfig(list(range(16)),list(z.ACTION_DIMS),action_configs=[
            {"rep":"RELATIVE" if k in z.RELATIVE else "ABSOLUTE",
             "type":"NON_EEF","format":"DEFAULT","state_key":k if k in z.RELATIVE else None}
             for k in z.ACTION_DIMS])}}
config=SimpleNamespace(data=SimpleNamespace(modality_configs=modes),
                       model=SimpleNamespace(use_mean_std=False))
flags=dict(use_percentiles=True,clip_outliers=True,use_relative_action=True)
install_processor()
a=StateActionProcessor(modes,stats,**flags)
state={k:np.full((1,d),4.) for k,d in z.STATE_DIMS.items()}
action={k:np.full((16,d),2.) for k,d in z.ACTION_DIMS.items()}
action["left_gripper"].fill(1.)
state_a=a.apply_state(state,z.TAG)
z.configure_train(config)
assert not modes[z.TAG]["action"].mean_std_embedding_keys
z.install_native_adapter(train_reference=stats)
bc=config.data.modality_configs
b=StateActionProcessor(bc,stats,**flags)
merged=deepcopy(stats)
merged[z.TAG]["relative_action"]["torso"]["std"][0][0]=.499
b.set_statistics(merged,override=True)
expected=z.receipt(stats,raw_reference=True)
z.verify_loaded_processor(SimpleNamespace(use_mean_std=True,state_action_processor=b),expected)
encode=b.apply_action(action,z.TAG,state)
for key in z.ACTION_DIMS:
    entry=stats[z.TAG]["relative_action" if key in z.RELATIVE else "action"][key]
    x=action[key]-(state[key][-1] if key in z.RELATIVE else 0.)
    mean,std=np.asarray(entry["mean"]),np.asarray(entry["std"])
    target=np.where(std>0,(x-mean)/np.where(std>0,std,1.),x)
    np.testing.assert_allclose(encode[key],target,rtol=0,atol=1e-12)
    if key!="left_gripper":assert np.max(np.abs(encode[key]))>1.
roundtrip=b.unapply_action(encode,z.TAG,state)
for key in z.ACTION_DIMS:
    np.testing.assert_allclose(roundtrip[key],action[key],rtol=0,atol=1e-12)
for _ in range(20):
    with ThreadPoolExecutor(2) as pool:
        future=pool.submit(b.apply_action,action,z.TAG,state)
        s=pool.submit(b.apply_state,state,z.TAG).result()
        for key in s:np.testing.assert_array_equal(s[key],state_a[key])
        future.result()
assert b.clip_outliers is True
serialized={"use_mean_std":True,**flags,"modality_configs":to_json_serializable(b.modality_configs)}
assert z.verify_serialized(serialized,b.statistics)==expected
reload=StateActionProcessor(serialized["modality_configs"],b.statistics,**flags)
z.verify_loaded_processor(SimpleNamespace(use_mean_std=True,state_action_processor=reload),expected)
for key,value in reload.apply_action(action,z.TAG,state).items():
    np.testing.assert_array_equal(value,encode[key])
print("ISSUE117_B_NATIVE_CPU_PASS: original state bitwise; six actions native Z-score unclipped; native inverse; zero variance; concurrent state; train stats and serialization")

# Exercise the real high-level native save_pretrained/from_pretrained paths.
# Substitute only visual/tokenizer construction (no downloads/models), not
# the native constructor, state/action processor, serialization or reload.
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from gr00t.model.gr00t_n1d7 import processing_gr00t_n1d7 as high
with patch.object(high,"build_processor",return_value=SimpleNamespace(tokenizer=SimpleNamespace())), \
     patch.object(high,"build_image_transformations",return_value=(None,None)), \
     patch.object(high.Gr00tN1d7Processor,"data_collator_class",return_value=None):
    proc=high.Gr00tN1d7Processor(modality_configs=bc,statistics=stats,use_mean_std=True,**flags)
    proc.set_statistics(merged,override=True)
    z.verify_loaded_processor(proc,expected)
    with TemporaryDirectory() as d:
        proc.save_pretrained(d)
        cfg=json.loads((Path(d)/"processor_config.json").read_text())["processor_kwargs"]
        saved=json.loads((Path(d)/"statistics.json").read_text())
        assert z.verify_serialized(cfg,saved)==expected
        restored=high.Gr00tN1d7Processor.from_pretrained(d,local_files_only=True)
        z.verify_loaded_processor(restored,expected)
        for key,value in restored.state_action_processor.apply_action(action,z.TAG,state).items():
            np.testing.assert_array_equal(value,encode[key])
print("ISSUE117_B_NATIVE_HIGH_LEVEL_SAVE_RELOAD_PASS: real native processor serialization, visual constructor stub only")
