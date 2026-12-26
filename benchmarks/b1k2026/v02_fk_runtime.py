"""V0.2 opt-in training runtime; metadata and FK never enter policy features."""
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

from .relative_quantile import RECIPE as QUANTILE_RECIPE, effective_statistics, bounds_digest

QNEXT_FK = "generic_fk_realized_qnext_v1"

def qnext_statistics():
    from .data.realized_a100 import accepted, reference_statistics
    receipt = accepted()
    stats = effective_statistics(reference_statistics())
    if bounds_digest(stats) != receipt["effective_bounds_sha256"]:
        raise ValueError("qnext FK bounds mismatch")
    return stats

ENV = "MEMORYVLA_V02_FK_SPEC"
PARENT_SHA = "2501efc173ef458104d9e352555049b06f3216d9b4cdd7cd275c9214678ff3a8"
STAT_SHA = "57fd54b62217da1ce12fbf8011ff65e2129b0d85638637c8d00f6a9e156c5d59"
CONFIG_SHA = "9716f939961fd410ebb41b1995498315784f9da89c6643e7c2beaaa29056b910"
_RUNTIME = None


def sample_metadata(episode_data, step_index):
    """Read actual full raw observation before native state dropout."""
    if not 0 <= step_index < len(episode_data):
        raise ValueError("V0.2 invalid episode anchor")
    raw = np.asarray(episode_data.iloc[step_index]["observation.state"], dtype=np.float32)
    if raw.shape != (61,) or not np.isfinite(raw).all():
        raise ValueError("V0.2 needs finite raw61")
    # Pinned R1Pro action delta indices are 0..15; checked at launch.
    valid = step_index + np.arange(16) < len(episode_data)
    return {"v02_fk_raw": raw.copy(), "v02_fk_valid": valid.astype(np.bool_)}


def _load_json(path, digest):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("V0.2 source fingerprint mismatch: " + str(path))
    return json.loads(data)


def initialize(spec_path, device):
    import torch
    from .kinematic_geometry_inputs import load_reference
    from .whole_body_fk_loss import WholeBodyFK
    from .r1pro_fk_action_decode import R1ProFKActionDecoder

    s = json.loads(Path(spec_path).read_text())
    quantile = s.get("recipe") in (QUANTILE_RECIPE, QNEXT_FK)
    fresh = s.get("recipe") in ("generic_fk_20k_v1", QUANTILE_RECIPE, QNEXT_FK)
    expected = {"parent_checkpoint","geometry_reference","job_dir","target_ratio"}
    if fresh:
        expected |= {"recipe","initialization_sha256"}
        if s["initialization_sha256"] != "6f381d7c9916112261c5d910ed1a54668c816fa3fb83b45ceef714f9b2b8546d":
            raise ValueError("fresh FK initialization digest mismatch")
    orientation_ratio = s.get("orientation_ratio")
    if orientation_ratio is not None:
        if s.get("recipe") != QNEXT_FK or orientation_ratio != .075:
            raise ValueError("pose FK requires corrected qnext and 7.5% orientation gradient target")
        expected.add("orientation_ratio")
    flow_time_schedule = s.get("flow_time_schedule")
    if flow_time_schedule is not None:
        from benchmarks.b1k2026.training.default_off_baselines import validate_flow_time_version
        flow_time_schedule = validate_flow_time_version("V_0_2", flow_time_schedule)
        expected.add("flow_time_schedule")
    if set(s) != expected:
        raise ValueError("invalid V0.2 runtime contract")
    if s.get("recipe") == QNEXT_FK:
        stats = qnext_statistics()
    else:
        parent = Path(s["parent_checkpoint"]).resolve(strict=True)
        if parent.name != "checkpoint" or parent.parent.name != "step020000" or parent.parent.parent.name != "train009":
            raise ValueError("V0.2 must initialize from original Train009 20k")
        manifest = json.loads((parent / "checkpoint_manifest.json").read_text())
        if (manifest.get("run_id") != "b1k2026__v0__v00__train009"
                or manifest.get("optimizer_step") != 20000
                or manifest.get("checkpoint_sha256") != PARENT_SHA):
            raise ValueError("V0.2 parent identity mismatch")
        stats = _load_json(parent / "statistics.json", STAT_SHA)
        if quantile:
            stats = effective_statistics(stats)
        _load_json(parent / "processor_config.json", CONFIG_SHA)
    geometry = load_reference(s["geometry_reference"])
    fk = WholeBodyFK(geometry, tcp_links=("left_gripper_link","right_gripper_link"),
                    tcp_offsets=[[0,0,-.06],[0,0,-.06]], dt=1/30,
                    velocity_frame="body").to(device)
    if set(fk.needed_actions) != set(range(23)) - {14,22}:
        raise ValueError("V0.2 FK action mapping does not cover all body commands")
    decoder = R1ProFKActionDecoder(stats).to(device)
    target = float(s["target_ratio"])
    if not (target == .15 if fresh else .05 <= target <= .10):
        raise ValueError("V0.2 target gradient ratio out of approved bounds")
    job = Path(s["job_dir"]).resolve(strict=True)
    weight_file = job / "v02_fk_calibration.json"
    weight, orientation_weight = None, None
    if weight_file.is_file():
        receipt = json.loads(weight_file.read_text())
        if (receipt.get("target_ratio") != target
                or receipt.get("parent_sha256") != s.get("initialization_sha256", PARENT_SHA)
                or (fresh and receipt.get("recipe") != s["recipe"])
                or receipt.get("flow_time_schedule") != flow_time_schedule
                or (quantile and receipt.get("effective_bounds_sha256") != bounds_digest(stats))):
            raise ValueError("V0.2 calibration lineage mismatch")
        if receipt.get("orientation_ratio") != orientation_ratio:
            raise ValueError("V0.2 orientation calibration lineage mismatch")
        if orientation_ratio is not None:
            orientation_weight = float(receipt["orientation_weight"])
            if not math.isfinite(orientation_weight) or orientation_weight <= 0:
                raise ValueError("V0.2 invalid orientation calibration")
        weight = float(receipt["weight"])
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError("V0.2 invalid saved calibration")
    return dict(fk=fk, decoder=decoder, target=target, weight=weight, job=job,
                weight_file=weight_file, count=0, fresh=fresh, recipe=s.get("recipe"),
                effective_bounds_sha256=bounds_digest(stats) if quantile else None,
                initialization_sha256=s.get("initialization_sha256", PARENT_SHA),
                calibration_batches=8 if fresh else 1, totals=None, calibration_count=0,
                orientation_ratio=orientation_ratio, orientation_weight=orientation_weight,
                flow_time_schedule=flow_time_schedule)


def verify_actual_processor(processor, *, spec=None):
    """Fail closed if training normalization differs from the FK decoder."""
    import torch
    from .r1pro_fk_action_decode import R1ProFKActionDecoder
    if spec is None:
        spec=json.loads(Path(os.environ[ENV]).read_text())
    if spec.get("recipe") not in ("generic_fk_20k_v1", QUANTILE_RECIPE, QNEXT_FK):
        return
    if spec.get("recipe") == QNEXT_FK:
        stats = qnext_statistics()
    else:
        stats=_load_json(Path(spec["parent_checkpoint"])/"statistics.json", STAT_SHA)
        if spec.get("recipe") == QUANTILE_RECIPE:
            stats=effective_statistics(stats)
    decoder=R1ProFKActionDecoder(stats)
    proc=processor.state_action_processor
    if not proc.use_relative_action or not proc.use_percentiles or not proc.clip_outliers:
        raise ValueError("fresh FK actual native processor flags mismatch")
    tag="new_embodiment"
    configs=proc.modality_configs[tag]["action"]
    for key,item in zip(configs.modality_keys,configs.action_configs):
        expected="relative" if key in {"torso","left_arm","right_arm"} else "absolute"
        if str(item.rep.value).lower()!=expected:
            raise ValueError("fresh FK actual action representation mismatch: "+key)
    for key in ("base","torso","left_arm","right_arm"):
        params=proc.norm_params[tag]["action"][key]
        for bound, attr in (("min","lo"),("max","hi")):
            actual=torch.as_tensor(params[bound],dtype=torch.float32)
            reference=getattr(decoder,key+"_"+attr)
            if actual.shape!=reference.shape or not torch.equal(actual,reference):
                raise ValueError("fresh FK actual action normalization differs: "+key+"/"+bound)


def training_loss(native_loss, prediction, noisy, clean, t, action_mask, action_input):
    import torch
    import torch.distributed as dist
    from .whole_body_fk_loss import fk_position_loss

    global _RUNTIME
    spec = os.environ.get(ENV)
    if not spec:
        raise RuntimeError("V0.2 training overlay requires an explicit runtime contract")
    if _RUNTIME is None:
        _RUNTIME = initialize(spec, prediction.device)
    r = _RUNTIME
    raw, valid = action_input.get("v02_fk_raw"), action_input.get("v02_fk_valid")
    if raw is None or valid is None:
        raise ValueError("V0.2 FK data missing from actual training batch")
    if (prediction.ndim != 3 or prediction.shape[1] < 16 or prediction.shape[2] < 23
            or valid.shape != (prediction.shape[0], 16)):
        raise ValueError("unexpected V0.2 native action/mask shape")
    if action_mask[:, 16:].bool().any() or action_mask[..., 23:].bool().any():
        raise ValueError("V0.2 native action horizon/dim differs from Train009")
    aux = fk_position_loss(fk=r["fk"], prediction=prediction[:, :16, :23],
                           noisy=noisy[:, :16, :23], clean=clean[:, :16, :23],
                           tau_data=t, action_mask=action_mask[:, :16, :23],
                           raw_state=raw, step_valid=valid,
                           decode_physical=lambda a: r["decoder"](a, raw),
                           horizon=8, reference_m=1.,
                           return_orientation=r["orientation_ratio"] is not None)
    orientation = None
    if r["orientation_ratio"] is not None:
        aux, orientation = aux
    distributed = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if distributed else 0
    if r["weight"] is None:
        # First real microbatch on all ranks: common, fixed output-space ratio.
        # No optimizer state or additional model forward is created.
        g0, = torch.autograd.grad(native_loss, prediction, retain_graph=True)
        g1, = torch.autograd.grad(aux, prediction, retain_graph=True)
        terms = [g0.float().square().sum(), g1.float().square().sum()]
        if orientation is not None:
            g2, = torch.autograd.grad(orientation, prediction, retain_graph=True)
            terms.append(g2.float().square().sum())
        totals = torch.stack(terms)
        if distributed:
            dist.all_reduce(totals, op=dist.ReduceOp.SUM)
        r["totals"] = totals.detach() if r["totals"] is None else r["totals"] + totals.detach()
        r["calibration_count"] += 1
        if r["calibration_count"] < r["calibration_batches"]:
            return native_loss
        norms = r["totals"].sqrt()
        if not torch.isfinite(norms).all() or (norms <= 0).any():
            raise RuntimeError("V0.2 nonfinite/zero first-batch gradient calibration")
        n0, n1 = norms[:2].tolist()
        if orientation is not None:
            n2 = float(norms[2])
            r["orientation_weight"] = r["orientation_ratio"] * n0/n2
            if not math.isfinite(r["orientation_weight"]) or r["orientation_weight"] <= 0:
                raise RuntimeError("invalid orientation weight")
        r["weight"] = r["target"] * n0/n1
        if not math.isfinite(r["weight"]) or r["weight"] <= 0:
            raise RuntimeError("V0.2 invalid calibrated weight")
        if rank == 0:
            receipt = dict(weight=r["weight"], target_ratio=r["target"],
                           fm_output_grad_norm=n0, fk_output_grad_norm=n1,
                           parent_sha256=r["initialization_sha256"],
                           scope="initial_microbatches_all_ranks",
                           calibration_batches=r["calibration_count"])
            if r["flow_time_schedule"] is not None:
                receipt["flow_time_schedule"] = r["flow_time_schedule"]
            if orientation is not None:
                receipt.update(orientation_ratio=r["orientation_ratio"],
                               orientation_weight=r["orientation_weight"],
                               orientation_output_grad_norm=n2,
                               orientation_metric="so3_half_squared_chordal")
            if r["fresh"]:
                receipt.update(recipe=r["recipe"], statistics_reference_sha256=(r["effective_bounds_sha256"] if r["recipe"] == QNEXT_FK else STAT_SHA))
                if r["effective_bounds_sha256"] is not None:
                    receipt["effective_bounds_sha256"] = r["effective_bounds_sha256"]
            tmp = r["weight_file"].with_suffix(".tmp")
            tmp.write_text(json.dumps(receipt, indent=2))
            tmp.replace(r["weight_file"])
        if distributed:
            dist.barrier()
        if r["fresh"]:
            # All calibration microbatches use native loss; apply fixed weight next step.
            return native_loss
    result = native_loss + r["weight"] * aux
    if orientation is not None:
        result = result + r["orientation_weight"] * orientation
    if not torch.isfinite(result).all():
        raise RuntimeError("nonfinite V0.2 combined loss")
    r["count"] += 1
    if r["count"] <= 8 or r["count"] % 100 == 0:
        row = dict(microbatch=r["count"], rank=rank, fm=float(native_loss.detach()),
                   fk=float(aux.detach()), weighted_fk=float(aux.detach())*r["weight"],
                   total=float(result.detach()), weight=r["weight"],
                   valid_prefix_steps=int(valid[:, :8].sum()))
        if orientation is not None:
            row.update(orientation=float(orientation.detach()),
                       weighted_orientation=float(orientation.detach())*r["orientation_weight"],
                       orientation_weight=r["orientation_weight"])
        with (r["job"] / f"v02_fk_rank{rank}.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")
    return result
