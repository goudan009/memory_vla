"""Task40 pinned native load-control pilot. Offline preview has no simulator or GPU side effects."""
from __future__ import annotations

import ast
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess

MODE = "task40_load_readback_v1"
KIND = "b1k2026_stage_restore"
CERT = "20261201-020825-0ea0060c"
CERT_SHA = "bfe42804d5228e18d7eb3c6097d133cac3bab2c95b290d7da3f444f1eac10db8"
FRESH_CERT = "20261220-195216-a834b2ad"
FRESH_CAPTURE = "20261214-140040-f8349dcd"
FRESH_STATE = "a79caacdcbe17c9e2963260585888b5e8bb7e5473e061f53000a6f12eba51c57"
BEHAVIOR_SHA = "a8247a8cc1633fe1ca0cc66aa07243d46c64f155"
OCCURRENCE, STAGE = "skill_3", "task040_1967bff4ce71"
START, STOP = 1377, 1840  # actions[START:STOP] advance the recorded initial state.
ACTION_STEPS, HOLD_STEPS = STOP-START, 120
MAX_STEPS = 600
MASS_END = 2610
MASS_MAX_STEPS = 1400
QUIET_STREAK = 30
EPS = 1e-5
REQUEST_KEYS={"kind","mode","gpu","notes","episode","seed","max_steps","phase"}
SHARE_FIELD="allow_idle_blender"
CONCURRENCY_FIELD="allow_a3_concurrency"
A3_RESERVED_MIB=16000
A3_MAX_USED_MIB=42000
LEGACY_POSITIVE_IDENTITY={
    "execution_commit":"caf02ecb45b567c1aaf4f1d17d1d44ff0b3555aa",
    "gateway_source_sha256":"b6ec53de806a43081daca789d505d69248d799dadc9c18a115a87a3a3b5599c0",
    "checkout_source_sha256":"7f337d1360c9ad4dade8fb23e0328d35d7c8d38f699e23829c32195d81407c86",
}
ADMISSION_ONLY_SYMBOLS={
    "require_positive","gpu_identity","shared_capacity_ok","legacy_science_compatible","science_worker_digest",
    "science_dependency_manifest","_NormalizePeerAdmission","CONCURRENCY_FIELD","A3_RESERVED_MIB",
    "A3_MAX_USED_MIB","LEGACY_POSITIVE_IDENTITY","ADMISSION_ONLY_SYMBOLS","SCIENCE_ARCHIVE_PATHS","ast",
    "QUIET_ERROR","position_static_summary","execute_verified_trace","verify_saved_hold",
}
SCIENCE_ARCHIVE_PATHS=("benchmarks/b1k2026","evaluation/scripts","evaluation/V_1_2/runtime_compat","src","train")
SHARED_USED_LIMIT_MIB=40*1024
SHARED_IDLE_UTIL_PERCENT=10
TRIAL_KEYS={"mass_scale","pair","positive_job","positive_sha256"}
SCALES = (0.5, 1.0, 1.5)
ROOT = Path(__file__).resolve().parents[3]
SOURCE = "benchmarks/b1k2026/simulation/task40_load_readback.py"
BEHAVIOR_RUNTIME_PINS=(
    "eval/evaluator.py","simulator.py","utils/usd_utils.py","robots/robot.py","prims/entity_prim.py",
    "eval/r1pro.yaml","controllers/__init__.py","controllers/controller_base.py","controllers/controller_view.py",
    "utils/constants.py")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)

def array(v):
    if hasattr(v, "detach"):
        v = v.detach().cpu()
    if hasattr(v, "tolist"):
        v = v.tolist()
    return v

def vec(v, n, msg):
    v = array(v)
    require(isinstance(v, (list, tuple)) and len(v)==n and
            all(type(a) in (int, float) and math.isfinite(a) for a in v), msg)
    return [float(a) for a in v]

def idxs(v, n=28):
    v = array(v)
    require(isinstance(v, (list, tuple)) and len(set(v))==len(v) and
            all(type(x) is int and 0<=x<n for x in v), "invalid runtime controller/dof indices")
    return tuple(v)

def native_pose(v):
    p,q = v
    p,q=vec(p,3,"missing world pose"),vec(q,4,"missing world orientation")
    require(abs(math.sqrt(sum(a*a for a in q))-1.)<1e-3, "bad world orientation")
    return {"position_m": p, "quaternion_xyzw":q}

def blob(v):
    return json.dumps(v, sort_keys=True, allow_nan=False, separators=(",",":")).encode()

def sha(path):
    # Runtime worker is Python 3.11, but the same verified artifact reader
    # runs on the registered Workbench service's Python 3.10.
    digest=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024),b""):
            digest.update(chunk)
    return digest.hexdigest()

def receipt(path, result):
    t=path.with_suffix(".pending")
    t.write_bytes(blob(result)+b"\n")
    t.replace(path)

def read_receipt(path):
    require(path.is_file() and not path.is_symlink() and path.resolve()==path,
            "immutable native receipt missing or linked")
    return json.loads(path.read_text(encoding="utf-8"))

def verify_grasp(obs, attached):
    truth=obs["truth"]
    return truth.get("held") is True and truth.get("grasp_unknown") is False and truth.get("on_bar") is False and any(attached.values())

def height(p, gravity):
    mag=math.sqrt(sum(g*g for g in gravity))
    require(mag>0, "gravity vector missing")
    return -sum(v*g for v,g in zip(p,gravity))/mag

def equal_on(values, witness, indices):
    return max((abs(values[i]-witness[i]) for i in indices), default=0.) <= EPS

def spec_request(req):
    require(isinstance(req,dict),"explicit bounded load diagnostic request required")
    trial=req.get("phase")=="mass_only"
    requested=(REQUEST_KEYS|TRIAL_KEYS if trial else REQUEST_KEYS)
    if SHARE_FIELD in req:
        require(req[SHARE_FIELD] is True and req.get("gpu")==1,
                "explicit sharing is available only for local GPU1's idle Blender")
        requested=requested|{SHARE_FIELD}
    if CONCURRENCY_FIELD in req:
        require(trial and req[CONCURRENCY_FIELD] is True,
                "explicit same-card concurrency is only for an A3 mass trial behind its positive")
        requested=requested|{CONCURRENCY_FIELD}
    require(set(req)==requested,
            "explicit bounded load diagnostic request required")
    require(req["kind"]==KIND and req["mode"]==MODE and type(req["gpu"]) is int and req["gpu"] in (0,1) and
            type(req["episode"]) is int and req["episode"]==8180 and type(req["seed"]) is int and req["seed"]==42 and
            type(req["max_steps"]) is int and req["max_steps"]==(MASS_MAX_STEPS if trial else MAX_STEPS) and
            req["phase"] in ("readback_only","mass_only") and
            isinstance(req["notes"],str) and 0<len(req["notes"].strip())<=300,
            "isolated native 1x or bounded paired-mass capture required")
    if trial:
        require(type(req["mass_scale"]) in (int,float) and req["mass_scale"] in SCALES and
                type(req["pair"]) is int and req["pair"] in (1,2,3) and
                isinstance(req["positive_job"],str) and re.fullmatch(r"\d{8}-\d{6}-[a-f0-9]{8}",req["positive_job"]) and
                isinstance(req["positive_sha256"],str) and re.fullmatch("[a-f0-9]{64}",req["positive_sha256"]),
                "A3 needs the approved three mass scales and a complete native positive receipt")
    return dict(req)

def request_from_spec(spec):
    keys=(REQUEST_KEYS|TRIAL_KEYS if spec["phase"]=="mass_only" else REQUEST_KEYS)
    if SHARE_FIELD in spec:keys=keys|{SHARE_FIELD}
    if CONCURRENCY_FIELD in spec:keys=keys|{CONCURRENCY_FIELD}
    return {k:spec[k] for k in keys}

class _NormalizePeerAdmission(ast.NodeTransformer):
    """Remove only the two exact schema clauses and the one added GPU keyword."""
    schema=(
        ast.dump(ast.parse("""if CONCURRENCY_FIELD in req:
    require(trial and req[CONCURRENCY_FIELD] is True,
            'explicit same-card concurrency is only for an A3 mass trial behind its positive')
    requested=requested|{CONCURRENCY_FIELD}""").body[0],include_attributes=False),
        ast.dump(ast.parse("if CONCURRENCY_FIELD in spec:keys=keys|{CONCURRENCY_FIELD}").body[0],include_attributes=False),
    )
    allowed_values=tuple(ast.dump(ast.parse(f"{n}.get(CONCURRENCY_FIELD,False)",mode="eval").body,
                    include_attributes=False) for n in ("request","req","spec"))
    def visit_If(self,node):
        return None if ast.dump(node,include_attributes=False) in self.schema else self.generic_visit(node)
    def visit_Call(self,node):
        self.generic_visit(node)
        if isinstance(node.func,ast.Name) and node.func.id=="execute_verified_trace":
            # Same arguments and same execute_trace, with additional terminal observation audit.
            node.func.id="execute_trace"
        if isinstance(node.func,ast.Name) and node.func.id=="gpu_identity":
            node.keywords=[k for k in node.keywords if not (k.arg=="allow_a3_concurrency" and
                           ast.dump(k.value,include_attributes=False) in self.allowed_values)]
        return node

def science_worker_digest(path):
    """Require the entire physical/main/prepare/worker AST unchanged."""
    module=_NormalizePeerAdmission().visit(ast.parse(path.read_text(encoding="utf-8")))
    scientific=[]
    for item in module.body:
        name=getattr(item,"name",None)
        if isinstance(item,ast.Assign) and len(item.targets)==1 and isinstance(item.targets[0],ast.Name):
            name=item.targets[0].id
        elif isinstance(item,ast.Import) and len(item.names)==1:
            name=item.names[0].name
        if name not in ADMISSION_ONLY_SYMBOLS:
            scientific.append(ast.dump(item,include_attributes=False))
    return hashlib.sha256(blob(scientific)).hexdigest()

def science_dependency_manifest(root):
    skip={SOURCE,"benchmarks/b1k2026/simulation/task40_load_gateway.py"}
    files={}
    for name in SCIENCE_ARCHIVE_PATHS:
        start=root/name
        for path in start.rglob("*") if start.is_dir() else ():
            relative=path.relative_to(root).as_posix()
            if relative not in skip and path.suffix in (".py",".json",".yaml",".yml",".toml") and path.is_file():
                require(path.resolve()==path,"unexpected linked scientific source")
                files[relative]=sha(path)
    require("benchmarks/b1k2026/simulation/task40_load_mass.py" in files and len(files)>40,
            "complete immutable scientific source is required")
    return files

def legacy_science_compatible(positive_root,saved,current_root):
    """Deliberately grandfather only the exact caf02ec A3 positive release."""
    if any(saved.get(key)!=value for key,value in LEGACY_POSITIVE_IDENTITY.items()):
        return False
    old=positive_root/"isolated-source"
    if old.resolve()!=old or current_root.resolve()!=current_root or not old.is_dir():
        return False
    past=old/SOURCE
    if not (past.is_file() and not past.is_symlink() and sha(past)==LEGACY_POSITIVE_IDENTITY["checkout_source_sha256"]
            and science_worker_digest(past)==science_worker_digest(current_root/SOURCE)):
        return False
    prior=science_dependency_manifest(old)
    # The Workbench preview runs in the main checkout (which can hold
    # unrelated untracked environments). Verify only the known archived
    # scientific paths there. The actual child checks the complete exact
    # source tree again, on two materialized, regular-file archives.
    if current_root==Path("/nvme3/projects/memory_vla"):
        return all((current_root/f).resolve()==current_root/f and (current_root/f).is_file()
                   and sha(current_root/f)==digest for f,digest in prior.items())
    return prior==science_dependency_manifest(current_root)

QUIET_ERROR = "no verified final 1-second quiet hold in the committed stationary phase"


def position_static_summary(records, metadata, post_hold):
    """Independent 30 Hz displacement QC; preserve the raw native velocity verdict."""
    end = ACTION_STEPS + HOLD_STEPS
    total = end + (MASS_END-STOP if post_hold else 0)
    require([r.get("tick") for r in records] == list(range(1,total+1)), "incomplete native trace")
    before = records[ACTION_STEPS-1]
    window = records[end-QUIET_STREAK-1:end]
    hold = idxs(metadata["hold_positions"])
    base = idxs(metadata["velocities"])
    require(len(hold)==18 and len(base)==3 and not set(hold)&set(base), "unverified static DOF slots")
    ordered=tuple(hold)+tuple(base)
    arms=("left","right")
    anchors=before["live_grasp"]
    active=[a for a in arms if anchors[a] and anchors[a].get("enabled") is True
            and anchors[a].get("target_bag") is True and anchors[a].get("type")=="PhysicsFixedJoint"]
    require(len(active)==1 and anchors[next(a for a in arms if a not in active)] is None,
            "hold is not attached at a single physical anchor")
    require(before.get("held") is True and before.get("source_state_frame")==STOP,
            "original replay did not establish the grasp")
    target=vec(before["drive"]["position_targets"],28,"missing fixed drive target")
    origin=[vec(window[0]["tcp_world"][a]["position_m"],3,"missing measured TCP") for a in arms]
    quiet_raw=0
    tcp_drift=[0.,0.]
    peaks=[0.]*len(ordered)
    raw_peaks=[0.]*len(ordered)
    powers=[.02]*len(hold)+[.01,.01,.02]
    prev=None
    for r in window:
        d=r["drive"]
        require(r["phase"]=="stationary_hold" and r.get("held") is True and r["live_grasp"]==anchors
                and r["native_truth"].get("on_bar") is False and r["native_truth"].get("grasp_unknown") is False
                and r.get("external_bag_support") is False and r["contact"].get("available") is True
                and d.get("arm_trunk_base_readback_agrees") is True
                and equal_on(vec(d["position_targets"],28,"missing drive target"),target,hold)
                and all(abs(vec(d["velocity_targets"],28,"missing base drive target")[i])<=EPS for i in base)
                and 0.<=r["base_drift_m"]<=.005 and 0.<=r["base_rotation_rad"]<=.01,
                "physical anchor, support, hold controls or base bounds not witnessed")
        q=vec(r["actual_q"],28,"missing measured joints")
        dq=vec(r["actual_dq"],28,"missing native reported velocities")
        vec(d["measured_projected_effort"],28,"missing measured efforts")
        for k,i in enumerate(ordered):
            raw_peaks[k]=max(raw_peaks[k],abs(dq[i]))
            if prev is not None:
                peaks[k]=max(peaks[k],30.*abs(q[i]-prev[i]))
        prev=q
        for k,a in enumerate(arms):
            p=vec(r["tcp_world"][a]["position_m"],3,"missing measured TCP")
            tcp_drift[k]=max(tcp_drift[k],math.dist(p,origin[k]))
        quiet_raw+=int(r["tick"]>window[0]["tick"] and r.get("stationary") is True)
    # Reuse the registered speed limits for position differences. The 0.10 mm
    # window bound is a measurement-quality criterion, not an outcome or tuneable score.
    require(all(v<=lim for v,lim in zip(peaks,powers)) and max(tcp_drift)<=.0001,
            "measured joints/TCP are not static over the matched hold")
    return dict(method="fixed_position_delta_and_world_tcp_v1", qualified_ticks=len(window)-1, uncounted_anchor_tick=window[0]["tick"],
                window_ticks=[window[1]["tick"],window[-1]["tick"]], arm=active[0],
                raw_velocity_quiet_ticks=quiet_raw,
                velocity_disagreement_dof_indices=[i for k,i in enumerate(ordered) if raw_peaks[k]>powers[k]],
                finite_difference_speed_abs_peak={str(i):peaks[k] for k,i in enumerate(ordered)},
                native_logged_speed_abs_peak={str(i):raw_peaks[k] for k,i in enumerate(ordered)},
                measured_tcp_max_drift_mm={a:1e3*tcp_drift[k] for k,a in enumerate(arms)},
                verified_controls=True, witnessed_unsupported_hold=True)


def execute_verified_trace(**kwargs):
    # No intervention/commands or simulator calls are performed by this observer.
    capture=kwargs["capture"]
    records=[]
    def observe(row):
        records.append(row)
        capture(row)
    kwargs["capture"]=observe
    error=None
    try:
        summary=execute_trace(**kwargs)
    except ValueError as exc:
        if str(exc)!=QUIET_ERROR:
            raise
        error=str(exc)
        summary=dict(recorded_steps=len(records), carry_enabled=kwargs.get("post_hold",False),
                     original_velocity_gate_error=error, first_physical_hold_tick=next(
                        (r["tick"] for r in records if r.get("held") is True),None),
                     first_carry_release_tick=next((r["tick"] for r in records
                        if r["phase"]=="carry_place_replay" and r["native_truth"]["held"] is False),None),
                     world_target=None, gravity_causality_supported=None)
    summary["position_static_audit"]=position_static_summary(records,kwargs["metadata"],kwargs.get("post_hold",False))
    return summary


def verify_saved_hold(result,state,trace_path):
    summary=result.get("sample_summary",{})
    traditional=(state.get("status")=="complete" and result.get("passed") is True
                 and result.get("execution_verified") is True
                 and summary.get("recorded_steps")==ACTION_STEPS+HOLD_STEPS)
    prior_velocity_only=(state.get("status")=="failed" and result.get("passed") is False
               and result.get("error")=={"type":"ValueError","message":QUIET_ERROR})
    require(traditional or prior_velocity_only,"verified A3 1x run is required before mass trial")
    require(result.get("phase")=="readback_only" and result.get("mass_scale")==1.
            and result.get("control_hz")==30 and result.get("physics_hz")==120
            and result.get("mass_changed") is False and result.get("model_invoked") is False
            and result.get("bag_body_at_hold_end") and result.get("intervention",{}).get("previous_tick")==ACTION_STEPS,
            "original native mass provenance is not complete")
    with trace_path.open("r",encoding="utf-8") as f:
        rows=[json.loads(line) for line in f]
    derived=position_static_summary(rows,result["drive_layout"],False)
    return dict(result, position_static_audit=derived,
                original_terminal_status=state.get("status"))


def require_positive(spec):
    read=read_receipt
    root=Path(spec.get("gateway_receipts_root",ROOT/"outputs/benchmarks/web"))/spec["positive_job"]
    require(root.resolve()==root,"positive job may not escape isolated output root")
    result_path=root/"load-readback.json"
    result=read(result_path)
    state=read(root/"state.json")
    own_spec=read(root/"load-readback-spec.json")
    require(sha(result_path)==spec["positive_sha256"] and own_spec.get("phase")=="readback_only",
            "unchanged registered positive receipt required")
    require(result.get("load_selection",{}).get("mass_intervention_eligible") is True,
            "accepted positive has no verified gravity-active load component")
    identity_keys=("certificate","certificate_sha256","snapshot_sha256","action_sha256","raw_sha256",
                   "identity","behavior_file_sha256","asset_file_sha256","gpu_uuid","gateway_receipts_root")
    require(all(own_spec.get(k)==spec.get(k) for k in identity_keys) and spec["certificate"]==FRESH_CERT,
            "positive and mass trial scientific/runtime identities differ")
    exact=all(own_spec.get(k)==spec.get(k) for k in LEGACY_POSITIVE_IDENTITY)
    require(exact or legacy_science_compatible(root,own_spec,ROOT),
            "prior positive cannot be used without matching its frozen physical source")
    trace=result.get("trace",{})
    trace_path=root/"load-readback-trace.jsonl"
    require(trace.get("file")==trace_path.name and trace_path.is_file() and not trace_path.is_symlink()
            and 0<trace_path.stat().st_size==trace.get("size")<=32*1024*1024
            and sha(trace_path)==trace.get("sha256"), "positive raw trace changed")
    return verify_saved_hold(result,state,trace_path)

def certificate_allowed(job, digest):
    return ((job == CERT and digest == CERT_SHA) or
            (job == FRESH_CERT and isinstance(digest, str) and bool(re.fullmatch("[a-f0-9]{64}", digest))))

def preview_binding(request, spec):
    request=spec_request(request)
    hash_keys={"certificate_sha256","snapshot_sha256","action_sha256","raw_sha256","checkout_source_sha256"}
    gateway_fields={"execution_commit","gateway_receipts_root","gateway_source_sha256"}
    if gateway_fields.intersection(spec):
        require(re.fullmatch("[a-f0-9]{40}",spec.get("execution_commit","")) and
                spec.get("gateway_receipts_root")=="/nvme3/projects/memory_vla/outputs/benchmarks/web" and
                isinstance(spec.get("gateway_source_sha256"),str) and re.fullmatch(
                    "[a-f0-9]{64}",spec["gateway_source_sha256"]),
                "native isolated gateway identity missing")
    else:
        gateway_fields=set()
    receipt_keys=set(request)|hash_keys|gateway_fields|{
        "certificate","identity","readonly_project","behavior_root",
        "behavior_file_sha256","asset_file_sha256","python","gpu_uuid"}
    def is_digest(v):
        return isinstance(v,str) and re.fullmatch("[a-f0-9]{64}",v) is not None
    require(isinstance(spec,dict) and set(spec)==receipt_keys and
            all(spec[k]==v and type(spec[k]) is type(v) for k,v in request.items()) and
            all(is_digest(spec[k]) for k in hash_keys) and certificate_allowed(spec["certificate"], spec["certificate_sha256"]) and
            isinstance(spec["gpu_uuid"],str) and re.fullmatch(r"GPU-[A-Fa-f0-9-]+",spec["gpu_uuid"]),
            "native load capture preview lacks frozen identities")
    for k in ("readonly_project","behavior_root","python"):
        require(isinstance(spec[k],str) and Path(spec[k]).is_absolute(),"nonabsolute runtime identity")
    for key,size in (("behavior_file_sha256",len(BEHAVIOR_RUNTIME_PINS)),("asset_file_sha256",3)):
        v=spec[key]
        require(isinstance(v,dict) and len(v)==size and all(isinstance(k,str) and Path(k).is_absolute() and is_digest(x) for k,x in v.items()),
                "unexpected runtime source digest coverage")
    j=spec["identity"]
    digests={"asset_revision","scene_sha256","controller_sha256","registry_sha256"}
    require(isinstance(j,dict) and set(j)==digests|{"behavior_revision","omnigibson_version"} and
            j["behavior_revision"]==BEHAVIOR_SHA and j["omnigibson_version"]=="3.9.3-post2" and
            all(is_digest(j[k]) for k in digests),"native scene identity not fully bound")
    return hashlib.sha256(blob(spec)).hexdigest()


def load_frozen(project, cert=CERT, expected_sha=CERT_SHA):
    from benchmarks.b1k2026.evaluation.stage_bundle import catalog_root,load_bundle
    require(certificate_allowed(cert, expected_sha), "not an approved source certification")
    project=Path(project).resolve(strict=True)
    from benchmarks.b1k2026.stages.registry import StageRegistry
    registry=StageRegistry.load(catalog_root(project)/"task040.json")
    resolved=load_bundle(project,registry,cert,expected_sha=expected_sha,verify_files=True)
    b=resolved["bundle"]
    e=b["entries"].get(OCCURRENCE)
    require(resolved["certified"].get(OCCURRENCE,{}).get("stage_id")==STAGE and e is not None and
            b["source_episode_id"]==8180 and b["identity"]["behavior_revision"]==BEHAVIOR_SHA and
            b["identity"]["omnigibson_version"]=="3.9.3-post2" and b["settings"]["seed"]==42 and
            e["source"]["start_action_index"]==START and e["source"]["end_action_index_exclusive"]==STOP and
            e["truth"].get("held") is False and e["truth"].get("on_bar") is True and
            e["verification"]["hold_steps"]==3 and
            len(e["source"]["source_action_sha256"])==64, "wrong certified native start")
    if cert==FRESH_CERT:
        require(b["official_capture_job"]==FRESH_CAPTURE and e["state_sha256"]==FRESH_STATE,
                "new certificate not bound to the approved immutable grasp snapshot")
    # load_bundle already verifies source on the data checkout. Never replay
    # that receipt using detached source which changed a physical dependency.
    physical=("simulation/stage_scene.py", "simulation/stage_states.py",
        "simulation/stage_certify.py", "evaluation/task40_predicates.py",
        "simulation/official_stage_store.py", "simulation/official_stage_certify.py",
        "simulation/official_replay.py", "simulation/official_raw.py")
    require(all(b["source_sha256"].get("benchmarks/b1k2026/"+name)
                ==sha(ROOT/"benchmarks/b1k2026"/name) for name in physical),
            "approved certificate and isolated executor use different physical source")
    return resolved,e

def same_user_blender(pid,name):
    if Path(name).name!="blender":return False
    p=Path("/proc")/str(pid)
    try:
        return p.stat().st_uid==os.getuid() and (p/"exe").resolve(strict=True).name=="blender"
    except OSError:
        return False


def can_share_blender(*, index, allowed, processes, utilization, used_mib, free_mib, owner):
    """Sharing is opt-in, GPU1 only, with exactly one confirmed idle Blender."""
    return (allowed is True and index==1 and len(processes)==1 and 0<=utilization<=SHARED_IDLE_UTIL_PERCENT
            and 0<=used_mib<SHARED_USED_LIMIT_MIB and free_mib>=16000
            and processes[0][0]>0 and owner(*processes[0]))


def shared_capacity_ok(*, used_mib, free_mib, current_reserve_mib=A3_RESERVED_MIB):
    return (type(used_mib) is int and type(free_mib) is int and type(current_reserve_mib) is int
            and 0<=used_mib and 0<current_reserve_mib<=free_mib
            and used_mib+current_reserve_mib<A3_MAX_USED_MIB)

def gpu_identity(index, *, require_idle=True, allow_idle_blender=False, allow_a3_concurrency=False,
                 identity_only=False):
    from workbench.jobs.benchmarks import local_gpus
    gpu=next((g for g in local_gpus() if g["index"]==index),None)
    require(gpu is not None and "4090" in gpu["name"],"only registered RTX4090 simulation GPU may be used")
    def nvidia(field,value):
        return [line.split(",") for line in subprocess.check_output(
            ["nvidia-smi",f"--query-{field}={value}","--format=csv,noheader,nounits"],
            text=True,timeout=10).splitlines()]
    rows=[tuple(x.strip() for x in col[1:]) for col in nvidia("gpu","index,uuid,utilization.gpu,memory.used")
          if len(col)==4 and col[0].strip()==str(index)]
    require(len(rows)==1 and rows[0][0].startswith("GPU-"),"GPU identity unknown")
    uuid,util,used=rows[0]
    if identity_only:
        # Read-only queue preview binds exact hardware, not current residency.
        require(used.isdigit(),"selected GPU occupancy evidence incomplete")
        return gpu,uuid
    if allow_a3_concurrency is True:
        from workbench.experiments.submissions import PreDispatchResourceWait
        require(used.isdigit(),"selected GPU occupancy evidence incomplete")
        if not shared_capacity_ok(used_mib=int(used),free_mib=gpu["free_mb"]):
            raise PreDispatchResourceWait("A3 actual plus conservative reserved memory would reach the 42 GB cap")
    elif require_idle:
        matches=[col for col in nvidia("compute-apps","gpu_uuid,pid,process_name")
                 if col[0].strip()==uuid]
        if matches:
            require(all(len(c)==3 and c[1].strip().isdigit() for c in matches) and
                    util.isdigit() and used.isdigit(),"selected GPU occupancy evidence incomplete")
            processes=[(int(c[1].strip()),c[2].strip()) for c in matches]
            require(can_share_blender(index=index,allowed=allow_idle_blender,processes=processes,
                    utilization=int(util),used_mib=int(used),free_mib=gpu["free_mb"],owner=same_user_blender),
                    "selected GPU already owns non-idle or unapproved compute work")
    return gpu,uuid


def prepare(manager, req, *, gateway=None, identity_only=False):
    request=spec_request(req)
    require(not identity_only or (request["phase"]=="mass_only" and request.get(CONCURRENCY_FIELD) is True),
            "queue identity preview requires an explicit mass comparison")
    from benchmarks.b1k2026.evaluation.workbench import B1K2026EvaluationMixin
    from benchmarks.b1k2026.simulation.behavior_capture import asset_identity
    # An isolated Workbench can set the read-only data root without making that
    # selector a client argument. All outputs remain at its own manager root.
    data=Path(os.environ.get("TASK40_LOAD_READONLY_PROJECT",str(manager.root))).resolve(strict=True)
    require(gateway is not None or Path(manager.root).resolve()!=Path("/nvme3/projects/memory_vla").resolve(),
            "load trial disabled on the production checkout except the registered isolated gateway")
    if gateway is None:
        cert=os.environ.get("TASK40_LOAD_CERTIFICATE",CERT)
        cert_sha=os.environ.get("TASK40_LOAD_CERTIFICATE_SHA256",CERT_SHA)
    else:
        require(data==Path("/nvme3/projects/memory_vla"),"gateway data project selector changed")
        cert,cert_sha=gateway["certificate"]
    resolved,entry=load_frozen(data,cert,cert_sha)
    native=B1K2026EvaluationMixin._v12_config()
    require(native["behavior_python"].is_file() and native["behavior_root"].is_dir(),"pinned native runtime unavailable")
    behavior=native["behavior_root"]
    require(subprocess.check_output(["git","-C",str(behavior),"rev-parse","HEAD"],text=True,timeout=10).strip()==BEHAVIOR_SHA,
            "registered BEHAVIOR runtime changed")
    # Keep dependency identities through preview and worker start, not merely HEAD.
    og=behavior/"OmniGibson/omnigibson"
    blobs={str(og/f):sha(og/f) for f in BEHAVIOR_RUNTIME_PINS}
    gpu_kwargs=dict(allow_idle_blender=request.get(SHARE_FIELD,False),
                    allow_a3_concurrency=request.get(CONCURRENCY_FIELD,False))
    if identity_only:
        gpu_kwargs["identity_only"]=True
    gpu,uuid=gpu_identity(request["gpu"],**gpu_kwargs)
    spec=dict(request, certificate=cert, certificate_sha256=cert_sha, snapshot_sha256=entry["state_sha256"],
              action_sha256=entry["source"]["source_action_sha256"], raw_sha256=entry["source"]["raw_sha256"],
              identity=entry["identity"], readonly_project=str(data), behavior_root=str(behavior),
              behavior_file_sha256=blobs, asset_file_sha256=asset_identity(), python=str(native["behavior_python"]),
              checkout_source_sha256=sha(Path(manager.root)/SOURCE), gpu_uuid=uuid)
    if gateway is not None:
        spec.update(gateway["identity"])
    preview_binding(request,spec)
    if request["phase"]=="mass_only":
        require_positive(spec)
    argv=["python3","-m","benchmarks.b1k2026.simulation.task40_load_readback",
          "--spec","{run}/load-readback-spec.json","--output","{run}/load-readback.json"]
    return dict(config=dict(request, category="engineering_smoke", research_denominator_eligible=False,
               model_invoked=False, mass_trials=request["phase"]=="mass_only"),
               title="Task40 native isolated load comparison",gpu=gpu,
               required_free_mb=16000,ready=gpu["free_mb"]>=16000,source_files=[SOURCE],
               stages=[dict(name="Native 1x readback",argv=argv,report="load-readback.json",
                            spec=spec,spec_file="load-readback-spec.json",
                            steps=ACTION_STEPS+HOLD_STEPS+(MASS_END-STOP if request["phase"]=="mass_only" else 0))])

def gravity_readback(sim):
    from pxr import UsdGeom, UsdPhysics
    stage=sim.stage
    require(math.isclose(float(UsdGeom.GetStageMetersPerUnit(stage)),1.,abs_tol=1e-9),
            "physical metrics require the verified metre stage")
    scenes=[p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]
    require(len(scenes)==1, "one active physics scene required")
    scene=UsdPhysics.Scene(scenes[0])
    direction=vec(tuple(scene.GetGravityDirectionAttr().Get()),3,"physics scene gravity direction missing")
    magnitude=float(scene.GetGravityMagnitudeAttr().Get())
    require(math.isfinite(magnitude) and 0<magnitude<30 and abs(math.sqrt(sum(v*v for v in direction))-1)<1e-5,
            "unresolved gravity direction or magnitude")
    usd=[v*magnitude for v in direction]
    getter=getattr(sim.physics_sim_view,"get_gravity",None)
    require(callable(getter),"runtime gravity getter unavailable; do not substitute a default")
    raw=array(getter())
    runtime=vec(list(raw),3,"invalid runtime gravity")
    require(max(abs(a-b) for a,b in zip(runtime,usd))<=1e-5,"USD and physics-engine gravity disagree")
    return runtime

def runtime_scene_receipt(sim,robot,bag):
    from pxr import UsdPhysics
    stage=sim.stage
    scenes=[p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]
    require(len(scenes)==1,"cannot bind scene flags to one physics scene")
    def attrs(prim,names):
        return {k:prim.GetAttribute(k).Get() if prim.GetAttribute(k) else None for k in names}
    return dict(source="native loaded USD settings; missing attributes remain unknown",
        scene_path=str(scenes[0].GetPath()),
        scene=attrs(scenes[0],("physxScene:enableCCD","physxScene:solverType")),
        articulation=attrs(stage.GetPrimAtPath(robot.articulation_root_path),
            ("physxArticulation:solverPositionIterationCount","physxArticulation:solverVelocityIterationCount")),
        bag_rigid={link.prim_path:attrs(stage.GetPrimAtPath(link.prim_path),("physxRigidBody:enableCCD",))
                   for link in bag.links.values()},
        base_footprint=rigid_packet(sim,robot.base_footprint_link))


def rigid_packet(sim, link):
    # From the active tensor backend, not asset YAML / MassAPI defaults.
    v=sim.physics_sim_view.create_rigid_body_view(link.prim_path)
    require(v.count==1,"rigid body identity not unique")
    mx=array(v.get_masses())[0]
    mass=vec(mx if isinstance(mx,list) else [mx],1,"invalid effective body mass")[0]
    inertia=vec(array(v.get_inertias())[0],9,"missing effective body inertia")
    com=vec(array(v.get_coms())[0],7,"missing effective body principal-frame CoM")
    flag=array(v.get_disable_gravities())[0]
    if isinstance(flag,list):
        require(len(flag)==1,"bad runtime gravity flag")
        flag=flag[0]
    require(flag in (False,True,0,1) and mass>0 and min(inertia[0],inertia[4],inertia[8])>0,
            "invalid body mass/inertia or gravity flag")
    state=None
    if callable(getattr(v,"get_disable_simulations",None)):
        state=array(v.get_disable_simulations())[0]
        if isinstance(state,list):
            require(len(state)==1,"bad runtime simulation-enabled flag")
            state=state[0]
        require(state in (False,True,0,1),"unresolved runtime simulation flag")
        state=bool(state)
    return dict(prim_path=link.prim_path,mass_kg=mass,inertia_kg_m2_colmajor=inertia,
                com_pose_body=com,gravity_disabled=bool(flag),simulation_disabled=state,
                native_link_type=type(link).__name__)

def native_bag_catalog(sim, bag):
    links={str(v.prim_path):v for v in bag.links.values()}
    require(0<len(links)<=16 and len(links)==len(bag.links),"unresolved native bag link inventory")
    return links,{path:rigid_packet(sim,link) for path,link in sorted(links.items())}

def native_load_topology(stage, links):
    from pxr import UsdPhysics
    edges=[]; external=[]
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.Joint) or not prim.IsActive():
            continue
        joint=UsdPhysics.Joint(prim)
        if joint.GetJointEnabledAttr().Get() is not True:
            continue
        a=[str(k) for k in joint.GetBody0Rel().GetTargets()]
        b=[str(k) for k in joint.GetBody1Rel().GetTargets()]
        if len(a)>1 or len(b)>1:
            require(not (set(a+b)&links.keys()),"ambiguous Task40 bag joint endpoints")
            continue
        a=a[0] if a else None
        b=b[0] if b else None
        if a in links and b in links:
            edges.append((a,b))
        elif a in links or b in links:
            external.append(dict(prim=str(prim.GetPath()),body0=a,body1=b))
    return sorted(edges),external

def constraint_packet(stage,robot,bag):
    from pxr import UsdPhysics
    bag_paths={x.prim_path for x in bag.links.values()}
    out={}
    for arm in ("left","right"):
        parent=robot.eef_links[arm].prim_path
        prim=stage.GetPrimAtPath(parent+"/ag_constraint")
        if not prim or not prim.IsValid() or not prim.IsActive():
            out[arm]=None
            continue
        require(prim.IsA(UsdPhysics.Joint),"assisted grasp prim is not a live native joint")
        j=UsdPhysics.Joint(prim)
        path0=[str(x) for x in j.GetBody0Rel().GetTargets()]
        path1=[str(x) for x in j.GetBody1Rel().GetTargets()]
        active=j.GetJointEnabledAttr().Get()
        require(type(active) is bool and path0==[parent] and len(path1)==1,"invalid assisted grasp relation")
        def rotation(value):
            xyz=list(value.GetImaginary())
            return native_pose(([0.,0.,0.],xyz+[value.GetReal()]))["quaternion_xyzw"]
        out[arm]=dict(type=prim.GetTypeName(), prim=str(prim.GetPath()),enabled=active,body0=path0[0],body1=path1[0],
                      target_bag=path1[0] in bag_paths,
                      local_pos0=vec(list(j.GetLocalPos0Attr().Get()),3,"joint anchor missing"),
                      local_pos1=vec(list(j.GetLocalPos1Attr().Get()),3,"joint anchor missing"),
                      local_rot0=rotation(j.GetLocalRot0Attr().Get()),
                      local_rot1=rotation(j.GetLocalRot1Attr().Get()))
    return out

def require_native_api(*, robot_cls, controller_view, control_type, joint_type, articulation_view):
    requirements=(
        (robot_cls,("get_joint_position_targets","get_joint_velocity_targets","get_joint_efforts",
                    "get_joint_positions","get_joint_velocities","get_eef_pose")),
        (controller_view,("get_control_type","get_isaac_kp","get_isaac_kd",
                          "get_use_delta_commands","reverse_preprocess_command")),
        (articulation_view,("flush_control",)),
    )
    for owner,attrs in requirements:
        for name in attrs:
            require(callable(getattr(owner,name,None)),f"missing pinned runtime method: {owner.__name__}.{name}")
    require(all(hasattr(control_type,k) for k in ("POSITION","VELOCITY","EFFORT")) and
            all(hasattr(joint_type,k) for k in ("JOINT_PRISMATIC","JOINT_REVOLUTE")),
            "pinned controller or joint enum changed")
    require(isinstance(vars(articulation_view).get("flush_control"),classmethod),
            "pinned native flush hook shape changed")

def native_api_preflight():
    # a8247a8 exports ControlType in controllers, not utils.constants.
    from omnigibson.controllers import ControllerView,ControlType
    from omnigibson.utils.constants import JointType
    from omnigibson.robots.robot import Robot
    from omnigibson.utils.usd_utils import ControllableObjectViewAPI
    require_native_api(robot_cls=Robot,controller_view=ControllerView,control_type=ControlType,
                       joint_type=JointType,articulation_view=ControllableObjectViewAPI)

def controller_packet(robot):
    from omnigibson.controllers import ControllerView,ControlType
    from omnigibson.utils.constants import JointType
    names=list(robot.dof_names_ordered)
    require(len(names)==28 and len(set(names))==28 and len(robot.joints)==28 and
            set(names)==set(robot.joints) and robot.action_dim==23 and robot.grasping_mode=="assisted",
            "not approved 28DOF/23-action assisted R1Pro")
    groups={}
    for key in robot.controller_order:
        group=robot.controllers[key][0]
        mode=ControllerView.get_control_type(group)
        groups[key]=dict(group_key=group, action=idxs(robot.controller_action_idx[key],23),
                         dofs=idxs(robot.controller_joint_idx[key]),
                         mode={ControlType.POSITION:"position", ControlType.VELOCITY:"velocity",
                               ControlType.EFFORT:"effort"}.get(mode, "unknown"),
                         isaac_kp=array(ControllerView.get_isaac_kp(group)),
                         isaac_kd=array(ControllerView.get_isaac_kd(group)))
    requires=("base","trunk","arm_left","arm_right","gripper_left","gripper_right")
    require(set(requires)<=groups.keys() and
            all(groups[k]["mode"]==("velocity" if k=="base" else "position") for k in requires),
            "unexpected arm/base/gripper servo modes")
    positions=tuple(sorted(i for g in groups.values() if g["mode"]=="position" for i in g["dofs"]))
    velocities=tuple(sorted(i for g in groups.values() if g["mode"]=="velocity" for i in g["dofs"]))
    poshold=tuple(sorted(i for k in ("trunk","arm_left","arm_right") for i in groups[k]["dofs"]))
    require(len(poshold)==18 and len(positions)==22 and len(velocities)==3 and
            len(set(positions+velocities))==25 and len(groups["base"]["action"])==3,
            "wrong addressed actuators or base controller shape")
    data=[]
    bounds=robot.control_limits
    for i,name in enumerate(names):
        j=robot.joints[name]
        k=j.joint_type
        require(k in (JointType.JOINT_PRISMATIC,JointType.JOINT_REVOLUTE),"unsupported runtime DOF unit")
        units=("m","m/s","N") if k==JointType.JOINT_PRISMATIC else ("rad","rad/s","Nm")
        limits={}
        for kind in ("position","velocity","effort"):
            lo,hi=map(array,bounds[kind])
            pair=[lo[i],hi[i]]
            limits[kind]=[float(v) if type(v) in (int,float) and math.isfinite(v) else None for v in pair]
        data.append(dict(name=name,units=units,limits=limits))
    return dict(names=names,groups=groups,positions=positions,velocities=velocities,
                hold_positions=poshold,native_dof_metadata=data,
                effort_source="PhysX projected/measured joint effort (not pure drive force; saturation unknown)")

@contextmanager
def flush_monitor(robot):
    """Read the final native buffer inside the isolated process; calls forward exactly once."""
    from omnigibson.utils.usd_utils import ControllableObjectViewAPI
    cls=ControllableObjectViewAPI
    descriptor=vars(cls)["flush_control"]
    views=[v for v in cls._VIEWS_BY_PATTERN.values() if robot.articulation_root_path in v._idx]
    require(isinstance(descriptor,classmethod) and len(views)==1,"native actuator flush not uniquely resolved")
    view=views[0]
    index=view._idx[robot.articulation_root_path]
    steps=[]
    def monitor(owner):
        out={}
        keys=("dof_position_targets","dof_velocity_targets","dof_actuation_forces")
        for key in keys:
            if index in view._write_idx_cache.get(key,()):
                out[key]=vec(view._read_cache[key][index],28,"invalid final drive buffer")
        descriptor.__get__(None,owner)()
        steps.append(out)
    cls.flush_control=classmethod(monitor)
    try:
        yield steps
    finally:
        cls.flush_control=descriptor

def read_drives(robot,flushed,controllers):
    require(len(flushed)==4,"expected exactly four native physics substeps per control step")
    p=vec(robot.get_joint_position_targets(normalized=False),28,"missing applied position targets")
    v=vec(robot.get_joint_velocity_targets(normalized=False),28,"missing applied velocity targets")
    w=flushed[-1]
    wp=vec(w.get("dof_position_targets"),28,"final position command was not written")
    wv=vec(w.get("dof_velocity_targets"),28,"final velocity command was not written")
    # On the first frames of native assisted grasp, the engine's step-end
    # finger target and the final submitted buffer need not agree. Preserve
    # both statements, rather than discarding this frame or passing a
    # step-end target off as what was submitted to the backend.
    pd={str(i):p[i]-wp[i] for i in controllers["positions"] if abs(p[i]-wp[i])>EPS}
    vd={str(i):v[i]-wv[i] for i in controllers["velocities"] if abs(v[i]-wv[i])>EPS}
    core_match=not any(str(i) in pd for i in controllers["hold_positions"]) and not vd
    e=vec(robot.get_joint_efforts(normalized=False),28,"missing PhysX measured joint efforts")
    return dict(position_targets=wp,velocity_targets=wv,step_end_position_readback=p,step_end_velocity_readback=v,
                arm_trunk_base_readback_agrees=core_match,
                position_readback_delta_by_dof=pd,velocity_readback_delta_by_dof=vd,
                measured_projected_effort=e,command_effort=w.get("dof_actuation_forces"),physics_substeps=4,
                command_source="last completed native actuator flush after robot post_step",
                endpoint_source="joint target readback after environment control step",
                cartesian_target_world_m=None,effort_saturation=None)

def quiet(qdot,controllers):
    names=controllers["names"]
    for name,cap in (("base_footprint_x_joint",.01),("base_footprint_y_joint",.01),
                     ("base_footprint_rz_joint",.02)):
        if abs(qdot[names.index(name)])>cap:
            return False
    return all(abs(qdot[i])<=.02 for i in controllers["hold_positions"])

def make_hold_action(robot,last_action,drives,controllers):
    import torch
    from omnigibson.controllers import ControllerView
    new=last_action.detach().clone()
    for key in ("base","trunk","arm_left","arm_right"):
        g=controllers["groups"][key]
        require(not ControllerView.get_use_delta_commands(g["group_key"]),"hold needs verified absolute commands")
        target=[0.]*len(g["action"]) if key=="base" else [drives["position_targets"][i] for i in g["dofs"]]
        y=ControllerView.reverse_preprocess_command(g["group_key"],torch.as_tensor(target,dtype=new.dtype,device=new.device))
        require(tuple(y.shape)==(len(g["action"]),),"reverse command layout changed")
        new[list(g["action"])]=y
    vec(new,23,"nonfinite hold action")
    return new

def execute_trace(*, env, robot, bag, sim, actions, metadata, capture, monitor=flush_monitor,
                  physical, make_hold=make_hold_action, contacts, constraints=constraint_packet,
                  before_stationary_hold=None, after_stationary_hold=None, bag_support=None, post_hold=False):
    """Exact source action suffix, fixed hold, then optional recorded carry/place suffix."""
    end_hold=ACTION_STEPS+HOLD_STEPS
    num_steps=end_hold+(MASS_END-STOP if post_hold else 0)
    require(num_steps<=(MASS_MAX_STEPS if post_hold else MAX_STEPS),"native trace exceeds committed budget")
    records=[]; first_held=None; hold_action=None; hold_targets=None
    existing_contact_observations=0; consecutive=0; longest=0
    start=physical(0)
    require(start["truth"]["held"] is False and start["truth"]["on_bar"] is True and
            start["truth"]["grasp_unknown"] is False,"restored initial state not ungrasped/on support")
    base_at_hold=None; grip_at_hold=None; hold_arm=None
    first_release=None; post_loss=None
    with monitor(robot) as substeps:
        for tick in range(1,num_steps+1):
            phase="source_replay" if tick<=ACTION_STEPS else "stationary_hold" if tick<=end_hold else "carry_place_replay"
            if phase=="source_replay":
                action=actions[START+tick-1]
            elif phase=="carry_place_replay":
                action=actions[STOP+tick-end_hold-1]
            else:
                if hold_action is None:
                    hold_targets=records[-1]["drive"]
                    hold_action=make_hold(robot,actions[STOP-1],hold_targets,metadata)
                    base_at_hold=records[-1]["base_world"]
                    grip_at_hold=records[-1]["live_grasp"]
                    hold_arms=[arm for arm,value in grip_at_hold.items() if value is not None and value["enabled"] and value["target_bag"]]
                    require(len(hold_arms)==1,"single unambiguous native bag constraint required")
                    hold_arm=hold_arms[0]
                    if before_stationary_hold is not None:
                        before_stationary_hold(records[-1], hold_arm)
                action=hold_action
            substeps.clear()
            _,_,terminated,truncated,_=env.step(action)
            drive=read_drives(robot,substeps,metadata)
            obs=physical(tick)
            sample=constraints(sim.stage,robot,bag)
            verified_arms={arm:bool(item is not None and item["enabled"] and item["target_bag"])
                           for arm,item in sample.items()}
            held=verify_grasp(obs,verified_arms)
            unknown=obs["truth"].get("grasp_unknown")
            require(type(unknown) is bool and not unknown and
                    (not obs["truth"]["held"] or any(verified_arms.values())),
                    "bag predicate lacks its native live assisted grasp relation")
            if first_held is None and held:
                first_held=tick
            if phase=="carry_place_replay":
                if first_release is None and not obs["truth"]["held"]:
                    first_release=tick
                elif first_release is not None and tick>first_release and not obs["truth"].get("inside") and post_loss is None:
                    post_loss=tick
            q=vec(obs["joint_positions"],28,"missing measured q")
            dq=vec(obs["joint_velocities"],28,"missing measured dq")
            eef={arm:native_pose(robot.get_eef_pose(arm)) for arm in ("left","right")}
            obs_contact=contacts(robot)
            existing_contact_observations+=int(obs_contact.get("available") is True)
            base=native_pose(robot.get_position_orientation())
            data=dict(tick=tick, source_state_frame=START+tick if phase=="source_replay" else (
                    STOP+tick-end_hold if phase=="carry_place_replay" else None),
                phase=phase,native_env_action=vec(action,23,"invalid native command"),drive=drive,
                actual_q=q, actual_dq=dq, tcp_world=eef, base_world=base,
                bag_pose=obs["object_poses"]["bag"], held=held, native_truth=obs["truth"],
                live_grasp=sample, contact=obs_contact,
                external_bag_support=None if bag_support is None else bag_support(), stationary=False)
            records.append(data)
            capture_pending=phase!="stationary_hold"
            if capture_pending:capture(data)
            if bool(terminated[0]) or bool(truncated[0]):
                if not capture_pending:capture(data)
            require(not bool(terminated[0]) and not bool(truncated[0]),"native episode terminated before pilot could finish")
            if phase=="stationary_hold":
                if not held:capture(data)
                require(held,"physical bag hold slipped or released")
                if sum(verified_arms.values())!=1 or not verified_arms.get(hold_arm) or sample[hold_arm]!=grip_at_hold[hold_arm]:
                    capture(data)
                    raise ValueError("native grasp arm/body/anchors changed during hold")
                require(equal_on(drive["position_targets"],hold_targets["position_targets"],metadata["hold_positions"]),
                        "commanded arm/torso position changed during fixed-target hold")
                require(max(abs(drive["velocity_targets"][i]) for i in metadata["velocities"])<=EPS,
                        "base final drive did not hold zero velocity")
                p0=base_at_hold["position_m"]
                p1=base["position_m"]
                quat0=base_at_hold["quaternion_xyzw"]
                quat1=base["quaternion_xyzw"]
                angle=2.*math.acos(min(1.,abs(sum(a*b for a,b in zip(quat0,quat1)))))
                data["base_drift_m"]=math.dist(p0,p1)
                data["base_rotation_rad"]=angle
                data["stationary"]=(drive["arm_trunk_base_readback_agrees"] and quiet(dq,metadata) and
                                    data["base_drift_m"]<=.005 and angle<=.01)
                consecutive=consecutive+1 if data["stationary"] else 0
                longest=max(longest,consecutive)
                capture(data)
                if tick==end_hold and after_stationary_hold is not None:
                    after_stationary_hold(data,hold_arm)
            elif tick==ACTION_STEPS:
                require(held and first_held is not None,"original remainder did not establish an off-support live assisted grasp")
    require(len(records)==num_steps and consecutive>=QUIET_STREAK,
            "no verified final 1-second quiet hold in the committed stationary phase")
    qwin=records[end_hold-QUIET_STREAK:end_hold]
    return dict(recorded_steps=len(records),first_physical_hold_tick=first_held,
                first_carry_release_tick=first_release,first_post_release_not_inside_tick=post_loss,
                qualified_stationary_unsupported_ticks=sum(r["external_bag_support"] is False and r["stationary"]
                                                            for r in qwin),
                core_target_disagreement_ticks=[r["tick"] for r in records
                                                if not r["drive"]["arm_trunk_base_readback_agrees"]],
                gripper_only_reset_or_disagreement_ticks=[r["tick"] for r in records
                    if r["drive"]["arm_trunk_base_readback_agrees"] and r["drive"]["position_readback_delta_by_dof"]],
                carry_enabled=post_hold,final_quiet_window=[end_hold-QUIET_STREAK+1,end_hold],longest_quiet_streak=longest,
                contact_available_ticks=existing_contact_observations,
                quiet_eef_height_m={arm:statistics.median(height(r["tcp_world"][arm]["position_m"],metadata["gravity_world_m_s2"])
                    for r in qwin) for arm in ("left","right")},
                world_target=None, gravity_causality_supported=None)

def _check_frozen_code(spec):
    req=request_from_spec(spec)
    preview_binding(req,spec)
    require(ROOT.resolve()!=Path("/nvme3/projects/memory_vla").resolve(),"production code root forbidden")
    require(sha(ROOT/SOURCE)==spec["checkout_source_sha256"] and
            certificate_allowed(spec["certificate"],spec["certificate_sha256"]) and
            all(sha(p)==s for p,s in spec["behavior_file_sha256"].items()) and
            all(sha(p)==s for p,s in spec["asset_file_sha256"].items()),"immutable pinned binaries/source changed")
    return req


def check_code_runtime(spec):
    req=_check_frozen_code(spec)
    live,u=gpu_identity(req["gpu"],allow_idle_blender=req.get(SHARE_FIELD,False),
                        allow_a3_concurrency=req.get(CONCURRENCY_FIELD,False))
    require(u==spec["gpu_uuid"] and live["free_mb"]>=16000,"selected GPU identity or headroom changed")
    if req["phase"]=="mass_only":
        require_positive(spec)
    return req

def _load_native_scene(spec, appdata_root):
    """Bootstrap exactly the existing pinned A3 scene and source actions."""
    from benchmarks.b1k2026.evaluation.evaluator import preload_cffi,preload_numba,preload_transport,configure_simulation_app
    preload_cffi();preload_numba();preload_transport();configure_simulation_app(appdata_root)
    import omnigibson as og
    try:
        return _open_pinned_native_scene(spec,og)
    except BaseException as error:
        # The handle has not reached either caller. A scene may already have
        # initialized Kit even when the final identity/cadence check rejects.
        if getattr(og,"app",None) is not None or getattr(og,"sim",None) is not None:
            try:
                og.shutdown(due_to_signal=True)
            except BaseException as cleanup:
                error.add_note(f"partially loaded native simulator cleanup failed: {cleanup!r}")
        raise


def _open_pinned_native_scene(spec,og):
    from types import SimpleNamespace
    # Exercise the actual pinned interpreter's symbols before an expensive
    # scene import/restore, rather than discovering obsolete aliases after it.
    native_api_preflight()
    print("A3 pinned controller and readback API preflight passed",flush=True)
    from omnigibson.eval.utils.eval_utils import seed_everything
    from benchmarks.b1k2026.simulation.stage_scene import load_raw_scene
    from benchmarks.b1k2026.simulation.stage_states import action_digest
    from benchmarks.b1k2026.simulation.official_stage_store import OfficialSceneStore
    from benchmarks.b1k2026.simulation.semantic_trace import physical_observation
    from benchmarks.b1k2026.evaluation.spatial_truth import robot_contacts
    resolved,entry=load_frozen(spec["readonly_project"],spec["certificate"],spec["certificate_sha256"])
    require(entry["identity"]==spec["identity"] and entry["state_sha256"]==spec["snapshot_sha256"] and
            entry["source"]["raw_sha256"]==spec["raw_sha256"] and
            entry["source"]["source_action_sha256"]==spec["action_sha256"],"frozen replay identity changed")
    seed_everything(42)
    env,robot,identity,actions,_=load_raw_scene(entry["source"],spec["behavior_root"],
                                                 spec["identity"]["registry_sha256"],BEHAVIOR_SHA)
    sim=og.sim
    require(identity==spec["identity"] and action_digest(actions)==spec["action_sha256"] and
            sim.get_sim_step_dt()==1/30 and sim.get_physics_dt()==1/120,
            "physical identity, source action or simulation frequencies changed")
    return SimpleNamespace(og=og, sim=sim, env=env, robot=robot, identity=identity, actions=actions,
                           entry=entry, snapshot_root=resolved["root"]/"snapshots", store_factory=OfficialSceneStore,
                           observe=physical_observation, contacts=robot_contacts, seed=seed_everything)


def _restore_native_scene(native, *, reseed=False):
    from benchmarks.b1k2026.evaluation.task40_predicates import OBJECTS
    if reseed:
        native.seed(42)
    native.env.reset()
    store=native.store_factory(native.snapshot_root,native.sim,native.env,native.robot,native.identity)
    restore=store.restore(native.entry)
    bag=native.env.scene.object_registry("name",OBJECTS["bag"])
    require(bag is not None and native.robot.name=="robot_r1","registered Task40 robot/bag binding missing")
    return restore,bag


def worker(spec, output):
    return _worker_attempt(spec, output)


def _worker_attempt(spec, output, *, qa_scene=None):
    trial=spec["phase"]=="mass_only"
    scale=spec["mass_scale"] if trial else 1.
    result=dict(passed=False,research_denominator_eligible=False,model_invoked=False,phase=spec["phase"],
                mass_scale=scale,mass_changed=False,pair=spec.get("pair"),
                certificate=spec["certificate"], certificate_sha256=spec["certificate_sha256"], budget=spec["max_steps"],
                meaning=("isolated mass intervention, use only a quality-gated paired result" if trial
                         else "measurement-channel positive control only; not load causality or official result"))
    receipt(output,result)
    sim=None
    try:
        if qa_scene is None:
            check_code_runtime(spec)
            native=_load_native_scene(spec,output.parent)
            sim=native.sim
            restore,bag=_restore_native_scene(native)
        else:
            require(not trial,"engineering warm reuse cannot perform a mass trial")
            _check_frozen_code(spec)
            # GPU UUID remains bound, but this is an already-admitted native
            # process, not a second launch competing with its own allocation.
            _,uuid=gpu_identity(spec["gpu"],require_idle=False)
            require(uuid==spec["gpu_uuid"],"resident GPU identity changed")
            native,restore,bag=qa_scene
            sim=native.sim
            result["engineering_same_scene_aa_only"]=True
        env,robot,identity,actions=native.env,native.robot,native.identity,native.actions
        physical_observation,robot_contacts=native.observe,native.contacts
        controls=controller_packet(robot)
        controls["gravity_world_m_s2"]=gravity_readback(sim)
        controls["eef_link_paths"]={arm:robot.eef_links[arm].prim_path for arm in ("left","right")}
        scene_receipt=runtime_scene_receipt(sim,robot,bag)
        # Actual asset topology, including optional additional links and disabled
        # gravity. The readback-only pilot does not assume or change them.
        from .task40_load_mass import apply_runtime_mass,select_gravity_load,mass_verified,body_properties_same
        bag_links,bag_initial=native_bag_catalog(sim,bag)
        robot_gravity={arm:rigid_packet(sim,robot.eef_links[arm])["gravity_disabled"] for arm in ("left","right")}
        result.update(identity=identity,snapshot_sha256=spec["snapshot_sha256"],raw_sha256=spec["raw_sha256"],
            action_sha256=spec["action_sha256"],restore=restore,drive_layout=controls,
            bag_body_before_replay=list(bag_initial.values()),eef_gravity_disabled=robot_gravity,
            runtime_scene=scene_receipt,control_hz=30,physics_hz=120)
        receipt(output,result)
        expected_bag=bag_initial
        def intervene(row, arm):
            nonlocal expected_bag
            _,current=native_bag_catalog(sim,bag)
            require(current.keys()==bag_initial.keys() and all(body_properties_same(bag_initial[k],current[k])
                    for k in current),"unexpected bag mass, inertia or CoM change before hold")
            anchor=row["live_grasp"][arm]
            edges,external=native_load_topology(sim.stage,bag_links)
            selection=select_gravity_load(current,edges,external,anchor)
            result.update(load_selection=selection,bag_body_at_grasp=list(current.values()))
            receipt(output,result)
            expected_bag=dict(current)
            if trial:
                require(selection["mass_intervention_eligible"],"runtime bag load chain is not eligible for mass")
                positive=require_positive(spec)
                require(positive["load_selection"]["load_paths"]==selection["load_paths"] and
                        positive["load_selection"]["attached_path"]==selection["attached_path"],
                        "native bag load path changed from the positive proof")
                for path in selection["load_paths"]:
                    _,expected_bag[path]=apply_runtime_mass(sim,bag_links[path],current[path],scale)
            load_paths=selection["load_paths"]
            result["intervention"]=dict(arm=arm,previous_tick=row["tick"],anchor=anchor,
                    start_base=row["base_world"],start_bag=native_pose((row["bag_pose"]["position"],
                                                                         row["bag_pose"]["quaternion"])),
                    start_q=row["actual_q"],start_dq=row["actual_dq"],
                    body_initial={path:current[path] for path in load_paths},
                    body_effective={path:expected_bag[path] for path in load_paths},
                    original_gravity_active_kg=sum(current[path]["mass_kg"] for path in load_paths),
                    effective_gravity_active_kg=sum(expected_bag[path]["mass_kg"] for path in load_paths))
            result["mass_changed"]=trial and scale!=1.
            receipt(output,result)
        def verify_hold_body(row,arm):
            _,last=native_bag_catalog(sim,bag)
            result["bag_body_at_hold_end"]=list(last.values())
            receipt(output,result)
            require(last.keys()==expected_bag.keys() and all(body_properties_same(expected_bag[k],last[k])
                    for k in last),"bag mass, inertia or CoM changed during hold")
            load=result["load_selection"]
            stable_gravity=all(mass_verified(expected_bag[k],last[k],1.) for k in load["load_paths"])
            if not stable_gravity:
                load.update(mass_intervention_eligible=False,
                            hold_gate_reason="gravity-active load component changed while holding")
                receipt(output,result)
            if trial:
                require(stable_gravity,"gravity-active load component changed while holding")
        from .task40_load_mass import bag_external_support
        def observed_support():
            connected=result.get("load_selection",{}).get("connected_paths")
            return bag_external_support(sim,robot,bag,connected) if connected else None
        trace=output.parent/"load-readback-trace.jsonl"
        digest=hashlib.sha256()
        with trace.open("xb") as f:
            def capture(r):
                raw=blob(r)+b"\n"
                f.write(raw);f.flush();digest.update(raw)
                if qa_scene is None and r["tick"]%60==0:
                    print(json.dumps({"step":r["tick"]}),flush=True)
            try:
                result["sample_summary"]=execute_verified_trace(env=env,robot=robot,bag=bag,sim=sim,actions=actions,metadata=controls,
                    capture=capture,physical=lambda tick: physical_observation(env,START+tick),
                    contacts=robot_contacts,
                    before_stationary_hold=intervene,after_stationary_hold=verify_hold_body,
                    bag_support=observed_support,post_hold=trial)
            finally:
                result["trace"]=dict(file=trace.name,sha256=digest.hexdigest(),size=trace.stat().st_size)
        _,last=native_bag_catalog(sim,bag)
        require(last.keys()==expected_bag.keys() and all(body_properties_same(expected_bag[k],last[k]) for k in last)
                and gravity_readback(sim)==controls["gravity_world_m_s2"] and runtime_scene_receipt(sim,robot,bag)==scene_receipt,
                "mass/inertia/CoM/gravity or scene settings changed during hold")
        result.update(passed=True,execution_verified=True)
    except Exception as exc:
        result["error"]={"type":type(exc).__name__,"message":str(exc)[:500]}
    finally:
        receipt(output,result)
        if sim is not None and qa_scene is None:
            native.og.shutdown(due_to_signal=True)
    return 0 if result["passed"] else 1

from benchmarks.b1k2026.simulation.runtime_pool import WARM_AA_MODE
_AA_UNITS = ("cold-reference", "warm-candidate")
_WARM_FILES = (SOURCE, "benchmarks/b1k2026/simulation/environment.py",
               "benchmarks/b1k2026/simulation/native_runner.py", "benchmarks/b1k2026/simulation/runtime_pool.py",
               "benchmarks/b1k2026/simulation/stage_scene.py", "benchmarks/b1k2026/simulation/official_stage_store.py",
               "benchmarks/b1k2026/simulation/task40_load_mass.py", "benchmarks/b1k2026/evaluation/evaluator.py")


def _batch_units(count):
    require(type(count) is int and 1 <= count <= 4, "one cold or two to four registered nominal units required")
    return _AA_UNITS[:count] + tuple(f"warm-candidate-{i:02d}" for i in range(2, count))


def warm_readback_request(request):
    fixed={"kind","mode","notes","gpu","repeat","opt_in_same_scene_reuse"}
    require(isinstance(request,dict) and fixed<=request.keys()
            and request.keys()-fixed<={"cold_job"}
            and request["mode"]==WARM_AA_MODE and request["kind"]==KIND
            and request["opt_in_same_scene_reuse"] is True, "explicit isolated warm registration required")
    units=_batch_units(request["repeat"])
    if "cold_job" in request:
        require(len(units)>1 and isinstance(request["cold_job"],str)
                and re.fullmatch(r"\d{8}-\d{6}-[a-f0-9]{8}",request["cold_job"]),
                "an exact independent cold reference job is required")
    return spec_request(dict(kind=KIND,mode=MODE,gpu=request["gpu"],notes=request["notes"],
                             episode=8180,seed=42,max_steps=MAX_STEPS,phase="readback_only"))


def _isolated_head(project):
    require(project.resolve()==ROOT.resolve() and project.resolve()!=Path("/nvme3/projects/memory_vla"),
            "warm recipe is available only in the isolated checkout")
    return subprocess.check_output(["git","-C",str(project),"rev-parse","HEAD"],text=True,timeout=10).strip()


def warm_argv(spec, output):
    return ["python3","-m","benchmarks.b1k2026.simulation.native_runner",WARM_AA_MODE,
            "--spec",str(spec),"--output",str(output)]


def warm_protocol(spec):
    return _profile_digest({k:v for k,v in spec.items() if k != "notes"})


def bind_warm_plan(plan, root, request, revision, *, independent_cold=None):
    from shlex import join
    units=_batch_units(request["repeat"])
    native=plan["stages"][0]["spec"]
    plan["config"]=dict(request,units=list(units),native_readback_spec=native,
                        execution_commit=revision,engineering_smoke=True,category="engineering_smoke",
                        research_denominator_eligible=False,model_invoked=False,mass_trials=False,
                        independent_cold=independent_cold,
                        runtime_sources={name:sha(root/name) for name in _WARM_FILES})
    argv=warm_argv("{run}/plan.json","{run}/same-scene-aa.json")
    plan.update(title="Task40 isolated resident-scene validation",source_files=list(_WARM_FILES),
                commands=[join(argv)],stages=[dict(name="Registered nominal units, one native runtime",
                    argv=argv,report="same-scene-aa.json",spec=native,spec_file="load-readback-spec.json",
                    steps=len(units)*(ACTION_STEPS+HOLD_STEPS))])
    return plan


def prepare_same_scene_batch(manager, request):
    native_request=warm_readback_request(request)
    revision=_isolated_head(manager.root)
    return bind_warm_plan(prepare(manager,native_request),manager.root,request,revision)


def _read_warm_registration(run_dir):
    root=Path(run_dir)
    require(ROOT!=Path("/nvme3/projects/memory_vla") and root.resolve(strict=True)==root
            and root.parent==ROOT/"outputs/benchmarks/web"
            and re.fullmatch(r"\d{8}-\d{6}-[a-f0-9]{8}",root.name),
            "registered isolated engineering directory required")
    plan,state=map(read_receipt,(root/"plan.json",root/"state.json"))
    config=plan["config"]
    units=_batch_units(config.get("repeat"))
    require(plan["id"]==root.name and state.get("status")=="running"
            and config.get("mode")==WARM_AA_MODE and config.get("research_denominator_eligible") is False
            and config.get("engineering_smoke") is True and config.get("units")==list(units)
            and config.get("opt_in_same_scene_reuse") is True,
            "frozen same-scene A/A engineering registration required")
    spec=config["native_readback_spec"]
    require(request_from_spec(spec)["phase"]=="readback_only" and "positive_job" not in spec
            and "mass_scale" not in spec,"warming is not allowed for A3 mass comparison")
    revision=config.get("execution_commit")
    require(isinstance(revision,str) and re.fullmatch(r"[a-f0-9]{40}",revision) is not None,
            "same-scene A/A requires the frozen registered execution commit")
    if spec.get("gateway_source_sha256"):
        # Gateway's archived source is not itself a Git checkout.
        owner=Path(spec["gateway_receipts_root"])/root.name
        original=read_receipt(owner/"plan.json")
        require(ROOT==owner/"isolated-source" and plan==original
                and read_receipt(owner/"state.json").get("status")=="running"
                and revision==spec.get("execution_commit"),"missing exact frozen gateway registration")
    else:
        require(revision==_isolated_head(ROOT),"registered warm execution source changed")
    require(config.get("runtime_sources")=={name:sha(ROOT/name) for name in _WARM_FILES},
            "registered warm execution source changed")
    return root,plan,spec,revision,units


def _same_scene_exit(output, staged, spec, units, independent, pid, code, stopped):
    """Promote verified evidence only after the exact local child exited normally."""
    from .task40_load_gateway import warm_trace
    try:
        require(not stopped and code==0,"native simulator stopped, timed out or exited unsuccessfully")
        proof=read_receipt(staged)
        steps=ACTION_STEPS+HOLD_STEPS
        require(proof.get("passed") is True and proof.get("worker_pid")==pid
                and proof.get("protocol_sha256")==warm_protocol(spec)
                and proof.get("registered_units")==list(units)
                and proof.get("startups")==["cold"]+["warm"]*(len(units)-1)
                and proof.get("verified_steps")==steps and proof.get("formal_or_mass_trial") is False
                and proof.get("independent_cold")==independent
                and len(proof.get("comparisons",()))==len(units)-1
                and len(proof.get("independent_checks",()))==(len(units) if independent else 0),
                "completed native receipt does not match this registered worker")
        for unit in units:
            warm_trace(output.parent,proof,unit)
    except (OSError,ValueError,KeyError,TypeError) as error:
        receipt(output,dict(passed=False,returncode=code,error=str(error)))
        return 1
    receipt(output,dict(proof,worker_exit_code=code))
    return 0


def launch_registered_same_scene(args):
    """Run one admitted child via the existing native launcher; fail closed."""
    from .native_runner import native_environment
    from .environment import stop_native_child
    import signal
    root,plan,spec,_,units=_read_warm_registration(args.spec.parent)
    staged=root/"same-scene-aa.native.json"
    require(args.spec==root/"plan.json" and not args.spec.is_symlink()
            and args.output==root/"same-scene-aa.json"
            and all(not path.exists() and not path.is_symlink() for path in (args.output,staged)),
            "exact fresh registered batch output required")
    if args.worker:
        # Kit's close can exit the interpreter, not just return.
        run_registered_same_scene_aa(root,publish=lambda proof:receipt(staged,dict(passed=True,**proof)))
        return 0
    check_code_runtime(spec)
    os.environ["B1K2026_ISAAC_APP_ROOT"]=str(root/"isaac")
    env=native_environment(spec,root,local_cache=True,fixed_gpu=None)
    env["OMNIGIBSON_APPDATA_PATH"]=str(root/"isaac_appdata")
    argv=[spec["python"],"-u",*warm_argv(args.spec,args.output)[1:],"--worker"]
    child=subprocess.Popen(argv,env=env,cwd=ROOT)
    stopped=False
    def stop(*_):
        nonlocal stopped
        stopped=True
        if child.poll() is None:
            stop_native_child(child,20)
    for sig in (signal.SIGTERM,signal.SIGINT):
        signal.signal(sig,stop)
    try:
        code=child.wait(timeout=1200*len(units))
    except subprocess.TimeoutExpired:
        stop()
        code=child.returncode
    finally:
        if child.poll() is None:
            stop()
    return _same_scene_exit(args.output,staged,spec,units,plan["config"].get("independent_cold"),
                            child.pid,code,stopped)


def _profile_digest(value):
    return hashlib.sha256(blob(value)).hexdigest()


class _ReadbackAA:
    """Private native adapter; validates only same-certificate nominal repeats."""
    def __init__(self, spec, root, units=_AA_UNITS, *, finalize=None):
        self.spec,self.root,self.units=spec,root,units
        self.finalize=finalize
        self.ready,self.baseline,self.flush=None,None,None
        self.bootstrap_s=None
        self.restore_s=[]

    @staticmethod
    def flush_hook():
        from omnigibson.utils.usd_utils import ControllableObjectViewAPI
        return vars(ControllableObjectViewAPI)["flush_control"]

    def start_runtime(self, key):
        from time import monotonic
        started=monotonic()
        native=_load_native_scene(self.spec,self.root)
        self.bootstrap_s=monotonic()-started
        self.flush=self.flush_hook()
        return native

    def reset_scene(self, native):
        from time import monotonic
        from .task40_load_mass import body_properties_same,orientation_close
        started=monotonic()
        require(self.flush_hook() is self.flush,
                "previous capture callback is still installed")
        restore,bag=_restore_native_scene(native,reseed=True)
        require(restore["roundtrip"]["passed"] is True and restore["stability"]["passed"] is True
                and len(native.sim.scenes)==1 and native.env.robots[0][0] is native.robot,
                "same-scene certified restore not witnessed")
        observation=native.observe(native.env,START)
        constraints=constraint_packet(native.sim.stage,native.robot,bag)
        require(observation["truth"]["held"] is False and observation["truth"]["on_bar"] is True
                and observation["truth"]["grasp_unknown"] is False
                and all(row is None or row["enabled"] is False for row in constraints.values()),
                "previous assisted grasp or scene state leaked")
        profile=controller_packet(native.robot)
        pos=vec(native.robot.get_joint_position_targets(normalized=False),28,"position readback missing")
        vel=vec(native.robot.get_joint_velocity_targets(normalized=False),28,"velocity readback missing")
        _,catalog=native_bag_catalog(native.sim,bag)
        identity=dict(profile=profile,truth=observation["truth"],
                      scene=runtime_scene_receipt(native.sim,native.robot,bag),
                      gravity=gravity_readback(native.sim))
        if self.baseline is None:
            self.baseline=(identity,catalog,pos,vel)
        else:
            old,bodies,op,ov=self.baseline
            require(old==identity and catalog.keys()==bodies.keys()
                    and all(body_properties_same(bodies[p],catalog[p])
                            and all(bodies[p][flag]==catalog[p][flag] for flag in
                                    ("gravity_disabled","simulation_disabled","native_link_type"))
                            and orientation_close(bodies[p]["com_pose_body"][3:],catalog[p]["com_pose_body"][3:])
                            for p in bodies)
                    and equal_on(pos,op,profile["positions"]) and equal_on(vel,ov,profile["velocities"]),
                    "previous controller target, non-nominal mass or simulation state leaked")
        self.restore_s.append(monotonic()-started)
        return native,restore,bag

    def open_scene(self, native, unit):
        if unit.unit_id==_AA_UNITS[0]:
            require(self.ready is None,"cold reference unexpectedly warm")
            return self.reset_scene(native)
        require(unit.unit_id in self.units[1:] and self.ready is not None
                and self.ready[0] is native,"warm reference has no verified restored scene")
        ready,self.ready=self.ready,None
        return ready

    def finish_scene(self, native, scene, unit):
        from .runtime_pool import CleanUnit
        # _worker_attempt has exited its context-managed monitor and writer.
        # Verify the class descriptor independently before requesting reuse.
        callbacks=self.flush_hook() is self.flush
        require(callbacks,"native drive capture did not detach")
        if unit.unit_id!=self.units[-1]:
            self.ready=self.reset_scene(native)
            return CleanUnit(True,True,True,True,True)  # no model exists in this code path
        if self.finalize is not None:
            self.finalize()  # callbacks detached and every trace checked; Kit still alive
        return CleanUnit(False,False,True,True,True)  # last unit: close, do not restore again

    def stop_runtime(self, native):
        self.ready=None
        native.og.shutdown(due_to_signal=True)


def _compare_warm_readback(first,second):
    """Compare deterministic physical observations, not hashes of timestamps."""
    from itertools import zip_longest
    body=("actual_q","actual_dq")
    peaks=dict(q=0.,dq=0.,tcp_m=0.)
    tick=0
    with first.open(encoding="utf-8") as a,second.open(encoding="utf-8") as b:
        for tick,(la,lb) in enumerate(zip_longest(a,b),1):
            require(la is not None and lb is not None and tick<=ACTION_STEPS+HOLD_STEPS,
                    "different cold/warm control budgets")
            r,s=json.loads(la),json.loads(lb)
            require(r["tick"]==s["tick"]==tick and r["phase"]==s["phase"]
                    and r["native_truth"]==s["native_truth"] and r["held"]==s["held"]
                    and r["external_bag_support"]==s["external_bag_support"]
                    and r["contact"]==s["contact"],
                    "cold/warm task, contact coverage or grasp differ")
            for field,k in zip(body,("q","dq")):
                x,y=vec(r[field],28,"invalid cold trace"),vec(s[field],28,"invalid warm trace")
                peaks[k]=max(peaks[k],max(abs(i-j) for i,j in zip(x,y)))
            for arm in ("left","right"):
                x,y=(vec(row["tcp_world"][arm]["position_m"],3,"missing world TCP") for row in (r,s))
                peaks["tcp_m"]=max(peaks["tcp_m"],math.dist(x,y))
            for field in ("position_targets","velocity_targets"):
                x,y=(vec(row["drive"][field],28,"missing native drive targets") for row in (r,s))
                require(equal_on(x,y,range(28)),"different cold/warm issued commands")
        require(tick==ACTION_STEPS+HOLD_STEPS and peaks["q"]<=EPS
                and peaks["dq"]<=EPS and peaks["tcp_m"]<=0.0001,
                "cold/warm physical traces do not meet the predeclared A/A gate")
    return dict(verified_steps=tick,max_abs=peaks,policy_invoked=False,research_eligible=False)


def run_registered_same_scene_aa(run_dir, *, publish=None):
    """One frozen engineering run, never an A3 positive or research sample."""
    from .runtime_pool import RuntimeKey, RuntimePool, UnitRef
    from workbench.jobs.benchmarks import process_start
    root,plan,spec,revision,units=_read_warm_registration(run_dir)
    check_code_runtime(spec)
    # Certified snapshot and exact action/raw inputs are part of residency identity.
    key=RuntimeKey(revision,BEHAVIOR_SHA,_profile_digest(spec["asset_file_sha256"]),
                   _profile_digest(spec),spec["gpu_uuid"])
    reference=None
    independent=plan["config"].get("independent_cold")
    independent_path=None
    if independent is not None:
        from .task40_load_gateway import cold_reference
        bound,independent_path=cold_reference(independent["job_id"],spec)
        require(bound==independent and (bound["worker_pid"],bound["worker_start_ticks"])
                !=(os.getpid(),process_start(os.getpid())),
                "independent cold reference changed or shares this worker")
    comparisons=[]
    cold_checks=[]
    traces={}
    startups=[]
    def finalize():
        result=dict(verified_steps=ACTION_STEPS+HOLD_STEPS,comparisons=comparisons,
                    independent_checks=cold_checks,independent_cold=independent,protocol_sha256=warm_protocol(spec),
                    worker_pid=os.getpid(),worker_start_ticks=process_start(os.getpid()),
                    traces=traces,startups=startups,registered_units=list(units),
                    setup_seconds=dict(one_bootstrap=adapter.bootstrap_s,certified_resets=adapter.restore_s),
                    formal_or_mass_trial=False,independent_cold_process_still_required=not bool(independent))
        if publish is not None:
            publish(result)
    adapter=_ReadbackAA(spec,root,units,finalize=finalize)
    with RuntimePool(adapter,job_id=root.name,ttl_seconds=30) as pool:
        for label in units:
            unit=UnitRef(root.name,label,1,_profile_digest(dict(plan=plan,unit=label)))
            output=root/label/"aa-load-readback.json"
            output.parent.mkdir(mode=0o700,exist_ok=False)
            with pool.acquire(key,unit) as lease:
                require(lease.startup==("cold" if label==_AA_UNITS[0] else "warm"),
                        "physical A/A requires exactly one load followed by a warm restore")
                code=_worker_attempt(spec,output,qa_scene=lease.scene)
                require(code==0,"registered nominal A/A unit did not pass")
                trace=read_receipt(output)["trace"]
                path=output.parent/"load-readback-trace.jsonl"
                require(path.is_file() and not path.is_symlink() and trace["file"]==path.name
                        and path.stat().st_size==trace["size"] and 0<trace["size"]<=32*1024*1024
                        and sha(path)==trace["sha256"],"exact unit trace required")
                if reference is None:
                    reference=path
                else:
                    comparisons.append(_compare_warm_readback(reference,path))
                if independent_path is not None:
                    cold_checks.append(_compare_warm_readback(independent_path,path))
                traces[label]=trace
                startups.append(lease.startup)
                print(json.dumps({"step":len(startups)*(ACTION_STEPS+HOLD_STEPS),"unit":label}),flush=True)


def main():
    import argparse
    import signal
    p=argparse.ArgumentParser()
    p.add_argument("--spec",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--worker",action="store_true")
    args=p.parse_args()
    require(not args.spec.is_symlink() and not args.output.exists() and not args.output.is_symlink() and
        args.spec.resolve().parent==args.output.parent.resolve() and args.spec.name=="load-readback-spec.json" and
        args.output.name=="load-readback.json" and args.output.parent.resolve().is_relative_to(ROOT/"outputs/benchmarks/web"),
        "operation requires a fresh isolated Workbench-allocated run")
    spec=json.loads(args.spec.read_text())
    if args.worker:
        return worker(spec,args.output)
    check_code_runtime(spec)
    live,u=gpu_identity(spec["gpu"],allow_idle_blender=spec.get(SHARE_FIELD,False),
                        allow_a3_concurrency=spec.get(CONCURRENCY_FIELD,False))
    require(u==spec["gpu_uuid"] and live["free_mb"]>=16000,"4090 not ready after preview")
    destination=args.output.parent.resolve()
    from benchmarks.b1k2026.simulation.environment import prepare_isolated_isaac_apps
    behavior=Path(spec["behavior_root"])
    env=dict(os.environ, OMNIGIBSON_DATA_PATH="/nvme3/datasets/b1k2026-assets/data",OMNIGIBSON_NO_OMNI_LOGS="True",
             CUDA_VISIBLE_DEVICES=str(spec["gpu"]),OMNIGIBSON_APPDATA_PATH=str(destination/"isaac_appdata"))
    env["PYTHONPATH"]=os.pathsep.join([str(Path(spec["python"]).parent.parent/"lib/python3.11/site-packages"),
       str(behavior/"OmniGibson"),str(behavior),str(behavior/"bddl3"),str(behavior/"joylo"),
       str(ROOT/"evaluation/V_1_2/runtime_compat"),"/nvme3/projects/GR00T/lerobot-b1k-py311/src",
       "/nvme3/envs/b1k2025-policy/lib/python3.11/site-packages",
       "/nvme3/projects/SERF-VLA/venvs/serf-official-clean/lib/python3.11/site-packages",str(ROOT)])
    os.environ["B1K2026_ISAAC_APP_ROOT"]=str(destination/"isaac")
    prepare_isolated_isaac_apps(behavior,env)
    child=subprocess.Popen([spec["python"],"-u","-m","benchmarks.b1k2026.simulation.task40_load_readback",
         "--spec",str(args.spec.resolve()),"--output",str(args.output.resolve()),"--worker"],cwd=ROOT,env=env)
    def terminate(*_):
        if child.poll() is None:
            child.terminate()
            try:child.wait(timeout=20)
            except subprocess.TimeoutExpired:
                child.kill();child.wait()
    signal.signal(signal.SIGTERM,terminate);signal.signal(signal.SIGINT,terminate)
    try:
        return child.wait(timeout=2400 if spec["phase"]=="mass_only" else 1200)
    except subprocess.TimeoutExpired:
        terminate()
        return 1

if __name__=="__main__":
    raise SystemExit(main())
