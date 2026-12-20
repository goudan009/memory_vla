"""A3 audited mass intervention and same-drive paired comparisons.

Native tensor API notes:
https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/extensions/runtime/source/omni.physics.tensors/docs/api/python.html
"""
import math
import statistics

from .task40_load_readback import height, require, rigid_packet, SCALES

POSITIONS_ATOL=1e-5
VELOCITIES_ATOL=1e-3
POSE_ATOL=1e-3
PAIR_COUNTS=(1,2,3)


def close(a,b,atol):
    return len(a)==len(b) and all(math.isclose(x,y,abs_tol=atol,rel_tol=0) for x,y in zip(a,b))


def body_properties_same(before,after):
    return (before["prim_path"]==after["prim_path"] and
        math.isclose(before["mass_kg"],after["mass_kg"],rel_tol=1e-5,abs_tol=1e-8) and
        all(math.isclose(b,a,rel_tol=1e-5,abs_tol=1e-9) for b,a in
            zip(before["inertia_kg_m2_colmajor"],after["inertia_kg_m2_colmajor"],strict=True)) and
        close(before["com_pose_body"][:3],after["com_pose_body"][:3],1e-6))


def select_gravity_load(bodies,edges,external,anchor):
    attached=anchor["body1"]
    require(anchor["enabled"] and anchor["target_bag"] and attached in bodies,"native grasp target is not a bag body")
    component={attached}
    for _ in range(len(bodies)):
        for a,b in edges:
            if a in component or b in component:component.update((a,b))
    require(component<=bodies.keys(),"bag load chain escaped verified body inventory")
    supports=[row for row in external if {row["body0"],row["body1"]}&component and row["prim"]!=anchor["prim"]]
    unknown=sorted(p for p in component if bodies[p].get("simulation_disabled") is None)
    dynamic_type="RigidDynamicPrim"
    active=sorted(p for p in component if bodies[p]["gravity_disabled"] is False and
                  bodies[p].get("simulation_disabled") is False and bodies[p].get("native_link_type")==dynamic_type)
    attached_live=bodies[attached].get("simulation_disabled") is False and bodies[attached].get("native_link_type")==dynamic_type
    eligible=bool(active and attached_live and not unknown and not supports)
    return dict(attached_path=attached,connected_paths=sorted(component),load_paths=active,
                excluded_paths=sorted(set(bodies)-set(active)),unresolved_simulation_paths=unknown,
                external_constraints=supports,attached_is_dynamic=attached_live,mass_intervention_eligible=eligible,
                mass_scope="gravity-enabled simulated rigid links connected to the actual grasp target")


def mass_verified(before,after,scale):
    return (before["prim_path"]==after["prim_path"] and
        before["gravity_disabled"] is False and after["gravity_disabled"] is False and
        before.get("simulation_disabled")==after.get("simulation_disabled") and
        math.isclose(before["mass_kg"]*scale,after["mass_kg"],rel_tol=1e-5,abs_tol=1e-8) and
        all(math.isclose(b*scale,a,rel_tol=1e-5,abs_tol=1e-9) for b,a in
            zip(before["inertia_kg_m2_colmajor"],after["inertia_kg_m2_colmajor"],strict=True)) and
        close(before["com_pose_body"][:3],after["com_pose_body"][:3],1e-6))


def mass_component_verified(before,after,scale):
    if "prim_path" in before:
        return mass_verified(before,after,scale)
    return bool(before) and before.keys()==after.keys() and all(
        mass_verified(before[path],after[path],scale) for path in before)


def apply_runtime_mass(sim, link, original, scale):
    # The body is already grasped in this isolated worker. Do not set any
    # commands, contacts, shape, gravity, gains, world pose or constraint.
    require(type(scale) in (int,float) and scale in SCALES,"unregistered mass scale")
    before=rigid_packet(sim,link)
    require(mass_verified(original,before,1.),"body already differs from original mass/inertia")
    if scale!=1.:
        import torch
        view=sim.physics_sim_view.create_rigid_body_view(link.prim_path)
        require(view.count==1,"bag root identity changed")
        idx=torch.tensor([0],dtype=torch.int32,device="cpu")
        view.set_masses(torch.tensor([[before["mass_kg"]*scale]],dtype=torch.float32,device="cpu"),idx)
        view.set_inertias(torch.tensor([[x*scale for x in before["inertia_kg_m2_colmajor"]]],
                                      dtype=torch.float32,device="cpu"),idx)
    after=rigid_packet(sim,link)
    require(mass_verified(before,after,scale),"PhysX did not apply only verified mass/inertia")
    return before,after


def orientation_close(a,b):
    return close(a,b,POSE_ATOL) or close(a,[-x for x in b],POSE_ATOL)


def anchor_agrees(a,b):
    return (a.keys()==b.keys() and
        all(a[k]==b[k] for k in ("body0","body1","enabled","target_bag","type")) and
        all(close(a[k],b[k],POSE_ATOL) for k in ("local_pos0","local_pos1")) and
        all(orientation_close(a[k],b[k]) for k in ("local_rot0","local_rot1")))


def pose_agrees(a,b):
    return (close(a["position_m"],b["position_m"],POSE_ATOL) and
            orientation_close(a["quaternion_xyzw"],b["quaternion_xyzw"]))


def paired_trials(reference, trial):
    """Return a comparison only when initial grip, drive and full final window match."""
    arm=reference["arm"]
    if not (arm==trial["arm"] and trial["pair"]==reference["pair"] and reference["scale"]==1. and
            reference["source_identity"]==trial["source_identity"] and
            close(reference["gravity"],trial["gravity"],1e-6) and
            reference["runtime_scene"]==trial["runtime_scene"] and
            reference["drive_slots"]==trial["drive_slots"] and
            pose_agrees(reference["start_base"],trial["start_base"]) and
            pose_agrees(reference["start_bag"],trial["start_bag"]) and
            anchor_agrees(reference["anchor"],trial["anchor"]) and
            close(reference["start_q"],trial["start_q"],POSITIONS_ATOL) and
            close(reference["start_dq"],trial["start_dq"],VELOCITIES_ATOL) and
            mass_component_verified(reference["body_initial"],trial["body_effective"],trial["scale"])):
        return dict(usable=False,reason="phase entry identity mismatch",comparison_mm=None)
    a,b=reference["hold"],trial["hold"]
    if (len(a)!=30 or len(b)!=30 or not all(x["stationary"] and y["stationary"] and x["held"] and y["held"]
            and x["tick"]==y["tick"] and x.get("external_bag_support") is False and y.get("external_bag_support") is False
            and close([x["drive"]["position_targets"][i] for i in trial["drive_slots"]],
                      [y["drive"]["position_targets"][i] for i in trial["drive_slots"]],POSITIONS_ATOL) for x,y in zip(a,b))):
        return dict(usable=False,reason="no complete homologous stationary unsupported window",comparison_mm=None)
    g=trial["gravity"]
    drop=[1000.*(height(x["tcp_world"][arm]["position_m"],g)-height(y["tcp_world"][arm]["position_m"],g))
          for x,y in zip(a,b)]
    peak={}
    q_error={}
    for i in trial["drive_slots"]:
        peak[str(i)]=max(abs(y["drive"]["measured_projected_effort"][i]) for y in b)
        q_error[str(i)]=statistics.median(y["drive"]["position_targets"][i]-y["actual_q"][i] for y in b)
    return dict(usable=True,p50_relative_droop_mm=statistics.median(drop),
                p95_relative_droop_mm=statistics.quantiles(drop,n=100,method="inclusive")[94],
                paired_ticks=len(drop),measured_effort_abs_peak_native=peak,
                joint_tracking_signed_median_native=q_error,world_target=None,effort_saturation=None)


def bag_external_support(sim,robot,bag,connected_paths):
    # Positive non-gripper contact is an exclusion; an empty filter is never
    # proof of no external support when the native contact rows are unavailable.
    from omnigibson.utils.usd_utils import RigidContactAPI as api
    scene_ids=[i for i,x in enumerate(sim.scenes) if x is robot.scene]
    if len(scene_ids)!=1:return None
    i=scene_ids[0]
    by_path={x.prim_path:x for x in bag.links.values()}
    if not connected_paths or not set(connected_paths)<=by_path.keys():
        return None
    # Noncolliding marker links cannot supply support. Every collidable link
    # in the independently verified grasp-connected component must be covered.
    paths={p for p in connected_paths if getattr(by_path[p],"collision_meshes",None)}
    grippers={x.prim_path for x in robot.eef_links.values()}
    for links in robot.finger_links.values():
        grippers.update(x.prim_path for x in links)
    if not paths or api.get_contact_matrix_shape(i) is None or api.get_contact_row_indices(i,paths).numel()!=len(paths):
        return None
    pairs=api.get_contact_pairs(i,query_set=paths,with_set=None,current_only=True)
    if any(a in paths and b not in paths|grippers for a,b in pairs):
        return True
    # Also consult the control-window accumulation; last substep alone can
    # miss contact. Empty rows with no live witness are still unknown.
    fs=api.get_contact_pairs(i,query_set=paths,with_set=None,current_only=False)
    if any(a in paths and b not in paths|grippers for a,b in fs):
        return True
    # Current contact / accumulated view can exclude known external contact.
    # A current pinch witness is required to rule out a completely silent
    # sensor view. Aggregate rows are never called force or wrench estimates.
    from benchmarks.b1k2026.evaluation.task40_predicates import OBJECTS
    relevant=set()
    for name in (OBJECTS["bar"],OBJECTS["microwave"],"floors_zqjkvm_0"):
        obj=robot.scene.object_registry("name",name)
        if obj is None:return None
        relevant.update(l.prim_path for l in obj.links.values()
                        if getattr(l,"collision_meshes",None))
    if not relevant or api.get_contact_col_indices(i,relevant).numel()!=len(relevant):
        return None
    return False if any(a in paths and b in grippers for a,b in pairs) else None
