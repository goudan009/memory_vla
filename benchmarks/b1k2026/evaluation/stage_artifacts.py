"""Validated diagnostic artifact exchange; independent of official rollout JSON."""
import json
import copy
import os
import tempfile
import re
from pathlib import Path
from benchmarks.b1k2026.stages.metrics import aggregate_stage_units

PROTOCOL="diagnostic-stage-v1"


def compact_comparison(value):
    return dict(passed=value.get('passed'),max_abs_error=value.get('max_abs_error'),
        difference_count=len(value.get('differences',[])),
        first_differences=[str(v)[:180] for v in value.get('differences',[])[:6]])


def base_pose_record_summary(record):
    """Finite MCP projection; the registered stage_diagnostics.json stays intact."""
    import hashlib
    result={k:record[k] for k in ('unit_id','source_episode_id','state_ref','seed','attempt',
        'valid','steps','sequence_success','stage_base_pose','research_denominator_eligible') if k in record}
    raw=json.dumps(record,sort_keys=True,ensure_ascii=True).encode()
    result['raw_evidence']=dict(artifact='stage_diagnostics.json',record_sha256=hashlib.sha256(raw).hexdigest())
    reason=record.get('invalid_reason')
    if isinstance(reason,str):
        result['invalid_reason']=reason[:512]
        result['invalid_reason_truncated']=len(reason)>512
    receipt=record.get('stage_base_pose_receipt') or {}
    # Read legacy eval059 without changing its retained giant error / raw bytes.
    if not receipt and isinstance(reason,str) and reason.startswith('base pose preservation/collision gate failed: {'):
        try:
            receipt=json.loads(reason[reason.index('{'):])
        except (ValueError,TypeError):
            receipt={}
    result['stage_base_pose_receipt']={k:receipt[k] for k in ('protocol','interpretation',
        'solver_rng_equivalence_verified','particle_contact_isolation','reference_physics_steps','physics_only_steps',
        'total_initialization_physics_steps','render_steps','control_steps','position_error_m','quaternion_component_error',
        'nonbase_joint_max_error_rad','immediate_joint_error_rad','pose_errors','initial_pose_errors','reference_pose_errors',
        'initial_truth','final_truth','reference_truth') if k in receipt}

    for key in ('state_fields','immediate_state_fields','same_start_state_fields','reference_state_fields'):
        value=receipt.get(key)
        if isinstance(value,dict):
            result['stage_base_pose_receipt'][key]=compact_comparison(value)
    if receipt.get('protocol') in ('base-pose-single-restore-v2','base-pose-engineering-v3'):
        import math
        def numeric(value):
            return type(value) in (int,float) and math.isfinite(value)

        def filter_summary(v,tick):
            old,new=v.get('before') or {},v.get('after') or {}
            keys=('current_idx','fully_filled')
            info=dict(passed=v.get('passed'),
                before={k:old[k] for k in keys if k in old},
                after={k:new[k] for k in keys if k in new})
            i=old.get('current_idx');filled=old.get('fully_filled')
            if type(i) is int and 0<=i<5 and type(tick) is int and 1<=tick<=4:
                info['expected_current_idx']=(i+tick)%5
                info['index_matches']=new.get('current_idx')==info['expected_current_idx']
                if type(filled) is bool:
                    info['expected_fully_filled']=filled or i+tick>=5
                    info['filled_matches']=new.get('fully_filled') is info['expected_fully_filled']
                old_samples,new_samples=old.get('past_samples'),new.get('past_samples')
                if (isinstance(old_samples,list) and isinstance(new_samples,list)
                        and len(old_samples)==len(new_samples)==5
                        and all(isinstance(a,list) and isinstance(b,list) and len(a)==len(b)>0
                            and all(numeric(x) for x in a+b) for a,b in zip(old_samples,new_samples))):
                    changed={(i+j)%5 for j in range(tick)}
                    max_delta=max(abs(x-y) for a,b in zip(old_samples,new_samples) for x,y in zip(a,b))
                    info.update(max_sample_delta=max_delta,projected_step_delta_max=max_delta/120,
                        untouched_changed_indices=[j for j,(a,b) in enumerate(zip(old_samples,new_samples))
                            if j not in changed and a!=b])
            return info

        compact=result['stage_base_pose_receipt']
        ident=receipt.get('particle_identity') or {}
        compact['particle_identity']={k:ident[k] for k in ('name','n_particles','radius_m','method',
            'geometric_margin_m','continuous_contact_verified') if k in ident}
        samples=receipt.get('particle_samples') or []
        compact['particle_samples']=[
            {k:row[k] for k in ('sample','robot_gap_after_margin_m','membership_unchanged','particle_count') if k in row}
            for row in samples[:6]]
        compact['contact_ticks']=[]
        for row in (receipt.get('contact_ticks') or [])[:4]:
            contacts=row.get('contacts') or {}
            introduced=row.get('introduced_non_ground_contacts') or []
            compact['contact_ticks'].append(dict(tick=row.get('tick'),available=contacts.get('available'),
                introduced_count=len(introduced),introduced_non_ground_contacts=[
                    [str(v)[:120] for v in pair[:3]] for pair in introduced[:6]]))
        compact['propagation_checks']=[]
        for row in (receipt.get('propagation_checks') or [])[:4]:
            fields=('tick','pose_errors','position_error_m','quaternion_component_error','nonbase_joint_max_error_rad')
            check={k:row[k] for k in fields if k in row}
            truth=row.get('truth') or {}
            check['truth']={k:truth[k] for k in ('open','held','inside','on_bar','toggled_on','door_angle_rad')
                if k in truth}
            for key in ('articulations','state_fields','particle_metadata'):
                if isinstance(row.get(key),dict):
                    check[key]=compact_comparison(row[key])
            vel=row.get('robot_velocity') or {}
            base=vel.get('base_indices') or []
            delta=vel.get('projected_step_delta')
            check['robot_velocity']=dict(passed=vel.get('passed'))
            if isinstance(delta,list) and len(delta)==28 and all(numeric(x) for x in delta):
                check['robot_velocity'].update(projected_step_delta_max=max(delta),
                    over_bound_indices=[i for i,d in enumerate(delta) if d>(.001 if i in base else .003)])
            check['velocity_passed']=vel.get('passed')  # retain the earlier projection
            check['articulation_passed']=(row.get('articulations') or {}).get('passed')
            rings=row.get('gripper_filter') or {}
            check['gripper_filter']={k:filter_summary(rings[k],row.get('tick')) for k in ('gripper_left','gripper_right')
                if isinstance(rings.get(k),dict)}
            compact['propagation_checks'].append(check)
    out=record.get('door_pose_outcome') or {}
    result['door_pose_outcome']={k:out[k] for k in ('peak_opened_angle_deg','final_opened_angle_deg',
        'angle_ge_80_any','native_open_any','native_open_final','sample_count','expected_samples') if k in out}
    return result


def _validated(plan, records):
    if plan.get("protocol")!=PROTOCOL:
        raise ValueError("expected stage diagnostic plan")
    expected=plan["units"]
    if not isinstance(expected,list) or not expected:
        raise ValueError("empty diagnostic plan")
    by_id={u["unit_id"]:u for u in expected}
    if len(by_id)!=len(expected):
        raise ValueError("duplicate planned unit")
    if not isinstance(records,list):
        raise ValueError("terminal records must be a list")
    from .stage_runner import (NAVIGATION_WINDOW, NAVIGATION_MODES, REAL_NAV_ANCHOR,
        NAVIGATION_BUDGETS, NAVIGATION_STAGES, TASK40_CONTINUOUS_BOUNDARY,
        validate_navigation_window)
    mode=plan.get("navigation_observation_mode")
    boundary_protocol=plan.get('continuous_boundary_protocol')
    if boundary_protocol is not None:
        selection=plan.get('selection') or {}
        if (boundary_protocol!=TASK40_CONTINUOUS_BOUNDARY or mode is not None
                or selection.get('execution')!='continuous'
                or tuple(selection.get('stage_ids',()))!=NAVIGATION_STAGES
                or plan.get('engineering_only') is True
                or plan.get('research_denominator_eligible') is not False):
            raise ValueError('invalid continuous boundary protocol binding')
        for unit in expected:
            if (unit.get('continuous_boundary_protocol')!=boundary_protocol
                    or unit.get('execution')!='continuous'
                    or tuple(s.get('stage_id') for s in unit.get('stages',()))!=NAVIGATION_STAGES
                    or [unit.get('budgets',{}).get(s.get('occurrence_id')) for s in unit.get('stages',())]!=list(NAVIGATION_BUDGETS)):
                raise ValueError('continuous boundary unit not frozen')
    elif any('continuous_boundary_protocol' in unit for unit in expected):
        raise ValueError('continuous boundary unit requires frozen protocol')
    pose=plan.get('stage_base_pose')
    if pose is not None:
        from .stage_runner import validate_stage_base_pose
        if (mode is not None or plan.get('engineering_only') is not True
                or plan.get('research_denominator_eligible') is not False or plan.get('environments')):
            raise ValueError('invalid base pose plan scope')
        for unit in expected:
            validate_stage_base_pose(pose, execution=unit['execution'], stage_ids=[s['stage_id'] for s in unit['stages']])
            if unit.get('stage_base_pose') != pose or list(unit.get('budgets', {}).values()) != [858]:
                raise ValueError('base pose unit not frozen')
    elif any('stage_base_pose' in unit for unit in expected):
        raise ValueError('base pose unit requires frozen mode')
    if pose is not None and len({r.get('unit_id') for r in records})!=len(records):
        raise ValueError('duplicate base pose terminal unit')
    if mode==REAL_NAV_ANCHOR and len({r.get('unit_id') for r in records})!=len(records):
        raise ValueError('duplicate real-navigation anchor record')
    if mode is not None:
        if (mode not in NAVIGATION_MODES or plan.get("engineering_only") is not True
                or plan.get("research_denominator_eligible") is not False or plan.get("environments")):
            raise ValueError("invalid navigation observation plan scope")
        for unit in expected:
            validate_navigation_window(mode,execution=unit["execution"],stage_ids=[s["stage_id"] for s in unit["stages"]])
            if (unit.get("navigation_observation_mode")!=mode or unit.get("engineering_only") is not True
                    or [unit["budgets"].get(s["occurrence_id"]) for s in unit["stages"]]!=list(NAVIGATION_BUDGETS)
                    or len(unit["budgets"])!=2):
                raise ValueError("navigation observation unit not frozen")
    elif any("navigation_observation_mode" in unit for unit in expected):
        raise ValueError("navigation observation unit requires frozen mode")
    sharded=('source_parts' in plan or any('source_parts' in c['plan'] for c in plan.get('environments', [])))
    if sharded and len({r['unit_id'] for r in records})!=len(records):
        raise ValueError('duplicate terminal unit in certified stage lanes')
    for record in records:
        unit=by_id.get(record["unit_id"])
        if unit is None:
            raise ValueError("unplanned diagnostic unit")
        if sharded:
            if record.get('seed')!=unit['seed']:
                raise ValueError('stage lane terminal seed mismatch')
            if plan.get('stage_chunk_ack') and record.get('valid'):
                ack=record.get('stage_chunk_receipt') or {}
                if (ack.get('complete') is not True or not record.get('steps')
                        or ack.get('ack_count')!=record['steps'] or ack.get('native_applied_count')!=record['steps']
                        or any(ack.get(k)!=record.get(k) for k in ('unit_id','source_episode_id','seed','state_ref','attempt'))
                        or not re.fullmatch('[0-9a-f]{64}',str(ack.get('journal_sha256')))):
                    raise ValueError('stage lane terminal ACK missing or bound to another unit')
        if record["source_episode_id"]!=unit["source_episode_id"] or record["state_ref"]!=unit["state_ref"]:
            raise ValueError("diagnostic state identity mismatch")
        if record.get("door_condition")!=unit.get("door_condition"):
            raise ValueError("diagnostic door intervention identity mismatch")
        if record.get("stage_gripper_intervention") != unit.get("stage_gripper_intervention"):
            raise ValueError("diagnostic gripper intervention identity mismatch")
        if record.get('stage_base_pose') != unit.get('stage_base_pose'):
            raise ValueError('diagnostic base pose identity mismatch')
        if pose is not None:
            if type(record.get('valid')) is not bool or record.get('research_denominator_eligible') is not False:
                raise ValueError('base pose record denominator identity missing')
            if record['valid']:
                _validate_base_pose_receipt(record, pose)
        elif any(k in record for k in ('stage_base_pose_receipt','door_pose_outcome','stage_base_pose_policy_verified')):
            raise ValueError('unexpected base pose receipt')
        if record["execution"]!=unit["execution"]:
            raise ValueError("diagnostic execution identity mismatch")
        if record.get('continuous_boundary_protocol')!=unit.get('continuous_boundary_protocol'):
            raise ValueError('continuous boundary protocol identity mismatch')
        expected_video = unit.get('video_ref')
        if expected_video and record.get('attempt_index', 1) > 1:
            path = Path(expected_video)
            expected_video = str(path.with_name(path.stem+f"-retry{record['attempt_index']:03d}"+path.suffix))
        if record.get('video_ref') is not None and record['video_ref']!=expected_video:
            raise ValueError('diagnostic video identity mismatch')
        expected_stages=[(s["stage_id"],s["occurrence_id"]) for s in unit["stages"]]
        actual_stages=[(s["stage_id"],s["occurrence_id"]) for s in record["stages"]]
        if expected_stages!=actual_stages:
            raise ValueError("diagnostic stage sequence mismatch")
        if mode==REAL_NAV_ANCHOR:
            _validate_real_anchor_receipt(record,unit,plan)
        elif mode is not None:
            _validate_navigation_receipt(record,mode,sum(NAVIGATION_BUDGETS),unit.get("hold_steps"))
        elif boundary_protocol==TASK40_CONTINUOUS_BOUNDARY:
            compatible=dict(record,navigation_observation_mode=NAVIGATION_WINDOW,
                navigation_observation=record.get('continuous_boundary_observation'))
            _validate_navigation_receipt(compatible,NAVIGATION_WINDOW,
                sum(NAVIGATION_BUDGETS),unit.get('hold_steps'),require_ordered=True)
        elif any(k in record for k in ("navigation_observation_mode","navigation_observation","legacy_shadow")):
            raise ValueError("unexpected navigation observation receipt")
        history = record.get('invalid_attempt_history', [])
        if history:
            if any(r.get('valid') is not False or r.get('invalid_attempt_history') for r in history):
                raise ValueError('invalid diagnostic attempt history')
            for index, previous in enumerate(history, 1):
                if previous.get('attempt_index') != index or previous['unit_id'] != record['unit_id']:
                    raise ValueError('invalid diagnostic retry sequence')
                _validated(dict(plan, units=[unit]), [previous])
            if record.get('attempt_index') != len(history)+1:
                raise ValueError('invalid diagnostic retry cursor')
    if mode==REAL_NAV_ANCHOR:
        paired=[r['navigation_observation'] for r in records]
        valid=sum(r['valid'] for r in records)
        summary=dict(protocol=PROTOCOL,navigation_observation_mode=mode,units=[],stages=[],transitions=[],
            research_denominator_eligible=False,
            navigation_observation=dict(eligible_valid=valid,research_denominator_eligible=False,
                anchors_captured=sum(r['anchor'] is not None for r in paired),
                pairs_valid=sum(sum(all(any(b['name']==name and b['valid'] for b in r['branches']) for name in pair)
                    for pair in (('A1','B1'),('A2','B2'))) for r in paired),
                no_anchor_count=sum(r['anchor'] is None for r in paired)))
    elif mode is not None:
        shadow=aggregate_stage_units([dict(r, valid=r["legacy_shadow"]["valid"]) for r in records])
        valid=sum(r["valid"] for r in records)
        summary=dict(protocol=PROTOCOL, navigation_observation_mode=mode,
            units=[dict(execution="continuous",planned=len(records),valid=valid,invalid=len(records)-valid,
                        success=0,success_rate=None)] if records else [],
            stages=[],transitions=[],legacy_shadow=shadow,
            navigation_observation=dict(eligible_valid=valid,planned_steps_per_unit=sum(NAVIGATION_BUDGETS),
                actual_steps=[r["navigation_observation"]["actual_steps"] for r in records if r["valid"]],
                completed_budget=sum(r["navigation_observation"]["completed_budget"] for r in records if r["valid"]),
                native_terminated=sum(r["navigation_observation"]["native_terminated"] for r in records if r["valid"]),
                research_denominator_eligible=False))
    elif pose is not None:
        valid=[r for r in records if r['valid']]
        summary=dict(protocol=PROTOCOL, units=[], stages=[], transitions=[],
            research_denominator_eligible=False,
            stage_base_pose=dict(config=pose, valid=len(valid), invalid=len(records)-len(valid),
                strict_success=sum(r['sequence_success'] for r in valid),
                angle_ge_80_any=sum(r['door_pose_outcome']['angle_ge_80_any'] for r in valid),
                native_open_any=sum(r['door_pose_outcome']['native_open_any'] for r in valid),
                research_denominator_eligible=False))
    elif boundary_protocol==TASK40_CONTINUOUS_BOUNDARY:
        valid=[r for r in records if r.get('valid') is True]
        shadow=aggregate_stage_units([dict(r,valid=r['legacy_shadow']['valid']) for r in records])
        ordered_rows=[r.get('continuous_boundary_observation',{}).get('ordered_sequence',{}) for r in records]
        ordered_valid=[row for r,row in zip(records,ordered_rows)
                       if r.get('valid') is True and row.get('assessable') is True]
        ordered_successes=sum(row.get('success') is True for row in ordered_valid)
        ordered_outcomes={}
        for record,row in zip(records,ordered_rows):
            outcome=row.get('outcome','not_recorded')
            ordered_outcomes[outcome]=ordered_outcomes.get(outcome,0)+1
        summary=dict(protocol=PROTOCOL,continuous_boundary_protocol=boundary_protocol,
            units=[dict(execution='continuous',planned=len(records),valid=len(valid),
                invalid=len(records)-len(valid),success=0,success_rate=None)] if records else [],
            stages=[],transitions=[],legacy_shadow=shadow,
            research_denominator_eligible=False,
            continuous_boundary=dict(planned=len(records),valid=len(valid),invalid=len(records)-len(valid),
                sequence_success=0,
                strict_open_same_tick_count=sum(r['continuous_boundary_observation']['strict_open_relative_to_gate']=='same_tick' for r in valid),
                actual_steps=[r['continuous_boundary_observation']['actual_steps'] for r in valid],
                native_terminated=sum(r['continuous_boundary_observation']['native_terminated'] for r in valid),
                native_open_any=sum(r['continuous_boundary_observation']['native_open']['ever'] is True for r in valid),
                raw_hinge_80_any=sum(r['continuous_boundary_observation']['raw_hinge_80']['ever'] is True for r in valid),
                opening_80_any=sum(r['continuous_boundary_observation']['opening_angle']['ever'] is True for r in valid),
                opening_angle_peak_deg=[r['continuous_boundary_observation']['opening_angle']['maximum_deg'] for r in valid],
                opening_angle_final_deg=[r['continuous_boundary_observation']['opening_angle']['final_deg'] for r in valid],
                strict_open_hold_any=sum(r['continuous_boundary_observation']['strict_open_gate']['ever'] is True for r in valid),
                strict_open_first_satisfied_ticks=[r['continuous_boundary_observation']['strict_open_gate']['first_satisfied_tick'] for r in valid],
                strict_open_first_pass_ticks=[r['continuous_boundary_observation']['strict_open_gate']['first_pass_tick'] for r in valid],
                native_open_relative_to_gate=[r['continuous_boundary_observation']['native_open_relative_to_gate'] for r in valid],
                strict_open_relative_to_gate=[r['continuous_boundary_observation']['strict_open_relative_to_gate'] for r in valid],
                ordered_sequence_denominator=len(ordered_valid),
                ordered_sequence_successes=ordered_successes,
                ordered_sequence_success_rate=(ordered_successes/len(ordered_valid) if ordered_valid else None),
                ordered_sequence_outcomes=ordered_outcomes,
                ordered_sequence=[row for row in ordered_rows],
                research_denominator_eligible=False))
    else:
        summary=aggregate_stage_units(records)
    if sharded:
        summary['by_source_episode']=[]
        for eid in dict.fromkeys(u['source_episode_id'] for u in expected):
            rows=[r for r in records if r['source_episode_id']==eid]
            valid=[r for r in rows if r['valid']]
            won=sum(all(s['status']=='success' for s in r['stages']) for r in valid)
            planned=sum(u['source_episode_id']==eid for u in expected)
            summary['by_source_episode'].append(dict(source_episode_id=eid,planned=planned,valid=len(valid),
                success=won,failed=len(valid)-won,invalid=len(rows)-len(valid),pending=planned-len(rows)))
    summary["planned_units"]=len(expected)
    summary["recorded_units"]=len(records)
    completed = sum(r['valid'] for r in records) if plan.get('valid_unit_budget') else len(records)
    summary["remaining_units"]=len(expected)-completed
    summary['invalid_attempts'] = sum(len(r.get('invalid_attempt_history', [])) + int(not r['valid']) for r in records)
    return summary


def _validate_base_pose_receipt(record, config):
    """Reject absent/partial evidence rather than counting a nominally valid trial."""
    import math, re
    def require(ok):
        if not ok:
            raise ValueError('invalid base pose physical receipt/outcome')
    def number(v):
        return type(v) in (int,float) and math.isfinite(v)
    def vector(v,n):
        return isinstance(v,list) and len(v)==n and all(number(x) for x in v)
    def close(a,b,tol=1e-8):
        return number(a) and number(b) and abs(a-b)<=tol
    receipt=record.get('stage_base_pose_receipt')
    out=record.get('door_pose_outcome')
    require(isinstance(receipt,dict) and isinstance(out,dict))
    v3=receipt.get('protocol')=='base-pose-engineering-v3'
    require(v3 or receipt.get('protocol') in ('base-pose-equal-time-v1','base-pose-single-restore-v2'))
    if receipt.get('protocol')=='base-pose-equal-time-v1':
        require(receipt.get('reference_physics_steps')==4
            and receipt.get('total_initialization_physics_steps')==8
            and receipt.get('solver_rng_equivalence_verified') is False
            and receipt.get('interpretation')=='exploratory_observable_state_comparison')
        for key in ('immediate_state_fields','same_start_state_fields'):
            comparison=receipt.get(key) or {}
            require(comparison.get('passed') is True and comparison.get('differences')==[]
                and comparison.get('max_abs_error')==0.)
        require(receipt.get('immediate_joint_error_rad')==0.)
        for key in ('immediate_pose_errors','same_start_pose_errors'):
            errors=receipt.get(key)
            require(isinstance(errors,dict) and bool(errors) and all(number(v) and v==0. for v in errors.values()))
        for key in ('initial_pose_errors','reference_pose_errors'):
            errors=receipt.get(key)
            require(isinstance(errors,dict) and bool(errors) and all(number(v) and 0<=v<=.003 for v in errors.values()))
        ticks=receipt.get('reference_contact_ticks')
        require(isinstance(ticks,list) and len(ticks)==4
            and all(r.get('tick')==i and r.get('introduced_non_ground_contacts')==[]
                and (r.get('contacts') or {}).get('available') is True for i,r in enumerate(ticks,1)))
        require(isinstance(receipt.get('reference_state_fields'),dict))
        truth=receipt.get('reference_truth') or {}
        require(number(truth.get('door_angle_rad')) and all(type(truth.get(k)) is bool and truth[k]==receipt.get('final_truth',{}).get(k)
            for k in ('open','held','inside','on_bar','toggled_on')))
    else:
        require(receipt.get('reference_physics_steps')==0
            and receipt.get('total_initialization_physics_steps')==4
            and receipt.get('solver_rng_equivalence_verified') is False
            and receipt.get('interpretation')=='exploratory_sampled_opening_initialization')
        immediate=receipt.get('immediate_state_fields') or {}
        require(immediate.get('passed') is True and immediate.get('differences')==[]
            and immediate.get('max_abs_error')==0. and receipt.get('immediate_joint_error_rad')==0.)
        e=receipt.get('immediate_pose_errors')
        require(isinstance(e,dict) and bool(e) and all(number(v) and v==0. for v in e.values()))
        ident=receipt.get('particle_identity') or {}; n=ident.get('n_particles')
        radius=ident.get('radius_m'); ids=ident.get('ids')
        require(ident.get('name')=='popcorn' and type(n) is int and n>0
            and isinstance(ids,list) and len(ids)==n and all(type(i) is int for i in ids) and len(set(ids))==n)
        rows=receipt.get('particle_samples')
        require(isinstance(rows,list) and len(rows)==6)
        if v3:
            require(receipt.get('particle_contact_isolation')=='unknown')
            for idx,row in enumerate(rows):
                require(isinstance(row,dict) and row.get('sample')==('before','immediate',1,2,3,4)[idx]
                    and row.get('particle_count')==n and isinstance(row.get('dynamics'),dict))
                for field,width in (('positions',3),('orientations',4),('lin_velocities',3),('ang_velocities',3)):
                    vs=row['dynamics'].get(field)
                    require(isinstance(vs,list) and len(vs)==n and all(vector(v,width) for v in vs))
                    if field=='orientations':
                        require(all(abs(math.sqrt(sum(x*x for x in v))-1)<=.001 for v in vs))
            require(rows[0]['dynamics']==rows[1]['dynamics'])
        else:
            # Keep historical v2 certificates under their original, stricter geometry contract.
            require(number(radius) and radius>0 and ident.get('geometric_margin_m')==.005
                and ident.get('method')=='native_macro_physical_minimum_bounding_sphere'
                and ident.get('continuous_contact_verified') is False)
            regions=None
            def bounds(value):
                require(isinstance(value,list) and len(value)==2 and all(vector(v,3) for v in value)
                    and all(l<=h for l,h in zip(*value)))
                return value
            for i,row in enumerate(rows):
                require(row.get('sample')==('before','immediate',1,2,3,4)[i]
                    and row.get('particle_count')==n and row.get('membership_unchanged') is True)
                x=row.get('world_positions')
                require(isinstance(x,list) and len(x)==n and all(vector(v,3) for v in x))
                lo,hi=bounds(row.get('robot_aabb'))
                gap=min(math.sqrt(sum(max(l-p,p-h,0.)**2 for p,l,h in zip(v,lo,hi))) for v in x)-radius-.005
                require(gap>0 and close(row.get('robot_gap_after_margin_m'),gap,1e-6))
                boxes=row.get('task_object_aabbs') or {}
                require(set(boxes)=={'bag','microwave','bar'})
                expected={}
                for k,v in boxes.items():
                    lower,upper=bounds(v)
                    expected[k]=[all(l<=p<=h for l,p,h in zip(lower,pt,upper)) for pt in x]
                require(row.get('task_object_aabb_membership')==expected)
                if regions is None: regions=expected
                require(regions==expected)
            for k in ('particle_initial_dynamics','particle_final_dynamics'):
                val=receipt.get(k) or {}
                for field,width in (('positions',3),('orientations',4),('lin_velocities',3),('ang_velocities',3)):
                    vs=val.get(field)
                    require(isinstance(vs,list) and len(vs)==n and all(vector(v,width) for v in vs))
        checks=receipt.get('propagation_checks')
        require(isinstance(checks,list) and len(checks)==4)
        for tick,row in enumerate(checks,1):
            require(row.get('tick')==tick)
            for key,limit in (('position_error_m',.001),('quaternion_component_error',.001),('nonbase_joint_max_error_rad',.003)):
                val=row.get(key);require(number(val) and 0<=val<=limit)
            e=row.get('pose_errors')
            require(isinstance(e,dict) and bool(e) and all(number(v) and 0<=v<=.003 for v in e.values()))
            for key,limit in (('articulations',.003),('state_fields',.003),('particle_metadata',0.)):
                val=row.get(key) or {}
                require(val.get('passed') is True and val.get('differences')==[]
                    and number(val.get('max_abs_error')) and 0<=val['max_abs_error']<=limit)
            vel=row.get('robot_velocity') or {}
            require(vel.get('passed') is True and all(vector(vel.get(k),28) for k in ('before','after','projected_step_delta')))
            bi=vel.get('base_indices')
            require(isinstance(bi,list) and len(bi)==6
                and all(type(i) is int and 0<=i<28 for i in bi) and len(set(bi))==6)
            require(all(close(abs(a-b)/120,d,1e-8) and 0<=d<=(.001 if i in bi else .003)
                for i,(a,b,d) in enumerate(zip(vel['before'],vel['after'],vel['projected_step_delta']))))
            rings=row.get('gripper_filter') or {}
            require(set(rings)=={'gripper_left','gripper_right'})
            for v in rings.values():
                old,new=v.get('before') or {},v.get('after') or {}
                idx,filled=old.get('current_idx'),old.get('fully_filled')
                u,w=old.get('past_samples'),new.get('past_samples')
                require(v.get('passed') is True and type(idx) is int and 0<=idx<5 and type(filled) is bool
                    and type(new.get('current_idx')) is int and new['current_idx']==(idx+tick)%5
                    and new.get('fully_filled') is (filled or idx+tick>=5)
                    and isinstance(u,list) and len(u)==5 and isinstance(w,list) and len(w)==5
                    and all(isinstance(x,list) and bool(x) and vector(x,len(x)) for x in u)
                    and all(vector(y,len(x)) for x,y in zip(u,w)))
                changed={(idx+j)%5 for j in range(tick)}
                require(all(x==y for j,(x,y) in enumerate(zip(u,w)) if j not in changed)
                    and all(abs(x-y)/120<=.003 for a,b in zip(u,w) for x,y in zip(a,b)))
            t=row.get('truth') or {}; initial=receipt.get('initial_truth') or {}
            require(number(t.get('door_angle_rad')) and number(initial.get('door_angle_rad'))
                and abs(t['door_angle_rad']-initial['door_angle_rad'])<=.003
                and all(type(t.get(k)) is bool and t[k]==initial.get(k) for k in ('open','held','inside','on_bar','toggled_on')))
    require(record.get('stage_base_pose_policy_verified') is True)
    require(receipt.get('config')==config and receipt.get('coordinate_frame')=='restored_base_local_xy_world_z_yaw'
        and receipt.get('physics_only_steps')==4 and receipt.get('control_steps')==0
        and receipt.get('render_steps')==3
        and receipt.get('collision_scope')=='no_new_reported_rigid_contact_pairs')
    dt=receipt.get('time_steps_s') or {}
    require(all(close(dt.get(k),v) for k,v in (('control',1/30),('physics',1/120),('render',1/30))))
    hashes=receipt.get('after_rgb_sha256')
    require(isinstance(hashes,dict) and bool(hashes)
        and all(isinstance(k,str) and isinstance(v,str) and re.fullmatch('[0-9a-f]{64}',v) for k,v in hashes.items()))
    for prefix in ('initial','target','actual'):
        require(vector(receipt.get(prefix+'_position'),3) and vector(receipt.get(prefix+'_quaternion'),4))
        require(abs(sum(x*x for x in receipt[prefix+'_quaternion'])-1)<1e-3)
    p,q=receipt['initial_position'],receipt['initial_quaternion']
    x,y,z,w=q
    yaw=math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
    expected=[p[0]+math.cos(yaw)*config['forward_m']-math.sin(yaw)*config['left_m'],
              p[1]+math.sin(yaw)*config['forward_m']+math.cos(yaw)*config['left_m'],p[2]]
    s,c=math.sin(math.radians(config['yaw_deg'])/2),math.cos(math.radians(config['yaw_deg'])/2)
    eq=[c*x-s*y,c*y+s*x,c*z+s*w,c*w-s*z]
    # Native tensors may be float32; recomputation must not demand float64 identity.
    require(max(abs(a-b) for a,b in zip(expected,receipt['target_position']))<=1e-5
        and max(abs(a-b) for a,b in zip(eq,receipt['target_quaternion']))<=1e-5)
    pe=max(abs(a-b) for a,b in zip(receipt['actual_position'],receipt['target_position']))
    qe=min(max(abs(a-sign*b) for a,b in zip(receipt['actual_quaternion'],receipt['target_quaternion'])) for sign in (-1,1))
    require(pe<=.001 and qe<=.001 and close(pe,receipt.get('position_error_m'),1e-6)
        and close(qe,receipt.get('quaternion_component_error'),1e-6))
    require(vector(receipt.get('nonbase_joints_before'),22) and vector(receipt.get('nonbase_joints_after'),22))
    je=max(abs(a-b) for a,b in zip(receipt['nonbase_joints_before'],receipt['nonbase_joints_after']))
    require(je<=.003 and close(je,receipt.get('nonbase_joint_max_error_rad'),1e-6))
    errors=receipt.get('pose_errors')
    state=receipt.get('state_fields') or {}
    require(isinstance(errors,dict) and bool(errors) and all(number(v) and 0<=v<=.003 for v in errors.values())
        and state.get('passed') is True and state.get('differences')==[]
        and number(state.get('max_abs_error')) and 0<=state['max_abs_error']<=.003)
    def pairs(value):
        require(isinstance(value,dict) and value.get('available') is True
            and value.get('source')=='RigidContactAPI.current_only'
            and type(value.get('sensor_rows')) is int and value['sensor_rows']>0
            and type(value.get('robot_link_count')) is int and value['robot_link_count']>0
            and isinstance(value.get('pairs'),list))
        result=set()
        for row in value['pairs']:
            require(isinstance(row,dict) and all(isinstance(row.get(k),str) and row[k] for k in ('robot_link','other_link','kind'))
                and row['kind'] in ('ground','self','external'))
            if row['kind']!='ground':result.add(tuple(row[k] for k in ('robot_link','other_link','kind')))
        return result
    original=pairs(receipt.get('original_contacts'))
    for row in receipt.get('reference_contact_ticks',[]):
        require(not (pairs(row.get('contacts'))-original))
    ticks=receipt.get('contact_ticks')
    require(isinstance(ticks,list) and len(ticks)==4)
    for tick,row in enumerate(ticks,1):
        require(isinstance(row,dict) and row.get('tick')==tick and row.get('introduced_non_ground_contacts')==[])
        require(not (pairs(row.get('contacts'))-original))
    require(receipt.get('introduced_non_ground_contacts')==[] and not (pairs(receipt.get('actual_contacts'))-original))
    for key in ('initial_truth','final_truth'):
        truth=receipt.get(key)
        require(isinstance(truth,dict) and all(type(truth.get(k)) is bool for k in ('open','held','inside','on_bar','toggled_on'))
            and number(truth.get('door_angle_rad')))
    require(all(receipt['initial_truth'][k]==receipt['final_truth'][k]
        for k in ('open','held','inside','on_bar','toggled_on')))
    steps=record.get('steps')
    require(type(steps) is int and 1<=steps<=858)
    samples=out.get('samples')
    require(isinstance(samples,list) and len(samples)==steps+1
        and out.get('sample_count')==steps+1 and out.get('expected_samples')==steps+1)
    for tick,row in enumerate(samples):
        require(isinstance(row,dict) and row.get('tick')==tick and number(row.get('opened_angle_deg'))
            and type(row.get('native_open')) is bool and type(row.get('strict_instant')) is bool)
    require(close(out.get('peak_opened_angle_deg'),max(r['opened_angle_deg'] for r in samples))
        and close(out.get('final_opened_angle_deg'),samples[-1]['opened_angle_deg']))
    for key,actual in dict(angle_ge_80_any=any(r['opened_angle_deg']>=80 for r in samples),
            angle_ge_80_final=samples[-1]['opened_angle_deg']>=80,
            native_open_any=any(r['native_open'] for r in samples),native_open_final=samples[-1]['native_open'],
            strict_instant_any=any(r['strict_instant'] for r in samples)).items():
        require(out.get(key) is actual)
    require(type(record.get('sequence_success')) is bool and len(record['stages'])==1
        and record['stages'][0].get('steps')==steps
        and record['sequence_success'] is (record['stages'][0].get('status')=='success'))
    if record['sequence_success']:
        require(steps>=15 and all(r['strict_instant'] for r in samples[-15:]))


def _validate_real_anchor_receipt(record,unit,plan):
    """Only independently verified same-anchor branch pairs enter the engineering report."""
    import math,re
    from .stage_runner import REAL_NAV_ANCHOR,REAL_NAV_ORDER
    def require(ok):
        if not ok:raise ValueError('invalid real-navigation anchor receipt')
    def sha(v):return isinstance(v,str) and re.fullmatch('[a-f0-9]{64}',v)
    def numeric(x):return type(x) in (int,float) and math.isfinite(x)
    x=record.get('navigation_observation') or {}
    require(record.get('navigation_observation_mode')==REAL_NAV_ANCHOR and x.get('mode')==REAL_NAV_ANCHOR
        and record.get('research_denominator_eligible') is False and x.get('research_denominator_eligible') is False
        and x.get('policy_rng_pairing_verified') is False and type(record.get('valid')) is bool
        and record.get('sequence_success') is False and not record.get('invalid_attempt_history')
        and type(x.get('prefix_steps')) is int and 0<=x['prefix_steps']<=1000
        and type(x.get('prefix_steps_known')) is bool and type(record.get('actual_steps_known')) is bool
        and (not record['valid'] or (x['prefix_steps_known'] and record['actual_steps_known'])))
    require(x.get('eligible_valid')==int(record['valid']))
    branches=x.get('branches')
    require(isinstance(branches,list) and len(branches)<=4 and [b.get('name') for b in branches]==list(REAL_NAV_ORDER[:len(branches)]))
    anchor=x.get('anchor')
    if anchor is None:
        require(not branches and record['valid'] is False and x.get('stop_reason') in ('invalid_prefix','no_anchor')
            and record.get('steps')==x['prefix_steps'])
        return
    require(x['prefix_steps_known'] is True)
    if not isinstance(anchor,dict):raise ValueError('invalid real anchor')
    require(sha(anchor.get('state_sha256')) and sha(anchor.get('metadata_sha256'))
        and anchor.get('particle_contact_isolation')=='unknown' and anchor.get('source')=='actual_native_model_navigation'
        and anchor.get('scene_file')==f"anchors/{unit['unit_id']}/{anchor['state_sha256']}.scene.json"
        and anchor.get('metadata_file')==f"anchors/{unit['unit_id']}/anchor.json")
    o=anchor.get('observation') or {};target=anchor.get('target') or {}
    require(target.get('source_frame')==780 and sha(target.get('source_sha256'))
        and target['source_sha256']==(plan.get('door_completion') or {}).get('start_sha256')
        and o.get('tick')==x['prefix_steps'] and 650<=o['tick']<=1000
        and type(o.get('stable_ticks')) is int and o['stable_ticks']>=3
        and all(o.get(k) is False for k in ('open','inside','held_any','toggled_on','registered_non_ground_contact'))
        and o.get('on_bar') is True and all(numeric(o.get(k)) for k in ('opening_deg','distance_m','yaw_error_rad',
            'speed_m_s','yaw_speed_rad_s','max_nonbase_speed','right_command'))
        and abs(o['opening_deg'])<=3. and 0<=o['distance_m']<=.25 and 0<=o['yaw_error_rad']<=math.radians(25)
        and 0<=o['speed_m_s']<=.03 and 0<=o['yaw_speed_rad_s']<=.03 and 0<=o['max_nonbase_speed']<=.09 and o['right_command']>0.
        and isinstance(o.get('right_fingers_m'),list) and len(o['right_fingers_m'])==2
        and all(numeric(v) and .04<=v<=.051 for v in o['right_fingers_m']))
    end=x['prefix_steps']
    for index,b in enumerate(branches):
        require(b.get('anchor_sha256')==anchor['state_sha256'] and type(b.get('valid')) is bool
            and type(b.get('steps')) is int and 0<=b['steps']<=858 and b.get('control_tick_first')==end+1)
        end+=b['steps']
        require(b.get('control_tick_last')==end)
        if not b['valid']:
            require(index==len(branches)-1 and bool(b.get('invalid_reason')))
            continue
        require(b.get('actual_steps_known') is True)
        restore=b.get('restore') or {}
        if b['name']!='A1':
            comparison=restore.get('observable_pairing') or {}
            require(comparison.get('passed') is True and comparison.get('difference_count')==0
                and numeric(comparison.get('max_abs_error')) and 0<=comparison['max_abs_error']<=.003)
        ticks=restore.get('contact_ticks') or []
        require(len(ticks)==4 and all(row.get('tick')==i and (row.get('contacts') or {}).get('available') is True
            and isinstance(row['contacts'].get('pairs'),list) and all(p.get('kind')=='ground' for p in row['contacts']['pairs'])
            for i,row in enumerate(ticks,1)))
        require(restore.get('propagation_steps')==4 and restore.get('roundtrip_atol')==.002 and restore.get('stability_atol')==.003
            and (restore.get('roundtrip') or {}).get('passed') is True
            and restore['roundtrip'].get('state_fields_passed') is True and (restore.get('stability') or {}).get('passed') is True
            and (b.get('stage_base_pose_receipt') or {}).get('protocol')=='base-pose-engineering-v3'
            and b['stage_base_pose_receipt'].get('particle_contact_isolation')=='unknown')
        config=b.get('stage_base_pose') or {}
        require(set(config)=={'forward_m','left_m','yaw_deg'} and all(numeric(v) for v in config.values()))
        if b['name'].startswith('A'):
            require(all(v==0. for v in config.values()))
        else:
            require(math.hypot(config['forward_m'],config['left_m'])<=.25 and abs(config['yaw_deg'])<=25.)
            p=b['stage_base_pose_receipt'].get('target_position') or []
            require(len(p)==3 and len(target.get('position',[]))==3 and max(abs(a-z) for a,z in zip(p[:2],target['position'][:2]))<=1e-5)
            def yaw(q):
                require(isinstance(q,list) and len(q)==4 and all(numeric(v) for v in q))
                x,y,z,w=q;return math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
            require(abs(math.remainder(yaw(b['stage_base_pose_receipt'].get('target_quaternion'))-yaw(target.get('quaternion')),2*math.pi))<=1e-5)
        _validate_base_pose_receipt(b,config)
        require(b['steps']==858 or b.get('native_terminated') is True)
    require(end==record.get('steps') and record['valid'] is (len(branches)==4 and all(b['valid'] for b in branches))
        and (x.get('stop_reason')=='complete') is record['valid'])


def real_anchor_record_summary(record):
    """Keep detailed arrays in raw stage artifact, bounded concrete branch evidence in MCP."""
    raw=record.get('navigation_observation') or {}
    branches=[]
    for b in raw.get('branches',[]):
        item={k:b[k] for k in ('name','anchor_sha256','valid','steps','actual_steps_known','native_terminated','control_tick_first','control_tick_last','invalid_reason','stage_base_pose') if k in b}
        if b.get('restore'):
            proof=b['restore']
            item['restore']={k:proof[k] for k in ('roundtrip','stability','observable_pairing') if k in proof}
            item['restore']['contact_ticks']=[dict(tick=r.get('tick'),available=(r.get('contacts') or {}).get('available'),
                non_ground=[p for p in (r.get('contacts') or {}).get('pairs',[]) if p.get('kind')!='ground'][:6]) for r in proof.get('contact_ticks',[])]
        if not b.get('valid') and b.get('stage_base_pose_receipt'):
            item['physical_gate']=base_pose_record_summary(b)['stage_base_pose_receipt']
            # Avoid page overflow: list concrete failed comparisons, not raw particle arrays.
            item['physical_gate'].pop('particle_samples',None)
        outcome=b.get('door_pose_outcome') or {}
        item['door_pose_outcome']={k:outcome[k] for k in ('peak_opened_angle_deg','final_opened_angle_deg','native_open_any','native_open_final','angle_ge_80_any','angle_ge_80_final') if k in outcome}
        branches.append(item)
    import hashlib
    return dict(raw,branches=branches,actual_steps_known=record.get('actual_steps_known'),
        confirmed_step_lower_bound=record.get('steps'),raw_evidence=dict(artifact='stage_diagnostics.json',
        record_sha256=hashlib.sha256(json.dumps(record,sort_keys=True,ensure_ascii=True).encode()).hexdigest()))


def _validate_navigation_receipt(record,mode,budget,hold_steps,*,require_ordered=False):
    import math
    physical=record.get("navigation_observation")
    shadow=record.get("legacy_shadow")
    steps=record.get("steps")
    if (record.get("navigation_observation_mode")!=mode or record.get("research_denominator_eligible") is not False
            or record.get("sequence_success") is not False or type(record.get("valid")) is not bool
            or not isinstance(physical,dict) or not isinstance(shadow,dict)
            or physical.get("mode")!=mode or physical.get("planned_steps")!=budget
            or physical.get("valid") is not record["valid"] or type(shadow.get("valid")) is not bool
            or type(steps) is not int or not 0<=steps<=budget
            or type(physical.get("actual_steps_known")) is not bool
            or physical.get("actual_steps")!=(steps if physical["actual_steps_known"] else None)
            or physical.get("observed_step_lower_bound")!=steps
            or type(physical.get("completed_budget")) is not bool or type(physical.get("native_terminated")) is not bool
            or type(shadow.get("steps")) is not int or not 0<=shadow["steps"]<=steps
            or physical.get("shadow_steps")!=shadow["steps"] or physical.get("tail_steps")!=steps-shadow["steps"]
            or physical.get("tail_steps_known") is not record["valid"]
            or any(type(r.get("steps")) is not int or r["steps"]<0 for r in record["stages"])
            or sum(r["steps"] for r in record["stages"])!=shadow["steps"]
            or shadow.get("sequence_success") is not (shadow["valid"] and all(r["status"]=="success" for r in record["stages"]))):
        raise ValueError("invalid navigation observation terminal identity")
    if physical["completed_budget"] is not (record["valid"] and steps==budget):
        raise ValueError("navigation observation budget evidence mismatch")
    if record["valid"] and (steps<1 or not physical["actual_steps_known"] or not (physical["completed_budget"] or physical["native_terminated"])):
        raise ValueError("incomplete navigation observation cannot be valid")
    if physical.get("stop_reason")!=("native_termination" if physical["native_terminated"] else "window_budget" if record["valid"] else "invalid"):
        raise ValueError("navigation observation stop reason mismatch")
    for key,first_field in (("strict_gate","first_pass_tick"),("strict_open_gate","first_pass_tick"),
                            ("native_open","first_true_tick"),
                            ("toggled_on","first_true_tick"),("raw_hinge_80","first_reached_tick"),
                            ("opening_angle","first_reached_tick")):
        value=physical.get(key)
        if (not isinstance(value,dict) or type(value.get("samples")) is not int
                or not 0<=value["samples"]<=steps+1 or value.get("expected_samples")!=steps+1
                or (value.get("ever") is not None and type(value["ever"]) is not bool)
                or value.get("ever") is False and value["samples"]!=steps+1):
            raise ValueError("navigation observation coverage mismatch")
        first=value.get(first_field)
        if (value["ever"] is True and (type(first) is not int or not 0<=first<=steps or not value["samples"])
                or value["ever"] is not True and first is not None):
            raise ValueError("navigation observation first event identity mismatch")
        if key=="strict_gate" and (type(hold_steps) is not int or hold_steps<1 or value.get("required_hold_ticks")!=hold_steps
                or first is not None and first<hold_steps):
            raise ValueError("navigation observation gate hold mismatch")
        if key=="strict_open_gate" and (type(value.get('required_hold_ticks')) is not int
                or value['required_hold_ticks']<1 or first is not None and first<value['required_hold_ticks']):
            raise ValueError('navigation observation strict door hold mismatch')
        if key=="strict_open_gate":
            satisfied=value.get('first_satisfied_tick')
            if satisfied is not None and (type(satisfied) is not int or not 0<=satisfied<=steps):
                raise ValueError('navigation observation strict door first event mismatch')
            if first is not None and (satisfied is None or first<satisfied+value['required_hold_ticks']-1):
                raise ValueError('navigation observation strict door hold interval mismatch')
        if key in ("native_open","toggled_on") and value.get("final") is not None and type(value["final"]) is not bool:
            raise ValueError("navigation observation terminal truth mismatch")
        if key in ("raw_hinge_80", "opening_angle"):
            for field in ("initial_deg","maximum_deg","final_deg"):
                v=value.get(field)
                if v is not None and (type(v) not in (int,float) or not math.isfinite(v)):
                    raise ValueError("navigation observation nonfinite angle")
            maximum=value.get("maximum_deg")
            if (value["samples"] and maximum is None or not value["samples"] and maximum is not None
                    or maximum is not None and (maximum>=80)!=(value["ever"] is True)
                    or maximum is not None and any(value.get(k) is not None and value[k]>maximum for k in ("initial_deg","final_deg"))):
                raise ValueError("navigation observation angle threshold mismatch")
    premature=physical.get("premature_toggle")
    if (not isinstance(premature,dict) or (premature.get("ever") is not None and type(premature["ever"]) is not bool)
            or (premature.get("ever") is True and (type(premature.get("first_tick")) is not int or not 1<=premature["first_tick"]<=steps))
            or premature.get("ever") is not True and premature.get("first_tick") is not None):
        raise ValueError("navigation observation premature toggle identity mismatch")
    gate=physical["strict_gate"]
    first_gate=gate["first_pass_tick"]
    def relative(t):
        if t is None:return None
        if first_gate is not None:
            return "before_observed_gate" if t<first_gate else "same_tick" if t==first_gate else "after_observed_gate"
        return "gate_not_observed_in_complete_window" if gate["samples"]==steps+1 else "gate_unknown"
    if (physical.get("native_open_relative_to_gate")!=relative(physical["native_open"]["first_true_tick"])
            or physical.get("strict_open_relative_to_gate")!=relative(physical["strict_open_gate"].get('first_satisfied_tick'))
            or physical.get("raw_80_relative_to_gate")!=relative(physical["raw_hinge_80"]["first_reached_tick"])
            or physical.get("opening_80_relative_to_gate")!=relative(physical["opening_angle"]["first_reached_tick"])):
        raise ValueError("navigation observation event order mismatch")
    ordered=physical.get('ordered_sequence')
    if ordered is None:
        if require_ordered and record['valid']:
            raise ValueError('valid continuous boundary record lacks ordered-sequence receipt')
        return
    if (not isinstance(ordered,dict) or type(ordered.get('assessable')) is not bool
            or type(ordered.get('premature_open_before_navigation')) is not bool
            or type(ordered.get('door_reopened_after_navigation')) is not bool
            or type(ordered.get('required_hold_ticks')) is not int
            or ordered['required_hold_ticks']<1):
        raise ValueError('navigation ordered-sequence receipt malformed')
    if not record['valid']:
        expected='invalid_before_action' if steps==0 else 'invalid_during_observation'
        if ordered.get('assessable') is not False or ordered.get('success') is not None or ordered.get('outcome')!=expected:
            raise ValueError('invalid navigation run entered ordered-sequence denominator')
        return
    if ordered['assessable'] is not (gate['samples']==steps+1 and physical['strict_open_gate']['samples']==steps+1):
        raise ValueError('navigation ordered-sequence coverage mismatch')
    first_door=physical['strict_open_gate'].get('first_satisfied_tick')
    if (ordered.get('navigation_first_pass_tick')!=first_gate
            or ordered.get('door_first_satisfied_tick')!=first_door):
        raise ValueError('navigation ordered-sequence first-event mismatch')
    transition=ordered.get('door_open_transition_tick')
    hold_pass=ordered.get('door_hold_first_pass_tick')
    for tick in (transition,hold_pass):
        if tick is not None and (type(tick) is not int or not 0<=tick<=steps):
            raise ValueError('navigation ordered-sequence tick outside observed window')
    premature=(first_gate is not None and first_door is not None and first_door<first_gate)
    if ordered['premature_open_before_navigation'] is not premature:
        raise ValueError('navigation ordered-sequence premature event mismatch')
    if (ordered['door_reopened_after_navigation']
            is not (premature and transition is not None and transition>=first_gate)):
        raise ValueError('navigation ordered-sequence reopen identity mismatch')
    if hold_pass is not None and (transition is None or hold_pass<transition+ordered['required_hold_ticks']-1):
        raise ValueError('navigation ordered-sequence hold interval mismatch')
    success=ordered.get('success')
    outcome=ordered.get('outcome')
    if type(success) is not bool:
        raise ValueError('assessable navigation ordered sequence requires a boolean result')
    if ordered['assessable']:
        expected_outcome=('navigation_not_reached' if first_gate is None
            else 'ordered_open_hold' if hold_pass is not None
            else 'door_opened_before_navigation' if premature and transition is None
            else 'door_not_reached_after_navigation' if transition is None
            else 'door_open_hold_not_sustained')
        if outcome!=expected_outcome or success is not (hold_pass is not None):
            raise ValueError('navigation ordered-sequence outcome mismatch')
    elif success is not None or outcome!='unknown_observation':
        raise ValueError('unknown navigation ordered sequence has a terminal result')




def write_stage_artifact(output, plan, records, *, execution_summary=None):
    """Atomically replace one sidecar from the single owning job writer."""
    summary=_validated(plan,records)
    root=Path(output).resolve(strict=True)
    path=root/"stage_diagnostics.json"
    payload=dict(protocol=PROTOCOL,plan=plan,records=records,summary=summary)
    if execution_summary is not None:
        payload["execution_summary"]=execution_summary
    fd,name=tempfile.mkstemp(dir=root,prefix=".stage-diagnostics-",suffix=".pending")
    try:
        with os.fdopen(fd,"w",encoding="utf-8") as stream:
            json.dump(payload,stream,ensure_ascii=False,allow_nan=False,indent=2)
            stream.write("\n")
        os.replace(name,path)
    finally:
        if os.path.exists(name):
            os.unlink(name)
    return summary


def read_stage_artifact(output, expected_plan, *, include_records=False):
    """Read only a bound diagnostic job; never trust a self-declared summary."""
    root=Path(output).resolve(strict=True)
    if expected_plan.get('environments'):
        records = []
        for child in expected_plan['environments']:
            directory = child['output']
            if Path(directory).name != directory or not directory.startswith('env'):
                raise ValueError('invalid diagnostic environment directory')
            folder = root/directory
            if not folder.exists():
                continue
            if folder.is_symlink():
                raise ValueError('invalid diagnostic environment path')
            payload = read_stage_artifact(folder, child['plan'], include_records=True)
            if payload is None:
                continue
            def scoped(row):
                row = copy.deepcopy(row)
                if row.get('video_ref'):
                    row['video_ref'] = directory+'/'+row['video_ref']
                row['invalid_attempt_history'] = [scoped(r) for r in row.get('invalid_attempt_history', [])]
                return row
            records.extend(scoped(r) for r in payload['records'])
        summary = _validated(expected_plan, records)
        return dict(summary=summary, records=records) if include_records else summary
    path=root/"stage_diagnostics.json"
    if not path.is_file():
        return None
    if path.is_symlink() or not path.resolve().is_relative_to(root):
        raise ValueError("invalid diagnostic artifact path")
    if path.stat().st_size>64*1024*1024:
        raise ValueError("diagnostic artifact too large")
    payload=json.loads(path.read_text(encoding="utf-8"))
    if payload.get("protocol")!=PROTOCOL or payload.get("plan")!=expected_plan:
        raise ValueError("diagnostic artifact plan mismatch")
    summary=_validated(expected_plan,payload["records"])
    return dict(summary=summary,records=payload['records']) if include_records else summary
