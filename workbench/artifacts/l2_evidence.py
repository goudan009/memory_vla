"""Compact L2 evidence for the existing episode diagnostics API and MCP.

No raw images, no new job or file access, no guessed geometry. Native and
legacy structural attention are separate measurements, never pooled.
"""
from benchmarks.b1k2026.evaluation.l2_checkpoint_audit import measure, summarize


def _rows(sample, target):
    return [dict(x) for x in measure(sample, target)]


def _targets(samples):
    values=set()
    for s in samples:
        e=s.get("target_masks") or {}
        if isinstance(e.get("candidates"),dict):
            values.update(k for k in e["candidates"] if isinstance(k,str))
        else:
            values.add(e.get("target_key") or e.get("target") or "unbound")
    return sorted(values)


def _matches(sample, target):
    e=sample.get("target_masks") or {}
    if "candidates" in e:
        return target in e["candidates"]
    return (e.get("target_key") or e.get("target") or "unbound")==target


def compact(data):
    journal=data.get("native_capture") or {}
    samples=journal.get("samples") or []
    targets=_targets(samples)
    if not targets:
        targets=["unbound"]
    # Per-target summaries must not mix bag and appliance in a long rollout.
    reports=[]
    per_frame=[]
    for target in targets:
        selected=[s for s in samples if _matches(s,target)]
        scoped=dict(journal,samples=selected)
        summary=summarize(scoped,target)
        reports.append(dict(target=target,**summary))
        for s in selected:
            for row in _rows(s,target):
                per_frame.append(dict(control_tick=s["control_tick"],
                    observation_sha256=s.get("observation_sha256"),
                    request_id=s.get("request_id"),target_scope=target,**row))
    layers=sorted({a["layer"] for s in samples for a in s.get("capture",{}).get("attention",[])})
    sampling=[dict(control_tick=s["control_tick"],
        observation_sha256=s.get("observation_sha256"),request_id=s.get("request_id"),
        layers=[dict(layer=a["layer"],query_count=a.get("query_count"),context_max_error=a.get("context_max_error")) for a in s.get("capture",{}).get("attention",[])],
        errors=s.get("capture",{}).get("errors",[]),
        attention_status=s.get("capture",{}).get("attention_status",{}),
        cameras=[dict(name=c.get("name"),rows=c.get("rows"),cols=c.get("cols"),wire_key=c.get("wire_key"),geometry_status=c.get("geometry_status")) for c in s.get("capture",{}).get("cameras",[])]) for s in samples]
    # Keep legacy evidence separately; omit decoded chunk/image IDs and
    # retain only numeric or short categorical fields from the bound reader.
    legacy=[]
    for s in data.get("target_attention",[]):
        for row in s.get("rows",[]):
            legacy.append(dict(control_tick=s["control_tick"],request_id=s.get("request_id"),
                **{k:row.get(k) for k in ("camera","group","kind","head","active","target_visible",
                    "target_pixels","uniform_target_mass","camera_mass","target_mass","enrichment","entropy","peak_hit")}))
    calibration=[]
    for s in samples:
        e=s.get("target_masks") or {}
        # Camera geometry is target independent. Use the first available
        # candidate; no geometry is certified merely because RGB is bound.
        if "candidates" in e:
            e=next(iter(e["candidates"].values()),{})
        for cam,entry in (e.get("cameras") or {}).items():
            if isinstance(entry.get("camera_geometry"),dict):
                calibration.append(dict(control_tick=s["control_tick"],camera=cam,
                    request_id=s.get("request_id"),observation_sha256=s.get("observation_sha256"),
                    rgb_fingerprint=entry.get("rgb_fingerprint"),**entry["camera_geometry"]))
    sensitivity=[]
    for s in samples:
        p=s.get("capture",{}).get("action_sensitivity")
        if not p:continue
        sensitivity.append(dict(control_tick=s["control_tick"],request_id=s.get("request_id"),
            status=p.get("status"),reason=p.get("reason"),prefix=p.get("prefix"),
            repeat_floor=p.get("repeat_floor"),
            cameras=[{k:c.get(k) for k in ("name","rows","cols","groups")} for c in p.get("cameras",[])]))
    network=[];actions=[];replay=[]
    for s in samples:
        cap=s.get("capture") or {}
        base=dict(control_tick=s["control_tick"],request_id=s.get("request_id"),
                  observation_sha256=s.get("observation_sha256"))
        for name,stats in cap.get("layers",{}).items():
            network.append(dict(base,layer=name,calls=(cap.get("calls") or {}).get(name),**stats))
        for name,stats in cap.get("decoded_action_groups",{}).items():
            actions.append(dict(base,group=name,**stats))
        if s.get("raw_observation") or s.get("raw_observation_error") or s.get("observation_fields"):
            replay.append(dict(base,receipt=s.get("raw_observation"),error=s.get("raw_observation_error"),
                               fields=s.get("observation_fields")))
    cfg=data.get("native_capture_configuration",journal.get("configuration"))
    steps=(data.get("summary") or {}).get("control_steps")
    ticks=[s["control_tick"] for s in samples]
    expected=None
    if isinstance(cfg,dict) and type(steps) is int and steps>=0:
        expected=min(cfg["max_samples"],(steps+cfg["stride"]-1)//cfg["stride"])
    counts=dict(vlm=sum(any(a["layer"].startswith("language.") for a in s["capture"].get("attention",[])) for s in samples),
        dit=sum(any(a["layer"].startswith("dit.") for a in s["capture"].get("attention",[])) for s in samples),
        l3=sum(bool(s["capture"].get("layers")) for s in samples),
        decoded=sum(any("values" in a for a in s["capture"].get("decoded_action_groups",{}).values()) for s in samples),
        raw=sum(bool(s.get("raw_observation")) for s in samples),
        masks=sum(bool(s.get("target_masks")) for s in samples))
    coverage=dict(configuration=cfg,control_steps=steps,expected_scheduled=expected,
        requested=journal.get("requested"),published=len(samples),first_tick=min(ticks) if ticks else None,
        last_tick=max(ticks) if ticks else None,
        last_tick_fraction=(max(ticks)/max(1,steps-1)) if ticks and type(steps) is int and steps>0 else None,
        cap_ends_before_terminal=bool(isinstance(cfg,dict) and type(steps) is int and steps>cfg["stride"]*cfg["max_samples"]),
        counts=counts,missing_reasons=sorted({str(reason)[:240] for s in samples for reason in
            [*s["capture"].get("errors",[]),s.get("target_mask_error"),s.get("raw_observation_error")] if reason}),
        capture_status=data.get("native_capture_status"),
        note="Scheduled ticks are not proof of model forwards; uncollected frames and unsupported components stay missing. Raw observation alone is not full stochastic/temporal replay.")
    # A single frame can contain no VLM even if there is DiT evidence.
    status=dict(native_samples=len(samples),native_requested=journal.get("requested"),
        native_capture_status=data.get("native_capture_status"),
        vlm="recorded" if any(k.startswith("language.") for k in layers) else "not_recorded",
        dit="recorded" if any(k.startswith("dit.") for k in layers) else "not_recorded",
        legacy_rows=len(legacy),target_valid_rows=sum(x["status"]=="valid" for x in per_frame),
        geometry="raw_calibration_captured_unverified" if any(x.get("status")=="captured_unverified" for x in calibration) else "not_verified_same_frame_calibration_and_patch_mapping",
        displacement="requires_registered_paired_intervention",
        noise="not_proven_by_episode_seed",
        note="Observed attention is not causal attribution. Legacy structural weights are not VLM attention.")
    # Flatten statistics for MCP pagination; no oversized journal element.
    stats=[dict(target_scope=r["target"],**x) for r in reports for x in r["statistics"]]
    first=[dict(target_scope=r["target"],**x) for r in reports if r.get("first_decision")
           for x in r["first_decision"]["metrics"]]
    return dict(schema="l2-evidence-v1",identity=data.get("identity"),status=status,
                layers=layers,sampling=sampling,first_decision=first,
                statistics=stats,frames=per_frame,legacy=legacy,sensitivity=sensitivity,calibration=calibration,
                coverage=coverage,network=network,decoded_actions=actions,replay=replay)


def attach(data):
    if not data.get("available"):
        return data
    try:
        data["l2_evidence"]=compact(data)
    except (ValueError,TypeError,KeyError,OverflowError) as exc:
        data["l2_evidence_error"]=str(exc)
    return data
