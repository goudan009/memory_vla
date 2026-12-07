"""Read-only pairing of measured behavior traces and terminal stage records."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from .behavior_diagnostics import analyze, write_report, GROUPS

SOURCES = (8181, 8182, 8183, 8185, 8186, 8187, 8188, 8190, 8191, 8192)
MODELS = {
    "008-12k": ("v00", "train008", 12000, "9ee7c3409820916d3594422fd1b97ab8fd3e3559e40c60bc1a5e8fdabf744e3c"),
    "021-20k": ("v00", "train021", 20000, "467be1717142b4b468fe85065c1146022a6c839565f74e5f222e34deeb93c6a2"),
    "V0.1-20k": ("v01", "train001", 20000, "925ffae399e3e129a3485d18ad9b5fe5f3bd58f96fe7a23c3016d3b7851bd1da"),
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def bind_terminal(trace, diagnostic, expected_sha):
    """Finalized trace alone cannot establish validity or experimental identity."""
    d = read(diagnostic)
    header = json.loads(Path(trace).open().readline())
    records = [r for r in d["records"] if r["unit_id"] == header["unit_id"]]
    units = [u for u in d["plan"]["units"] if u["unit_id"] == header["unit_id"]]
    if len(records) != 1 or len(units) != 1:
        raise ValueError("missing or ambiguous terminal/unit binding")
    r, u = records[0], units[0]
    if (r.get("valid") is not True or not r["stages"] or
        any(s["status"] not in ("success", "failed") for s in r["stages"]) or
        r["seed"] != u["seed"] or r["seed"] != header["seed"] or
        r["source_episode_id"] != u["source_episode_id"] or r["state_ref"] != u["state_ref"] or
        d["plan"]["checkpoint_sha256"] != expected_sha or header["checkpoint_sha256"] != expected_sha):
        raise ValueError("invalid terminal result or source/seed/checkpoint mismatch")
    rows = [json.loads(line) for line in Path(trace).open() if line.strip()]
    restored = [x for x in rows if x["event"] == "restored"]
    if len(restored) != 1 or restored[0]["state_ref"] != r["state_ref"]:
        raise ValueError("restored state mismatch")
    if sum(x["event"] == "step" for x in rows) != r["steps"]:
        raise ValueError("terminal physical step count mismatch")
    return dict(record=r, unit=u, plan=d["plan"], terminal_sha256=sha(diagnostic))


def frequency_evidence(root, plan):
    """Read actual raw config bound through the certified bundle, not a default."""
    import h5py
    path = root / "outputs/benchmarks/web" / plan["bundle_job"] / "stage_bundle.json"
    if sha(path) != plan["bundle_sha256"]:
        raise ValueError("bundle identity mismatch")
    bundle = read(path)
    raw = bundle["raw_request"]
    with h5py.File(raw["raw_path"], "r") as f:
        config = json.loads(f["data"].attrs["config"])
    # No change is made to the source. Its full SHA was verified by certification;
    # config SHA below records exactly what is used for this derivative analysis.
    env = config["env"]
    hz = env.get("action_frequency")
    scene_source = root / "benchmarks/b1k2026/simulation/stage_scene.py"
    verified = (sha(scene_source) == plan["source_sha256"].get(str(scene_source.relative_to(root))))
    return dict(control_hz=hz if verified else None, raw_path=raw["raw_path"],
        certified_raw_sha256=raw["raw_sha256"], bundle_sha256=sha(path),
        config_sha256=hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
        env_frequencies={k: env.get(k) for k in ("action_frequency", "physics_frequency", "rendering_frequency")},
        scene_source_sha256=sha(scene_source), scene_source_matches_bound_plan=verified,
        semantics="one step event per env.step at action_frequency; not wall clock or physics substeps")


def differences(left, right):
    """Right minus left; retain channels, never pool unlike units."""
    keys = ("bag_max_lift_m", "bag_final_lift_m", "poststep_held_fraction",
            "poststep_grasp_unknown_fraction", "joint_velocity_rms_per_channel",
            "joint_acceleration_rms_per_channel", "joint_jerk_rms_per_channel")
    result = {k: (None if left[k] is None or right[k] is None else
                  (np.asarray(right[k]) - np.asarray(left[k])).tolist()) for k in keys}
    result["action_difference_rms_per_channel"] = {
        g: (np.asarray(right["physical_action_groups"][g]["action_difference_rms_per_channel"]) -
            np.asarray(left["physical_action_groups"][g]["action_difference_rms_per_channel"])).tolist()
        for g in GROUPS}
    return result


def plot_svg(path, reports):
    """Small dependency-free plot of real trajectories, distinct rows per state."""
    ns = "http://www.w3.org/2000/svg"
    ET.register_namespace("", ns)
    svg = ET.Element("{" + ns + "}svg", width="1100", height="1830", viewBox="0 0 1100 1830")
    def node(tag, **attrs):
        return ET.SubElement(svg, "{" + ns + "}" + tag, {k.replace('_', '-'): str(v) for k, v in attrs.items()})
    node("rect", width=1100, height=1830, fill="white")
    node("text", x=20, y=25, font_size=18).text = "Real closed-loop bag lift (m); tick axis; each curve ends at its true terminal"
    colors = dict(zip(MODELS, ("#2166ac", "#b2182b", "#238b45")))
    for i, (model, color) in enumerate(colors.items()):
        node("text", x=30 + i * 220, y=50, fill=color, font_size=16).text = model
    for i, source in enumerate(SOURCES):
        selected = [(r["model"], r["curves"]["bag_lift_m"]) for r in reports if r["source_episode_id"] == source]
        x0, y0, w, h = 110, 85 + 170 * i, 930, 120
        lo = min(0, min(min(c) for _, c in selected)); hi = max(.01, max(max(c) for _, c in selected))
        xmax = max(len(c) - 1 for _, c in selected)
        node("text", x=15, y=y0 + 50, font_size=14).text = str(source)
        node("rect", x=x0, y=y0, width=w, height=h, fill="none", stroke="#ccc")
        for model, curve in selected:
            points = " ".join(f"{x0+j/xmax*w:.2f},{y0+h-(v-lo)/(hi-lo)*h:.2f}" for j, v in enumerate(curve))
            node("polyline", points=points, fill="none", stroke=colors[model], stroke_width=1.3)
        node("text", x=x0, y=y0 + h + 18, font_size=12).text = f"ticks 0–{xmax}; lift range {lo:.4f}–{hi:.4f} m"
    ET.ElementTree(svg).write(path, encoding="utf-8", xml_declaration=True)


def paired_plot_svg(path, paired):
    """Per-channel signed action-difference RMS changes, no mixed-unit scalar."""
    ns="http://www.w3.org/2000/svg";ET.register_namespace('',ns)
    svg=ET.Element('{'+ns+'}svg',width='1160',height='1830',viewBox='0 0 1160 1830')
    def node(tag,**attrs):
        return ET.SubElement(svg,'{'+ns+'}'+tag,{k.replace('_','-'):str(v) for k,v in attrs.items()})
    node('rect',width=1160,height=1830,fill='white')
    node('text',x=20,y=25,font_size=16).text='Per-state RIGHT-minus-LEFT change in action-difference RMS; red increase / blue decrease'
    comparisons=[('008-12k','021-20k'),('021-20k','V0.1-20k'),('008-12k','V0.1-20k')]
    for k,(left,right) in enumerate(comparisons):
        y0=75+k*570
        node('text',x=20,y=y0-15,font_size=16).text=f'{right} minus {left}; whole observed rollouts, terminal lengths retained'
        rr=[r for r in paired if r['left']==left and r['right']==right]
        matrix=np.asarray([[v for group in GROUPS for v in r['difference']['action_difference_rms_per_channel'][group]] for r in rr])
        # Individual column scale is explicitly independent; mixed-unit magnitudes
        # are never combined to form a single color normalization or score.
        scales=np.maximum(np.max(np.abs(matrix),axis=0),1e-12)
        for i,row in enumerate(rr):
            node('text',x=20,y=y0+i*42+23,font_size=14).text=str(row['source_episode_id'])
            for j,value in enumerate(matrix[i]):
                intensity=abs(value)/scales[j];light=100-intensity*45
                color=f'hsl({0 if value>=0 else 215},70%,{light:.1f}%)'
                node('rect',x=100+j*44,y=y0+i*42,width=43,height=41,fill=color)
        for j in range(23):
            node('text',x=102+j*44,y=y0+442,font_size=11).text=str(j)
        node('text',x=100,y=y0+468,font_size=12).text='channel: base0–2 | torso3–6 | left arm7–13 | L grip14 | right arm15–21 | R grip22'
        node('text',x=100,y=y0+490,font_size=12).text='Color strength normalized separately per channel within each comparison; exact signed values in paired-channel.csv.'
    ET.ElementTree(svg).write(path,encoding='utf-8',xml_declaration=True)


def write_supplement(output):
    """Append previously absent visual/tabular views without altering evidence."""
    manifest=read(output/'manifest.json')
    if (output/'paired-action.svg').exists() or (output/'paired-channel.csv').exists():
        raise FileExistsError('supplement already published')
    with (output/'paired-channel.csv').open('x',newline='') as f:
        writer=csv.writer(f);writer.writerow(['source','left','right','group','channel','right_minus_left_difference_rms'])
        for pair in manifest['paired']:
            for group,(lo,hi) in GROUPS.items():
                for channel,value in zip(range(lo,hi),pair['difference']['action_difference_rms_per_channel'][group]):
                    writer.writerow([pair['source_episode_id'],pair['left'],pair['right'],group,channel,value])
    paired_plot_svg(output/'paired-action.svg',manifest['paired'])


def run(root, output):
    output.mkdir(parents=True, exist_ok=False)
    reports, inventory, errors = [], [], []
    for model, (version, train, step, checkpoint_sha) in MODELS.items():
        base = root / f"Output/B1k2026/v0/{version}/{train}/step{step:06d}/eval/task040"
        seen = set()
        for diagnostic in sorted(base.glob("eval*/**/stage_diagnostics.json")):
            for trace in sorted((diagnostic.parent / "progress").glob("*.jsonl")):
                raw = read(diagnostic)
                matches = [r for r in raw.get("records", []) if r["unit_id"] == trace.stem]
                source = matches[0].get("source_episode_id") if len(matches) == 1 else None
                if source not in SOURCES:
                    inventory.append(dict(model=model, trace=str(trace), included=False, reason="outside fixed ten states or ambiguous record"))
                    continue
                try:
                    binding = bind_terminal(trace, diagnostic, checkpoint_sha)
                    if source in seen:
                        raise ValueError("duplicate fixed source")
                    freq = frequency_evidence(root, binding["plan"])
                    report = analyze(trace, control_hz=freq["control_hz"])
                    n = report["summary"]["control_steps"]
                    if n != binding["record"]["steps"]:
                        raise ValueError("step mismatch")
                    held = report["curves"]["held"][1:]
                    report["summary"]["poststep_grasp_unknown_fraction"] = sum(v is None for v in held) / n
                    report.update(model=model, source_episode_id=source,
                        terminal_record=binding["record"], terminal_sha256=binding["terminal_sha256"],
                        trace_path=str(trace.relative_to(root)), terminal_path=str(diagnostic.relative_to(root)),
                        frequency_evidence=freq, state_ref=binding["unit"]["state_ref"],
                        start_frame=binding["unit"]["start_frame"], checkpoint_sha256=checkpoint_sha,
                        budget=binding["unit"]["budgets"], seed=binding["record"]["seed"])
                    write_report(output / f"{model}-{source}.json", report)
                    reports.append(report); seen.add(source)
                    inventory.append(dict(model=model, trace=str(trace.relative_to(root)), included=True, source_episode_id=source,
                        trace_sha256=report["trace_sha256"], terminal_sha256=binding["terminal_sha256"]))
                except (ValueError, KeyError, OSError) as exc:
                    errors.append(dict(model=model, trace=str(trace), error=str(exc)))
    paired = []
    for source in SOURCES:
        selected = {r["model"]: r for r in reports if r["source_episode_id"] == source}
        for left, right in (("008-12k", "021-20k"), ("021-20k", "V0.1-20k"), ("008-12k", "V0.1-20k")):
            if left not in selected or right not in selected:
                continue
            a, b = selected[left], selected[right]
            for key in ("state_ref", "seed", "start_frame", "budget"):
                if a[key] != b[key]:
                    raise ValueError(f"unpaired {source}: {key}")
            paired.append(dict(source_episode_id=source, left=left, right=right,
                difference=differences(a["summary"], b["summary"]),
                common_prefix_ticks=min(a["summary"]["control_steps"], b["summary"]["control_steps"]),
                note="whole observed rollout summaries, unequal termination lengths are retained"))
    counts = {m: dict(valid=len([r for r in reports if r["model"] == m]),
        success=sum(r["terminal_record"]["sequence_success"] for r in reports if r["model"] == m),
        expected_valid=10) for m in MODELS}
    write_report(output / "manifest.json", dict(models=MODELS, counts=counts, inventory=inventory, errors=errors,
        fixed_acceptance_sources=[8187,8182,8188], paired=paired,
        source_sha256={f:sha(root/f) for f in ("benchmarks/b1k2026/evaluation/behavior_diagnostics.py", "benchmarks/b1k2026/evaluation/behavior_batch.py")}))
    with (output / "per-state.csv").open("x", newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["model", "source", "seed", "valid", "success", "steps", "max_lift_m", "final_lift_m", "held_known_fraction", "unknown_fraction", "trace_sha256"])
        for r in reports:
            s=r["summary"]
            writer.writerow([r["model"],r["source_episode_id"],r["seed"],True,r["terminal_record"]["sequence_success"],s["control_steps"],s["bag_max_lift_m"],s["bag_final_lift_m"],s["poststep_held_fraction"],s["poststep_grasp_unknown_fraction"],r["trace_sha256"]])
    with (output / "per-channel.csv").open("x", newline="") as f:
        writer=csv.writer(f); writer.writerow(["model","source","kind","group","channel","rms"])
        for r in reports:
            s=r["summary"]
            for g,data in s["physical_action_groups"].items():
                for k in ("action_rms_per_channel", "action_difference_rms_per_channel"):
                    for channel,value in zip(data["indices"],data[k]):
                        writer.writerow([r["model"],r["source_episode_id"],k,g,channel,value])
            for k in ("joint_velocity_rms_per_channel","joint_acceleration_rms_per_channel","joint_jerk_rms_per_channel"):
                for channel,value in enumerate(s[k] or []):
                    writer.writerow([r["model"],r["source_episode_id"],k,"physical_joint_index_unmapped",channel,value])
    if reports:
        plot_svg(output / "bag-lift.svg", reports)
    write_supplement(output)
    print(json.dumps(dict(counts=counts,errors=errors,output=str(output)),indent=2))


def main():
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=Path.cwd());p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();run(a.root.resolve(),a.output)


if __name__ == "__main__":
    main()
