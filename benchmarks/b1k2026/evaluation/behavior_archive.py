"""Immutable numeric export of already-bound behavior reports; never replay."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from .behavior_batch import sha
from .behavior_diagnostics import write_report


def plot_kinematics(output):
    """One channel per panel; never pool linear and rotational joint units."""
    output=Path(output)
    manifest=json.loads((output/'manifest.json').read_text())
    ns='http://www.w3.org/2000/svg'
    ET.register_namespace('',ns)
    for episode in (8187,8182,8188):
        rows=[e for e in manifest['entries'] if e['source_episode_id']==episode]
        for field,tkey in [('joint_velocities','control_tick'),
                           ('joint_acceleration','acceleration_tick'),('joint_jerk','jerk_tick')]:
            target=output/f'{episode}-{field}.svg'
            if target.exists():
                raise FileExistsError(str(target))
            series=[]
            for entry in rows:
                with np.load(output/entry['archive'],allow_pickle=False) as a:
                    series.append((entry['model'],a[tkey],a[field]))
            count=series[0][2].shape[1]
            svg=ET.Element('{'+ns+'}svg',width='1440',height=str(90+190*((count+3)//4)))
            def node(tag,**attrs):
                return ET.SubElement(svg,'{'+ns+'}'+tag,{k.replace('_','-'):str(v) for k,v in attrs.items()})
            node('rect',width='100%',height='100%',fill='white')
            node('text',x=15,y=22,font_size=16).text=f'{episode}: {field}; 30 Hz measured velocity derivatives; no filtering'
            colors=['#2166ac','#b2182b','#238b45']
            for i,((model,_,_),color) in enumerate(zip(series,colors)):
                node('text',x=20+220*i,y=45,fill=color,font_size=14).text=model
            for ch in range(count):
                x=50+360*(ch%4);y=80+190*(ch//4);w=290;h=115
                lo=min(float(a[:,ch].min()) for _,_,a in series)
                hi=max(float(a[:,ch].max()) for _,_,a in series)
                span=max(hi-lo,1e-12)
                xmax=max(int(t[-1]) for _,t,_ in series)
                node('rect',x=x,y=y,width=w,height=h,fill='none',stroke='#ccc')
                node('text',x=x,y=y-7,font_size=12).text=f'joint index {ch} | range [{lo:.3g}, {hi:.3g}]'
                for (_,ticks,values),color in zip(series,colors):
                    points=' '.join(f'{x+t/xmax*w:.2f},{y+h-(v-lo)/span*h:.2f}' for t,v in zip(ticks,values[:,ch]))
                    node('polyline',points=points,fill='none',stroke=color,stroke_width=0.8)
                node('text',x=x,y=y+h+17,font_size=11).text=f'actual ticks 0–{xmax}; true terminal lengths retained'
            ET.ElementTree(svg).write(target,encoding='utf-8',xml_declaration=True)


def export(history, output):
    history, output = Path(history), Path(output)
    manifest = json.loads((history / 'manifest.json').read_text())
    output.mkdir(parents=True, exist_ok=False)
    entries = []
    for model in manifest['models']:
        for episode in (8187, 8182, 8188):
            source = history / f'{model}-{episode}.json'
            report = json.loads(source.read_text())
            curves = report['curves']
            hz = report['summary']['control_hz']
            dq = np.asarray(curves['joint_velocities'], dtype=float)
            tick = np.asarray(curves['control_tick'], dtype=int)
            held = np.asarray([np.nan if v is None else float(v) for v in curves['held']])
            numeric = dict(control_tick=tick, bag_lift_m=np.asarray(curves['bag_lift_m']),
                held=held, joint_positions=np.asarray(curves['joint_positions']),
                joint_velocities=dq, applied_post_te_action=np.asarray(curves['applied_physical_action']))
            if hz is not None:
                numeric.update(simulation_time_s=tick / hz,
                    acceleration_tick=tick[1:], joint_acceleration=np.diff(dq, axis=0) * hz,
                    jerk_tick=tick[2:], joint_jerk=np.diff(dq, n=2, axis=0) * hz**2)
            target = output / f'{model}-{episode}.npz'
            np.savez_compressed(target, **numeric)
            # Ensure there are no pickled objects and the export preserves every value.
            with np.load(target, allow_pickle=False) as check:
                assert set(check.files) == set(numeric)
                for key, value in numeric.items():
                    np.testing.assert_equal(check[key], value)
            entries.append(dict(model=model, source_episode_id=episode,
                report=str(source), report_sha256=sha(source), trace_sha256=report['trace_sha256'],
                checkpoint_sha256=report['checkpoint_sha256'],terminal_sha256=report['terminal_sha256'],
                seed=report['seed'],state_ref=report['state_ref'],valid=report['terminal_record']['valid'],
                archive=target.name, archive_sha256=sha(target), control_hz=hz,
                measured_samples=len(tick), fields=list(numeric),
                unavailable=['verified grasp center/reference distance', 'physical contact pairs',
                    'per-trace runtime joint limits', 'predicted action chunk']))
    result = dict(schema='behavior-numeric-archive-v1', entries=entries,
        semantics='existing terminal-valid closed loops; post-TE actions, finite differences of measured velocities; no replay',
        unknown='Missing fields are absent, not zero; held unknown encoded as NaN.')
    write_report(output / 'manifest.json', result)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--history', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    result = export(a.history, a.output)
    print(json.dumps(dict(exported=len(result['entries']), output=str(a.output))))


if __name__ == '__main__':
    main()
