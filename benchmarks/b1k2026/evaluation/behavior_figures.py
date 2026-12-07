"""Export standard figures from SHA-bound real archives; never simulate."""
import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from .behavior_batch import sha
from .behavior_diagnostics import write_report


def export(reference_folder, native_folder, output):
    # Existing environment only; keep Matplotlib cache inside writable /tmp.
    if 'MPLCONFIGDIR' not in os.environ:
        os.environ['MPLCONFIGDIR'] = tempfile.mkdtemp(prefix='behavior-figures-')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    reference_folder, native_folder, output = map(Path, (reference_folder, native_folder, output))
    summary = json.loads((reference_folder/'summary.json').read_text())
    reference = json.loads((reference_folder/'reference.json').read_text())
    if sha(reference_folder/'reference.json') != summary['reference_sha256']:
        raise ValueError('reference identity changed')
    physical = json.loads((native_folder/'summary.json').read_text())
    manifest = json.loads((native_folder/'manifest.json').read_text())
    for row in manifest['files']:
        if sha(native_folder/row['path']) != row['sha256']:
            raise ValueError('native archive changed')
    output.mkdir(parents=True, exist_ok=False)
    colors = {'008-12k': '#2166ac', '021-20k': '#b2182b', 'V0.1-20k': '#238b45'}
    # Discover the actual third-model spelling while retaining the actual labels.
    models = list(dict.fromkeys(e['model'] for e in summary['entries']))
    palette = dict(zip(models, ('#2166ac', '#b2182b', '#238b45')))
    colors.update(palette)
    figure_inputs = []

    def save(fig, name):
        for suffix in ('svg', 'pdf', 'png'):
            fig.savefig(output/f'{name}.{suffix}', dpi=160, facecolor='white')
        plt.close(fig)

    for index, ref in enumerate(reference['references']):
        fig, axes = plt.subplots(5, 3, figsize=(15, 12), sharex='col', constrained_layout=True)
        for col, episode in enumerate((8187, 8182, 8188)):
            entries = [e for e in summary['entries'] if e['source_episode_id'] == episode]
            if len(entries) != 3 or any(not e['valid'] for e in entries):
                raise ValueError('three actual valid models per fixed state required')
            if len({(e['seed'], e['state_ref']) for e in entries}) != 1:
                raise ValueError('paired state/seed differs')
            for entry in entries:
                archive = reference_folder/entry['archive']
                if sha(archive) != entry['archive_sha256']:
                    raise ValueError('reference archive changed')
                with np.load(archive, allow_pickle=False) as data:
                    ticks = data['control_tick']
                    delta = data[f'reference{index}_signed_object_deviation_m']
                    values = [data[f'reference{index}_position_distance_m'], *delta.T,
                              data[f'reference{index}_orientation_distance_rad']]
                    if len(ticks) != entry['samples']:
                        raise ValueError('actual tick denominator differs')
                    for row, value in enumerate(values):
                        valid = int(np.isfinite(value).sum())
                        axes[row, col].plot(ticks, value, lw=1, color=colors[entry['model']],
                            label=f"{entry['model']} {valid}/{entry['samples']}")
                figure_inputs.append(dict(path=str(archive), sha256=sha(archive),
                    source_episode_id=episode, model=entry['model'], samples=entry['samples'],
                    state_ref=entry['state_ref'], seed=entry['seed'],
                    checkpoint_sha256=entry['checkpoint_sha256'], trace_sha256=entry['trace_sha256']))
            axes[0, col].set_title(f"State {episode}; seed {entries[0]['seed']}")
            for row, label in enumerate(('Position distance (m)', 'Object signed dx (m)',
                    'Object signed dy (m)', 'Object signed dz (m)', 'SO(3) distance (rad)')):
                axes[row, col].grid(alpha=.22)
                axes[row, col].legend(fontsize=7, loc='best')
                if col == 0:
                    axes[row, col].set_ylabel(label)
            axes[-1, col].set_xlabel('Actual control tick (terminal lengths retained)')
        count = reference['demonstration_count']
        fig.suptitle(f"Descriptive distance to train {ref['source_episode_id']} / frame {ref['frame']} / {ref['arm']}\n"
            f"{count} preliminary train reference(s); no threshold or contact inference", fontsize=13)
        save(fig, f"paired-train{ref['source_episode_id']}-reference")

    with np.load(native_folder/'physical.npz', allow_pickle=False) as data:
        if physical.get('control_hz') != 30 or not physical.get('restore_verified'):
            raise ValueError('certified native 30Hz archive required')
        ticks = data['elapsed_control_seconds']
        fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True, constrained_layout=True)
        axes[0].plot(ticks, data['bag_lift_m'], color='#2166ac')
        axes[0].set_ylabel('Bag lift from first\nremainder sample (m)')
        axes[1].step(ticks, data['held'], where='post', color='#7b3294')
        axes[1].set_ylabel('Assisted held')
        for arm, color in (('left', '#2166ac'), ('right', '#b2182b')):
            contact = data[arm+'_dual_finger_contact']
            count = int(np.isfinite(contact).sum())
            axes[2].step(ticks, contact, where='post', color=color,
                label=f'{arm}: contact known {count}/{len(ticks)}')
        axes[2].set_ylabel('Both finger links\ntouch bag')
        axes[2].legend()
        axes[2].set_xlabel('Elapsed native control seconds from first recorded sample')
        for ax in axes:
            ax.grid(alpha=.22)
        axes[1].set_ylim(-.1, 1.1)
        axes[2].set_ylim(-.1, 1.1)
        fig.suptitle(f"Train {physical['source']['episode']}: certified original actions, 30Hz control / 120Hz physics\n"
            'Rigid-link contact at last physics substep; assisted held shown separately; no contact point inferred')
        save(fig, 'native-contact-lift')
    write_report(output/'manifest.json', dict(
        source_sha256=sha(Path(__file__)), reference_summary_sha256=sha(reference_folder/'summary.json'),
        native_manifest_sha256=sha(native_folder/'manifest.json'), inputs=figure_inputs,
        semantics='Real archived samples, no interpolation of missing values, smoothing, threshold fitting or resimulation',
        files=[dict(path=p.name, bytes=p.stat().st_size, sha256=sha(p)) for p in sorted(output.iterdir())]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--references', type=Path, required=True)
    parser.add_argument('--native', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    export(args.references, args.native, args.output)
