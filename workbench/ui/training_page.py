"""Render the training partial without duplicating its stylesheet.

Inline the shared CSS so a dashboard tab always receives one matching
template/script revision, rather than a second independently cached asset.
"""

from pathlib import Path
import sys

_UI = Path(__file__).resolve().parent / 'training'
_SHARED = '/* @shared-training-style */\n'
_VIEW = '/* @training-view '


def render_training_page(*, legacy=False, ui_root=_UI):
    variant = 'legacy' if legacy else 'modern'
    template_path = ui_root.parents[2] / 'train/dashboard.html' if legacy else ui_root / 'dashboard.html'
    template = template_path.read_text(encoding='utf-8')
    if template.count(_SHARED) != 1:
        raise ValueError('Training template must include its shared stylesheet exactly once')
    style, scope = [], 'all'
    for line in (ui_root / 'dashboard_common.css').read_text(encoding='utf-8').splitlines(keepends=True):
        if line.startswith(_VIEW):
            scope = line[len(_VIEW):].removesuffix(' */\n')
            if scope not in ('all', 'modern', 'legacy'):
                raise ValueError(f'Unknown training stylesheet scope: {scope}')
        elif scope in ('all', variant):
            style.append(line)
    return template.replace(_SHARED, ''.join(style), 1)


if __name__ == '__main__':
    if sys.argv[1:] not in ([], ['--legacy']):
        raise SystemExit('usage: python -m workbench.ui.training_page [--legacy]')
    sys.stdout.write(render_training_page(legacy='--legacy' in sys.argv[1:]))
