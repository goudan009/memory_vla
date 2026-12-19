"""Read-only provenance for graph members missing from the live catalog.

Graph archive text and scheduler receipts never become evaluation results. Only
exact, in-scope record keys may contribute a locator; do not resolve by title,
checkpoint step, display Eval number or a neighboring artifact path.
"""
import json
import re

from workbench.experiments.evaluation_ledger import HISTORY_TERMINAL_STATES


_GROUP = re.compile(r'cmp-[a-zA-Z0-9_-]{1,96}')
_NATIVE_EVALUATION = re.compile(r'[a-zA-Z0-9_-]{1,128}')
_NATIVE_PATH = re.compile(
    r'v(\d+)/v(\d{2})/train(\d+|_official)(?:/continuations/(?:append|correction)\d+)?'
    r'/step(\d+)/eval/task(\d+)/eval(\d+)'
)
_QUEUE_RUN = re.compile(r'b1k2026__v(\d+)__v(\d{2})__train(\d+)(?:__(?:append|correction)\d+)?')


def _archive_locator(member):
    """Extract only a relative locator from the frozen archive, never its scores."""
    path = member['note'].partition('；')[0]
    if match := _NATIVE_PATH.fullmatch(path):
        major, minor, train, step, task, evaluation = match.groups()
        label = f'V{int(major)}.{int(minor)} · '
        label += '官方权重' if train == '_official' else f'Train{int(train):03d}'
        label += f' · {int(step):,} 步 · Task{task} / eval{evaluation}'
        return dict(type='archive', label=label, path=path)
    # Older engineering references use other layouts. An archived reference is
    # useful provenance, but is not automatically a path or a clickable result.
    return dict(type='archive')


def _queue_index(plans):
    result = {}
    for plan in plans or []:
        if not isinstance(plan, dict) or not isinstance(plan.get('items'), dict):
            continue
        for item in plan['items'].values():
            if (isinstance(item, dict) and isinstance(item.get('evaluation_id'), str)
                    and item.get('state') != 'cancelled'):
                result.setdefault(item['evaluation_id'], []).append((plan, item))
    return result


def _scheduled_source(plan, item, archive):
    source = dict(type='schedule', state=item['state'])
    match = _QUEUE_RUN.fullmatch(str(plan.get('run') or ''))
    step = item.get('step')
    if match and type(step) is int and step > 0:
        major, minor, run = match.groups()
        source['label'] = f'V{int(major)}.{int(minor)} · Train{int(run):03d} · {step:,} 步'
    if archive and archive.get('path'):
        source['archive_path'] = archive['path']
    return source


def project_history(graph, archive, group_id, plans=None):
    """Return source-only projections for one registered group.

    This is fallback data. A live catalog node takes precedence in the UI.
    Scheduler state is shown as scheduler state only; 'complete' without a
    native result does not imply a completed evaluation or even one valid trial.
    """
    if not isinstance(group_id, str) or not _GROUP.fullmatch(group_id):
        raise ValueError('科研对照标识无效')
    group = next((g for g in graph.get('comparisons', []) if g['id'] == group_id), None)
    if group is None:
        return None
    archived = next((g for g in (archive or {}).get('comparisons', [])
                     if (g['id'], g['scope']) == (group_id, group['scope'])), None)
    old_refs = {tuple(json.loads(m['record'])): m for m in archived['members']} if archived else {}
    queue = _queue_index(plans)
    rows = []
    for member in group['members']:
        key = tuple(json.loads(member['record']))
        old = _archive_locator(old_refs[key]) if key in old_refs else None
        is_native_eval = (len(key) == 3 and key[:2] == ('eval', 'b1k2026')
                          and group['scope'] == 'b1k2026'
                          and isinstance(key[2], str) and _NATIVE_EVALUATION.fullmatch(key[2]))
        matches = queue.get(key[2], []) if is_native_eval else []
        row = dict(record=member['record'])
        if len(matches) > 1:
            row.update(state='unverified', message='同一编号对应多条调度记录；未自动关联，不计入成绩。')
            if old:
                row['source'] = old
        elif matches and matches[0][1].get('state') in HISTORY_TERMINAL_STATES:
            plan, item = matches[0]
            message = ('调度记录为失败；原始评估结果当前不可读，不计入成绩。'
                       if item['state'] == 'failed'
                       else '仅保留调度记录；原始评估结果当前不可读，不计入成绩。')
            row.update(state='schedule_only', message=message, source=_scheduled_source(plan, item, old))
        elif matches or (plans is None and is_native_eval):
            row.update(state='unverified', message='原生记录暂未核实，不能据此判断评估结果。')
            if old:
                row['source'] = old
        elif old:
            row.update(state='archive_reference',
                       message='归档中保留引用；当前目录没有可打开的原始记录，不计入成绩。', source=old)
        else:
            row.update(state='unavailable',
                       message='当前目录没有定位到原始记录；未用相近记录替代，不计入成绩。')
        rows.append(row)
    return dict(group=group_id, members=rows,
                archive_conclusion=bool(archived and group['conclusion'] == archived['conclusion']))


def read_history(store, group_id, plans=None):
    """Use the same validated comparison groups without writing a migration."""
    graph = store.read(persist_history_migration=False)
    archive = None
    archive_path = store.history_path
    if archive_path and archive_path.is_file():
        archive = json.loads(archive_path.read_text(encoding='utf-8'))
    return project_history(graph, archive, group_id, plans=plans)
