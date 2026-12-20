"""Research graph metadata only; no mutation of training or checkpoint records."""
import json
import os
import tempfile
import threading
from pathlib import Path


PAPER1_TOPIC_ID = "rg-paper1-whole-body-motion"
# Persist on a legacy-valid common root. The new graph UI projects this
# exact node to the research root without moving or reclassifying any runs.
PAPER1_TOPIC_PARENT = '["engineering","b1k2026"]'


class GraphConflict(ValueError):
    pass


class ResearchGraph:
    def __init__(self, path, defaults=None):
        self.path = Path(path)
        self.defaults = Path(defaults) if defaults else None
        self.lock = threading.RLock()

    @property
    def history_path(self):
        return self.defaults.with_name('graph_history_20261213.json') if self.defaults else None

    def read(self, *, persist_history_migration=True):
        with self.lock:
            try:
                value = json.loads(self.path.read_text(encoding='utf-8'))
            except FileNotFoundError:
                value = {'revision': 0, 'items': [], 'links': [], 'styles': []}
            if (self.defaults and self.defaults.is_file() and value == {'revision': 0, 'items': [], 'links': [], 'styles': []}):
                value = json.loads(self.defaults.read_text(encoding='utf-8'))
            # Migrate only the new comparison index, never overwrite existing
            # user topics, notes or links. Once saved, edits are authoritative.
            if 'comparisons' not in value and self.defaults and self.defaults.is_file():
                seed = json.loads(self.defaults.read_text(encoding='utf-8'))
                if 'comparisons' in seed:
                    value['comparisons'] = seed['comparisons']
            self.validate(value)
            history_path = self.history_path
            if history_path and history_path.is_file():
                history = json.loads(history_path.read_text(encoding='utf-8'))
                if type(history.get('version')) is not int or history['version'] < 1:
                    raise ValueError('历史实验归档版本不正确')
                if value.get('history_archive_version', 0) < history['version']:
                    seed = json.loads(self.defaults.read_text(encoding='utf-8'))
                    old = {g['id']: g for g in seed.get('comparisons', [])}
                    # Replace untouched defaults only; preserve edited groups.
                    existing = [g for g in value.get('comparisons', []) if old.get(g['id']) != g]
                    known = {g['id'] for g in existing}
                    archive = [g for g in history['comparisons'] if g['id'] not in known]
                    value = dict(value, comparisons=archive + existing,
                                 history_archive_version=history['version'],
                                 revision=value['revision'] + 1)
                    self.validate(value)
                    if persist_history_migration:
                        self._write(value)
            return value

    @staticmethod
    def validate(value):
        if not isinstance(value, dict) or not {'revision', 'items', 'links', 'styles'} <= set(value) <= {'revision', 'items', 'links', 'styles', 'comparisons', 'history_archive_version'}:
            raise ValueError('图谱格式不正确')
        if type(value['revision']) is not int or value['revision'] < 0:
            raise ValueError('图谱版本不正确')
        if 'history_archive_version' in value and (type(value['history_archive_version']) is not int or value['history_archive_version'] < 1):
            raise ValueError('历史实验归档版本不正确')
        def string(v, limit=4096):
            return isinstance(v, str) and 0 < len(v) <= limit
        def color(v):
            return v is None or type(v) is int and 0 <= v < 6
        def record(v):
            if not string(v):
                return False
            try:
                p = json.loads(v)
                return isinstance(p, list) and len(p) >= 2 and p[0] in (
                    'family', 'version', 'train', 'checkpoint', 'task', 'eval', 'job', 'unlinked', 'document', 'research', 'engineering', 'engineering_run')
            except (ValueError, TypeError):
                return False
        def scope(v):
            return isinstance(v, str) and v in ('all', 'b1k', 'b1k2026', 'libero', 'mikasa', 'simpler')
        for key in ('items', 'links', 'styles'):
            if not isinstance(value[key], list) or len(value[key]) > 5000:
                raise ValueError('图谱记录超出限制')
        items = {}
        for item in value['items']:
            if not isinstance(item, dict) or set(item) != {'id','kind','parent','scope','title','note','color','status','conclusion'}:
                raise ValueError('研究节点格式不正确')
            if not string(item['id'], 100) or not item['id'].startswith('rg-') or item['id'] in items:
                raise ValueError('研究节点标识不正确')
            if (item['kind'] not in ('topic','scheme') or not scope(item['scope'])
                    or not string(item['title'], 120) or not color(item['color'])
                    or item['status'] not in ('待整理','待验证','验证中','已有结果','暂时结束')
                    or any(not isinstance(item[k], str) or len(item[k]) > 4000 for k in ('note','conclusion'))):
                raise ValueError('研究节点属性不正确')
            items[item['id']] = item
        for item in items.values():
            p = item['parent']
            if item['id'] == PAPER1_TOPIC_ID:
                if (item['kind'], item['scope'], p) != ('topic', 'b1k2026', PAPER1_TOPIC_PARENT):
                    raise ValueError('当前论文主题必须绑定 BEHAVIOR-1K 2026 的兼容公共根')
                continue
            if item['kind'] == 'topic':
                if not record(p) or json.loads(p)[0] not in ('version', 'engineering'):
                    raise ValueError('研究主题必须属于真实小版本或工程实验')
            elif not isinstance(p, str) or p not in items or items[p]['kind'] != 'topic' or items[p]['scope'] != item['scope']:
                raise ValueError('实验方案必须属于同一 Benchmark 的研究主题')
        seen = set()
        for link in value['links']:
            if not isinstance(link, dict) or set(link) != {'scope','record','scheme'}:
                raise ValueError('实验归属格式不正确')
            p = link['scheme']
            if (not scope(link['scope']) or not record(link['record']) or json.loads(link['record'])[0] not in ('train','checkpoint','unlinked','engineering_run','eval')
                    or not isinstance(p, str) or p not in items or items[p]['kind'] != 'scheme' or items[p]['scope'] != link['scope']):
                raise ValueError('实验归属不正确')
            key = (link['scope'], link['record'])
            if key in seen:
                raise ValueError('同一实验不能重复归类')
            seen.add(key)
        comparisons = value.get('comparisons', [])
        if not isinstance(comparisons, list) or len(comparisons) > 500:
            raise ValueError('科研对照记录超出限制')
        compare_ids = set()
        for group in comparisons:
            if not isinstance(group, dict) or set(group) != {
                    'id','scope','title','kind','purpose','variable','protocol','metrics','conclusion','members'}:
                raise ValueError('科研对照格式不正确')
            if (not string(group['id'], 100) or not group['id'].startswith('cmp-')
                    or group['id'] in compare_ids or not scope(group['scope'])
                    or group['kind'] not in ('research','engineering')
                    or not string(group['title'],120)
                    or any(not isinstance(group[k],str) or len(group[k])>4000
                           for k in ('purpose','variable','protocol','metrics','conclusion'))):
                raise ValueError('科研对照属性不正确')
            compare_ids.add(group['id'])
            members = group['members']
            if not isinstance(members,list) or len(members)>200:
                raise ValueError('科研对照成员超出限制')
            records=set()
            for member in members:
                if (not isinstance(member,dict) or set(member)!={'record','role','note'}
                        or not record(member['record']) or member['record'] in records
                        or json.loads(member['record'])[0] not in ('train','checkpoint','eval','engineering_run')
                        or not string(member['role'],80) or not isinstance(member['note'],str)
                        or len(member['note'])>4000):
                    raise ValueError('科研对照成员格式不正确')
                records.add(member['record'])
        seen = set()
        for style in value['styles']:
            if (not isinstance(style, dict) or not {'scope','record','color','note'} <= set(style) <= {'scope','record','color','note','note_set'}
                    or ('note_set' in style and type(style['note_set']) is not bool)
                    or not scope(style['scope']) or not record(style['record']) or not color(style['color'])
                    or not isinstance(style['note'], str) or len(style['note']) > 4000):
                raise ValueError('记录样式不正确')
            key = (style['scope'],style['record'])
            if key in seen:
                raise ValueError('记录样式重复')
            seen.add(key)

    def save(self, value):
        self.validate(value)
        with self.lock:
            current = self.read()
            if value['revision'] != current['revision']:
                raise GraphConflict('研究图谱已被其他客户端更新，请重新读取后再修改')
            data = {**value, 'revision': current['revision'] + 1}
            if 'comparisons' not in data and 'comparisons' in current:
                data['comparisons'] = current['comparisons']
            if 'history_archive_version' in current:
                data['history_archive_version'] = current['history_archive_version']
            else:
                data.pop('history_archive_version', None)
            self._write(data)
            return data

    def _write(self, data):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=self.path.parent, delete=False) as handle:
            temp = Path(handle.name)
            try:
                json.dump(data, handle, ensure_ascii=False, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
            except BaseException:
                temp.unlink(missing_ok=True)
                raise
        try:
            os.replace(temp, self.path)
        finally:
            temp.unlink(missing_ok=True)


def training_notes_view(value, graph, device, benchmark=None):
    """Project the shared experiment annotation into read-only training responses.

    Preserve launch-time notes and never mutate the manager's live objects.
    Exact device/run/arm matching prevents cross-experiment note leakage.
    """
    styles = {}
    for style in graph.get('styles', []):
        try:
            key = tuple(json.loads(style['record']))
            if len(key) == 4 and key[0] == 'train' and (style.get('note_set') is True or style.get('note')):
                styles[(style['scope'], key)] = style['note']
        except (ValueError, TypeError, KeyError):
            continue

    def annotate(job):
        if not isinstance(job, dict):
            return job
        scope = job.get('benchmark') or benchmark or 'b1k'
        run, arm = job.get('run'), job.get('arm')
        if not isinstance(run, str) or not isinstance(arm, str):
            return job
        key = (scope, ('train', device, run, arm))
        if key not in styles:
            return job
        return dict(job, experiment_note=styles[key])

    if isinstance(value, list):
        return [annotate(job) for job in value]
    if not isinstance(value, dict):
        return value
    result = dict(value)
    if isinstance(value.get('jobs'), list):
        result['jobs'] = [annotate(job) for job in value['jobs']]
    if isinstance(value.get('job'), dict):
        result['job'] = annotate(value['job'])
    return result
