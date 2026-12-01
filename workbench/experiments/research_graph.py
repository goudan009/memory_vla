"""Research graph metadata only; no mutation of training or checkpoint records."""
import json
import os
import tempfile
import threading
from pathlib import Path


class GraphConflict(ValueError):
    pass


class ResearchGraph:
    def __init__(self, path, defaults=None):
        self.path = Path(path)
        self.defaults = Path(defaults) if defaults else None
        self.lock = threading.RLock()

    def read(self):
        with self.lock:
            try:
                value = json.loads(self.path.read_text(encoding='utf-8'))
            except FileNotFoundError:
                value = {'revision': 0, 'items': [], 'links': [], 'styles': []}
            if (self.defaults and self.defaults.is_file() and value == {'revision': 0, 'items': [], 'links': [], 'styles': []}):
                value = json.loads(self.defaults.read_text(encoding='utf-8'))
            self.validate(value)
            return value

    @staticmethod
    def validate(value):
        if not isinstance(value, dict) or set(value) != {'revision', 'items', 'links', 'styles'}:
            raise ValueError('图谱格式不正确')
        if type(value['revision']) is not int or value['revision'] < 0:
            raise ValueError('图谱版本不正确')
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
            if (not scope(link['scope']) or not record(link['record']) or json.loads(link['record'])[0] not in ('train','checkpoint','unlinked','engineering_run')
                    or not isinstance(p, str) or p not in items or items[p]['kind'] != 'scheme' or items[p]['scope'] != link['scope']):
                raise ValueError('实验归属不正确')
            key = (link['scope'], link['record'])
            if key in seen:
                raise ValueError('同一实验不能重复归类')
            seen.add(key)
        seen = set()
        for style in value['styles']:
            if (not isinstance(style, dict) or set(style) != {'scope','record','color','note'}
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
            return data
