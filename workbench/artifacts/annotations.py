"""Persistent, benchmark-scoped annotation storage for Workbench artifacts."""

from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import threading


FIELDS = {'notes': 2000, 'stage': 120, 'cause': 120, 'reason': 500}


class AnnotationStore:
    """Store structured human annotations without changing benchmark results."""

    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.RLock()

    def _read(self):
        if not self.path.is_file():
            return {}
        data = json.loads(self.path.read_text(encoding='utf-8'))
        if not isinstance(data, dict):
            raise ValueError('标注文件格式不正确')
        return data

    def read(self, benchmark, run, keys):
        with self.lock:
            rows = self._read().get(benchmark, {}).get(run, {})
            return {key: rows[key] for key in keys if key in rows}

    def save(self, benchmark, run, keys, episode, value):
        if episode not in keys:
            raise ValueError('回合不存在或尚未结束')
        if not isinstance(value, dict) or set(value) != set(FIELDS):
            raise ValueError('标注字段不正确')
        for field, limit in FIELDS.items():
            if not isinstance(value[field], str) or len(value[field]) > limit:
                raise ValueError('标注字段长度不正确')
        with self.lock:
            data = self._read()
            rows = data.setdefault(benchmark, {}).setdefault(run, {})
            record = {key: item.strip() for key, item in value.items()}
            record['updated_at'] = datetime.now(timezone.utc).isoformat()
            if any(record[key] for key in FIELDS):
                rows[episode] = record
            else:
                rows.pop(episode, None)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=self.path.parent,
                                             prefix='.annotations-', delete=False) as handle:
                temporary = Path(handle.name)
                try:
                    json.dump(data, handle, ensure_ascii=False, indent=2)
                    handle.close()
                    temporary.replace(self.path)
                finally:
                    temporary.unlink(missing_ok=True)
            return record
