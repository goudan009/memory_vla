"""Free-form notes on a recorded episode, independent from human scoring."""
import json
import hashlib
from datetime import datetime, timezone
from pathlib import Path
import tempfile

import human_review


def _path(run, episode_index, identity=None):
    name = (hashlib.sha256(identity['key'].encode()).hexdigest() if identity and not identity['key'].startswith('episode:')
            else f'episode_{episode_index}')
    return Path(run)/'episode_notes'/f'{name}.json'


def read(run, episode_index, identity=None):
    path = _path(run,episode_index,identity)
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else None


def save(run, episode_index, notes, identity=None):
    identity = identity or human_review.target(Path(run), episode_index=episode_index)
    if not isinstance(notes, str) or len(notes) > 2000:
        raise ValueError('回合备注最多 2000 个字符')
    record = dict(**identity, notes=notes.strip(), updated_at=datetime.now(timezone.utc).isoformat())
    folder = Path(run)/'episode_notes'
    folder.mkdir(exist_ok=True)
    path = _path(run,episode_index,identity)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=folder,
                                     prefix='.', suffix='.pending', delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(record, handle, ensure_ascii=False, indent=2)
            handle.write('\n'); handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return record
