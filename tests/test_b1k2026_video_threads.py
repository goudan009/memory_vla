from collections import OrderedDict
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.b1k2026.training import video


def test_decoder_threads_keep_lru_indices_pixels_and_clear(monkeypatch):
    opened = []
    def decoder(path, threads):
        opened.append((path, threads))
        return SimpleNamespace(get_frames_at=lambda *, indices: SimpleNamespace(
            data=SimpleNamespace(numpy=lambda: np.array(indices))))
    monkeypatch.setattr(video, '_open_decoder', decoder)
    readers = OrderedDict()
    native = SimpleNamespace(video_backend='torchcodec', _readers=readers, max_size=2, clear=readers.clear)
    pool = video.ThreadLimitedVideoReaderPool(native, 1)
    indices = [8, 0, 8, 24]
    assert pool.get_frames_by_indices('a', indices).tolist() == indices
    pool.get_frames_by_indices('b', indices)
    pool.get_frames_by_indices('a', indices)
    pool.get_frames_by_indices('c', indices)
    assert list(readers) == ['a', 'c']
    assert opened == [('a', 1), ('b', 1), ('c', 1)]
    pool.clear()
    assert not readers
    pool.get_frames_by_indices('a', indices)
    assert opened[-1] == ('a', 1) and len(opened) == 4


def test_native_default_and_recipe_identity():
    from benchmarks.b1k2026.training.config import fingerprint
    request = dict(seed=42)
    assert video.decode_threads(request) == 0 and request == dict(seed=42)
    plan = dict(request=request,data_manifest_sha256='d',source_revision='s',adapter_source_sha256={})
    assert fingerprint(plan) != fingerprint(dict(plan,request=dict(request,video_decode_threads=1)))


@pytest.mark.parametrize('value', [True, -1, 3, '1', None])
def test_decoder_thread_count_is_explicit(value):
    with pytest.raises(ValueError, match='video_decode_threads'):
        video.decode_threads(dict(video_decode_threads=value))
