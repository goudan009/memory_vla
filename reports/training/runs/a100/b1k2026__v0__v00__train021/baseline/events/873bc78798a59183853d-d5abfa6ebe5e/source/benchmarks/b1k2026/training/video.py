"""Bound native torchcodec decoder concurrency without changing decoded frames."""


def decode_threads(request):
    threads = request.get('video_decode_threads', 0)
    if type(threads) is not int or threads not in (0, 1, 2, 4, 8):
        raise ValueError('video_decode_threads must be 0 (native auto), 1, 2, 4 or 8')
    return threads


def _open_decoder(path, threads):
    from gr00t.utils.video_utils import _lazy_import_torchcodec
    return _lazy_import_torchcodec().decoders.VideoDecoder(
        path, device='cpu', dimension_order='NHWC', num_ffmpeg_threads=threads)


class ThreadLimitedVideoReaderPool:
    """Keep the native process-local LRU and frame API; bound decoder threads.

    Pinned upstream hard-codes num_ffmpeg_threads=0 rather than forwarding
    video_backend_kwargs. This adapter supplies only that missing control.
    The wrapper and native cache remain spawn-pickleable and child-local.
    """
    def __init__(self, native_pool, threads):
        self.pool, self.threads = native_pool, threads

    def clear(self):
        self.pool.clear()

    def get_frames_by_indices(self, video_path, indices):
        if self.pool.video_backend != 'torchcodec':
            return self.pool.get_frames_by_indices(video_path, indices)
        readers = self.pool._readers
        reader = readers.get(video_path)
        if reader is None:
            reader = _open_decoder(video_path, self.threads)
            readers[video_path] = reader
            while len(readers) > self.pool.max_size:
                readers.popitem(last=False)
        else:
            readers.move_to_end(video_path)
        return reader.get_frames_at(indices=indices).data.numpy()
