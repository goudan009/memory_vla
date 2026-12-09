"""Resolve a local immutable HF snapshot without hub metadata requests."""
import os
from pathlib import Path


def local_processor_source(model_name, loading_kwargs):
    """Keep the original native processor, tokenizer, and image parameters.

    In offline mode resolve the exact requested revision using HF's local cache
    resolver. Do not choose an arbitrary cached revision, download anything,
    substitute another tokenizer, or alter the serialized model_name.
    """
    loading = dict(loading_kwargs)
    if not (loading.get("local_files_only") or
            os.environ.get("HF_HUB_OFFLINE", "").upper() in ("1", "TRUE", "YES", "ON") or
            os.environ.get("TRANSFORMERS_OFFLINE", "").upper() in ("1", "TRUE", "YES", "ON")):
        return model_name, loading
    loading["local_files_only"] = True
    path = Path(model_name)
    if not path.is_dir():
        if path.is_absolute() or model_name.startswith("."):
            raise FileNotFoundError("missing explicit local processor: " + str(path))
        from huggingface_hub import snapshot_download
        path = Path(snapshot_download(repo_id=str(model_name),
            revision=loading.get("revision") or "main",
            cache_dir=loading.get("cache_dir"), local_files_only=True))
    if loading.get("subfolder"):
        path = path / loading.pop("subfolder")
    if not path.is_dir():
        raise FileNotFoundError("missing cached processor directory: " + str(path))
    # Pass the snapshot directory itself, NOT resolve() on its individual
    # files: HF uses symlinks to immutable blobs inside this directory.
    for name in ("revision", "cache_dir", "force_download", "token", "_commit_hash"):
        loading.pop(name, None)
    return str(path.absolute()), loading
