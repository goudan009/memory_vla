"""Bounded file transport for prepared native parallel evaluation plans."""
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import tempfile


MAX_PARALLEL_SPECS_BYTES = 8 * 1024 * 1024
_NAME = re.compile(r"parallel-specs-([0-9a-f]{64})\.json")

NATIVE_RUNNER = Path("benchmarks/b1k2026/evaluation/runner.py")
LEGACY_NATIVE_RUNNER = Path("evaluation/scripts/run_v12_b1k2026.py")
_RUNNER_ALIASES = (NATIVE_RUNNER, LEGACY_NATIVE_RUNNER)


def native_runner_path(project):
    """New native launches use the implementation, not its old Python shim."""
    return Path(project) / NATIVE_RUNNER


def is_native_runner(argv, project=None):
    """Recognize legacy and canonical persisted native command identities."""
    if project is None:
        suffixes = tuple("/" + path.as_posix() for path in _RUNNER_ALIASES)
        return any(isinstance(arg, str) and arg.endswith(suffixes) for arg in argv[1:3])
    allowed = {str(Path(project) / alias) for alias in _RUNNER_ALIASES}
    return any(arg in allowed for arg in argv[1:3])


def _matches_prepared_runner(prepared, registered):
    prepared, registered = Path(prepared), Path(registered)
    if prepared == registered:
        return True
    # The launcher accepts only aliases in the same registered checkout.
    # Custom test/extension runner paths still require an exact match.
    for alias in _RUNNER_ALIASES:
        width = len(alias.parts)
        if len(registered.parts) > width and registered.parts[-width:] == alias.parts:
            root = registered.parents[width - 1]
            return prepared in {root / sibling for sibling in _RUNNER_ALIASES}
    return False


def materialize_parallel_specs(argv, output, runner):
    """Copy a prepared argv, replacing only the native runner's inline list.

    Called at real launch, after the Workbench checks the output reservation.
    Preview/preparation must not call this function.
    """
    argv = list(argv)
    if len(argv) < 5 or argv[1] != "-u" or not _matches_prepared_runner(argv[2], runner):
        return argv
    # The manager controls this flag/value stream; inspect flags only.
    args = argv[3:]
    flags = args[::2]
    if "--parallel-specs" not in flags:
        return argv
    if len(args) % 2 or flags.count("--parallel-specs") != 1 or "--parallel-specs-file" in flags:
        raise ValueError("invalid native parallel evaluator arguments")
    i = 3 + 2 * flags.index("--parallel-specs")
    raw = argv[i + 1].encode("utf-8")
    if not raw or len(raw) > MAX_PARALLEL_SPECS_BYTES:
        raise ValueError("native parallel specs exceed the file transport limit")
    folder = Path(output).resolve(strict=True)
    output_index = 3 + 2 * flags.index("--output")
    if Path(argv[output_index + 1]).resolve(strict=True) != folder:
        raise ValueError("native parallel evaluator output does not match reservation")
    digest = hashlib.sha256(raw).hexdigest()
    target = folder / ("parallel-specs-" + digest + ".json")
    fd, temporary = tempfile.mkstemp(prefix=".parallel-specs-", dir=folder)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
        os.replace(temporary, target)
    finally:
        Path(temporary).unlink(missing_ok=True)
    argv[i:i + 2] = ["--parallel-specs-file", str(target)]
    return argv


def read_parallel_specs_file(path, output):
    """Read only the bounded, digest-named regular file in this job output."""
    path = Path(path)
    match = _NAME.fullmatch(path.name)
    if not match or path.parent.resolve() != Path(output).resolve():
        raise ValueError("native parallel specs file is outside the job output")
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= MAX_PARALLEL_SPECS_BYTES:
                raise ValueError("native parallel specs file is not a bounded regular file")
            raw = stream.read(MAX_PARALLEL_SPECS_BYTES + 1)
    except OSError as error:
        raise ValueError("unable to open native parallel specs file") from error
    if len(raw) > MAX_PARALLEL_SPECS_BYTES or hashlib.sha256(raw).hexdigest() != match[1]:
        raise ValueError("native parallel specs file digest does not match")
    specs = json.loads(raw.decode("utf-8"))
    if not isinstance(specs, list) or not specs:
        raise ValueError("native parallel specs file must contain a nonempty list")
    return specs
