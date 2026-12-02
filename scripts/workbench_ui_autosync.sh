#!/usr/bin/env bash
# Keep the installed timer entrypoint stable. The Python policy owns the shared Git lock.
set -euo pipefail
repo="${1:-/nvme3/projects/memory_vla}"
exec /usr/bin/python3 "$repo/scripts/workbench_git_sync.py" "$repo"
