#!/usr/bin/env bash
# Opt-in UI-only fast-forward. Never reset, stash, rebase, or restart a service.
set -euo pipefail
repo="${1:-/nvme3/projects/memory_vla}"
cd "$repo"
git rev-parse --is-inside-work-tree >/dev/null
# A second timer invocation must not race the previous one.
lock="$(git rev-parse --absolute-git-dir)/workbench-ui-autosync.lock"
exec 9>"$lock"
flock -n 9 || { echo "SKIP: another UI sync is active"; exit 0; }
skip(){ printf 'SKIP: %s\n' "$*"; exit 0; }
[[ "$(git symbolic-ref --quiet --short HEAD || true)" == main ]] || skip "checkout is not main"
[[ -z "$(git status --porcelain --untracked-files=normal)" ]] || skip "local changes exist; manual reconciliation required"
# The existing training evidence archiver may publish independently.
# Fetch only; a diverged checkout is never rewritten.
git fetch --no-tags origin main
current="$(git rev-parse HEAD)"
target="$(git rev-parse FETCH_HEAD)"
[[ "$current" != "$target" ]] || { echo "UP TO DATE: ${current:0:12}"; exit 0; }
git merge-base --is-ancestor "$current" "$target" || skip "main is ahead locally or diverged"
# Only the canonical browser assets, legacy copies from the UI migration,
# dedicated UI tests, this opt-in timer, and existing evidence archives.
# Other Python/backend/model/data changes must be reconciled manually.
while IFS= read -r -d '' file; do
  case "$file" in
    workbench/ui/__init__.py) skip "Python package change: $file" ;;
    workbench/ui/*.html|workbench/ui/*.js|workbench/ui/*.css|workbench/ui/*.png|workbench/ui/*.webmanifest|\
    train/dashboard.html|train/dashboard.js|\
    evaluation/scripts/benchmark_workbench.js|evaluation/scripts/workbench_adapters.js|\
    tests/workbench_layout_browser.cjs|tests/workbench_adapters.cjs|\
    reports/training/*|\
    scripts/workbench_ui_autosync.sh|scripts/systemd/memory-vla-workbench-ui-sync.service|scripts/systemd/memory-vla-workbench-ui-sync.timer) ;;
    *) skip "non-UI change: $file" ;;
  esac
done < <(git diff --name-only -z "$current" "$target")
[[ "$(git rev-parse HEAD)" == "$current" ]] || skip "HEAD changed during fetch"
[[ -z "$(git status --porcelain --untracked-files=normal)" ]] || skip "local changes appeared during fetch"
git merge --ff-only "$target"
echo "UI UPDATED: ${current:0:12} -> ${target:0:12}; refresh the browser. No service restarted."
