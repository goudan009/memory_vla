"""Temporary read-only repo inspection helper for isolated CPU sandbox."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cmd", choices=["env", "slice", "search", "lines"], required=True)
    parser.add_argument("--path", default="")
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--end", type=int, default=200)
    parser.add_argument("--pattern", default="")
    parser.add_argument("--ctx", type=int, default=3)
    args = parser.parse_args()

    out_dir = Path(os.environ["MEMORY_VLA_RESULT_DIR"])
    source = Path("/source").resolve()
    info: dict = {"cmd": args.cmd}

    if args.cmd == "env":
        data = {
            "python": shutil.which("python3"),
            "node": shutil.which("node"),
            "firefox": shutil.which("firefox"),
            "pytest": shutil.which("pytest"),
            "cwd": os.getcwd(),
            "entries": sorted(p.name for p in source.iterdir())[:50],
        }
        print(json.dumps(data, ensure_ascii=False, indent=2))
        info.update(data)
    else:
        target = (source / args.path).resolve()
        if not str(target).startswith(str(source) + "/") or not target.is_file():
            raise SystemExit(f"invalid path: {args.path}")
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        info["path"] = args.path
        info["total_lines"] = len(lines)
        info["bytes"] = target.stat().st_size

        if args.cmd == "lines":
            print(json.dumps(info, ensure_ascii=False))
        elif args.cmd == "slice":
            s = max(1, args.start)
            e = min(len(lines), args.end)
            print(f"=== {args.path} ({s}-{e}/{len(lines)}) ===")
            for i in range(s, e + 1):
                print(f"{i}: {lines[i - 1]}")
            info["start"] = s
            info["end"] = e
        elif args.cmd == "search":
            rx = re.compile(args.pattern)
            hits = [i for i, line in enumerate(lines, 1) if rx.search(line)]
            print(f"=== SEARCH {args.path} /{args.pattern}/ ({len(hits)} hits, {len(lines)} lines) ===")
            shown: set[int] = set()
            for h in hits[:80]:
                lo = max(1, h - args.ctx)
                hi = min(len(lines), h + args.ctx)
                if shown and lo > max(shown) + 1:
                    print("---")
                for i in range(lo, hi + 1):
                    if i not in shown:
                        mark = "*" if i == h else " "
                        print(f"{i}{mark}: {lines[i - 1]}")
                        shown.add(i)
            info["hit_count"] = len(hits)
            info["hit_lines"] = hits[:120]

    (out_dir / "out.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
