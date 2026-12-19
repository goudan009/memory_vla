"""Temporary read-only repo inspection helper for isolated CPU sandbox."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re


def _truncate_utf8(text: str, limit: int = 15800) -> str:
    data = text.encode("utf-8")
    if len(data) <= limit:
        return text
    return data[:limit].decode("utf-8", errors="ignore") + "\n...[TRUNCATED]"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--specs", nargs="+", required=True)
    args = parser.parse_args()

    out_dir = Path(os.environ["MEMORY_VLA_RESULT_DIR"])
    source = Path("/source").resolve()

    for idx, spec in enumerate(args.specs[:4]):
        if spec.startswith("grep:"):
            _, rel, pat = spec.split(":", 2)
            target = (source / rel).resolve()
            if not str(target).startswith(str(source) + "/") or not target.is_file():
                body = f"ERROR invalid path: {rel}"
            else:
                lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
                rx = re.compile(pat)
                hits = [i for i, line in enumerate(lines, 1) if rx.search(line)]
                parts = [f"=== GREP {rel} /{pat}/ ({len(hits)} hits, {len(lines)} lines) ==="]
                shown: set[int] = set()
                for h in hits[:120]:
                    lo = max(1, h - 2)
                    hi = min(len(lines), h + 2)
                    if shown and lo > max(shown) + 1:
                        parts.append("---")
                    for i in range(lo, hi + 1):
                        if i not in shown:
                            mark = "*" if i == h else " "
                            parts.append(f"{i}{mark}: {lines[i - 1]}")
                            shown.add(i)
                body = _truncate_utf8("\n".join(parts))
        else:
            rel, s_str, e_str = spec.rsplit(":", 2)
            target = (source / rel).resolve()
            if not str(target).startswith(str(source) + "/") or not target.is_file():
                body = f"ERROR invalid path: {rel}"
            else:
                lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
                s = max(1, int(s_str))
                e = min(len(lines), int(e_str))
                parts = [f"=== SLICE {rel} ({s}-{e}/{len(lines)}, {target.stat().st_size}B) ==="]
                for i in range(s, e + 1):
                    parts.append(f"{i}: {lines[i - 1]}")
                body = _truncate_utf8("\n".join(parts))
        (out_dir / f"f{idx}.txt").write_text(body, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
