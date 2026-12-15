"""Restore archived HTML previews byte-for-byte, with SHA-256 verification.

Usage: python workbench/artifacts/template_previews/restore.py
The original full HTML files are emitted alongside this script. For the three
large previews, concatenate the numbered parts in order, not in arbitrary order.
These are visual reference prototypes, not the production rendering API.
"""
from pathlib import Path
import hashlib

ROOT = Path(__file__).resolve().parent
ARCHIVE = {
    "02_V2": (0, "3b417ee56c6092ef36622878ce7ba9099db9386830e273aa79ad178be54e847e"),
    "03_V4": (0, "40e1b3913980d2688ca4a3e1772429545860473bfd0748e56c2d69e9f8caa336"),
    "04A_V6": (4, "0803c486a7ec127646f23098711b47cd54a5b3baee245756ba289e8f1bcb7b71"),
    "04B_V6": (0, "2f67ab217e0f0ddeb46a32bfcc297e9ba35149daac9e5d8305f5177c8b7a9e8f"),
    "05_V4": (0, "ee0cd99ac2f8c4078451ac5da6f6c54b7140eeb5f9bd947864834fb019ed6bb1"),
    "06_V4": (0, "a5277064651800f5f887be28f08cf24304ca9d4d76e3fd3b89f3d3aa541698be"),
    "07_V5": (5, "f4dd14610df2c3c92f0488b0e74a4d424bdde74f22e09387e152e665811bf1de"),
    "08_V2": (5, "2df262c005eb5d678e9d25bb33f37ae1b72e8c805b035b187a103fbfe0f4cb80"),
}

def restore():
    for name, (count, expected) in ARCHIVE.items():
        target = ROOT / (name + ".html")
        data = (b"".join((ROOT / f"{name}.html.part{i:02d}").read_bytes()
                         for i in range(1, count + 1))
                if count else target.read_bytes())
        actual = hashlib.sha256(data).hexdigest()
        if actual != expected:
            raise ValueError(f"{name}: SHA-256 mismatch: {actual}")
        if count:
            target.write_bytes(data)
        print(f"OK {target.name} ({len(data):,} bytes)")

if __name__ == "__main__":
    restore()
