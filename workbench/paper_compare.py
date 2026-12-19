"""Conservative, bounded comparison of two already verified Markdown snapshots."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from difflib import SequenceMatcher
import re
import unicodedata

MAX_LINES = 8000
MAX_BLOCKS = 650
MAX_SECTIONS = 180
MAX_ROWS = 100
MAX_EXCERPT = 1600

_HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)\s*#*\s*$")
_FENCE = re.compile(r"^ {0,3}(\x60{3,}|~{3,})")
_LIST = re.compile(r"^\s*(?:[-*+]\s+|\d{1,3}[.)]\s+)")
_CONVENTIONAL_TRANSLATION = re.compile(
    r"\s*\((?:introduction|related work|experiments?|results and discussion|"
    r"method|methods|conclusion|references|problem formulation)\)$", re.I)
_TABLE_RULE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$")
_NUMBER = r"(?:\d{1,3}(?:,\d{3})+|\d{1,14})(?:\.\d{1,10})?(?:[eE][+-]?\d{1,2})?"
_MEASURE = re.compile(
    r"(?<![A-Za-z\d_.])(?P<value>[+\-−]?" + _NUMBER + r")\s*(?P<unit>"
    r"个百分点|万步|毫秒|毫米|厘米|微米|千克|秒|小时|分钟|回合|到位率点|帧|步|"
    r"(?:mm|cm|km|ms|min|hrs?|kg|kHz|Hz|rad|deg|fps|ticks?|pp|m|s|h|g)(?![A-Za-z\d_])|"
    r"μm|µm|°|\\?%)(?![0-9])"
)
_RATIO = re.compile(r"(?<![A-Za-z\d_.])(\d{1,8})\s*/\s*(\d{1,8})(?![A-Za-z\d_./])")
_ANY_NUMBER = re.compile(r"(?<!\d)[+\-−]?\d+(?:\.\d+)?")
_SCALE = {
    "mm": ("length", ".001"), "毫米": ("length", ".001"),
    "cm": ("length", ".01"), "厘米": ("length", ".01"),
    "m": ("length", "1"), "km": ("length", "1000"),
    "μm": ("length", ".000001"), "µm": ("length", ".000001"), "微米": ("length", ".000001"),
    "ms": ("time", ".001"), "毫秒": ("time", ".001"), "s": ("time", "1"), "秒": ("time", "1"),
    "min": ("time", "60"), "分钟": ("time", "60"), "h": ("time", "3600"),
    "hr": ("time", "3600"), "hrs": ("time", "3600"), "小时": ("time", "3600"),
    "kg": ("mass", "1"), "千克": ("mass", "1"), "g": ("mass", ".001"),
    "Hz": ("frequency", "1"), "kHz": ("frequency", "1000"), "fps": ("fps", "1"),
    # Angles are recognized but radian ↔ degree conversion is intentionally not inferred.
    "rad": ("angle_rad", "1"), "deg": ("angle_deg", "1"), "°": ("angle_deg", "1"),
    "%": ("percent", "1"), "pp": ("pp", "1"), "个百分点": ("pp", "1"),
    "步": ("steps", "1"), "万步": ("steps", "10000"), "帧": ("frames", "1"),
    "回合": ("episodes", "1"), "tick": ("ticks", "1"), "ticks": ("ticks", "1"),
}


def _clean(value):
    return " ".join(unicodedata.normalize("NFKC", value).strip().split())


@dataclass(frozen=True)
class Block:
    text: str
    kind: str = "text"
    context: tuple = ()


@dataclass
class Section:
    path: tuple[str, ...]
    blocks: list[Block]
    alignment_path: tuple[str, ...] = ()

    @property
    def key(self):
        return tuple(_CONVENTIONAL_TRANSLATION.sub("", _clean(h)).casefold()
                     for h in self.alignment_path or self.path)

    @property
    def title(self):
        return self.path[-1] if self.path else "卷首"


def _parse(text):
    lines = text.splitlines()
    truncated = len(lines) > MAX_LINES
    lines = lines[:MAX_LINES]
    sections = [Section((), [])]
    hierarchy = []
    paragraph = []
    count = 0

    def push(text, kind="text", context=()):
        nonlocal count, truncated
        if not text:
            return
        if count >= MAX_BLOCKS or len(sections) > MAX_SECTIONS:
            truncated = True
            return
        sections[-1].blocks.append(Block(text, kind, context))
        count += 1

    def flush():
        if paragraph:
            push("\n".join(paragraph))
            paragraph.clear()

    i = 0
    while i < len(lines):
        line = lines[i]
        fence = _FENCE.match(line)
        if fence or line.strip() == "$$":
            flush()
            start = i
            delim = fence.group(1) if fence else "$$"
            i += 1
            while i < len(lines):
                close = lines[i].strip()
                i += 1
                if close == "$$" and delim == "$$":
                    break
                if delim != "$$" and len(close) >= len(delim) and close and set(close) == {delim[0]}:
                    break
            push("\n".join(lines[start:i]), "verbatim")
            continue
        head = _HEADING.match(line)
        if head:
            flush()
            level, title = len(head.group(1)), head.group(2).strip()
            hierarchy = [(n, s) for n, s in hierarchy if n < level] + [(level, title)]
            if len(sections) >= MAX_SECTIONS:
                truncated = True
                break
            literal = tuple(s for _, s in hierarchy)
            # The bilingual H1 manuscript title can change while the Abstract
            # and numbered chapters remain meaningfully identifiable.
            scoped = tuple(s for n, s in hierarchy if n > 1) or literal
            sections.append(Section(scoped, [], scoped))
            i += 1
            continue
        if "|" in line and i + 1 < len(lines) and _TABLE_RULE.fullmatch(lines[i + 1]):
            flush()
            header = _clean(line)
            push("\n".join(lines[i:i + 2]), "table_header")
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|") and lines[i].count("|") >= 2:
                row = lines[i]
                first = _clean(row.strip().split("|", 2)[1])
                push(row, "table_row", (header, first))
                i += 1
            continue
        if _LIST.match(line):
            flush()
            paragraph.append(line)
        elif line.strip():
            paragraph.append(line)
        else:
            flush()
        i += 1
    flush()
    return [s for s in sections if s.path or s.blocks], truncated


def _masked(text):
    """Mask only explicit quantities, keeping all surrounding text and order."""
    replacements = []
    measure_spans = []
    for m in _MEASURE.finditer(text):
        unit = m.group("unit").lstrip("\\")
        scale = _SCALE.get(unit)
        if not scale:
            continue
        try:
            value = Decimal(m.group("value").replace("−", "-").replace(",", "")) * Decimal(scale[1])
        except InvalidOperation:
            continue
        measure_spans.append(m.span())
        replacements.append((m.start(), m.end(), scale[0], value, unit))
    for m in _RATIO.finditer(text):
        if any(a < m.end() and m.start() < b for a, b in measure_spans):
            continue
        denom = int(m.group(2))
        if denom > 0:
            replacements.append((m.start(), m.end(), "ratio", (int(m.group(1)), denom), "同分母比值"))
    fragments, terms, end = [], [], 0
    for a, b, dim, value, unit in sorted(replacements):
        if a < end:
            continue
        fragments.extend((text[end:a], " ‹quantity› "))
        terms.append((dim, value, unit, _clean(text[a:b])))
        end = b
    fragments.append(text[end:])
    return _clean("".join(fragments)), terms


def _metric_changes(before, after):
    """No number-only alignment, inferred roles or false conversions."""
    if before.kind in ("verbatim", "heading") or after.kind in ("verbatim", "heading"):
        return "none", []
    old_mask, old = _masked(before.text)
    new_mask, new = _masked(after.text)
    changed_literals = _ANY_NUMBER.findall(before.text) != _ANY_NUMBER.findall(after.text)
    if not old and not new:
        return ("ambiguous" if changed_literals else "none"), []
    old_literals = [t[3] for t in old]
    new_literals = [t[3] for t in new]
    if old_mask != new_mask or len(old) != len(new):
        return ("ambiguous" if changed_literals or old_literals != new_literals else "none"), []
    # A naked pair of numbers never establishes what was measured.
    label = old_mask.replace("‹quantity›", "")
    if before.kind != "table_row" and sum(char.isalpha() for char in label) < 3:
        return ("ambiguous" if changed_literals or old_literals != new_literals else "none"), []
    changes = []
    for (a_dim, a_val, a_unit, a_display), (b_dim, b_val, b_unit, b_display) in zip(old, new):
        if a_dim != b_dim or (a_dim == "ratio" and a_val[1] != b_val[1]):
            return "ambiguous", []
        if a_val != b_val:
            changes.append(dict(before=a_display, after=b_display,
                                unit=a_unit if a_unit == b_unit else f"{a_unit} / {b_unit}"))
    return ("aligned" if changes else "none"), changes


def _signature(block):
    if block.kind == "table_row" and block.context[1]:
        return ("table", *block.context)
    if block.kind != "text" or len(block.text) > MAX_EXCERPT:
        return None
    masked, values = _masked(block.text)
    if values and sum(c.isalpha() for c in masked.replace("‹quantity›", "")) >= 3:
        return ("meaning", masked)
    return None


def _aligned(a, b):
    if a.kind != b.kind or a.context != b.context or a.kind == "verbatim":
        return False
    if _signature(a) is not None and _signature(a) == _signature(b):
        return True
    x, y = _clean(a.text)[:MAX_EXCERPT], _clean(b.text)[:MAX_EXCERPT]
    if min(len(x), len(y)) < 14:
        return False
    return min(SequenceMatcher(None, x, y).ratio(), SequenceMatcher(None, y, x).ratio()) >= 0.7


def _row(state, section, before=None, after=None, i=None, j=None):
    old = before.text if before else ""
    new = after.text if after else ""
    if state == "changed" and max(len(old), len(new)) <= MAX_EXCERPT:
        metric_state, metrics = _metric_changes(before, after)
    elif state == "changed":
        # Never show a numeric extraction without its full compared context.
        metric_state, metrics = "ambiguous", []
    elif state == "ambiguous":
        x, y = old[:MAX_EXCERPT], new[:MAX_EXCERPT]
        measures_changed = _masked(x)[1] != _masked(y)[1]
        literals_changed = _ANY_NUMBER.findall(x) != _ANY_NUMBER.findall(y)
        metric_state, metrics = ("ambiguous" if measures_changed or literals_changed else "none"), []
    else:
        metric_state, metrics = "none", []
    return dict(state=state, section=section.title, section_path=list(section.path),
                before_index=(i + 1 if i is not None else None),
                after_index=(j + 1 if j is not None else None),
                before=old[:MAX_EXCERPT], after=new[:MAX_EXCERPT],
                partial_excerpt=len(old) > MAX_EXCERPT or len(new) > MAX_EXCERPT,
                numeric_state=metric_state, numeric=metrics)


def _matched_section(left, right):
    rows, unchanged = [], 0
    a, b = left.blocks, right.blocks
    searches, targets = (Counter(_signature(block) for block in side) for side in (a, b))
    for tag, i0, i1, j0, j1 in SequenceMatcher(None, a, b).get_opcodes():
        if tag == "equal":
            unchanged += i1 - i0
            continue
        if tag == "replace" and i1 - i0 == j1 - j0 == 1:
            aa, bb = _signature(a[i0]), _signature(b[j0])
            repeated = (aa is not None and searches[aa] > 1) or (bb is not None and targets[bb] > 1)
            rows.append(_row("changed" if not repeated and _aligned(a[i0], b[j0]) else "ambiguous",
                             right, a[i0], b[j0], i0, j0))
            continue
        unique = {_signature(b[j]): j for j in range(j0, j1)
                  if _signature(b[j]) and targets[_signature(b[j])] == 1}
        used, remaining_before = set(), []
        for i in range(i0, i1):
            signature = _signature(a[i])
            j = unique.get(signature) if signature and searches[signature] == 1 else None
            if j is not None:
                rows.append(_row("changed", right, a[i], b[j], i, j))
                used.add(j)
            else:
                remaining_before.append(i)
        remaining_after = [j for j in range(j0, j1) if j not in used]
        nearby = min(len(remaining_before), len(remaining_after))
        for i, j in zip(remaining_before[:nearby], remaining_after[:nearby]):
            # Adjacent unmatched rewrite fragments may be read side-by-side,
            # but have no certified paragraph or numeric correspondence.
            rows.append(_row("ambiguous", right, a[i], b[j], i, j))
        rows.extend(_row("removed", right, before=a[i], i=i) for i in remaining_before[nearby:])
        rows.extend(_row("added", right, after=b[j], j=j) for j in remaining_after[nearby:])
    return rows, unchanged


def compare_markdown(before, after, offset=0):
    """No file access: caller must supply two verified immutable texts."""
    left, old_partial = _parse(before)
    right, new_partial = _parse(after)
    sides = []
    for documents in (left, right):
        all_sections = {}
        for section in documents:
            all_sections.setdefault(section.key, []).append(section)
        sides.append(all_sections)
    old, new = sides
    all_rows, sections = [], []
    for key in dict.fromkeys([*new, *old]):
        a, b = old.get(key, []), new.get(key, [])
        display = (b or a)[0]
        x, y = sum(len(s.blocks) for s in a), sum(len(s.blocks) for s in b)
        unchanged = 0
        if len(a) > 1 or len(b) > 1:
            state = "ambiguous"
            rows = [_row("ambiguous", s, before=t, i=i) for s in a for i, t in enumerate(s.blocks)]
            rows += [_row("ambiguous", s, after=t, j=j) for s in b for j, t in enumerate(s.blocks)]
        elif a and b:
            rows, unchanged = _matched_section(a[0], b[0])
            if a[0].title != b[0].title:
                rows.insert(0, _row("changed", display, Block(a[0].title, "heading"),
                                   Block(b[0].title, "heading")))
            state = "changed" if rows else "unchanged"
        elif b:
            state = "added"
            rows = [_row("added", display, after=t, j=j) for j, t in enumerate(display.blocks)]
            if not rows:
                rows = [_row("added", display, after=Block(display.title, "heading"))]
        else:
            state = "removed"
            rows = [_row("removed", display, before=t, i=i) for i, t in enumerate(display.blocks)]
            if not rows:
                rows = [_row("removed", display, before=Block(display.title, "heading"))]
        all_rows.extend(rows)
        sections.append(dict(title=display.title, path=list(display.path), state=state,
                             before_count=x, after_count=y, unchanged=unchanged))
    counts = Counter(r["state"] for r in all_rows)
    summary = {k: counts[k] for k in ("added", "removed", "changed")}
    summary["ambiguous"] = sum(r["state"] == "ambiguous" or r["numeric_state"] == "ambiguous"
                               for r in all_rows)
    # Keep numeric-bearing / same-section rewrites visible even if a wholesale
    # rewrite has many new or removed chapters.
    priority = sorted(range(len(all_rows)), key=lambda i: (
        0 if all_rows[i]["numeric_state"] == "aligned" else
        1 if all_rows[i]["state"] in ("changed", "ambiguous") else 2, i))
    keep = set(priority[offset:offset + MAX_ROWS])
    next_offset = offset + len(keep)
    remaining = max(0, len(all_rows) - next_offset)
    summary.update(omitted=remaining, row_count=len(all_rows), source_truncated=old_partial or new_partial)
    return dict(summary=summary, sections=sections, offset=offset,
                next_offset=next_offset if remaining else None,
                rows=[r for i, r in enumerate(all_rows) if i in keep])
