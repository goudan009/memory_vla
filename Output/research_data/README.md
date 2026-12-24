# MemoryVLA Research Data Snapshot

## Source and time

This directory contains a public, point-in-time export of three MemoryVLA
Workbench stores:

- `submission_receipts.sqlite3`: submission/training/evaluation receipts and
  associated evidence metadata.
- `manuscripts.sqlite3`: manuscript section revisions and review comments.
- `research_line_memory.sqlite3`: research-line memory records.

The snapshot batch timestamp is **2026-12-24 13:02 Asia/Shanghai**. Each
database was copied as a consistent SQLite snapshot and passed
`PRAGMA integrity_check` and `PRAGMA foreign_key_check` before publication.

## Files and SHA-256

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `submission_receipts.sqlite3` | 3,096,576 | `b5f26666c68203f5eeda9d54f2e5e600908969d255169650d1200e5315d4f7c2` |
| `manuscripts.sqlite3` | 90,112 | `a6b078cca89c2b30eb522864900d8b48f3223c9a8aed4ae5a7d23ea496d13f4a` |
| `research_line_memory.sqlite3` | 57,344 | `b234459e8ceb296967fb31d091630468532a150e5dacf704f8b35e56e1d36efe` |

## Tables and row counts

The three databases contain seven tables and 1,050 rows in total.

| Database | Table | Rows |
| --- | --- | ---: |
| `submission_receipts.sqlite3` | `workbench_evidence_objects_v1` | 455 |
| `submission_receipts.sqlite3` | `workbench_evidence_refs_v1` | 480 |
| `submission_receipts.sqlite3` | `workbench_resource_wait` | 0 |
| `submission_receipts.sqlite3` | `workbench_submissions` | 75 |
| `manuscripts.sqlite3` | `comment` | 21 |
| `manuscripts.sqlite3` | `revision` | 8 |
| `research_line_memory.sqlite3` | `memory` | 11 |

## Sanitization

The public copies remove authentication secrets, tokens, session credentials,
private account and contact details, private repository paths, local host
details, process identifiers, and network addresses. Receipt JSON and evidence
objects that contained such metadata were rewritten before export. After
rewriting, all 382 inline gzip evidence objects were decoded and checked against
their recorded SHA-256 and size. A final scan found no embedded private keys,
provider tokens, JWTs, email addresses, account values, known IP addresses, or
local repository paths.

The export preserves public research history and evidence digests. It does not
include control credentials or anything needed to operate the live Workbench.

## Query and download

Clone the public repository:

```sh
git clone https://github.com/goudan009/memory_vla.git
cd memory_vla/Output/research_data
```

The files can also be downloaded individually from:

```text
https://raw.githubusercontent.com/goudan009/memory_vla/main/Output/research_data/submission_receipts.sqlite3
https://raw.githubusercontent.com/goudan009/memory_vla/main/Output/research_data/manuscripts.sqlite3
https://raw.githubusercontent.com/goudan009/memory_vla/main/Output/research_data/research_line_memory.sqlite3
```

Open them with any SQLite 3 client, preferably in read-only mode. For example:

```sh
sqlite3 'file:submission_receipts.sqlite3?mode=ro'
```

Users may fork the repository or modify their own copies, including adding
analysis tables or views.

## `pinned_git` evidence limit

Of the 455 evidence objects, 382 contain inline gzip data and 73 use
`codec='pinned_git'`. The latter retain only SHA-256 and size metadata;
`inline_blob` is null. Their referenced bytes are not embedded in this export
and cannot be reconstructed from the GitHub files alone. A reader with access
to the corresponding source Git repository can resolve the recorded logical
path and verify the content against the retained digest and size. The public
snapshot does not grant access to that repository or any live system.

## Status boundary

These GitHub files are static research copies, not an online control database.
They are not produced by, authoritative for, or connected to the live MemoryVLA
Workbench. Queries against these files do not submit, pause, resume, cancel,
queue, train, infer, or evaluate any job. Editing a fork or other GitHub copy
does not modify the source stores.

## Compact analysis export

`research.sqlite3`, `manifest.json`, and the following three CSV files provide
a compact, sanitized snapshot for web-based AI analysis of real training and
evaluation results:

- `research.sqlite3`: normalized training, checkpoint, evaluation, stage,
  failure, and evidence-index records in SQLite format.
- `manifest.json`: source reconciliation, integrity results, table row counts,
  and export boundaries.
- `training_runs.csv`: one row per training run (39 rows).
- `evaluations.csv`: one row per evaluation (275 rows).
- `evaluation_stage_units.csv`: one row per evaluation stage unit (665 rows).

The CSV row counts match their corresponding SQLite tables. The principal
SQLite tables contain 39 training runs, 64 checkpoints, 275 evaluations, 665
evaluation stage units, 623 failure events, and 480 evidence references.

Missing values remain SQL `NULL` or empty CSV fields; they are not replaced by
zero, success, or failure. This analysis snapshot does not include model
weights, videos, HDF5/parquet observations or actions, full traces, or private
manuscript text. It is not sufficient to reconstruct full episodes or resume
training.

The compact export database has SHA-256
`2a220ed376b745a2b8898ff7c6750aac481833f9f7edd83f1876d0c0c5f73380`.

## Episode and stage forensics

The [episode forensics directory](episode_forensics/README.md) adds compact,
public research evidence for 846 episode records, 705 stage events, 8,120
task-state events, 666,804 contact/anomaly records, and Task40 anomaly-window
time series. The full 1.1 GB index and 1.7 GB tick JSONL are deliberately not
committed. The 681 MB Task40 time series is split into nine zstd assets under
the same repository release:

```text
https://github.com/goudan009/memory_vla/releases/tag/research-data-episode-forensics-20261224
```

The stable join identity is `job_id + native_episode_key + tick`. Stage-unit
IDs and historical archive folder IDs are never substituted for native episode
keys. Unknown identities and uncovered ticks remain explicit rather than being
converted to zero or success.
