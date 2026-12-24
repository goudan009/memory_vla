# MemoryVLA Episode Forensics

This directory is a public, static research export. It is not a live control
service and is not connected to the MemoryVLA Workbench.

## Files

| File | Purpose |
| --- | --- |
| `episode_index.sqlite3` | Episodes, raw evaluation anchors, stage events, coverage, progress locators, and task-state events. The 3,571,248-row tick table is intentionally excluded. |
| `events_index.sqlite3` | Participant-level index for 666,804 contact, anomaly, recovery, and data-quality events. Event UIDs and segment row locators are indexed; full records remain in zstd segments. |
| `events_core.zst` | 56,192 non-contact event records as one NDJSON record per line. |
| `events_contacts.zst` | 610,612 contact and related event records as one NDJSON record per line. |
| `contact_manifest.json` | Public, path-sanitized contact-event manifest and coverage boundary. |
| `task40_time_manifest.json` | Public, path-sanitized Task40 time-series manifest and release-asset list. |
| `task40_episode_index.json` | 262 Task40 episode window definitions linking `job_id`, `native_episode_key`, event intervals, and source/selected tick counts. |

The two SQLite files passed `PRAGMA integrity_check` and have zero foreign-key
violations. SHA-256 values and byte sizes are recorded in `PUBLIC_MANIFEST.json`.

## Identity boundary

Use these keys without mixing their levels:

- Episode/event identity: `job_id + native_episode_key + tick`.
- Contact-event internal identity: `event_uid`, then `(segment_code, row_number)`.
- Stage evidence: `job_id + unit_id + stage_id + occurrence_id`; `unit_id` is
not a native episode key.
- Historical episode evidence: `job_id + source_locator` only when the historical
`origin.json` SHA matched.

Unknown stays `unknown`. Missing ticks are not filled, and stage or archive
identifiers are not promoted into native episode keys.

Some upstream identity strings use a `native:` display namespace. The exported
columns remove only that namespace prefix and retain the key value, for example
`native:env02/json/make_microwave_popcorn_304_1.json` is stored as
`env02/json/make_microwave_popcorn_304_1.json`. The bare key is not globally
unique across jobs, so always match it together with the exact `job_id`.
Task40 time JSONL records use this same bare `native_episode_key` format.

## Coverage

The compact episode index contains:

- 275 evaluation registrations.
- 205 unique raw `evaluation.json` files after exact-file SHA deduplication.
- 846 episode records: 452 raw metric episodes and 394 historical episodes.
- 705 stage events.
- 8,120 task-state events.
- 3,571,248 explicit ticks described by summary coverage only; the full tick
rows are not in Git.

The contact export contains 666,804 events:

- 610,612 raw contacts.
- 46,664 failure-timeline diagnostic events.
- 9,213 observed object-state transitions.
- 183 recovery observations.
- 132 data-quality rows.

The 183 recovery rows are observations, not causal proof. Ten legacy evidence
payloads were already truncated at 4,000 characters in the upstream export.
They remain explicitly marked with
`evidence_payload_truncated=1` and
`evidence_payload_status="legacy_export_truncated_at_4000_chars"`.

The Task40 time export covers 1,272,534 source ticks and retains 698,078 exact
ticks in event windows, or 54.8573% of source ticks. Each window includes 100
ticks before and after merged event intervals. The remaining 574,456 source
ticks are not present in the compressed time files. This is a declared coverage
limit, not a claim that those ticks were absent. The time records retain exact
JSON numeric text for 23 action dimensions, 28 joint dimensions, robot pose,
end-effector pose, targets, object interaction state, and contact evidence.

The per-episode `selected_ticks` metadata in `task40_episode_index.json` sums to
698,340 because each of the 262 window entries also describes its boundary.
The compressed files contain 698,078 actual row records after exact row
deduplication. Use 698,078 for row counts and coverage ratios; do not add the
per-window metadata as if it were another set of rows.

Full episodes, compact contact events, and Task40 time windows are distinct
layers. Do not count their rows or episodes as additive totals.

## Task40 time-series release assets

Release:

```text
https://github.com/goudan009/memory_vla/releases/tag/research-data-episode-forensics-20261224
```

Direct downloads:

```text
https://github.com/goudan009/memory_vla/releases/download/research-data-episode-forensics-20261224/event-windows-000.jsonl.zst
https://github.com/goudan009/memory_vla/releases/download/research-data-episode-forensics-20261224/event-windows-001.jsonl.zst
https://github.com/goudan009/memory_vla/releases/download/research-data-episode-forensics-20261224/event-windows-002.jsonl.zst
https://github.com/goudan009/memory_vla/releases/download/research-data-episode-forensics-20261224/event-windows-003.jsonl.zst
https://github.com/goudan009/memory_vla/releases/download/research-data-episode-forensics-20261224/event-windows-004.jsonl.zst
https://github.com/goudan009/memory_vla/releases/download/research-data-episode-forensics-20261224/event-windows-005.jsonl.zst
https://github.com/goudan009/memory_vla/releases/download/research-data-episode-forensics-20261224/event-windows-006.jsonl.zst
https://github.com/goudan009/memory_vla/releases/download/research-data-episode-forensics-20261224/event-windows-007.jsonl.zst
https://github.com/goudan009/memory_vla/releases/download/research-data-episode-forensics-20261224/event-windows-008.jsonl.zst
```

Each asset is below 90 MiB. Sizes, row counts, and SHA-256 values are in
`task40_time_manifest.json` and `PUBLIC_MANIFEST.json`.

## Queries

This actual-key example returns one distinct episode for each of two jobs that
share the same native episode name:

```sql
-- episode_index.sqlite3
SELECT record_id, source_kind, job_id, native_episode_key,
       identity_status, task_id, steps, success, valid, termination_reason
FROM episode_records
WHERE job_id IN ('6d3fe69f445b', '0fe75137908e')
  AND native_episode_key = 'env02/json/make_microwave_popcorn_304_1.json';

-- events_index.sqlite3
SELECT p.job_id, p.episode_key, p.episode_uid, p.steps, p.success, p.valid
FROM episode_index AS p
WHERE p.job_id IN ('6d3fe69f445b', '0fe75137908e')
  AND p.episode_key = 'env02/json/make_microwave_popcorn_304_1.json';
```

Find known episodes and their evidence coverage:

```sql
SELECT record_id, source_kind, job_id, native_episode_key,
       identity_status, task_id, steps, success, valid, termination_reason
FROM episode_records
WHERE job_id = :job_id
  AND native_episode_key = :native_episode_key;

SELECT unit_id, stage_id, occurrence_id, status, observed_steps, reason,
       tick_basis, unknown_fields
FROM stage_events
WHERE job_id = :job_id
ORDER BY unit_id, stage_order;

SELECT job_id, coverage_status, missing_json, raw_evaluation_count,
       observed_episode_count, historical_episode_count,
       progress_file_count, explicit_tick_count
FROM coverage
WHERE job_id = :job_id;
```

Find an indexed event interval:

```sql
SELECT p.job_id, p.episode_key, k.event_class, k.event_kind,
       c.confidence, e.tick_start, e.tick_end, e.segment_code,
       e.row_number, e.evidence_payload_truncated
FROM event_index AS e
JOIN episode_index AS p ON p.episode_id = e.episode_id
JOIN kind_index AS k ON k.kind_id = e.kind_id
JOIN confidence_index AS c ON c.confidence_id = e.confidence_id
WHERE p.job_id = :job_id
  AND p.episode_key = :native_episode_key
  AND e.tick_start <= :tick_end
  AND e.tick_end >= :tick_start;
```

`episode_key` in the contact index is the exported native episode key. The
contact export contains 1,157 indexed episodes, which is a different scope from
the 846 rows in `episode_index.sqlite3`.

To retrieve a complete indexed event record, read the row locator from SQLite,
then stream the referenced compressed segment. `row_number` is the 1-based NDJSON
row within that segment:

```sh
zstd -dc events_contacts.zst | sed -n '12345p' | jq .
```

Task40 time records retain the same `job_id`, `native_episode_key`, and integer
`tick`. Window membership can be checked against `task40_episode_index.json`.
The `selection` field also identifies event and context rows:

```sh
zstd -dc event-windows-000.jsonl.zst |
  jq -c 'select(.job_id == "JOB" and .native_episode_key == "KEY")' |
  head
```

## Privacy and provenance

The public copies remove authentication secrets, credentials, private notes,
local absolute paths, addresses, ports, PIDs, and account-specific values.
Source research history and evidence digests remain. The source databases and
Workbench state were not modified.
