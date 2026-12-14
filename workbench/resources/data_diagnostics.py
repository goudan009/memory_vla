"""Read-only catalog for real B1K2026 data pairing diagnostics.

The report is evidence, not training authorization. Only regular, non-symlink
summary files in the registered behavior-diagnostics directory are eligible.
Missing report sections stay explicit instead of becoming zeroes.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any


SCHEMA = "b1k2026-pairing-data-audit-v1"
REPORT_ID = re.compile(r"pairing-data-audit-[0-9]{8}(?:-[a-z0-9-]+)?")
REPORT_NAMES = ("summary.json", "pairing-data-audit.json")
MAX_REPORT_BYTES = 16 * 1024 * 1024
MAX_REPORTS = 64
REPORT_ROOT = Path("Output/B1k2026/engineering/behavior-diagnostics")
STAGE_LABELS = {
    "move_to_popcorn": "接近爆米花袋",
    "pick_up_popcorn": "抓取爆米花袋（夹爪闭合前）",
}
MODEL_LABELS = {
    "hold_current_physical": "保持当前动作",
    "stage_mean_physical": "阶段平均动作",
    "cross_episode_knn": "跨回合近邻",
    "state_mlp": "state-only MLP",
}
THRESHOLD_LABELS = {"strict": "严格", "medium": "中等", "relaxed": "宽松"}
GAP_LABELS = {
    "no explicit popcorn_bag pose or goal field in source annotations/HDF5":
        "原始注解和 HDF5 没有 popcorn_bag 位姿或目标字段",
    "per-episode popcorn_bag pose or goal in a declared frame":
        "缺少声明坐标系下的逐回合目标位姿或目标点",
    "time-aligned object pose provenance":
        "缺少与观测时间对齐的目标位姿来源",
    "verified contact/grasp boundary":
        "缺少已验证的接触或抓取边界",
    "5 cm and 10 cm target-distance labels":
        "缺少 5 cm / 10 cm 目标距离标签",
}


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _list(value: Any) -> list:
    return value if isinstance(value, list) else []


def _inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _task_id(report: Any) -> int | None:
    if not isinstance(report, dict):
        return None
    if report.get("schema") == SCHEMA and _is_int(report.get("task_id")):
        return report["task_id"]
    if (
        report.get("schema_version") == 1
        and isinstance(report.get("stage_ids"), dict)
        and isinstance(report.get("classification"), dict)
    ):
        tasks = {
            int(match.group(1))
            for stage_id in report["stage_ids"].values()
            if isinstance(stage_id, str)
            for match in [re.fullmatch(r"task([0-9]{3})_[a-f0-9]+", stage_id)]
            if match
        }
        if len(tasks) == 1:
            return tasks.pop()
    return None


def _report_status(report: dict) -> str | None:
    if isinstance(report.get("status"), str):
        return report["status"]
    sufficiency = report.get("training_sufficiency")
    if isinstance(sufficiency, dict):
        return (
            "complete_with_gaps"
            if sufficiency.get("sufficient_for_target_conditioned_pair_training") is False
            else "complete"
        )
    return None


def _report_paths(root: Path, task_id: int) -> tuple[dict[str, Path], int]:
    paths: dict[str, Path] = {}
    rejected = 0
    if not root.is_dir() or root.is_symlink():
        return paths, rejected
    for directory in sorted(root.iterdir(), reverse=True):
        if not REPORT_ID.fullmatch(directory.name):
            continue
        if directory.is_symlink() or not directory.is_dir():
            rejected += 1
            continue
        path = next(
            (directory / name for name in REPORT_NAMES if (directory / name).is_file()),
            None,
        )
        if path is None or path.is_symlink() or not path.is_file():
            continue
        resolved = path.resolve()
        if not _inside(resolved, root):
            rejected += 1
            continue
        try:
            if path.stat().st_size > MAX_REPORT_BYTES:
                rejected += 1
                continue
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            rejected += 1
            continue
        if (
            _task_id(value) != task_id
            or (
                value.get("report_id") is not None
                and value.get("report_id") != directory.name
            )
        ):
            continue
        paths[directory.name] = path
        if len(paths) >= MAX_REPORTS:
            break
    return paths, rejected


def _report_options(paths: dict[str, Path], project_root: Path) -> list[dict]:
    rows = []
    for report_id, path in paths.items():
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            continue
        status = _report_status(report)
        generated_at = (
            report.get("generated_at")
            or _dict(report.get("inputs")).get("generated_at")
        )
        rows.append(
            {
                "id": report_id,
                "task_id": _task_id(report),
                "status": status if isinstance(status, str) else None,
                "generated_at": generated_at if isinstance(generated_at, str) else None,
                "label": report_id,
                "path": str(path.relative_to(project_root)),
            }
        )
    rows.sort(key=lambda row: (str(row.get("generated_at") or ""), row["id"]), reverse=True)
    return rows


def _stage_options(report: dict) -> list[dict]:
    rows = []
    seen = set()
    for row in _list(report.get("stages")):
        row = _dict(row)
        stage_id = row.get("stage_id")
        if not isinstance(stage_id, str) or not stage_id or stage_id in seen:
            continue
        seen.add(stage_id)
        rows.append(
            {
                "stage_id": stage_id,
                "label": row.get("label") if isinstance(row.get("label"), str) else stage_id,
            }
        )
    for row in _list(_dict(report.get("pairing")).get("candidate_frame_index")):
        stage_id = _dict(row).get("stage_id")
        if not isinstance(stage_id, str) or not stage_id or stage_id in seen:
            continue
        seen.add(stage_id)
        rows.append({"stage_id": stage_id, "label": stage_id})
    return rows


def _normalized_report(
    report: dict,
    report_id: str,
    path: Path,
    raw: bytes,
    project_root: Path,
) -> dict:
    generated_at = report.get("generated_at")
    if not isinstance(generated_at, str) or not generated_at:
        generated_at = datetime.fromtimestamp(
            path.stat().st_mtime, tz=timezone.utc
        ).isoformat()
    training = _dict(report.get("training"))
    blockers = [row for row in _list(training.get("blockers")) if isinstance(row, str)]
    gaps = []
    for row in _list(report.get("gaps")):
        if isinstance(row, dict):
            gaps.append(row)
        elif isinstance(row, str) and row:
            gaps.append({"code": "report-gap", "message": row, "blocking": False})
    for row in gaps:
        if row.get("blocking") is True:
            message = row.get("message") or row.get("code")
            if isinstance(message, str) and message and message not in blockers:
                blockers.append(message)
    return {
        "available": True,
        "schema": SCHEMA,
        "report_id": report_id,
        "report_path": str(path.relative_to(project_root)),
        "report_sha256": hashlib.sha256(raw).hexdigest(),
        "modified_at": datetime.fromtimestamp(
            path.stat().st_mtime, tz=timezone.utc
        ).isoformat(),
        "generated_at": generated_at,
        "status": report.get("status") if isinstance(report.get("status"), str) else None,
        "task_id": report.get("task_id"),
        "task_name": (
            report.get("task_name") if isinstance(report.get("task_name"), str) else None
        ),
        "dataset": _dict(report.get("dataset")),
        "stages": _stage_options(report),
        "target_spatial": _dict(report.get("target_spatial")),
        "robot_state": _dict(report.get("robot_state")),
        "pairing": _dict(report.get("pairing")),
        "expert_action": _dict(report.get("expert_action")),
        "state_only": _dict(report.get("state_only")),
        "inputs": [row for row in _list(report.get("inputs")) if isinstance(row, dict)],
        "gaps": gaps,
        "training": {
            "authorization": "read_only_report",
            "ready": False,
            "reported_ready": (
                training.get("ready") if isinstance(training.get("ready"), bool) else None
            ),
            "blockers": blockers,
            "reason": "诊断报告只提供证据，不授权启动训练",
        },
        "execution": {
            "available": False,
            "reason": "安全扫描作业入口尚未注册；当前仅读取已发布真实报告",
        },
    }


def _actual_stage_rows(report: dict) -> list[dict]:
    counts = _dict(report.get("stage_counts"))
    result = []
    for stage_id in _dict(report.get("stage_ids")):
        episode_key = "move_episodes" if stage_id == "move_to_popcorn" else "pick_episodes"
        sample_key = "move_samples" if stage_id == "move_to_popcorn" else "pick_preclose_samples"
        result.append(
            {
                "stage_id": stage_id,
                "label": STAGE_LABELS.get(stage_id, stage_id),
                "episode_count": counts.get(episode_key),
                "sample_count": counts.get(sample_key),
            }
        )
    return result


def _actual_state(stage_id: str, report: dict) -> dict:
    distribution = _dict(_dict(report.get("state_distributions")).get(stage_id))
    train = _dict(distribution.get("train"))
    validation = _dict(distribution.get("validation"))
    normalization = _dict(report.get("state_normalization"))
    dimensions = _dict(normalization.get("state_groups"))
    groups = []
    for name, values in _dict(train.get("groups")).items():
        values = _dict(values)
        span = dimensions.get(name)
        dimension = (
            span[1] - span[0]
            if isinstance(span, list)
            and len(span) == 2
            and all(_is_int(item) for item in span)
            else None
        )
        groups.append(
            {
                "name": name,
                "dimension": dimension,
                "min": values.get("min"),
                "median": values.get("q50"),
                "max": values.get("max"),
            }
        )
    pairing = _dict(_dict(report.get("pairing")).get(stage_id))
    sensitivity = _dict(pairing.get("threshold_sensitivity"))
    coverage = [
        float(_dict(row)["coverage"])
        for row in sensitivity.values()
        if isinstance(_dict(row).get("coverage"), (int, float))
        and not isinstance(_dict(row).get("coverage"), bool)
    ]
    pair_count = len(_list(pairing.get("pairs")))
    summary = (
        f"{pair_count} 个跨回合配对，覆盖率 "
        f"{min(coverage):.1%}–{max(coverage):.1%}"
        if pair_count is not None and coverage
        else "报告未提供跨回合近邻摘要"
    )
    return {
        "dimension": normalization.get("selected_state_dim"),
        "sample_count": (
            train.get("samples", 0) + validation.get("samples", 0)
            if _is_int(train.get("samples")) and _is_int(validation.get("samples"))
            else None
        ),
        "train_samples": train.get("samples"),
        "validation_samples": validation.get("samples"),
        "groups": groups,
        "cross_episode_knn": {
            "status": "available" if pair_count is not None else "missing",
            "summary": summary,
            "pair_count": pair_count,
            "coverage_min": min(coverage) if coverage else None,
            "coverage_max": max(coverage) if coverage else None,
        },
    }


def _actual_pairing(stage_id: str, report: dict) -> dict:
    pairing = _dict(_dict(report.get("pairing")).get(stage_id))
    sensitivity = _dict(pairing.get("threshold_sensitivity"))
    thresholds = []
    sensitivity_rows = []
    for name, values in sensitivity.items():
        values = _dict(values)
        episode_pairs = values.get("episodes_with_pair")
        thresholds.append(
            {
                "label": THRESHOLD_LABELS.get(name, name),
                "threshold_m": None,
                "threshold_details": _dict(values.get("thresholds")),
                "pair_count": values.get("passing_pairs"),
                "episode_pair_count": episode_pairs,
                "independent_episode_count": episode_pairs,
                "coverage": values.get("coverage"),
            }
        )
        sensitivity_rows.append(
            {
                "label": THRESHOLD_LABELS.get(name, name),
                "threshold_m": None,
                "threshold_details": _dict(values.get("thresholds")),
                "candidate_frames": len(_list(pairing.get("pairs"))),
                "paired_frames": values.get("passing_pairs"),
                "note": f"覆盖 {float(values.get('coverage')):.1%}"
                if isinstance(values.get("coverage"), (int, float))
                else "报告未提供覆盖率",
            }
        )
    candidates = []
    for row in _list(report.get("visual_index")):
        row = _dict(row)
        if row.get("stage") != stage_id:
            continue
        cameras = list(_dict(row.get("cameras")))
        camera_labels = {
            "head": "头部",
            "left_wrist": "左腕",
            "right_wrist": "右腕",
        }
        candidates.append(
            {
                "episode_id": row.get("episode_id"),
                "frame_index": row.get("local_frame"),
                "stage_id": stage_id,
                "distance_m": None,
                "camera": "、".join(camera_labels.get(name, name) for name in cameras),
                "pair_role": row.get("pair_role"),
                "split": row.get("split"),
            }
        )
    episodes_with_pair = [
        row["independent_episode_count"]
        for row in thresholds
        if row.get("independent_episode_count") is not None
    ]
    return {
        "definition": (
            "真实 25 维 state 的跨回合近邻；底盘使用 qvel 代理，"
            "因为数据没有声明底盘位姿"
        ),
        "unit": "native",
        "independent_episode_count": max(episodes_with_pair) if episodes_with_pair else None,
        "thresholds": thresholds,
        "sensitivity": sensitivity_rows,
        "candidate_frame_index": candidates,
    }


def _actual_expert(stage_id: str, report: dict) -> dict:
    models = _dict(_dict(report.get("state_only_models")).get(stage_id))
    metrics = _dict(models.get("metrics"))
    selected = _dict(metrics.get("state_mlp")) or _dict(next(iter(metrics.values()), {}))
    motion = _dict(_dict(selected.get("fk")).get("expert_motion"))
    rows = []
    arm_labels = {"left": "左腕", "right": "右腕"}
    for arm in ("left", "right"):
        for horizon, values in _dict(motion.get(arm)).items():
            values = _dict(values)
            displacement = _dict(values.get("displacement_m"))
            orientation = _dict(values.get("orientation_change_deg"))
            rows.append(
                {
                    "arm": arm_labels.get(arm, arm),
                    "horizon": int(horizon) if str(horizon).isdigit() else horizon,
                    "displacement_median_m": displacement.get("q50"),
                    "displacement_q95_m": displacement.get("q95"),
                    "orientation_median_deg": orientation.get("q50"),
                }
            )
    gap = _dict(_dict(report.get("expert_future")).get("target_position_gap"))
    return {
        "availability": "partial" if gap.get("available") is False else "verified",
        "horizon": max(
            [row["horizon"] for row in rows if isinstance(row["horizon"], int)],
            default=None,
        ),
        "future_motion": rows,
        "gaps": (
            [GAP_LABELS.get(gap["reason"], gap["reason"])]
            if isinstance(gap.get("reason"), str)
            else []
        ),
    }


def _actual_state_only(stage_id: str, report: dict) -> dict:
    models = _dict(_dict(report.get("state_only_models")).get(stage_id))
    rows = []
    for model_id, value in _dict(models.get("metrics")).items():
        value = _dict(value)
        groups = _dict(value.get("action_group_errors"))
        row = {
            "id": model_id,
            "label": MODEL_LABELS.get(model_id, model_id),
            "groups": [
                {
                    "name": group,
                    "mae": _dict(stats).get("mae"),
                    "rmse": _dict(stats).get("rmse"),
                }
                for group, stats in groups.items()
            ],
        }
        rows.append(row)
    return {
        "availability": (
            "verified" if models.get("available") is True
            else "missing" if models else "partial"
        ),
        "model": "state_mlp",
        "train_episodes": models.get("train_episodes"),
        "validation_episodes": models.get("validation_episodes"),
        "models": rows,
        "limitations": [
            "输入不含目标位姿或阶段标签"
            if models.get("deployment_inputs_exclude_target_pose_and_stage_label") is True
            else "报告未声明部署输入约束"
        ],
    }


def _normalized_pairing_v1(
    report: dict,
    report_id: str,
    path: Path,
    raw: bytes,
    project_root: Path,
) -> dict:
    inputs = _dict(report.get("inputs"))
    stage_rows = _actual_stage_rows(report)
    stage_analysis = {
        row["stage_id"]: {
            "robot_state": _actual_state(row["stage_id"], report),
            "pairing": _actual_pairing(row["stage_id"], report),
            "expert_action": _actual_expert(row["stage_id"], report),
            "state_only": _actual_state_only(row["stage_id"], report),
        }
        for row in stage_rows
    }
    first_stage = stage_rows[0]["stage_id"] if stage_rows else ""
    first = _dict(stage_analysis.get(first_stage))
    target_gap = _dict(_dict(report.get("expert_future")).get("target_position_gap"))
    sufficiency = _dict(report.get("training_sufficiency"))
    missing = [
        row
        for row in _list(sufficiency.get("missing_for_target_conditioned_pair_training"))
        if isinstance(row, str)
    ]
    contact = _dict(report.get("contact_boundaries"))
    gaps = [
        {
            "code": "target-pose-missing",
            "message": (
                "原始注解和 HDF5 没有 popcorn_bag 位姿或目标字段"
            ),
            "blocking": True,
        }
    ]
    gaps.extend(
        {
            "code": "target-training-missing",
            "message": GAP_LABELS.get(row, row),
            "blocking": True,
        }
        for row in missing
    )
    if isinstance(contact.get("limitation"), str):
        gaps.append(
            {
                "code": "contact-boundary-proxy",
                "message": "抓取边界仅是夹爪闭合命令前的保守代理，未验证真实接触",
                "blocking": False,
            }
        )
    task_id = _task_id(report)
    dataset_root = inputs.get("dataset_root")
    input_rows = [{
        "label": "数据集根目录",
        "path": dataset_root,
        "sha256": None,
        "version": "dataset",
    }] if isinstance(dataset_root, str) else []
    for label, path_value, sha_value in (
        ("数据 manifest", inputs.get("data_manifest_source"), inputs.get("data_manifest_sha256")),
        ("阶段 registry", None, inputs.get("registry_file_sha256")),
        ("阶段审计", None, inputs.get("audit_file_sha256")),
        ("处理器配置", None, inputs.get("processor_config_sha256")),
        ("处理器统计", None, inputs.get("processor_statistics_sha256")),
        ("几何 manifest", None, inputs.get("geometry_manifest_sha256")),
    ):
        if isinstance(path_value, str) or isinstance(sha_value, str):
            input_rows.append(
                {"label": label, "path": path_value, "sha256": sha_value, "version": "input"}
            )
    for relpath, sha in _dict(inputs.get("source_parquet_sha256")).items():
        input_rows.append({"path": relpath, "sha256": sha, "version": "parquet"})
    if isinstance(inputs.get("code_sha256"), str):
        input_rows.append(
            {
                "label": "审计代码",
                "path": None,
                "sha256": inputs["code_sha256"],
                "version": "code",
            }
        )
    return {
        "available": True,
        "schema": SCHEMA,
        "source_schema": "b1k2026-pairing-data-audit-v1-raw",
        "report_id": report_id,
        "report_path": str(path.relative_to(project_root)),
        "report_sha256": hashlib.sha256(raw).hexdigest(),
        "modified_at": datetime.fromtimestamp(
            path.stat().st_mtime, tz=timezone.utc
        ).isoformat(),
        "generated_at": inputs.get("generated_at"),
        "status": _report_status(report),
        "task_id": task_id,
        "task_name": (
            "make_microwave_popcorn" if task_id == 40 else None
        ),
        "dataset": {
            "name": "B1K-2026 Task40" if task_id == 40 else "B1K-2026",
            "version": None,
            "root": dataset_root,
            "manifest_path": inputs.get("data_manifest_source"),
            "manifest_sha256": inputs.get("data_manifest_sha256"),
            "registry_sha256": inputs.get("registry_canonical_sha256"),
        },
        "stages": stage_rows,
        "stage_analysis": stage_analysis,
        "target_spatial": {
            "availability": "missing" if target_gap.get("available") is False else "partial",
            "coordinate_frame": None,
            "source": "原始 HDF5、注解和训练 manifest",
            "episode_count": None,
            "position_distribution": {},
            "coverage": {},
            "gaps": (
                [GAP_LABELS.get(target_gap["reason"], target_gap["reason"])]
                if isinstance(target_gap.get("reason"), str)
                else []
            ),
        },
        "robot_state": first.get("robot_state") or {},
        "pairing": first.get("pairing") or {},
        "expert_action": first.get("expert_action") or {},
        "state_only": first.get("state_only") or {},
        "inputs": input_rows,
        "gaps": gaps,
        "training": {
            "authorization": "read_only_report",
            "ready": False,
            "reported_ready": sufficiency.get(
                "sufficient_for_target_conditioned_pair_training"
            ),
            "blockers": [GAP_LABELS.get(row, row) for row in missing],
            "reason": "诊断报告只提供证据，不授权启动训练",
            "summary": sufficiency.get("summary"),
            "state_only_ready": sufficiency.get(
                "sufficient_for_state_only_action_baseline"
            ),
        },
        "execution": {
            "available": False,
            "reason": "安全扫描作业入口尚未注册；当前仅读取已发布真实报告",
        },
    }


def catalog(project: Path | str, task_id: int = 40, report_id: str | None = None) -> dict:
    """Return a compact real report and the history available for one task."""
    if not _is_int(task_id) or not 0 <= task_id < 100:
        raise ValueError("Task 必须是 0 到 99 的整数")
    if report_id is not None and (
        not isinstance(report_id, str) or REPORT_ID.fullmatch(report_id) is None
    ):
        raise ValueError("未知数据诊断报告")

    project_root = Path(project).resolve()
    root = project_root / REPORT_ROOT
    cursor = project_root
    for part in REPORT_ROOT.parts:
        cursor /= part
        if cursor.is_symlink():
            raise ValueError("数据诊断报告根目录不能是软链接")
    if root.exists() and (not root.is_dir() or not _inside(root.resolve(), project_root)):
        raise ValueError("数据诊断报告根目录无效")
    paths, rejected = _report_paths(root, task_id)
    options = _report_options(paths, project_root)
    common = {
        "api_version": 1,
        "schema": SCHEMA,
        "task_id": task_id,
        "datasets": [{"id": "b1k2026", "label": "B1K-2026"}],
        "reports": options,
        "rejected_reports": rejected,
        "execution": {
            "available": False,
            "reason": "安全扫描作业入口尚未注册；当前仅读取已发布真实报告",
        },
    }
    if report_id is not None and report_id not in paths:
        raise ValueError("找不到所选数据诊断报告")
    if not paths:
        return {
            **common,
            "available": False,
            "reason": (
                "尚无已发布的数据诊断报告；需要 "
                "behavior-diagnostics/pairing-data-audit-<日期>/pairing-data-audit.json"
            ),
        }

    selected_id = report_id or options[0]["id"]
    path = paths[selected_id]
    if path.stat().st_size > MAX_REPORT_BYTES:
        raise ValueError("数据诊断报告超过大小限制")
    raw = path.read_bytes()
    try:
        report = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("数据诊断报告不是有效 JSON") from error
    if (
        not isinstance(report, dict)
        or _task_id(report) != task_id
        or (
            report.get("report_id") is not None
            and report.get("report_id") != selected_id
        )
    ):
        raise ValueError("数据诊断报告身份不匹配")
    if report.get("schema") == SCHEMA:
        value = _normalized_report(report, selected_id, path, raw, project_root)
    elif report.get("schema_version") == 1:
        value = _normalized_pairing_v1(report, selected_id, path, raw, project_root)
    else:
        raise ValueError("不支持的数据诊断报告版本")
    return {**common, **value}
