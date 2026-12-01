"""CPU-only mapping audit and statistics for existing B1K-2026 action exports.

This accompanies plot_b1k2026_stage_actions.py; it never creates evaluations.
"""
import argparse
import csv
import hashlib
import json
import re
import shutil
from collections import defaultdict, deque
from pathlib import Path

import numpy as np


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def verify(output, behavior, asset, model_mapping, snapshot):
    """Audit the actual USD graph, pinned configuration and saved controller state."""
    usd = asset / "usd/r1pro.usda"
    graph, children, kinds, limits = defaultdict(list), set(), {}, {}
    for m in re.finditer(r'def Physics(\w+)Joint "([^"]+)"[^{}]*\{([^{}]*)\}', usd.read_text()):
        kind, name, block = m.groups()
        a = re.search(r'rel physics:body0 = <([^>]+)>', block)
        b = re.search(r'rel physics:body1 = <([^>]+)>', block)
        if a and b:
            graph[a[1]].append((b[1], name, kind))
            children.add(b[1])
            kinds[name] = kind
            bounds = dict(re.findall(r'float physics:(lowerLimit|upperLimit) = ([^\s]+)', block))
            if kind == "Revolute" and len(bounds) == 2:
                limits[name] = np.deg2rad([float(bounds["lowerLimit"]), float(bounds["upperLimit"])]).tolist()
    roots = set(graph) - children
    assert roots == {"/r1pro/base_footprint_x"}, roots
    queue, ordered = deque(sorted(roots)), []
    while queue:
        for child, name, kind in graph[queue.popleft()]:
            if kind != "Fixed":
                ordered.append(name)
            queue.append(child)
    assert len(ordered) == len(set(ordered)) == 28
    scene = json.loads(snapshot.read_text())
    assert scene["objects_info"]["init_info"]["robot_r1"]["args"]["action_normalize"] is False
    cfg = scene["objects_info"]["init_info"]["robot_r1"]["args"]["controller_config"]
    state = scene["state"]["registry"]["object_registry"]["robot_r1"]
    model = json.loads(model_mapping.read_text())
    channels, checks = [], []
    groups = [("base", [0, 1, 2], [ordered[i] for i in (0, 1, 5)], None),
              ("torso", list(range(3, 7)), [f"torso_joint{i}" for i in range(1, 5)], "trunk"),
              ("left_arm", list(range(7, 14)), [f"left_arm_joint{i}" for i in range(1, 8)], "arm_left"),
              ("left_gripper", [14], [f"left_gripper_finger_joint{i}" for i in (1, 2)], "gripper_left"),
              ("right_arm", list(range(15, 22)), [f"right_arm_joint{i}" for i in range(1, 8)], "arm_right"),
              ("right_gripper", [22], [f"right_gripper_finger_joint{i}" for i in (1, 2)], "gripper_right")]
    for group, actions, names, ctrl in groups:
        assert actions == list(range(model["action"][group]["start"], model["action"][group]["end"]))
        indices = [ordered.index(n) for n in names]
        if group in ("torso", "left_arm", "right_arm"):
            c = cfg[ctrl]
            assert c["name"] == "JointController" and c["motor_type"] == "position"
            assert c["use_delta_commands"] is False
            assert c["command_input_limits"] is None and c["command_output_limits"] is None
            assert all(kinds[n] == "Revolute" for n in names)
            target = np.asarray(state["controller_groups"][ctrl]["goals"]["target"])
            q = np.asarray(state["joint_pos"])[indices]
            error = float(np.max(np.abs(target - q)))
            assert error < .001, (group, error)
            checks.append(dict(group=group, qpos_indices=indices, controller_target=target.tolist(),
                               snapshot_qpos=q.tolist(), max_abs_difference_rad=error))
        for k, action in enumerate(actions):
            gripper = "gripper" in group
            ids = indices if gripper else [indices[k]]
            channels.append(dict(action_index=action, group=group, simulation_qpos_indices=ids,
                                 physical_joints=[ordered[i] for i in ids],
                                 physical_unit=("normalized" if gripper else
                                                "normalized_velocity" if group == "base" else "rad"),
                                 joint_position_limits_rad=(limits.get(names[k]) if group in ("torso", "left_arm", "right_arm") else None),
                                 sim_control=("normalized gripper command" if gripper else
                                              "base velocity input [-1,1], scaled to x/y +/-0.75m/s and yaw +/-1rad/s" if group == "base" else "absolute joint position")))
    sources = [usd, asset / "r1pro.yaml", model_mapping, snapshot,
               behavior / "OmniGibson/omnigibson/eval/r1pro.yaml",
               behavior / "OmniGibson/omnigibson/eval/utils/eval_utils.py",
               behavior / "OmniGibson/omnigibson/robots/robot.py",
               behavior / "OmniGibson/omnigibson/prims/entity_prim.py",
               behavior / "OmniGibson/omnigibson/controllers/joint_controller.py",
               Path("benchmarks/b1k2026/simulation/semantic_trace.py"),
               Path("benchmarks/b1k2026/evaluation/isaac_stage_backend.py"),
               Path("benchmarks/b1k2026/evaluation/stage_native.py")]
    evidence = []
    for i, source in enumerate(sources):
        dest = output / f"mapping_source_{i:02d}_{source.name}"
        shutil.copy2(source, dest)
        evidence.append(dict(source=str(source.resolve()), copy=dest.name, sha256=sha(dest)))
    dump(output / "verified_mapping.json", dict(
        schema="b1k2026-action23-qpos28", behavior_revision="a8247a8cc1633fe1ca0cc66aa07243d46c64f155",
        verification="USD joint graph breadth-first order, corroborated by saved startup controller targets; no simulator launched",
        simulation_joint_names=ordered, action_channels=sorted(channels, key=lambda x: x["action_index"]),
        action_normalize=False, snapshot_controller_config=cfg, snapshot_checks=checks, source_evidence=evidence,
        model_proprioception_mapping=model,
        limitations=["USD traversal and saved controller targets corroborate qpos order without a live DOF query.",
                     "Base velocity and normalized gripper targets cannot be subtracted from qpos."] ))
    print(json.dumps(checks))


def metrics(command, measured, velocity, delta_command, delta_q, second_command, second_q):
    error = command - measured
    return dict(samples=int(error.size), bias_rad=float(error.mean()), mae_rad=float(np.abs(error).mean()),
                rmse_rad=float(np.sqrt(np.mean(error ** 2))), p95_abs_error_rad=float(np.quantile(np.abs(error), .95)),
                max_abs_error_rad=float(np.abs(error).max()),
                p95_abs_command_delta_rad=float(np.quantile(np.abs(delta_command), .95)),
                max_abs_command_delta_rad=float(np.abs(delta_command).max()),
                p95_abs_measured_delta_rad=float(np.quantile(np.abs(delta_q), .95)),
                max_abs_measured_delta_rad=float(np.abs(delta_q).max()),
                p95_abs_command_second_diff_rad=float(np.quantile(np.abs(second_command), .95)),
                p95_abs_measured_second_diff_rad=float(np.quantile(np.abs(second_q), .95)),
                p95_abs_measured_velocity_rad_s=float(np.quantile(np.abs(velocity), .95)))


def limit_metrics(command, measured, limits):
    lo, hi = limits
    outside = (command < lo) | (command > hi)
    clipped = np.clip(command, lo, hi)
    error = np.abs(command - measured)
    return dict(command_outside_limit_steps=int(outside.sum()),
                command_outside_limit_fraction=float(outside.mean()),
                max_command_limit_overflow_rad=float(np.abs(command - clipped).max()),
                abs_error_share_at_outside_limit_steps=float(error[outside].sum() / error.sum()) if error.sum() else 0.,
                derived_clipped_target_mae_rad=float(np.abs(clipped - measured).mean()),
                derived_clipped_target_max_abs_error_rad=float(np.abs(clipped - measured).max()))


def write_report(output, metadata, mapping, per_unit, aggregates, raw):
    all_rows = [r for r in aggregates if r["scope"] == "all"]
    text = ["# 开机阶段动作曲线诊断", "", "2026-12-01；仅处理已有日志，新增训练、评估及 GPU 作业均为 0。", "",
            f"来源：`{metadata['source']}`；{metadata['units']} 个有效回合，种子 {metadata['seeds']}，"
            f"共 {metadata['steps']} 控制步。全部每轮 534 步 / 17.8 秒，成功 {metadata['successes']}/{metadata['units']}，原判据为 stage_timeout。", "",
            f"checkpoint SHA256：`{metadata['checkpoint_sha256'][0]}`。原始 job/evaluation/冻结计划副本见 `source_*.json`。", "",
            "## 观测结论", "",
            f"模型输出与实际下发的最大绝对差为 {metadata['prediction_vs_submitted_max_abs']:.1f}。"
            "预测曲线与下发曲线完全重合；下发记录位于控制器内部限幅之前。", "",
            "右臂第 4、6 关节的主要残差与目标越限同时出现。实际关节停在 USD 限位附近；"
            "锁定的 JointController._compute_goal 会按关节位置范围裁剪目标。下表的限幅参考是按此源码和资产限位计算的派生值，并非内部 target 实测。", "",
            "| 关节 | 下发对实测 MAE / 最大值(rad) | 越限步数/总步数 | 残差绝对和落在越限步的比例 | 派生限幅参考 MAE(rad) |", "|---|---:|---:|---:|---:|"]
    for r in all_rows:
        if r["joint"] in ("right_arm_joint4", "right_arm_joint6"):
            text.append(f"| {r['joint']} | {r['mae_rad']:.6f} / {r['max_abs_error_rad']:.6f} | "
                        f"{r['command_outside_limit_steps']}/{r['samples']} | {r['abs_error_share_at_outside_limit_steps']:.2%} | {r['derived_clipped_target_mae_rad']:.6f} |")
    text += ["", "躯干前 3 关节主要呈缓慢漂移；第 4 关节虽在自动缩放图中可见高频波动，其绝对幅度应按原始纵轴判断。"
             "双臂的细小波动在预测端和实测端都可见，不能把整段有意运动量都称作抖动。"
             "逐步差分、二阶差分、方向反转及真实速度已保留，属于描述统计，未额外设定物理失败判据。", "",
             "## 分关节统计（全部回合）", "",
             "| 关节 | MAE | RMSE | P95绝对误差 | 最大绝对误差 | 指令/实测二阶差分P95 |", "|---|---:|---:|---:|---:|---:|"]
    for r in all_rows:
        text.append(f"| {r['joint']} | {r['mae_rad']:.6f} | {r['rmse_rad']:.6f} | {r['p95_abs_error_rad']:.6f} | "
                    f"{r['max_abs_error_rad']:.6f} | {r['p95_abs_command_second_diff_rad']:.6f} / {r['p95_abs_measured_second_diff_rad']:.6f} |")
    text += ["", "单位均为 rad；二阶差分未乘 30²，不作为加速度估计。MAE 是当前下发绝对目标与同一步完成后实测关节位置之差。"
             "差分不跨回合；实测首差分包含恢复初态，指令首跳另列。未做角度环绕或轨迹间按步相减。", "",
             "## 异常时间点", "", "| 类型 | seed | 关节 | tick / 仿真秒 | 绝对值(rad) |", "|---|---:|---|---:|---:|"]
    for field, tickfield, label in (("max_abs_error_rad", "max_error_tick", "最大下发-实测残差"),
                                    ("max_abs_command_delta_rad", "max_command_delta_tick", "最大相邻指令变化"),
                                    ("max_abs_measured_delta_rad", "max_measured_delta_tick", "最大相邻实测变化")):
        r = max(per_unit, key=lambda x: x[field])
        text.append(f"| {label} | {r['seed']} | {r['joint']} | {r[tickfield]} / {r[tickfield]/30:.4f} | {r[field]:.6f} |")
    text += ["", "`anomaly_events.csv` 完整列出相邻变化绝对值 >0.1 rad、残差绝对值 >0.2 rad 的时间点；"
             "仅用于定位，非官方成功/失败阈值。`joint_statistics.csv` 另列首跳、峰值位置与排除前 1 秒的 MAE。", "",
             "## 2026 映射", "",
             "已核对固定 BEHAVIOR revision a8247a8cc1633fe1ca0cc66aa07243d46c64f155、实际 r1pro USD/YAML、"
             "官方模型 61 维 proprio 切片、23 维动作配置及已保存的开机场景 controller_groups。"
             "USD 关节图的广度优先顺序与快照目标吻合；未启动仿真查询。", "",
             "| 动作索引 | 含义 | 对应 qpos 索引 |", "|---|---|---|",
             "| 0,1,2 | 底盘归一化速度输入，x/y缩放到±0.75m/s、yaw到±1rad/s | 0,1,5；不能直接减位置 |",
             "| 3–6 | 躯干绝对位置 rad | 6,7,8,9 |",
             "| 7–13 | 左臂绝对位置 rad | 10,12,14,16,18,20,22 |",
             "| 14 | 左夹爪归一化指令 | 24,25；不能直接减位置 |",
             "| 15–21 | 右臂绝对位置 rad | 11,13,15,17,19,21,23 |",
             "| 22 | 右夹爪归一化指令 | 26,27；不能直接减位置 |", "",
             "快照控制器目标对实测静态差最大 4.36008e-5 rad，action_normalize=false；双臂与躯干为 position / 非 delta。"
             "全部 28 关节名、角度限位、配置、源码副本及 SHA256 在 `verified_mapping.json` / `mapping_source_*`。", "",
             "## 原数据与曲线索引", "",
             "每个回合目录包含原始 `trace.jsonl`（与来源 SHA256 一致）、`actions.csv`、`actions.npz`、`summary.json`、"
             "六组动作曲线及四张全量实测 qpos 图。NPZ 保留初始 qpos、逐步预测23/下发23/qpos28/qvel28、控制 tick、仿真时间及独立墙钟时间；原 JSONL 还保留恢复回执、truth 等全部原字段。", "",
             "| seed | 躯干三线图 | 左臂三线图 | 右臂三线图 | 原始数据 |", "|---:|---|---|---|---|"]
    for u, _ in sorted(raw, key=lambda x: x[0]["seed"]):
        path = next(p for p in output.glob("*/*/summary.json") if p.parent.name == u["unit_id"])
        rel = path.parent.relative_to(output).as_posix()
        text.append(f"| {u['seed']} | [torso]({rel}/torso.png) | [left]({rel}/left_arm.png) | [right]({rel}/right_arm.png) | "
                    f"[JSONL]({rel}/trace.jsonl) / [CSV]({rel}/actions.csv) / [NPZ]({rel}/actions.npz) |")
    text += ["", "[分回合18关节统计](joint_statistics.csv)、[按关节聚合统计](joint_aggregates.csv)（all 与 matched_seeds_42_46）、"
             "[全部28关节位置/速度统计](measured_joint_statistics.csv)、[数据索引](index.json)、[来源和总量](analysis_summary.json)、"
             "[文件SHA256清单](archive_manifest.json)。", "",
             "## 可解释范围与后续保留", "",
             "Train005/6000 用 eval006 开机种子42–46；Train007/6000 用 eval001 种子42–51。比较时另取共同种子42–46，"
             "种子相同也不代表两策略经历相同轨迹。Train005 eval007 是开门，不纳入。历史缺 seed/attempt 仅从相同 unit 的冻结计划取得，显式冲突仍拒绝，原日志不改写。", "",
             "预测是 policy wrapper 处理后的单步动作，缺少 ensemble 前 diffusion chunk/chunk id、控制器内部实际 target 和末端/按钮位姿；"
             "不能据此定位 chunk 边界、末端高度误差，亦不能证明越限是任务失败的唯一原因。", "",
             "后续已经批准的正式阶段评估继续保留每步 model_action、step.action、physical_state(qpos/qvel)、恢复初态和终态身份，"
             "沿用现有 progress/*.jsonl；终态后离线导出至同一 diagnostics/action_curves。此诊断不触发新回合、不修改策略/控制/判据。", ""]
    (output / "report.md").write_text("\n".join(text))


def summarize(output):
    index = json.loads((output / "index.json").read_text())
    assert not index["skipped"] and index["completed_units"]
    mapping = json.loads((output / "verified_mapping.json").read_text())
    pairs = [r for r in mapping["action_channels"] if r["group"] in ("torso", "left_arm", "right_arm")]
    stats_rows, events, raw = [], [], []
    for path in sorted(output.glob("*/*/actions.npz")):
        unit = json.loads((path.parent / "summary.json").read_text())
        assert sha(path.parent / "trace.jsonl") == unit["source_sha256"] == sha(Path(unit["source"]))
        with np.load(path) as arrays:
            data = {k: arrays[k] for k in arrays.files}
        assert len(data["tick"]) == unit["steps"] == 534
        assert np.array_equal(data["tick"], np.arange(1, 535))
        assert all(np.isfinite(v).all() for v in data.values())
        with (path.parent / "actions.csv").open() as f:
            assert sum(1 for _ in csv.reader(f)) == 535
        raw.append((unit, data))
        for row in pairs:
            i, j = row["action_index"], row["simulation_qpos_indices"][0]
            c, q, v = data["command"][:, i], data["qpos"][:, j], data["qvel"][:, j]
            dc, dq = np.diff(c), np.diff(np.r_[data["initial_qpos"][j], q])
            err = c - q
            s = dict(unit_id=unit["unit_id"], seed=unit["seed"], group=row["group"],
                     joint=row["physical_joints"][0], action_index=i, qpos_index=j,
                     **metrics(c, q, v, dc, dq, np.diff(dc), np.diff(dq)),
                     **limit_metrics(c, q, row["joint_position_limits_rad"]))
            s.update(initial_command_jump_rad=float(c[0] - data["initial_qpos"][j]),
                     max_error_tick=int(np.argmax(np.abs(err)) + 1),
                     max_command_delta_tick=int(np.argmax(np.abs(dc)) + 2),
                     max_measured_delta_tick=int(np.argmax(np.abs(dq)) + 1),
                     command_reversals_gt_001rad=int(np.sum((dc[:-1] * dc[1:] < 0) &
                                                          (np.abs(dc[:-1]) > .001) & (np.abs(dc[1:]) > .001))),
                     mae_after_first_second_rad=float(np.abs(err[30:]).mean()))
            stats_rows.append(s)
            for kind, values, start, threshold in (("tracking_abs_gt_0.2rad", err, 1, .2),
                                                    ("command_jump_abs_gt_0.1rad", dc, 2, .1),
                                                    ("measured_jump_abs_gt_0.1rad", dq, 1, .1)):
                for k in np.flatnonzero(np.abs(values) > threshold):
                    events.append(dict(unit_id=unit["unit_id"], seed=unit["seed"], joint=s["joint"],
                                       kind=kind, tick=int(k + start), sim_time_s=float((k + start) / 30),
                                       signed_value_rad=float(values[k])))
    assert len(raw) == index["completed_units"]
    aggregates = []
    for scope in ("all", "matched_seeds_42_46"):
        selected = [(u, d) for u, d in raw if scope == "all" or 42 <= u["seed"] <= 46]
        for row in pairs:
            i, j = row["action_index"], row["simulation_qpos_indices"][0]
            c = [d["command"][:, i] for _, d in selected]
            q = [d["qpos"][:, j] for _, d in selected]
            v = [d["qvel"][:, j] for _, d in selected]
            dc = [np.diff(x) for x in c]
            dq = [np.diff(np.r_[d["initial_qpos"][j], d["qpos"][:, j]]) for _, d in selected]
            aggregates.append(dict(scope=scope, units=len(selected), group=row["group"],
                                   joint=row["physical_joints"][0], action_index=i, qpos_index=j,
                                   **metrics(np.concatenate(c), np.concatenate(q), np.concatenate(v),
                                             np.concatenate(dc), np.concatenate(dq),
                                             np.concatenate([np.diff(x) for x in dc]),
                                             np.concatenate([np.diff(x) for x in dq])),
                                   **limit_metrics(np.concatenate(c), np.concatenate(q), row["joint_position_limits_rad"])))
    table(output / "joint_statistics.csv", stats_rows)
    dump(output / "joint_statistics.json", stats_rows)
    table(output / "joint_aggregates.csv", aggregates)
    dump(output / "joint_aggregates.json", aggregates)
    if events:
        table(output / "anomaly_events.csv", events)
    # All measured DOFs, including base and grippers, retain descriptive statistics.
    measured = []
    for u, d in raw:
        for j, name in enumerate(mapping["simulation_joint_names"]):
            q = d["qpos"][:, j]
            dq = np.diff(np.r_[d["initial_qpos"][j], q])
            measured.append(dict(unit_id=u["unit_id"], seed=u["seed"], qpos_index=j, joint=name,
                                 unit="m" if j in (0, 1, 2, 24, 25, 26, 27) else "rad",
                                 minimum=float(q.min()), maximum=float(q.max()),
                                 p95_abs_delta=float(np.quantile(np.abs(dq), .95)),
                                 max_abs_delta=float(np.abs(dq).max()),
                                 max_abs_velocity=float(np.abs(d["qvel"][:, j]).max())))
    table(output / "measured_joint_statistics.csv", measured)
    source = Path(index["source"])
    provenance = []
    for file in sorted(source.glob("*.json")) + sorted(source.glob("env*/*.json")):
        dest = output / ("source_" + "_".join(file.relative_to(source).parts))
        shutil.copy2(file, dest)
        provenance.append(dict(source=str(file), copy=dest.name, sha256=sha(dest)))
    metadata = dict(source=index["source"], units=len(raw), steps=sum(u["steps"] for u, _ in raw),
                    seeds=sorted(u["seed"] for u, _ in raw), successes=sum(bool(u["success"]) for u, _ in raw),
                    checkpoint_sha256=sorted(set(u["checkpoint_sha256"] for u, _ in raw)),
                    prediction_vs_submitted_max_abs=float(max(np.abs(d["prediction"] - d["command"]).max() for _, d in raw)),
                    event_thresholds="Descriptive screens, not physical failure criteria: command/measured delta >0.1rad, tracking >0.2rad; no angle wrapping.",
                    differences="First differences never cross unit boundaries; measured first difference includes restored qpos, command first difference excludes initial jump (reported separately).",
                    clipping="Derived clipped target uses USD radian joint limits and pinned JointController._compute_goal clipping; it is a computed reference, not a logged internal target.",
                    provenance=provenance,
                    analysis_code=[dict(path=str(p), sha256=sha(p)) for p in
                                   (Path("scripts/plot_b1k2026_stage_actions.py"), Path(__file__))])
    dump(output / "analysis_summary.json", metadata)
    write_report(output, metadata, mapping, stats_rows, aggregates, raw)
    files = [p for p in sorted(output.rglob("*")) if p.is_file() and p.name != "archive_manifest.json"]
    dump(output / "archive_manifest.json", dict(files=[dict(path=str(p.relative_to(output)), bytes=p.stat().st_size,
                                                            sha256=sha(p)) for p in files]))
    print(json.dumps({k: metadata[k] for k in ("source", "units", "steps", "seeds", "prediction_vs_submitted_max_abs")}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    audit = sub.add_parser("verify")
    audit.add_argument("output", type=Path)
    audit.add_argument("--behavior", type=Path, required=True)
    audit.add_argument("--asset", type=Path, required=True)
    audit.add_argument("--model-mapping", type=Path, required=True)
    audit.add_argument("--snapshot", type=Path, required=True)
    sub.add_parser("summarize").add_argument("output", type=Path)
    args = vars(parser.parse_args())
    mode = args.pop("mode")
    (verify if mode == "verify" else summarize)(**args)
