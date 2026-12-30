"""Single fixed registry of reusable engineering test recipes.

Each recipe uses the existing committed-script runner, not a second launcher.
The listed data sampling diagnostic is not a certified full-dataset analysis.
"""
import copy
from workbench.mcp import train002_gradient_gate as train002
from workbench.mcp import paired_door_archive_gate as archive
from workbench.mcp import control_scan_gate as scan

RECIPES = {
    scan.RECIPE:dict(title="Task40 QNEXT示教夹爪时序全量CPU扫描",
        script=scan.ENTRY,runtime_profile="a100_repo_cpu",artifacts=[scan.ARTIFACT],
        timeout_seconds=300,data_id=scan.DATA_ID),
    archive.RECIPE:dict(title="Task40 固定归档开门配对的只读 CPU 检查",
        script=archive.ENTRY,runtime_profile="service",artifacts=[archive.ARTIFACT],
        timeout_seconds=archive.TIMEOUT,data_id=archive.DATA_ID),
    **{f"train002_gradient_{n}":dict(title=f"Train002 20k 固定只读梯度诊断 ({n}窗)",
        script=train002.ENTRY,runtime_profile="a100_repo_cpu",artifacts=[train002.ARTIFACT],
        timeout_seconds=300,data_id=train002.DATA_ID,registered_windows=n) for n in (1,24)},
    "stage_motion_space": dict(title="Task40 同阶段构型与速度可操作空间",script="tests/engineering/task40_stage_motion_space.py",
        runtime_profile="gr00t_cpu",artifacts=["stage_motion_space.json"],timeout_seconds=240,data_id="task40_stage_native"),
    "cpu_autograd": dict(title="CPU 梯度与图像回传",script="tests/engineering/torch_image_probe.py",
        runtime_profile="gr00t_cpu",artifacts=["torch.json","frame.png"],timeout_seconds=120),
    "cuda_autograd": dict(title="4090 CUDA 梯度与显存",script="tests/engineering/cuda_probe.py",
        runtime_profile="gr00t_gpu",artifacts=["cuda.json"],timeout_seconds=120),
    "dataset_integrity": dict(title="Task40 数据完整性和维度",script="tests/engineering/dataset_probe.py",
        runtime_profile="gr00t_cpu",artifacts=["dataset.json"],timeout_seconds=120,data_id="task40_native"),
    "full_action_distribution": dict(title="Task40 全量原始动作分位数",script="tests/engineering/full_action_distribution.py",
        runtime_profile="gr00t_cpu",artifacts=["full_distribution.json"],timeout_seconds=240,data_id="task40_native"),
    "action_distribution": dict(title="Task40 动作分布抽样",script="tests/engineering/action_distribution.py",
        runtime_profile="gr00t_cpu",artifacts=["distribution.json"],timeout_seconds=120,data_id="task40_native"),
}

def list_recipes():
    return [dict(id=k,**copy.deepcopy(v),parameters=(
        ["data_split"] if v.get("data_id") and k not in (archive.RECIPE,scan.RECIPE) else ["gpu_index"] if v["runtime_profile"]=="gr00t_gpu" else []))
        for k,v in RECIPES.items()]

def resolve(recipe, data_split=None, gpu_index=None):
    if recipe not in RECIPES:
        raise ValueError("unknown registered diagnostic")
    cfg=copy.deepcopy(RECIPES[recipe])
    cfg.pop("title")
    windows=cfg.pop("registered_windows",None)
    if windows is not None:
        if data_split != "validation":
            raise ValueError("Train002 gradient uses validation only")
        cfg.update(data_split=data_split,script_args=["--windows",str(windows)])
    elif recipe==scan.RECIPE:
        if data_split is not None:
            raise ValueError("fixed Task40 scan covers both splits")
        cfg.update(script_args=list(scan.ARGS))
    elif recipe==archive.RECIPE:
        if data_split is not None:
            raise ValueError("this fixed archive has no selectable subset")
    elif cfg.get("data_id"):
        if data_split not in ("train","validation"):
            raise ValueError("explicit train or validation split required")
        cfg.update(data_split=data_split,script_args=["--split",data_split])
    elif data_split is not None:
        raise ValueError("this diagnostic has no data split")
    if cfg["runtime_profile"]=="gr00t_gpu":
        if type(gpu_index) is not int or gpu_index<0:
            raise ValueError("explicit local GPU index required")
        cfg["gpu_index"]=gpu_index
    elif gpu_index is not None:
        raise ValueError("this diagnostic is CPU-only")
    return cfg
