"""Disabled-by-default notification observer; never controls experiment jobs."""
from __future__ import annotations

import base64
from contextlib import closing
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
import logging
import math
import os
from pathlib import Path
import re
import sqlite3
import shutil
import subprocess
import threading
import time
from urllib.parse import urlsplit
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener, HTTPRedirectHandler, ProxyHandler
import uuid
from workbench.episode_validity import episode_validity_summary

EVENTS = ("training_start", "training_complete", "evaluation_complete",
          "evaluation_start", "evaluation_anomaly", "exception", "gpu_queue", "daily", "issue_result")
GITHUB_REPO = "goudan009/memory_vla"
GITHUB_PUBLIC_MIN_POLL = 180
GITHUB_PUBLIC_CACHE_TTL = 30
_github_public_cache = {}
_github_public_backoff_until = 0.0
_github_public_lock = threading.Lock()
_logger = logging.getLogger(__name__)
ACTIVE = {"starting","loading","running","training","started","launching","initializing","resuming","validating","saving_checkpoint"}
COMPLETE = {"complete","completed","succeeded","success","finished"}
FAILED = {"failed","error","exited","crashed","timeout","interrupted"}
WAITING = {"queued","waiting","waiting_for_gpu","waiting_for_gpus","pending"}
TZ = timezone(timedelta(hours=8))


def _github_cli_path():
    """Resolve gh from PATH, then the standard per-user install location."""
    executable = shutil.which("gh")
    if executable:
        return executable
    candidate = Path.home()/".local"/"bin"/"gh"
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return str(candidate)
    raise FileNotFoundError("GitHub CLI is unavailable")


def github_error_category(exc):
    """Return a safe diagnostic category without exposing command output."""
    category = getattr(exc, "category", None)
    if category:
        return category
    if isinstance(exc, FileNotFoundError):
        return "github_cli_unavailable"
    if isinstance(exc, (TimeoutError, subprocess.TimeoutExpired)):
        return "github_timeout"
    if isinstance(exc, HTTPError):
        if exc.code == 401:
            return "github_auth_failed"
        if exc.code == 403:
            remaining = exc.headers.get("X-RateLimit-Remaining") if exc.headers else None
            return "github_rate_limited" if remaining == "0" else "github_forbidden"
        if exc.code == 429:
            return "github_rate_limited"
        return "github_http_error"
    if isinstance(exc, subprocess.CalledProcessError):
        detail = " ".join(str(part or "") for part in (exc.stdout, exc.stderr)).lower()
        if "rate limit" in detail or "secondary rate" in detail:
            return "github_rate_limited"
        if re.search(r"\b401\b|unauthorized|authentication failed", detail):
            return "github_auth_failed"
        if re.search(r"\b403\b|forbidden", detail):
            return "github_forbidden"
        if "timed out" in detail or "timeout" in detail:
            return "github_timeout"
        if "could not resolve" in detail or "connection" in detail or "network" in detail:
            return "github_network_error"
        return "github_command_failed"
    if isinstance(exc, URLError):
        return "github_network_error"
    if isinstance(exc, ConnectionError):
        return "github_network_error"
    if isinstance(exc, ValueError):
        return "github_invalid_response"
    return "github_unavailable"


class GitHubReadError(RuntimeError):
    def __init__(self, category):
        super().__init__(category)
        self.category = category


def github_read(path):
    """Use the installed read-only GitHub CLI and its existing credentials."""
    result = subprocess.run([_github_cli_path(), "api", "--method", "GET", path],
                            stdin=subprocess.DEVNULL, capture_output=True,
                            text=True, check=True, timeout=20)
    return json.loads(result.stdout)


def github_public_read(path):
    """Read only the fixed public repository without credentials as a fallback."""
    if not (path == f"repos/{GITHUB_REPO}" or path.startswith(f"repos/{GITHUB_REPO}/")):
        raise ValueError("unexpected GitHub path")
    if "//" in path or ".." in path:
        raise ValueError("unexpected GitHub path")
    now = time.time()
    global _github_public_backoff_until
    with _github_public_lock:
        if now < _github_public_backoff_until:
            raise GitHubReadError("github_rate_limited")
        cached = _github_public_cache.get(path)
        if cached and now - cached[0] < GITHUB_PUBLIC_CACHE_TTL:
            return cached[1]
    request = Request(
        f"https://api.github.com/{path}",
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "memory-vla-workbench-notifications",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    try:
        with build_opener(NoRedirect()).open(request, timeout=10) as response:
            value = json.loads(response.read())
    except HTTPError as exc:
        if exc.code in (403, 429):
            with _github_public_lock:
                _github_public_backoff_until = time.time() + GITHUB_PUBLIC_MIN_POLL
        raise GitHubReadError(github_error_category(exc)) from exc
    except (URLError, TimeoutError, ValueError) as exc:
        raise GitHubReadError(github_error_category(exc)) from exc
    with _github_public_lock:
        _github_public_cache[path] = (time.time(), value)
    return value


def github_time(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


def issue_message(issue, status, link, summary):
    title = " ".join(str(issue["title"]).split())[:120]
    summary = " ".join(summary.split())[:240]
    return f"GitHub Issue #{issue['number']} · {title}\n状态：{status}\n{link}\n摘要：{summary}"


def pull_request_message(pr, status, link, summary):
    title = " ".join(str(pr["title"]).split())[:120]
    summary = " ".join(summary.split())[:240]
    return f"GitHub PR #{pr['number']} · {title}\n状态：{status}\n{link}\n摘要：{summary}"


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None

def validate_url(provider, url):
    u = urlsplit(url)
    if u.scheme != "https" or u.username or u.password or u.fragment or u.port is not None:
        raise ValueError("仅允许官方 HTTPS Webhook")
    if provider == "feishu":
        if u.netloc != "open.feishu.cn" or u.query or not re.fullmatch(r"/open-apis/bot/v2/hook/[A-Za-z0-9_-]+", u.path):
            raise ValueError("飞书 Webhook 格式错误")
    elif provider == "wecom":
        if u.netloc != "qyapi.weixin.qq.com" or u.path != "/cgi-bin/webhook/send" or not re.fullmatch(r"key=[A-Za-z0-9_-]+", u.query):
            raise ValueError("企业微信 Webhook 格式错误")
    else:
        raise ValueError("不支持的渠道")
    return url

def feishu_signature(secret, timestamp):
    key = f"{timestamp}\n{secret}".encode()
    return base64.b64encode(hmac.new(key, b"", hashlib.sha256).digest()).decode()

def payload(config, message, now):
    if config["provider"] == "wecom":
        return {"msgtype":"text","text":{"content":message[:1800]}}
    p = {"msg_type":"interactive","card":research_card(message)}
    if config.get("secret"):
        p.update(timestamp=str(int(now)), sign=feishu_signature(config["secret"], int(now)))
    return p

def research_card(message):
    """Render stored plain-text events as Feishu cards; old outbox rows remain compatible."""
    lines = message.splitlines()
    first = lines[0] if lines else "科研通知"
    title, color = "科研通知", "blue"
    if first in ("评估矩阵", "评估完成 · 评估矩阵") and len(lines)>1:
        complete=first.startswith("评估完成")
        info=lines[1:3] if complete else lines[1:2]
        rows=lines[3:] if complete else lines[2:]
        return {"config":{"wide_screen_mode":True},
                "header":{"template":"green" if complete else "blue","title":{"tag":"plain_text","content":first}},
                "elements":[{"tag":"div","text":{"tag":"plain_text","content":line}} for line in info]+[{"tag":"hr"}]+
                [{"tag":"div","fields":[{"is_short":True,"text":{"tag":"plain_text","content":parts[0]}},
                {"is_short":True,"text":{"tag":"plain_text","content":" · ".join(parts[1:])}}]} for parts in (line.split(" | ") for line in rows)]}
    if first == "当前实验概览":
        title, color = "当前实验概览", "blue"
    elif first.startswith("MemoryVLA 通知测试"):
        title, color = "通知连接测试", "green"
    elif "科研日报" in first or "通知事件汇总" in first:
        title, color = "每日科研简报", "blue"
    elif "疑似空闲 GPU" in first:
        title, color = "GPU 调度提醒", "orange"
    elif first == "评估运行异常":
        title, color = first, "red"
    elif first.startswith("GitHub Issue #"):
        title, color = first, "blue"
    else:
        kind, _, status = first.partition(" ")
        if status in FAILED:
            title, color = kind+"异常", "red"
        elif status in COMPLETE:
            title, color = kind+"完成", "green"
        elif status in ACTIVE:
            title, color = kind+"开始", "blue"
    def plain(value):
        return {"tag":"plain_text","content":str(value)[:500]}
    elements = []
    if title == "每日科研简报":
        labels = dict(training_start="训练启动",training_complete="训练完成",
                      evaluation_start="评估启动",evaluation_complete="评估完成",
                      exception="异常事件",gpu_queue="调度提醒")
        try:
            counts = json.loads(lines[1])
            elements.append({"tag":"div","text":plain(first)})
            lines = [f"{label}：{counts.get(key,0)}" for key,label in labels.items()] + lines[2:]
            lines.extend(message.splitlines()[2:])
        except (ValueError, IndexError, AttributeError):
            pass
    else:
        lines = lines[1:] if title != "科研通知" and len(lines)>1 else lines
    priority = ("成功率：","原生成功率：","成功回合：","原始成功率：","步数：","Loss：")
    highlights = [v for v in lines if v.startswith(priority)]
    if highlights:
        elements.append({"tag":"div","text":plain("  |  ".join(highlights))})
        elements.append({"tag":"hr"})
    fields = []
    for line in lines:
        if line in highlights:
            continue
        if "：" in line and len(line)<180:
            fields.append({"is_short":True,"text":plain(line)})
        else:
            if fields:
                elements.append({"tag":"div","fields":fields}); fields=[]
            elements.append({"tag":"div","text":plain(line)})
    if fields:
        elements.append({"tag":"div","fields":fields})
    return {"config":{"wide_screen_mode":True},"header":{"template":color,"title":plain(title)},"elements":elements}

def send(config, message, now):
    url = validate_url(config["provider"], config["url"])
    req = Request(url, json.dumps(payload(config,message,now),ensure_ascii=False).encode(),
                  {"Content-Type":"application/json"}, method="POST")
    # TLS verification is retained, redirects and environment proxies disabled.
    with build_opener(ProxyHandler({}), NoRedirect()).open(req, timeout=6) as response:
        result = json.loads(response.read(65536))
    code = result.get("errcode") if config["provider"]=="wecom" else result.get("code",result.get("StatusCode"))
    if type(code) is not int or code != 0:
        raise RuntimeError("platform_rejected")

def job_identity(row):
    return next((str(row[k]) for k in ("id","job_id","run","training_run_id","folder") if row.get(k)), None)

def state(row):
    return str(row.get("state") or row.get("status") or "").lower()

# Read only the registered local output tree, never a path supplied by an alert.
ANOMALY_ROOT = Path(__file__).resolve().parents[1] / "Output" / "B1k2026"


def runtime_anomalies(row):
    from benchmarks.b1k2026.evaluation.wb_watchdog import ALERT_FILE, read_alerts
    if (row.get("device", "local") != "local" or row.get("registry_source","local") != "local" or
            (row.get("task40_controls") or {}).get("task40_wb_avoidance") != "v1" or not row.get("output")):
        return
    root = Path(row["output"])
    if not root.is_relative_to(ANOMALY_ROOT) or root.resolve() != root or not root.is_dir():
        return
    for directory in [root, *root.glob("env[0-9][0-9]")]:
        if directory.is_symlink() or not directory.is_dir():
            continue
        env = "single" if directory==root else directory.name
        for event in read_alerts(directory/ALERT_FILE):
            if (event.get("job_id") != job_identity(row) or event.get("env") != env or
                    type(event.get("tick")) is not int or not isinstance(event.get("metrics"),dict)):
                continue
            yield event


def anomaly_message(row, event):
    metrics = event["metrics"]
    pairs = metrics.get("top_triggered_pairs")
    ident = job_identity(row)
    lines = ["评估运行异常", f"评估：{row.get('display_evaluation_name') or Path(row['output']).name}",
             f"作业：{ident}", f"环境：{event['env']}", f"红线：{event['rule']}", f"步数：{event['tick']}"]
    for key,label,fmt in (("mean_elapsed_ms","避障均耗时","ms"), ("geometry_query_ms","几何查询","ms"),
                          ("intervention_rate","介入率","%"), ("dominant_pair_rate","首要对占比","%"),
                          ("native_step_ms","当前128步均耗时","ms"), ("previous_window_ms","上个128步","ms")):
        v = metrics.get(key)
        if type(v) in (float,int) and math.isfinite(v):
            lines.append(f"{label}：{v:.1%}" if fmt=="%" else f"{label}：{v:.1f} ms")
    if isinstance(pairs,dict):
        for i,(pair,count) in enumerate(list(pairs.items())[:3],1):
            if type(count) is int:
                lines.append(f"触发对{i}：{' '.join(pair.split())[:180]}（{count}步）")
    return "\n".join(lines)


NAVIGATION_OBSERVATION_MODE = "task40-navigation-door-window-v1"
REAL_NAV_ANCHOR = "task40-real-navigation-anchor-ab-v1"
NAVIGATION_OBSERVATION_MODES = (NAVIGATION_OBSERVATION_MODE, REAL_NAV_ANCHOR)
CONTINUOUS_BOUNDARY_PROTOCOL = "task40-nav-door-boundary-v2"


def navigation_observation_job(row):
    """Recognize only the explicit engineering protocol, even in compact inventory."""
    sources = [row, row.get("stage_plan"), row.get("evaluation_request"),
               row.get("request"), row.get("stage_summary")]
    return (any(isinstance(source, dict) and source.get("navigation_observation_mode") in NAVIGATION_OBSERVATION_MODES
                for source in sources)
            or any(isinstance(source, dict)
                   and source.get("continuous_boundary_protocol") == CONTINUOUS_BOUNDARY_PROTOCOL
                   for source in sources))


def navigation_observation_completion(row):
    """Raw observation only; never use a shadow gate as a scoring result."""
    stage = row.get("stage_summary")
    if row.get("continuous_boundary_protocol") == CONTINUOUS_BOUNDARY_PROTOCOL:
        boundary = row.get("continuous_boundary") or (stage.get("continuous_boundary") if isinstance(stage, dict) else None)
        shadow = row.get("legacy_shadow") or (stage.get("legacy_shadow") if isinstance(stage, dict) else None)
        if not isinstance(boundary, dict):
            return "连续导航 → 开门边界观察：暂无可核验终态；不计科研成绩"
        def field(source, key):
            value = source.get(key) if isinstance(source, dict) else None
            return str(value) if type(value) in (int, float, str, bool) else "未知"
        denominator = boundary.get("ordered_sequence_denominator")
        successes = boundary.get("ordered_sequence_successes")
        if (type(denominator) is int and denominator > 0 and type(successes) is int
                and 0 <= successes <= denominator
                and isinstance(boundary.get("ordered_sequence_success_rate"), (int, float))):
            ordered = f"{successes}/{denominator}（{boundary['ordered_sequence_success_rate']:.0%}）"
        else:
            ordered = "未知（无可评估分母）"
        outcomes = boundary.get("ordered_sequence_outcomes")
        outcome_text = ("、".join(f"{name} {count}" for name, count in sorted(outcomes.items())
                                if isinstance(name, str) and type(count) is int and count > 0)
                        if isinstance(outcomes, dict) else "") or "未知"
        lines = ["连续导航 → 开门边界观察（工程结果 · 不计科研分母）",
                 f"实际有效 / 无效：{field(boundary, 'valid')} / {field(boundary, 'invalid')}；控制步：{field(boundary, 'actual_steps')}",
                 f"物理事件：native Open {field(boundary, 'native_open_any')}；铰链到 80° {field(boundary, 'raw_hinge_80_any')}；开度到 80° {field(boundary, 'opening_80_any')}；严格开门 hold {field(boundary, 'strict_open_hold_any')}；同拍开门 {field(boundary, 'strict_open_same_tick_count')}",
                 f"新有序目标：{ordered}；结局：{outcome_text}（不使用旧 sequence_success）"]
        if isinstance(shadow, dict):
            units = shadow.get("units")
            if isinstance(units, list):
                valid = sum(u.get("valid", 0) for u in units if isinstance(u, dict) and type(u.get("valid")) is int)
                invalid = sum(u.get("invalid", 0) for u in units if isinstance(u, dict) and type(u.get("invalid")) is int)
                lines.append(f"原门禁 shadow：有效 / 无效 {valid} / {invalid}（仅对照，不替代实际观察）")
        execution = row.get("execution_summary") or (stage.get("execution_summary") if isinstance(stage, dict) else None)
        if isinstance(execution, dict) and execution.get("schema") == "b1k2026-execution-summary-v1":
            coverage = execution.get("coverage") if isinstance(execution.get("coverage"), dict) else {}
            complete, listed = coverage.get("complete_episodes"), coverage.get("listed_episodes")
            coverage_text = (f"{complete}/{listed}" if type(complete) is int and type(listed) is int
                             else "未知")
            episode_rows = execution.get("episodes") if isinstance(execution.get("episodes"), list) else []
            def aggregate_count(key):
                values = [item.get("summary", {}).get("execution_counts", {}).get(key)
                          if isinstance(item, dict) and isinstance(item.get("summary"), dict) else None
                          for item in episode_rows]
                if (not values or len(values) != len(episode_rows)
                        or any(not isinstance(value, dict) or value.get("status") != "recorded"
                                      or type(value.get("value")) is not int or value["value"] < 0
                                      for value in values)):
                    return "未知"
                return str(sum(value["value"] for value in values))
            clamp_values = [joint.get("safety_clamp_ticks")
                            for item in episode_rows if isinstance(item, dict)
                            for joint in (item.get("summary", {}).get("position", {}).get("by_joint", {}) or {}).values()
                            if isinstance(joint, dict)]
            clamp_text = (str(sum(clamp_values)) if clamp_values
                          and all(type(value) is int and value >= 0 for value in clamp_values) else "未知")
            lines.append("执行证据覆盖：" + coverage_text + "；策略调用 / 应用调用 / 环境 step / 确认控制步 / 动作块：" +
                         " / ".join(aggregate_count(key) for key in (
                             "policy_forward_including_transport", "apply_actions_calls", "native_step_calls",
                             "application_acknowledged_control_steps", "action_blocks")) +
                         f"；安全限幅触发：{clamp_text}（限幅不是实际跟踪误差）")
        return "\n".join(lines)
    observation = stage.get("navigation_observation") if isinstance(stage, dict) and stage.get("navigation_observation_mode") in NAVIGATION_OBSERVATION_MODES else None
    if row.get('navigation_observation_mode')==REAL_NAV_ANCHOR or (isinstance(stage,dict) and stage.get('navigation_observation_mode')==REAL_NAV_ANCHOR):
        if not isinstance(observation,dict) or observation.get('research_denominator_eligible') is not False:
            return "真实导航锚 A/B 工程观察：暂无可核验终态；不计科研成绩"
        return ("真实导航锚 A/B 工程观察（不计科研成绩）\n"
                f"实际锚：{observation.get('anchors_captured','未知')}；同锚合法配对：{observation.get('pairs_valid','未知')}；无锚：{observation.get('no_anchor_count','未知')}。"
                "逐分支门角与视频区间见工作台。")
    lines = ["工程观察 · 导航门口连续观察（不计科研分母）", "每回合预算：2418 控制步"]
    if not isinstance(observation, dict) or observation.get("research_denominator_eligible") is not False:
        return "\n".join([*lines, "有效回合、实际控制步与终止状态：未知（尚未取得可核验记录）"])
    def count(value):
        return value if type(value) is int and value >= 0 else None
    def label(value):
        return str(value) if value is not None else "未知"
    valid = count(observation.get("eligible_valid"))
    actual = observation.get("actual_steps")
    if not isinstance(actual, list) or valid is None or len(actual) > valid:
        actual = []
    actual = [n if type(n) is int and 0 <= n <= 2418 else None for n in actual]
    known = sum(n is not None for n in actual)
    unknown = valid-known if valid is not None else None
    planned = count(stage.get("planned_units"))
    recorded = count(stage.get("recorded_units"))
    invalid = recorded-valid if recorded is not None and valid is not None and recorded >= valid else None
    def outcome(key):
        value = count(observation.get(key))
        return value if value is not None and valid is not None and value <= valid else None
    lines += [f"计划回合：{label(planned)}；有效回合：{label(valid)}；无效回合：{label(invalid)}",
              "实际控制步："+ (", ".join(label(n) for n in actual[:20]) if actual else "未知") + ("（其余见工作台）" if len(actual)>20 else ""),
              f"实际步数未知回合：{label(unknown)}；完成预算：{label(outcome('completed_budget'))}；环境终止：{label(outcome('native_terminated'))}"]
    return "\n".join(lines)


def full_task40(row):
    return (not navigation_observation_job(row)
            and row.get("task_id") in ("make_microwave_popcorn", "task040", 40)
            and not row.get("evaluation_stage_ids")
            and row.get("stage_protocol") != "diagnostic-stage-v1")


def ordered_completion(row):
    report = row.get("ordered_stage_report") or {}
    if report.get("status") != "complete":
        return "有序阶段报告：未知（尚未取得可核验报告）"
    scope = "工程专项 · 不计科研分母" if report.get("scope")=="engineering" else "完整任务有序阶段"
    lines = [scope, f"有效回合：{report['valid']}；无效：{report['invalid']}；有效性未知：{report['validity_unknown']}",
             "阶段 | 有序达到 | 未观察到有序推进 | 未知"]
    for stage in report["stages"]:
        lines.append(f"{stage['label']} | {stage['reached']} | {stage['not_reached']} | {stage['unknown']}")
    early = next((v for v in report.get("events", []) if v.get("id") == "early_start"), None)
    if early is not None:
        lines.append(f"独立事件：提前启动 {early['observed']}；未知 {early['unknown']}")
    return "\n".join(lines)


def message_for(kind, row):
    ident = job_identity(row)
    title = {"training":"训练","evaluation":"评估","inference":"推理"}[kind]
    fields = [f"{title} {state(row)}"]
    if kind == "evaluation" and navigation_observation_job(row):
        # Ordinary score fields or stale historical counters may coexist in an
        # inventory row; never publish them for an engineering observation.
        return "\n".join([fields[0], completion_summary(row)])
    if kind == "evaluation" and row.get("evaluation_category") == "engineering":
        return "\n".join([fields[0], completion_summary(row)])
    ordered_full = kind=="evaluation" and full_task40(row)
    # Extract only bounded, explicit experiment identifiers; never publish filesystem paths.
    row = dict(row)
    if not row.get("display_version") and re.fullmatch(r"V[0-9._]+",str(row.get("name",""))):
        row["display_version"] = row["name"]
    checkpoint = str(row.get("checkpoint") or "")
    match = re.search(r"/(train[0-9]+)/step([0-9]+)(?:/|$)",checkpoint)
    if match:
        fields.append("训练编号："+match.group(1))
        fields.append("Checkpoint："+str(int(match.group(2)))+" 步")
    if row.get("task_id") == "make_microwave_popcorn":
        row["task_id"] = "Task40 · 微波炉爆米花"
    if kind=="training":
        run_name = next((row[k].strip() for k in ("display_training_name","training_run_name","name")
                         if isinstance(row.get(k),str) and row[k].strip()), "")
        if run_name:
            fields.append("实验："+run_name[:100])
        purpose = next((row[k].strip() for k in ("experiment_purpose","training_purpose","purpose","objective","hypothesis","notes")
                        if isinstance(row.get(k),str) and row[k].strip()), "")
        if purpose and not re.fullmatch(r"auto[-_:]?[0-9a-f-]{20,}",purpose,re.IGNORECASE):
            fields.append("实验目的："+" ".join(purpose.split())[:240])
    # Only publish whitelisted fields, not arbitrary log text / secrets.
    for key,label in (("display_version","版本"),("task_id","任务"),("step","步数"),
                      ("max_steps","计划步数"),("display_evaluation_name","评估编号"),("evaluation_purpose","验证内容"),("planned_episodes","计划回合"),("completed_episodes","已完成回合"),
                      ("valid_episodes","有效回合"),("successful_episodes","成功回合"),
                      ("success_count","成功回合"),("success_rate","原始成功率"),
                      ("loss","Loss"),("device","设备")):
        value = row.get(key)
        if isinstance(value,(int,float)) or (key in ("display_version","task_id","device","display_evaluation_name","evaluation_purpose") and isinstance(value,str)):
            fields.append(f"{label}：{str(value)[:100]}")
    if kind=="evaluation":
        n=row.get("valid_episodes")
        k=row.get("successful_episodes",row.get("success_count"))
        if type(n) is int and type(k) is int and 0<=k<=n and n>0:
            fields.append(f"成功率：{k}/{n}（{k/n:.0%}）")
    metrics = row.get("native_metrics")
    if kind=="evaluation" and isinstance(metrics,list) and metrics:
        validity=episode_validity_summary(metrics)
        valid=[m for m in metrics if isinstance(m,dict) and m.get("valid") is True]
        if validity["episodes_validity_unknown"]:
            fields.append(f"有效性未知回合：{validity['episodes_validity_unknown']}")
        if valid:
            known=[m for m in valid if type(m.get("success")) is bool]
            if len(known)==len(valid):
                successful=sum(m["success"] for m in known)
                fields.append(f"原生成功率：{successful}/{len(valid)}（{successful/len(valid):.0%}）")
            else:
                fields.append("原生成绩：部分回合缺少成功标记，不计算成功率")
    stage = row.get("stage_summary")
    if isinstance(stage, dict):
        for k in ("valid_units","successful_units","planned_units"):
            if type(stage.get(k)) is int:
                fields.append(f"{dict(valid_units='有效阶段',successful_units='成功阶段',planned_units='计划阶段')[k]}：{stage[k]}")
    if kind == "evaluation" and not metrics and not stage and not any(k in row for k in ("success_count","successful_episodes","success_rate")):
        fields.append("成绩未记录于当前作业快照，请在工作台查看。")
    if any(x.startswith("原生成功率：") for x in fields):
        fields=[x for x in fields if not x.startswith(("成功率：","原始成功率："))]
    elif any(x.startswith("成功率：") for x in fields):
        fields=[x for x in fields if not x.startswith("原始成功率：")]
    if ordered_full:
        fields=[x for x in fields if not x.startswith(("成功率：","原生成功率：","原始成功率：","成功回合：","原生成绩：","成绩未记录"))]
    return "\n".join(dict.fromkeys(fields))

def evaluation_counts(row):
    """Return observed successes / valid outcomes, never treating missing results as failures."""
    stage=row.get("stage_summary")
    if navigation_observation_job(row):
        raw = stage.get("navigation_observation") if isinstance(stage, dict) and stage.get("navigation_observation_mode") in NAVIGATION_OBSERVATION_MODES else None
        n = raw.get("eligible_valid") if isinstance(raw, dict) and raw.get("research_denominator_eligible") is False else None
        return None, n if type(n) is int and n >= 0 else None
    if row.get("evaluation_category") in ("engineering", "archived", "no_valid_result"):
        return None, None
    native=row.get("native_metrics")
    metrics=row.get("metrics")
    def counts(k,n):
        return (k,n) if type(k) is int and type(n) is int and n>=0 and 0<=k<=n else None
    if row.get("evaluation_stage_ids") and isinstance(stage,dict):
        pair=counts(stage.get("successful_units"),stage.get("valid_units"))
        if pair is not None:
            return pair
    if isinstance(metrics,dict) and not metrics.get("episodes_outcome_unknown"):
        pair=counts(metrics.get("episodes_successful"),metrics.get("episodes_valid"))
        if pair is not None:
            return pair
    if isinstance(native,list) and native:
        valid=[m for m in native if isinstance(m,dict) and m.get("valid") is True]
        return (sum(m["success"] for m in valid),len(valid)) if all(type(m.get("success")) is bool for m in valid) else (None,len(valid))
    return counts(row.get("successful_episodes",row.get("success_count")),row.get("valid_episodes")) or (None,row.get("valid_episodes"))

def completion_summary(row):
    k,n=evaluation_counts(row)
    metrics=row.get("metrics") if isinstance(row.get("metrics"),dict) else {}
    unknown=row.get("validity_unknown_episodes",metrics.get("episodes_validity_unknown"))
    if row.get("evaluation_category") == "engineering":
        result="工程结果；不计科研成绩"
    elif type(unknown) is int and unknown>0 and n==0:
        result="有效性未知"
    else:
        result=f"{k}/{n}（{k/n:.0%}）" if k is not None and n>0 else "无有效结果" if n==0 else "暂未读取到"
    fields=[]
    if row.get("display_evaluation_name"):
        fields.append("评估编号："+str(row["display_evaluation_name"])[:70])
    if row.get("evaluation_purpose"):
        fields.append("验证内容："+str(row["evaluation_purpose"])[:100])
    fields.append(navigation_observation_completion(row) if navigation_observation_job(row) else
                  "工程结果；不计科研成绩" if row.get("evaluation_category") == "engineering" else
                  ordered_completion(row) if full_task40(row) else "成功率："+result)
    if type(unknown) is int and unknown>0:
        fields.append(f"有效性未知回合：{unknown}")
    return "\n".join(fields)

def evaluation_matrix(row, rows, *, completed=False):
    if navigation_observation_job(row):
        return "\n".join(["评估完成 · 工程观察" if completed else "工程观察 · 导航到开门", completion_summary(row)])
    if row.get("evaluation_category") == "engineering":
        return "\n".join(["评估完成 · 工程记录" if completed else "工程评估记录", completion_summary(row)])
    from workbench.experiments.evaluation_ledger import STAGES
    checkpoint = str(row.get("checkpoint") or "")
    match = re.search(r"/(train[0-9]+)/step([0-9]+)(?:/|$)", checkpoint)
    version = str(row.get("display_version") or row.get("name") or "")
    if not match or not checkpoint:
        if completed:
            message=message_for("evaluation",row).splitlines()
            details=[x for x in message[1:] if not x.startswith(("成功率：","原生成功率：","原始成功率：","成绩未记录","评估编号：","验证内容：","计划回合：","已完成回合：","有效回合：","成功回合："))]
            return "\n".join([message[0],completion_summary(row),*details])
        return message_for("evaluation", row)
    lines = ["评估完成 · 评估矩阵" if completed else "评估矩阵", f"{version} · {match.group(1)} · {int(match.group(2)):,} 步"]
    if completed:
        lines.append(completion_summary(row))
    else:
        evaluation_name=row.get("display_evaluation_name")
        purpose=row.get("evaluation_purpose")
        if isinstance(evaluation_name,str) and evaluation_name.strip():
            lines.append("评估编号："+evaluation_name.strip()[:70])
        if isinstance(purpose,str) and purpose.strip():
            lines.append("验证内容："+purpose.strip()[:100])
    if completed and full_task40(row):
        return "\n".join(lines)
    lines.append("项目 | 进度 | 成功率" if row.get("task_id") not in ("make_microwave_popcorn", "task040",40) else "项目 | 进度 | 专项结果")
    candidates = [r for r in rows if not navigation_observation_job(r) and r.get("checkpoint")==row.get("checkpoint") and r.get("task_id")==row.get("task_id") and r.get("evaluation_category") not in ("engineering","archived","no_valid_result") and (not row.get("checkpoint_sha256") or r.get("checkpoint_sha256")==row.get("checkpoint_sha256"))]
    groups = {}
    if row.get("task_id") in ("make_microwave_popcorn","task040",40):
        groups = {v:[] for v in STAGES.values()}
    groups["完整任务评估"]=[]
    for r in candidates:
        ids=r.get("evaluation_stage_ids") or []
        label="、".join(STAGES.get(i,i) for i in ids) if ids else "完整任务评估"
        if r.get("evaluation_condition") in ("open","closed"):
            label += " · 门"+("开" if r["evaluation_condition"]=="open" else "关")
        groups.setdefault(label,[]).append(r)
    for label, items in groups.items():
        if not items:
            lines.append(f"{label} | 未评估 | —")
            continue
        for r in sorted(items,key=lambda x:str(x.get("started_at") or ""),reverse=True)[:1]:
            k,n=evaluation_counts(r)
            total=r.get("planned_episodes")
            rate="见有序阶段报告" if full_task40(r) else f"{k}/{n}（{k/n:.0%}）" if k is not None and n>0 else "—"
            status="评估中" if state(r) in ACTIVE or state(r) in ("starting","loading") else "已完成" if state(r) in COMPLETE else "排队" if state(r) in WAITING else "异常" if state(r) in FAILED else "未确认"
            progress=f"{n}/{total}" if type(n) is int and type(total) is int and total>0 else "—"
            lines.append(f"{label} | {status} {progress} | {rate}")
    return "\n".join(lines)

class NotificationCenter:
    def __init__(self, directory=None, clock=time.time, transport=send, *, github=github_read):
        self.directory = Path(directory or Path.home()/".config"/"memory-vla-notifications")
        self.clock, self.transport = clock, transport
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.thread = None
        self.sender = None
        self.last_poll = None
        self.poll_error = None
        self.inventory = {}
        self.matrix_preview = None
        self.ordered_report_waits = {}
        self.github = github
        self._default_github = github is github_read
        self._github_public_next = 0.0
        self.issue_poll_error = None
        self.issue_last_poll = None

    def _db(self):
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.directory.chmod(0o700)
        path = self.directory/"notifications.sqlite3"
        db = sqlite3.connect(path, timeout=3)
        path.chmod(0o600)
        db.executescript("""
        CREATE TABLE IF NOT EXISTS config (id INTEGER PRIMARY KEY CHECK(id=1), data TEXT);
        CREATE TABLE IF NOT EXISTS seen (source TEXT, job TEXT, state TEXT, generation INT, PRIMARY KEY(source,job));
        CREATE TABLE IF NOT EXISTS baselines (source TEXT PRIMARY KEY);
        CREATE TABLE IF NOT EXISTS outbox (id TEXT PRIMARY KEY, event TEXT, message TEXT, created REAL,
          status TEXT, attempts INT, next REAL, error TEXT);
        CREATE TABLE IF NOT EXISTS gpu_snapshot (id INTEGER PRIMARY KEY CHECK(id=1), message TEXT, observed REAL);
        CREATE TABLE IF NOT EXISTS research_snapshot (source TEXT, job TEXT, kind TEXT, state TEXT, message TEXT, observed REAL, PRIMARY KEY(source,job));
        CREATE TABLE IF NOT EXISTS queue_watch (device TEXT PRIMARY KEY, since REAL, alerted INT);
        CREATE TABLE IF NOT EXISTS issue_cursor (id INTEGER PRIMARY KEY CHECK(id=1), baseline REAL, scanned REAL);
        """)
        return db

    def _config(self, db):
        row=db.execute("SELECT data FROM config WHERE id=1").fetchone()
        if row:
            c = json.loads(row[0])
            # Existing evaluation subscribers receive the new alert by default.
            # On next save keep an explicit opt-out across restarts.
            if not c.get("anomaly_subscription_version") and "evaluation_start" in c["events"] and "evaluation_anomaly" not in c["events"]:
                c["events"].append("evaluation_anomaly")
            return c
        return {"enabled":False,"provider":"feishu","url":"","secret":"","events":[e for e in EVENTS if e != "issue_result"]}

    def public(self):
        with self.lock, closing(self._db()) as db:
            c=self._config(db)
            history=[dict(zip(("id","event","created","status","attempts","error"),r))
                     for r in db.execute("SELECT id,event,created,status,attempts,error FROM outbox ORDER BY created DESC LIMIT 30")]
            return dict(enabled=c["enabled"], provider=c["provider"], configured=bool(c["url"]),
                        signed=bool(c["secret"]), events=c["events"], history=history,
                        last_poll=self.last_poll,poll_error=self.poll_error,
                        issue_last_poll=self.issue_last_poll,issue_poll_error=self.issue_poll_error)

    def configure(self, request):
        if not isinstance(request,dict) or set(request)-{"enabled","provider","url","secret","events"}:
            raise ValueError("不支持的配置字段")
        with self.lock, closing(self._db()) as db, db:
            old=self._config(db)
            c=dict(old, anomaly_subscription_version=1)
            provider=request.get("provider",old["provider"])
            if provider not in ("feishu","wecom"):
                raise ValueError("不支持的渠道")
            if provider!=old["provider"]:
                c.update(provider=provider,url="",secret="")
            for k in ("enabled","events","url","secret"):
                if k in request:
                    c[k]=request[k]
            if type(c["enabled"]) is not bool or not isinstance(c["events"],list) or any(e not in EVENTS for e in c["events"]):
                raise ValueError("配置类型错误")
            if any(not isinstance(c[k],str) or len(c[k])>2048 for k in ("url","secret")):
                raise ValueError("配置类型错误")
            if c["url"]:
                validate_url(provider,c["url"])
            if c["enabled"] and not c["url"]:
                raise ValueError("请先填写 Webhook")
            if provider=="wecom":
                c["secret"]=""
            issue_subscription_changed = (
                ("issue_result" in c["events"]) != ("issue_result" in old["events"])
                or c["enabled"] != old["enabled"] or c["url"] != old["url"]
                or provider != old["provider"])
            if issue_subscription_changed:
                # A new subscription establishes its own forward-only baseline.
                db.execute("DELETE FROM issue_cursor")
                db.execute("UPDATE outbox SET status='cancelled' WHERE event='issue_result' AND status='pending'")
                self.issue_poll_error = None
                self.issue_last_poll = None
            if c["url"]!=old["url"] or provider!=old["provider"] or not c["enabled"] or not old["enabled"]:
                db.execute("UPDATE outbox SET status='cancelled' WHERE status='pending'")
                db.execute("DELETE FROM seen")
                db.execute("DELETE FROM baselines")
                db.execute("DELETE FROM queue_watch")
            db.execute("INSERT OR REPLACE INTO config VALUES (1,?)",(json.dumps(c),))
        return self.public()

    def _enqueue(self, db, c, ident, event, message, force=False):
        if not c["enabled"] or (not force and event not in c["events"]):
            return
        now=self.clock()
        db.execute("INSERT OR IGNORE INTO outbox VALUES (?,?,?,?, 'pending',0,?,NULL)",
                   (ident,event,message,now,now))

    def _github_pages(self, endpoint, since, *, chronological=False, reader=None):
        reader = reader or self.github
        rows = []
        for page in range(1, 11):
            batch = reader(f"repos/{GITHUB_REPO}/{endpoint}&per_page=100&page={page}")
            if not isinstance(batch, list) or any(not isinstance(r, dict) for r in batch):
                raise ValueError("incomplete GitHub inventory")
            rows.extend(batch)
            if len(batch) < 100:
                return rows
            if chronological and github_time(batch[-1]["created_at"]) < since:
                return rows
        raise ValueError("GitHub pagination limit reached")

    def _issue_results(self, baseline, since, seen, *, reader=None):
        reader = reader or self.github
        stamp = datetime.fromtimestamp(since, timezone.utc).isoformat().replace("+00:00", "Z")
        comments = self._github_pages(f"issues/comments?since={stamp}", since, reader=reader)
        events = self._github_pages("issues/events?", since, chronological=True, reader=reader)
        results = []
        issues = {}

        def read_issue(number):
            if number not in issues:
                issues[number] = reader(f"repos/{GITHUB_REPO}/issues/{number}")
            issue = issues[number]
            if issue.get("repository_url") != f"https://api.github.com/repos/{GITHUB_REPO}":
                raise ValueError("unexpected issue repository")
            return issue

        for comment in comments:
            ident = f"github:{GITHUB_REPO}:comment:{comment['id']}"
            body = re.sub(r"<!--.*?-->", "", comment.get("body") or "", flags=re.S).strip()
            if ident in seen or github_time(comment["created_at"]) <= baseline or not body:
                continue
            match = re.fullmatch(rf"https://api.github.com/repos/{GITHUB_REPO}/issues/([1-9][0-9]*)", comment["issue_url"])
            if not match:
                continue
            issue = read_issue(int(match[1]))
            if issue.get("pull_request"):
                continue
            # The issue author's follow-up tasks are not completion evidence.
            # Same-author result reports remain useful, and are labelled as replies.
            same_author = comment.get("user", {}).get("login") == issue.get("user", {}).get("login")
            if same_author and not re.search(r"已完成|已修复|已实现|已交付|验收结果|测试结果|\b(?:implemented|fixed|resolved|completed)\b", body, re.I):
                continue
            results.append((ident, issue_message(issue, "新回复（解决状态请查看 Issue）",
                                                comment["html_url"], body)))
        for event in events:
            ident = f"github:{GITHUB_REPO}:event:{event['id']}"
            event_name = event.get("event")
            if ident in seen or github_time(event["created_at"]) <= baseline:
                continue
            issue = event["issue"]
            if issue.get("pull_request"):
                pr = reader(f"repos/{GITHUB_REPO}/pulls/{issue['number']}")
                if pr.get("base", {}).get("repo", {}).get("full_name") != GITHUB_REPO:
                    raise ValueError("unexpected pull request repository")
                if event_name not in {"opened", "ready_for_review", "merged", "closed"}:
                    continue
                if event_name == "opened":
                    state_key = "submitted"
                    status = "已提交（草稿，待验收）" if pr.get("draft") else "已提交（待审）"
                elif event_name == "ready_for_review":
                    state_key = "ready"
                    status = "待审（已就绪）"
                elif pr.get("merged_at") or event_name == "merged":
                    state_key = "merged"
                    status = "已合并"
                else:
                    state_key = "closed"
                    status = "已关闭未合并"
                references = str(pr.get("title") or "") + "\n" + str(pr.get("body") or "")
                pattern = (rf"(?:\bissue\s*#|\b(?:fixes|closes|resolves|refs|references)\s+#|"
                           rf"https://github\.com/{GITHUB_REPO}/issues/)([1-9][0-9]*)\b")
                linked_issues = []
                for number in sorted({int(n) for n in re.findall(pattern, references, re.I)}):
                    linked = read_issue(number)
                    if not linked.get("pull_request"):
                        linked_issues.append(linked)
                state_ident = f"github:{GITHUB_REPO}:pr:{pr['number']}:{state_key}"
                if state_ident in seen:
                    continue
                if linked_issues:
                    linked = linked_issues[0]
                    linked_status = (
                        f"关联 PR #{pr['number']} {status}"
                        f"（Issue 当前{'已关闭' if linked['state'] == 'closed' else '仍开放'}）")
                    message = issue_message(linked, linked_status, pr["html_url"],
                                            pr.get("title") or "查看关联 PR 结果")
                else:
                    message = pull_request_message(pr, status, pr["html_url"],
                                                   pr.get("title") or "查看 PR 结果")
                results.append((state_ident, message))
            elif event_name == "closed":
                # Closing a task is observable. Its scientific/robot outcome is not inferred.
                results.append((ident, issue_message(issue, "已关闭", issue["html_url"],
                                                    "Issue 已关闭，请查看原帖处理结果。")))
        return results

    def poll_issues(self):
        """Observe only the fixed repository, on the existing notification poll thread."""
        with self.lock, closing(self._db()) as db:
            config = self._config(db)
            if not config["enabled"] or "issue_result" not in config["events"]:
                return False
            cursor = db.execute("SELECT baseline,scanned FROM issue_cursor WHERE id=1").fetchone()
            seen = {r[0] for r in db.execute("SELECT id FROM outbox WHERE event='issue_result'")}
        started = self.clock()
        try:
            def collect_results(reader):
                if cursor is None:
                    # Verify existing GitHub access before accepting the first baseline.
                    repository = reader(f"repos/{GITHUB_REPO}")
                    if repository.get("full_name") != GITHUB_REPO:
                        raise ValueError("unexpected repository")
                    return [], started
                baseline, scanned = cursor
                return self._issue_results(baseline, max(baseline, scanned - 120), seen,
                                           reader=reader), baseline

            try:
                results, baseline = collect_results(self.github)
            except Exception as auth_error:
                if not self._default_github or started < self._github_public_next:
                    raise
                auth_category = github_error_category(auth_error)
                _logger.warning("GitHub authenticated read failed (%s)", auth_category)
                self._github_public_next = started + GITHUB_PUBLIC_MIN_POLL
                results, baseline = collect_results(github_public_read)
            with self.lock, closing(self._db()) as db, db:
                if (self._config(db) != config or cursor != db.execute(
                        "SELECT baseline,scanned FROM issue_cursor WHERE id=1").fetchone()):
                    return False
                for ident, message in results:
                    self._enqueue(db, config, ident, "issue_result", message)
                db.execute("INSERT OR REPLACE INTO issue_cursor VALUES (1,?,?)", (baseline, started))
                self.issue_last_poll = started
                self.issue_poll_error = None
            return False
        except Exception as exc:
            # CLI errors may include credentials or private response bodies.
            self.issue_poll_error = github_error_category(exc)
            _logger.warning("GitHub issue poll failed (%s)", self.issue_poll_error)
            return True

    def observe_gpu(self, devices):
        lines=[]
        for host,label in (("remote","A100"),("local","4090"),("a6000","6000 Ada")):
            d=devices.get(host,{})
            if not isinstance(d,dict) or d.get("ok") is not True: continue
            for g in d.get("gpus",[]):
                used=g.get("used_mb",g.get("memory_used_mb"))
                total=g.get("total_mb",g.get("memory_total_mb"))
                util=g.get("utilization",g.get("utilization_percent"))
                if all(type(v) in (int,float) for v in (used,total,util)) and total>0:
                    lines.append(f"{label} #{g.get('index','?')}：利用率 {util:.0f}% · 显存 {used/1024:.1f}/{total/1024:.0f} GiB")
        with self.lock, closing(self._db()) as db, db:
            db.execute("INSERT OR REPLACE INTO gpu_snapshot VALUES (1,?,?)",("\n".join(lines),self.clock()))

    def gpu_lines(self, db):
        row=db.execute("SELECT message FROM gpu_snapshot WHERE observed>=?",(self.clock()-300,)).fetchone()
        return ["GPU 占用"]+(row[0].splitlines() if row and row[0] else ["暂无有效 GPU 遥测"])

    def test(self, matrix=None, require_matrix=False):
        with self.lock, closing(self._db()) as db, db:
            c=self._config(db)
            if not c["enabled"]:
                raise ValueError("请先启用通知")
            ident=uuid.uuid4().hex
            rows=db.execute("SELECT kind,message FROM research_snapshot WHERE observed>=? AND state IN ('running','training','started','launching','initializing','resuming','validating','saving_checkpoint') ORDER BY observed DESC LIMIT 4",(self.clock()-300,)).fetchall()
            if matrix is not None:
                self._enqueue(db,c,ident,"test",matrix,True)
                return {"queued":True,"id":ident,"format":"evaluation_matrix"}
            if (self.matrix_preview and self.clock()-self.matrix_preview[0]<300
                    and not any(kind=="training" for kind,_ in rows)):
                self._enqueue(db,c,ident,"test",self.matrix_preview[1],True)
                return {"queued":True,"id":ident}
            if require_matrix:
                raise ValueError("评估矩阵尚未准备好")
            lines=["当前实验概览"]
            if rows:
                for kind,message in rows:
                    lines.append("当前训练" if kind=="training" else "当前评估")
                    lines.extend(x for x in message.splitlines()[1:] if not x.startswith("作业："))
            else:
                lines.append("暂无最近5分钟的运行实验快照")
            self._enqueue(db,c,ident,"test","\n".join(lines),True)
        return {"queued":True,"id":ident}

    def note_ordered_report_timeout(self, source, row):
        """A separate, persisted warning; do not consume the completion event."""
        ident=job_identity(row)
        with self.lock, closing(self._db()) as db, db:
            c=self._config(db)
            old=db.execute("SELECT generation FROM seen WHERE source=? AND job=?",(source,ident)).fetchone()
            gen=old[0] if old else 0
            key=hashlib.sha256(f"{source}:{ident}:{gen}:ordered_report_delay".encode()).hexdigest()
            name=str(row.get("display_evaluation_name") or ident)[:100]
            self._enqueue(db,c,key,"exception",f"评估报告异常\n评估编号：{name}\n有序阶段报告：暂不可用；后台继续重试，尚无可核验阶段统计")

    def pending_evaluation_completions(self, source, rows):
        """Identify transitions before detail I/O; no reads of historical completed jobs."""
        with self.lock, closing(self._db()) as db:
            if not self._config(db)["enabled"] or not db.execute("SELECT 1 FROM baselines WHERE source=?",(source,)).fetchone():
                return set()
            seen=dict(db.execute("SELECT job,state FROM seen WHERE source=?",(source,)))
            return {job_identity(r) for r in rows if state(r) in COMPLETE and job_identity(r)
                    and seen.get(job_identity(r)) not in COMPLETE}

    def observe(self, source, kind, rows):
        """Call only after a successful complete inventory, first sample is baseline."""
        with self.lock, closing(self._db()) as db, db:
            c=self._config(db)
            if not c["enabled"]:
                return
            self.inventory[source] = (self.clock(), kind, [message_for(kind,r) for r in rows if state(r) in ACTIVE or state(r) in WAITING])
            if kind=="evaluation":
                active=[r for r in rows if state(r) in ACTIVE and r.get("checkpoint")]
                candidates=active or [r for r in rows if r.get("checkpoint") and r.get("evaluation_category") not in ("engineering","archived","no_valid_result")]
                if candidates:
                    selected=max(candidates,key=lambda r:str(r.get("updated_at") or r.get("started_at") or ""))
                    matrix=evaluation_matrix(selected,rows)
                    if matrix.startswith("评估矩阵\n"):
                        self.matrix_preview=(self.clock(),matrix)
            baseline=db.execute("SELECT 1 FROM baselines WHERE source=?",(source,)).fetchone()
            for row in rows:
                ident=job_identity(row)
                new=state(row)
                if not ident or not new:
                    continue
                old=db.execute("SELECT state,generation FROM seen WHERE source=? AND job=?",(source,ident)).fetchone()
                prev,gen=old if old else ("",0)
                if kind in ("training","evaluation"):
                    db.execute("INSERT OR REPLACE INTO research_snapshot VALUES (?,?,?,?,?,?)",(source,ident,kind,new,message_for(kind,row),self.clock()))
                if (source=="b1k2026:evaluation:local" and "evaluation_anomaly" in c["events"]
                        and (new in ACTIVE or prev in ACTIVE)):
                    for event_row in runtime_anomalies(row):
                        rule, env = event_row["rule"], event_row["env"]
                        self._enqueue(db,c,f"runtime:{source}:{ident}:{env}:{rule}",
                                      "evaluation_anomaly",anomaly_message(row,event_row))
                if prev==new:
                    continue
                if new in ACTIVE and prev not in ACTIVE:
                    gen+=1
                if baseline:
                    event=None
                    if new in FAILED and prev not in FAILED: event="exception"
                    elif new in COMPLETE and prev not in COMPLETE and kind!="inference": event=kind+"_complete"
                    elif new in ACTIVE and prev not in ACTIVE and kind!="inference": event=kind+"_start"
                    if event:
                        key=hashlib.sha256(f"{source}:{ident}:{gen}:{event}".encode()).hexdigest()
                        self._enqueue(db,c,key,event,evaluation_matrix(row,rows,completed=event=="evaluation_complete")
                                      if event in ("evaluation_start","evaluation_complete") else message_for(kind,row))
                db.execute("INSERT OR REPLACE INTO seen VALUES (?,?,?,?)",(source,ident,new,gen))
            db.execute("INSERT OR IGNORE INTO baselines VALUES (?)",(source,))

    def observe_queue(self, device, suspicious):
        with self.lock, closing(self._db()) as db, db:
            c=self._config(db)
            now=self.clock()
            if not c["enabled"] or not suspicious:
                db.execute("DELETE FROM queue_watch WHERE device=?",(device,))
                return
            row=db.execute("SELECT since,alerted FROM queue_watch WHERE device=?",(device,)).fetchone()
            if row is None:
                db.execute("INSERT INTO queue_watch VALUES (?,?,0)",(device,now))
            elif now-row[0]>=300 and not row[1]:
                self._enqueue(db,c,f"gpu:{device}:{row[0]}","gpu_queue",
                    f"{device} 存在等待作业且检测到疑似空闲 GPU 已持续5分钟。请核对显存、依赖及调度器；未自动调度。")
                db.execute("UPDATE queue_watch SET alerted=1 WHERE device=?",(device,))

    def daily(self):
        now=datetime.fromtimestamp(self.clock(),TZ)
        if now.hour<8:
            return
        with self.lock, closing(self._db()) as db, db:
            c=self._config(db)
            yesterday=(now-timedelta(days=1)).date()
            start=datetime.combine(yesterday,datetime.min.time(),TZ).timestamp()
            end=start+86400
            counts=dict(db.execute("SELECT event,count(*) FROM outbox WHERE created>=? AND created<? AND event NOT IN ('test','daily') GROUP BY event",(start,end)))
            details = []
            for event, message in db.execute("SELECT event,message FROM outbox WHERE created>=? AND created<? AND event IN ('training_complete','evaluation_complete','exception') ORDER BY created DESC LIMIT 12",(start,end)):
                lines = message.splitlines()
                prefixes = ("版本：","训练编号：","Checkpoint：","评估编号：","评估类型：","任务：","成功率：","原生成功率：","步数：","Loss：")
                details.append(" · ".join([lines[0]]+[v for v in lines[1:] if v.startswith(prefixes)])[:450])
            active = []
            for stamp,kind,messages in self.inventory.values():
                if self.clock()-stamp>180 or kind=="inference":
                    continue
                for message in messages:
                    lines=message.splitlines()
                    active.append(" · ".join([lines[0]]+[v for v in lines[1:] if v.startswith(("版本：","训练编号：","Checkpoint：","评估编号：","有效回合：","计划回合：","步数：","计划步数："))])[:350])
            body = [f"MemoryVLA {yesterday} 科研日报（已观测事件，非全量历史）",json.dumps(counts,ensure_ascii=False),
                    "【昨日实验成果 · 最近12条】",*(details or ["暂无已观测完成或异常事件"]),
                    "【当前运行与排队 · 最近3分钟快照】",*(active[:8] or ["暂无新鲜作业快照"]),
                    "版本对比：仅在评估协议及场景一致时计算；本日报不自动推断。"]
            self._enqueue(db,c,"daily:"+str(now.date()),"daily","\n".join(body))

    def deliver(self):
        # Network is never on an experiment/request thread. Hold no DB lock during transport.
        with self.lock, closing(self._db()) as db, db:
            c=self._config(db)
            if not c["enabled"]: return
            row=db.execute("SELECT id,message,attempts FROM outbox WHERE status='pending' AND next<=? ORDER BY (event='evaluation_anomaly') DESC, created LIMIT 1",(self.clock(),)).fetchone()
        if not row: return
        ident,message,attempts=row
        try:
            self.transport(c,message,self.clock())
            status,error="sent",None
        except Exception:
            # Never persist exception text containing a URL or secret.
            status,error=("failed" if attempts>=4 else "pending"),"delivery_failed"
        with self.lock, closing(self._db()) as db, db:
            db.execute("UPDATE outbox SET status=?,attempts=?,next=?,error=? WHERE id=? AND status='pending'",
                       (status,attempts+1,self.clock()+min(3600,30*2**attempts),error,ident))

    def start(self, poll):
        def observe_loop():
            while not self.stop.is_set():
                try:
                    if self.public()["enabled"]:
                        failed = poll(self)
                        self.last_poll=self.clock()
                        self.poll_error="partial_inventory" if failed else None
                except Exception:
                    self.poll_error="observer_unavailable"
                self.stop.wait(60)
        def deliver_loop():
            while not self.stop.is_set():
                try:
                    if self.public()["enabled"]:
                        self.daily()
                        self.deliver()
                except Exception:
                    pass  # Never terminate the workbench due to notifications.
                self.stop.wait(3)
        self.thread=threading.Thread(target=observe_loop,name="workbench-notification-observer",daemon=True)
        self.sender=threading.Thread(target=deliver_loop,name="workbench-notification-sender",daemon=True)
        self.thread.start()
        self.sender.start()

    def close(self):
        self.stop.set()
        for thread in (self.thread,self.sender):
            if thread: thread.join(timeout=1)

def poll_workbench(center, base):
    issue_failed = center.poll_issues()
    opener=build_opener(ProxyHandler({}),NoRedirect())
    def read(path, timeout=15):
        with opener.open(base+path,timeout=timeout) as response:
            data=json.loads(response.read(32*1024*1024))
        if not isinstance(data,dict) or data.get("error"):
            raise ValueError("inventory unavailable")
        return data
    sources=read("/api/workbench/job-sources")["benchmarks"]
    waiting={"remote":False,"local":False}
    complete={"remote":True,"local":True}
    failed=issue_failed
    for benchmark,inventory in sources.items():
        routes=[(kind,device,f"/api/{kind}/jobs?benchmark={benchmark}&device={device}") for kind in ("training","inference") for device in inventory[kind] if device!="a6000"]
        routes.append(("evaluation","local",f"/api/launch/jobs?benchmark={benchmark}"+("&view=catalog&coverage=0" if benchmark=="b1k2026" else "")))
        for kind,device,path in routes:
            host="remote" if device=="a100" else "local"
            try:
                data=read(path)
                rows=data["jobs"]
                if not isinstance(rows,list):
                    raise ValueError("partial inventory")
                if data.get("device_errors") or any(not isinstance(r,dict) or r.get("detail_error") for r in rows):
                    complete[host]=False
                    failed=True
                rows=[r for r in rows if isinstance(r,dict) and not r.get("detail_error")]
                # A partial source can still contain valid, explicitly observed job records.
                source=f"{benchmark}:{kind}:{device}"
                if kind=="evaluation" and benchmark=="b1k2026":
                    pending=center.pending_evaluation_completions(source,rows)
                    # The compact catalog does not necessarily include scores. Hydrate the
                    # displayed completed peers only when a new completion needs its matrix.
                    selected=[r for r in rows if job_identity(r) in pending and r.get("checkpoint") and not navigation_observation_job(r)]
                    peer_ids=set()
                    for target in selected:
                        latest={}
                        for peer in sorted(rows,key=lambda r:str(r.get("started_at") or ""),reverse=True):
                            if (navigation_observation_job(peer) or peer.get("checkpoint")!=target["checkpoint"] or peer.get("task_id")!=target.get("task_id")
                                or (target.get("checkpoint_sha256") and peer.get("checkpoint_sha256")!=target["checkpoint_sha256"])
                                or peer.get("evaluation_category") in ("engineering","archived","no_valid_result")):
                                continue
                            label=(tuple(peer.get("evaluation_stage_ids") or []),peer.get("evaluation_condition"))
                            latest.setdefault(label,peer)
                        peer_ids.update(job_identity(peer) for peer in latest.values()
                                        if state(peer) in COMPLETE and not full_task40(peer) and evaluation_counts(peer)[0] is None)
                    wanted=pending|set(sorted(x for x in peer_ids if x)[:12])
                    deferred=set()
                    for index,row in enumerate(rows):
                        ident=job_identity(row)
                        if ident not in wanted or not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}",ident):
                            continue
                        if ident in pending and full_task40(row):
                            try:
                                report=read(f"/api/task40-flow?run=b1k2026/{ident}&ordered=1",timeout=3)
                                if report.get("status")=="complete":
                                    rows[index]={**row,"ordered_stage_report":report}
                                    center.ordered_report_waits.pop(ident,None)
                                    continue
                            except Exception:
                                # Short transport/storage failures remain retryable.
                                failed=True
                            started=center.ordered_report_waits.setdefault(ident,center.clock())
                            if center.clock()-started >= 900:
                                if row.get("valid_episodes")==0:
                                    # No scientific denominator; explicit unknown can conclude.
                                    center.ordered_report_waits.pop(ident,None)
                                    continue
                                center.note_ordered_report_timeout(source,row)
                            deferred.add(ident)
                            continue
                        try:
                            detail=read(f"/api/launch/jobs?benchmark=b1k2026&job_id={ident}",timeout=3)
                            exact=next((r for r in detail.get("jobs",[]) if job_identity(r)==ident
                                        and state(r) in COMPLETE and (r.get("device") or device)==(row.get("device") or device)),None)
                            if exact is not None:
                                # Preserve catalog identity/category; hydrate only authoritative outcomes.
                                rows[index]={**row,**{k:exact[k] for k in ("native_metrics","stage_summary","metrics","successful_episodes","success_count") if k in exact}}
                        except Exception:
                            failed=True  # Still send; missing success is displayed as unknown.
                    if deferred:
                        rows=[r for r in rows if job_identity(r) not in deferred]
                center.observe(source,kind,rows)
                if kind!="inference" and any(state(r) in WAITING and r.get("device",device) in (device,"4090" if device=="local" else "a100") for r in rows):
                    waiting[host]=True
            except Exception:
                complete[host]=False
                failed=True
    try:
        devices=read("/api/services")
        for host in waiting:
            d=devices.get(host,{})
            gpu=d.get("gpus",[])
            processes=d.get("gpu_processes",[])
            used={p.get("gpu_index") for p in processes}
            idle=(d.get("ok") is True and d.get("gpu_processes_known") is True and any(
                type(g.get("used_mb")) in (int,float) and g["used_mb"]<2048 and
                type(g.get("utilization")) in (int,float) and g["utilization"]<10 and g.get("index") not in used for g in gpu))
            center.observe_queue(host,complete[host] and waiting[host] and idle)
    except Exception:
        failed=True
        for host in waiting: center.observe_queue(host,False)
    return failed
