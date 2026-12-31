import json
from unittest.mock import MagicMock, patch
from workbench.notifications import NotificationCenter, evaluation_matrix, poll_workbench, research_card

OPEN = "task040_8f4e844fcf43"

def row(**kw):
    return dict(dict(id="r1", name="V0.4", state="complete", device="local",
                     checkpoint="/private/train002/step020000/checkpoint", checkpoint_sha256="a",
                     task_id="make_microwave_popcorn", evaluation_stage_ids=[OPEN],
                     evaluation_purpose="开门", display_evaluation_name="Eval101",
                     valid_episodes=10, planned_episodes=10), **kw)

def test_completion_card_uses_exact_rate_and_no_duplicate_counters():
    r=row(metrics={"episodes_valid":10,"episodes_successful":1})
    msg=evaluation_matrix(r,[r],completed=True)
    summary = ["评估编号：Eval101", "验证内容：开门", "成功率：1/10（10%）"]
    assert msg.splitlines()[2:5] == summary
    assert all(msg.splitlines().count(line) == 1 for line in summary)
    assert "开门 | 已完成 10/10 | 1/10（10%）" in msg
    assert "完整任务评估 | 未评估" in msg
    assert "/private" not in msg and "有效回合：" not in msg
    card=research_card(msg)
    assert card["header"]["title"]["content"]=="评估完成 · 评估矩阵"
    assert card["elements"][1]["text"]["content"] == summary[0]
    fields = [field["text"]["content"] for element in card["elements"]
              for field in element.get("fields", [])]
    assert fields.count(summary[1]) == fields.count(summary[2]) == 1

def test_unknown_is_not_zero_but_real_zero_is_reported():
    old=row()
    assert "成功率：暂未读取到" in evaluation_matrix(old,[old],completed=True)
    r=row(metrics={"episodes_valid":10,"episodes_successful":0})
    assert "成功率：0/10（0%）" in evaluation_matrix(r,[r],completed=True)
    assert "成功率：无有效结果" in evaluation_matrix(row(valid_episodes=0),[],completed=True)


def test_native_missing_validity_is_not_scored_by_notification_fallback():
    from workbench.notifications import evaluation_counts, message_for
    r = row(task_id="other", evaluation_stage_ids=[], native_metrics=[
        {"valid": True, "success": True},
        {"success": False},
        {"valid": False, "success": True},
    ])
    assert evaluation_counts(r) == (1, 1)
    message = message_for("evaluation", r)
    assert "原生成功率：1/1（100%）" in message
    assert "2/3" not in message

def test_catalog_transition_reads_exact_job_and_sends_one_matrix(tmp_path):
    sent=[]
    center=NotificationCenter(tmp_path,lambda:1800000000,lambda c,m,t:sent.append(m))
    center.configure(dict(enabled=True,url="https://open.feishu.cn/open-apis/bot/v2/hook/dummy"))
    source="b1k2026:evaluation:local"
    peer=row(id="old",evaluation_stage_ids=[],evaluation_purpose="完整任务评估")
    center.observe(source,"evaluation",[row(state="running"),peer])
    responses={
        "/api/workbench/job-sources":{"benchmarks":{"b1k2026":{"training":[],"inference":[]}}},
        "/api/launch/jobs?benchmark=b1k2026&view=catalog&coverage=0":{"jobs":[row(),peer]},
        "/api/launch/jobs?benchmark=b1k2026&job_id=r1":{"jobs":[row(stage_summary={"successful_units":2,"valid_units":10})]},
        "/api/launch/jobs?benchmark=b1k2026&job_id=old":{"jobs":[dict(peer,native_metrics=[{"success":True}])]},
        "/api/services":{},
    }
    calls=[]
    def read(url,timeout):
        path=url.removeprefix("http://local")
        calls.append(path)
        result=MagicMock()
        result.__enter__.return_value=result
        result.read.return_value=json.dumps(responses[path]).encode()
        return result
    with patch("workbench.notifications.build_opener") as opener:
        opener.return_value.open.side_effect=read
        assert poll_workbench(center,"http://local") is False
        assert poll_workbench(center,"http://local") is False
    center.deliver()
    assert len(sent)==1
    assert "成功率：2/10（20%）" in sent[0]
    assert "完整任务评估 | 已完成 10/10 | 见有序阶段报告" in sent[0]
    assert calls.count("/api/launch/jobs?benchmark=b1k2026&job_id=r1")==1
    assert calls.count("/api/launch/jobs?benchmark=b1k2026&job_id=old")==0


def test_navigation_observation_never_displays_shadow_stage_scores():
    from workbench.notifications import message_for, evaluation_counts
    mode='task40-navigation-door-window-v1'
    nav=row(navigation_observation_mode=mode, evaluation_category='engineering',
            stage_summary=dict(navigation_observation_mode=mode, planned_units=4,
                               recorded_units=3, successful_units=2, valid_units=3,
                               navigation_observation=dict(eligible_valid=2, actual_steps=[2418,400],
                                   completed_budget=1,native_terminated=1,research_denominator_eligible=False)),
            success_count=3, success_rate=.75, metrics={'episodes_valid':4,'episodes_successful':3})
    for message in (message_for('evaluation',nav),evaluation_matrix(nav,[nav,row()],completed=True),
                    evaluation_matrix(nav,[nav,row()])):
        assert '不计科研分母' in message and '每回合预算：2418' in message
        assert '有效回合：2；无效回合：1' in message
        assert '2418, 400' in message and '完成预算：1；环境终止：1' in message
        assert '成功率' not in message and '成功回合' not in message and '75%' not in message
    assert evaluation_counts(nav)==(None,2)
    # A partially hydrated compact row is unknown, not zero or a full-task report.
    compact=row(stage_plan={'navigation_observation_mode':mode},valid_episodes=0,success_count=0)
    msg=evaluation_matrix(compact,[compact],completed=True)
    assert '未知（尚未取得可核验记录）' in msg and '成功率' not in msg
    assert evaluation_counts(compact)==(None,None)
    # Missing coverage contributes unknown, not an inferred failure/0 steps.
    missing=dict(nav,stage_summary=dict(nav['stage_summary'],navigation_observation=dict(
        eligible_valid=2,actual_steps=[2418],completed_budget=1,research_denominator_eligible=False)))
    assert '实际步数未知回合：1' in evaluation_matrix(missing,[missing],completed=True)
    assert '环境终止：未知' in evaluation_matrix(missing,[missing],completed=True)
    # A normal stage matrix must not adopt a peer engineering row as its result.
    assert '2418' not in evaluation_matrix(row(),[nav,row()],completed=True)
