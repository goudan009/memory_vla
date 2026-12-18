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
    assert "Eval101 · 开门 · 成功率：1/10（10%）" in msg
    assert "开门 | 已完成 10/10 | 1/10（10%）" in msg
    assert "完整任务评估 | 未评估" in msg
    assert "/private" not in msg and "有效回合：" not in msg
    card=research_card(msg)
    assert card["header"]["title"]["content"]=="评估完成 · 评估矩阵"
    assert card["elements"][1]["text"]["content"].endswith("1/10（10%）")

def test_unknown_is_not_zero_but_real_zero_is_reported():
    old=row()
    assert "成功率：暂未读取到" in evaluation_matrix(old,[old],completed=True)
    r=row(metrics={"episodes_valid":10,"episodes_successful":0})
    assert "成功率：0/10（0%）" in evaluation_matrix(r,[r],completed=True)
    assert "成功率：无有效结果" in evaluation_matrix(row(valid_episodes=0),[],completed=True)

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
    assert "完整任务评估 | 已完成 1/10 | 1/1（100%）" in sent[0]
    assert calls.count("/api/launch/jobs?benchmark=b1k2026&job_id=r1")==1
    assert calls.count("/api/launch/jobs?benchmark=b1k2026&job_id=old")==1
