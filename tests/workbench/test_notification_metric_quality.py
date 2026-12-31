from workbench.notifications import message_for

def test_missing_success_is_not_failure():
    msg=message_for("evaluation",{"id":"a","state":"completed","native_metrics":[{"success":True,"valid":True},{"valid":True}]})
    assert "原生成功率：" not in msg
    assert "缺少成功标记" in msg

def test_native_rate_is_not_duplicated():
    msg=message_for("evaluation",{"id":"a","state":"completed","valid_episodes":2,"success_count":1,"success_rate":0.5,"native_metrics":[{"success":True,"valid":True},{"success":False,"valid":True}]})
    assert "原生成功率：1/2" in msg
    assert "\n成功率：" not in msg
    assert "原始成功率：" not in msg


def test_missing_validity_is_unknown_not_a_zero_success_rate():
    msg=message_for("evaluation",{"id":"a","state":"completed","native_metrics":[{"success":True},{"success":False}]})
    assert "有效性未知回合：2" in msg
    assert "成功率：0/0" not in msg
    assert "原生成功率：" not in msg


def test_engineering_result_is_not_rendered_as_research_failure():
    from workbench.notifications import evaluation_counts, evaluation_matrix
    row={"id":"eng","state":"complete","evaluation_category":"engineering",
         "valid_episodes":0,"success_count":0,"success_rate":0,
         "native_metrics":[{"valid":True,"success":False}]}
    message=message_for("evaluation",row)
    assert evaluation_counts(row)==(None,None)
    assert "不计科研成绩" in message
    assert "0/0" not in message and "0%" not in message
    assert "不计科研成绩" in evaluation_matrix(row,[row],completed=True)
