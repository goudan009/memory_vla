from workbench.notifications import message_for

def test_missing_success_is_not_failure():
    msg=message_for("evaluation",{"id":"a","state":"completed","native_metrics":[{"success":True},{}]})
    assert "原生成功率：" not in msg
    assert "缺少成功标记" in msg

def test_native_rate_is_not_duplicated():
    msg=message_for("evaluation",{"id":"a","state":"completed","valid_episodes":2,"success_count":1,"success_rate":0.5,"native_metrics":[{"success":True},{"success":False}]})
    assert "原生成功率：1/2" in msg
    assert "\n成功率：" not in msg
    assert "原始成功率：" not in msg
