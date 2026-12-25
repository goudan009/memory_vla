"""Issue #96 CPU-only config/launch identity checks for equal-budget screening."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.b1k2026.evaluation.runner import policy_command
from benchmarks.b1k2026.inference.server import validate_action_mux_settings
from benchmarks.b1k2026.inference.workbench import (
    EQUAL_BUDGET_MODES, action_mux_service_spec, action_mux_settings_from_service,
    normalize_action_mux_config,
)


def _service():
    cwd = '/tmp/fake-upstream'
    return dict(checkpoint_sha256='a' * 64, port=8003, cwd=cwd,
                session_isolation='connection-v1', version='V_0_0',
                argv=['python', '-u', cwd + '/scripts/b1k/serve_b1k.py'])


@pytest.mark.parametrize('mode', ['all_model', 'steady_waist', 'rate_limited_unload'])
def test_legacy_omitted_gate_preserves_service_identity(mode, tmp_path):
    request = dict(enabled=True, mode=mode)
    settings = normalize_action_mux_config(request)
    old_settings = dict(enabled=True, **validate_action_mux_settings(mode))
    assert settings == old_settings and 'activate_at_tick' not in settings
    spec = _service()
    old_hash = hashlib.sha256(json.dumps(dict(checkpoint=spec['checkpoint_sha256'],
        port=spec['port'], settings=old_settings), sort_keys=True).encode()).hexdigest()[:20]
    service = action_mux_service_spec(spec, settings, tmp_path)
    assert service['action_mux'] == dict(mode=mode, thresholds=old_settings['thresholds'],
        output=str(tmp_path / 'outputs/shared/web_launch/action_mux' / f'policy-{spec["port"]}-{old_hash}'))
    assert '--action-mux-activate-at-tick' not in policy_command(service)
    assert action_mux_settings_from_service(service) == old_settings
    assert normalize_action_mux_config({'enabled': False}) is None


@pytest.mark.parametrize('gate', [None, True, False, '10', 2.0, 0, -1, [], {}])
def test_activation_tick_rejects_nonpositive_or_noninteger(gate):
    with pytest.raises(ValueError, match='activate_at_tick'):
        normalize_action_mux_config(dict(enabled=True, mode='all_model', activate_at_tick=gate))


def test_disabled_mux_rejects_activation_tick():
    with pytest.raises(ValueError, match='activate_at_tick'):
        normalize_action_mux_config(dict(enabled=False, activate_at_tick=10))


@pytest.mark.parametrize('mode', ['all_model', 'steady_waist', 'rate_limited_unload',
                                 *sorted(EQUAL_BUDGET_MODES)])
def test_explicit_gate_is_frozen_in_service_and_cli(mode, tmp_path):
    request = dict(enabled=True, mode=mode, activate_at_tick=41)
    settings = normalize_action_mux_config(request)
    assert settings['activate_at_tick'] == 41
    service = action_mux_service_spec(_service(), settings, tmp_path)
    assert action_mux_settings_from_service(service) == settings
    assert service['action_mux']['activate_at_tick'] == 41
    argv = policy_command(service)
    assert argv[argv.index('--action-mux-activate-at-tick') + 1] == '41'
    assert json.loads(argv[argv.index('--action-mux-thresholds') + 1]) == settings['thresholds']
    assert not Path(service['action_mux']['output']).exists()
    different = action_mux_service_spec(_service(),
        normalize_action_mux_config(dict(request, activate_at_tick=42)), tmp_path)
    assert service['action_mux']['output'] != different['action_mux']['output']
    assert action_mux_settings_from_service(service) != action_mux_settings_from_service(different)


@pytest.mark.parametrize('mode', sorted(EQUAL_BUDGET_MODES))
def test_equal_budget_modes_freeze_gate_and_threshold_defaults(mode, tmp_path):
    settings = normalize_action_mux_config(dict(enabled=True, mode=mode))
    assert settings['activate_at_tick'] == 1
    service = action_mux_service_spec(_service(), settings, tmp_path)
    assert action_mux_settings_from_service(service) == settings
    missing = deepcopy(service)
    missing['action_mux'].pop('activate_at_tick')
    with pytest.raises(ValueError, match='frozen'):
        action_mux_settings_from_service(missing)
    missing = deepcopy(service)
    missing['action_mux']['thresholds'].pop('joint_step_limit')
    with pytest.raises(ValueError, match='frozen'):
        action_mux_settings_from_service(missing)


@pytest.mark.parametrize('mode', sorted(EQUAL_BUDGET_MODES))
def test_new_modes_reject_independent_stage_preview(mode, tmp_path, monkeypatch):
    from benchmarks.b1k2026.evaluation.workbench import B1K2026EvaluationMixin
    from benchmarks.b1k2026.stages.registry import StageRegistry
    import benchmarks.b1k2026.stages.request as stage_request

    self = SimpleNamespace(root=tmp_path)
    monkeypatch.setattr(StageRegistry, 'load', lambda *a: object())
    monkeypatch.setattr(stage_request, 'resolve_stage_request', lambda *a, **kw: object())
    with pytest.raises(ValueError, match='complete episode from its initial state'):
        B1K2026EvaluationMixin._v12_prepare(self, dict(task='make_microwave_popcorn',
            stage_selection={}, action_mux=dict(enabled=True, mode=mode)))


@pytest.mark.parametrize('kind', ['inference', 'evaluation'])
@pytest.mark.parametrize('mode', sorted(EQUAL_BUDGET_MODES))
def test_mcp_config_retains_new_mode_and_gate(kind, mode):
    from workbench.mcp.job_control import _request_config
    action_mux = dict(enabled=True, mode=mode, activate_at_tick=51)
    request = dict(gpu_index=1, action_mux=action_mux)
    if kind == 'inference':
        request['port'] = 8003
    else:
        request.update(protocol='b1k2026_websocket', use_existing_policy=True,
                       rollouts=1, seed=42, policy_host='127.0.0.1', policy_port=8003)
    config = _request_config(kind, request)
    assert config['action_mux'] == normalize_action_mux_config(action_mux)


@pytest.mark.parametrize('mode', sorted(EQUAL_BUDGET_MODES))
def test_native_pipeline_forwards_gate_and_refuses_service_identity_change(mode):
    from benchmarks.b1k2026.inference.workbench import NativeInferenceManager
    manager = object.__new__(NativeInferenceManager)
    calls = []
    manager.start = lambda req, **kw: calls.append((req, kw)) or 'ready'
    settings = normalize_action_mux_config(dict(enabled=True, mode=mode, activate_at_tick=73))
    evaluation = dict(action_mux=settings)
    payload = dict(request=dict(port=8003), evaluation=evaluation)
    assert manager.start_for_evaluation(payload) == 'ready'
    assert calls == [(dict(port=8003, action_mux=settings), dict(evaluation=evaluation))]
    mismatch = dict(payload, request=dict(port=8003, action_mux=dict(settings, activate_at_tick=74)))
    with pytest.raises(ValueError, match='Action Mux'):
        manager.start_for_evaluation(mismatch)
    assert len(calls) == 1
