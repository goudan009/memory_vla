"""Fast contract regression; real checkpoint and websocket acceptance run on host."""
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from benchmarks.b1k2026 import contracts
from benchmarks.b1k2026.evaluation.runner import policy_command


def serve(version):
    return dict(version=version, cwd='/native', argv=['/python','-u',
        '/native/scripts/b1k/serve_b1k.py','--model-path','/checkpoint'],
        session_isolation='connection-v1',
        language=dict(mode='native_tasks', text_prompt='task'))


def test_policy_argv_binds_geometry_once():
    spec = serve('V_0_1')
    spec['kinematic_runtime'] = dict(reference={'path':'/real/manifest.json','sha256':'a'*64},
        upstream='/native', overlay='/real/overlay', overlay_sha256='b'*64, source_sha256={})
    argv = policy_command(spec)
    assert argv.count('--kinematic-runtime') == 1
    assert json.loads(argv[argv.index('--kinematic-runtime')+1]) == spec['kinematic_runtime']
    assert argv[argv.index('--text-prompt')+1] == 'task'
    assert argv[-2:] == ['--model-path','/checkpoint']


@pytest.mark.parametrize('version,geometry', [('V_0_1',None), ('V_0_0',{'reference':{}})])
def test_geometry_cannot_be_silently_bypassed_or_added(version, geometry):
    spec = serve(version)
    spec['kinematic_runtime'] = geometry
    with pytest.raises(ValueError, match='geometry runtime'):
        policy_command(spec)


def test_v00_policy_has_no_geometry_argument():
    assert '--kinematic-runtime' not in policy_command(serve('V_0_0'))


@pytest.mark.parametrize('version,run_id,has_geometry,valid', [
    ('V_0_1','b1k2026__v0__v01__train001',True,True),
    ('V_0_1','b1k2026__v0__v00__train001',True,False),
    ('V_0_1','b1k2026__v0__v01__train001',False,False),
    ('V_0_0','b1k2026__v0__v00__train001',True,False),
    ('V_0_0','b1k2026__v0__v00__train001',False,True)])
def test_checkpoint_version_and_geometry_cannot_disagree(tmp_path,version,run_id,has_geometry,valid):
    ref = {'path':'/real/manifest.json','sha256':'a'*64} if has_geometry else None
    identity = dict(version=version, run_id=run_id, benchmark='b1k2026',
        complete=True, parameter_update_verified=True, optimizer_step=12000,
        source_revision=contracts.FORK_REVISION, tasks=[40], checkpoint_sha256='b'*64)
    (tmp_path/'b1k2026_training.json').write_text(json.dumps(identity))
    (tmp_path/'config.json').write_text(json.dumps(dict(kinematic_geometry_spec=ref,
        kinematic_spatial_config={'nodes':2} if has_geometry else None)))
    (tmp_path/'processor_config.json').write_text(json.dumps(dict(processor_kwargs=dict(kinematic_geometry_spec=ref))))
    with patch.object(contracts,'inspect_checkpoint',return_value={'processor':str(tmp_path)}):
        if valid:
            assert contracts.inspect_inference_checkpoint(tmp_path) == identity
        else:
            with pytest.raises(ValueError):
                contracts.inspect_inference_checkpoint(tmp_path)
