import ast
import json
import os
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def test_live_stage_progress(tmp_path):
    source=(ROOT/'evaluation/scripts/groot_web_launch.py').read_text()
    tree=ast.parse(source)
    node=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='_live_stage_progress')
    node.decorator_list=[]
    ns=dict(Path=Path,os=os,time=time,json=json)
    exec(compile(ast.Module(body=[node],type_ignores=[]),'<progress>','exec'),ns)
    progress=ns['_live_stage_progress']
    for env in ('env01','env02'):
        (tmp_path/env).mkdir()
    a=tmp_path/'env01'/'evaluator.log'
    a.write_text('STAGE_PROGRESS {"tick":120,"elapsed_s":44,"mean_seconds":{"infer":0.2}}\n')
    b=tmp_path/'env02'/'evaluator.log'
    b.write_text('STAGE_PROGRESS {"tick":3000}\nSTAGE_MILESTONE {"event":"unit_start","tick":0}\n')
    rows=progress(tmp_path)
    assert rows[0]['tick']==120 and rows[0]['phase']=='executing'
    assert rows[1]['tick']==0 and rows[1]['phase']=='restoring'
    a.write_text('STAGE_MILESTONE {"event":"unit_stop","tick":3000}\n')
    assert progress(tmp_path)[0]['phase']=='between_units'

    (tmp_path/'env01'/'runner.json').write_text(json.dumps({'state':'complete','evaluator_returncode':0}))
    rows=progress(tmp_path)
    assert rows[0]['phase']=='complete' and rows[0]['returncode']==0
    assert rows[1]['phase']=='restoring'
