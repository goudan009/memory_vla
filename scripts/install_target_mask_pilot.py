"""Apply only narrow, exact anchors to the local stage_native file.
Run in check mode first; no checkout/reset/stash or full-file overwrite from GitHub.
"""
import argparse
import ast
from pathlib import Path

def patched(src):
    replacements=[
      ("        trace=None\n        control_tick=0\n",
       "        from .target_mask_capture import TargetMaskCapture, NOTE, MAX_SAMPLES as TARGET_CAP\n        target_capture=None\n        if job.get('notes')==NOTE:\n            if not bound or job.get('engineering_smoke') is not True or not measure_target_stage(plan):\n                raise ValueError('target mask pilot requires independent bound grasp engineering job')\n            target_capture=TargetMaskCapture(robot,predicates,output)\n        trace=None\n        control_tick=0\n"),
      ("            trace.write(json.dumps(row,allow_nan=False)+'\\n')\n",
       "            if event=='decision_observation' and target_capture is not None:\n                row['target_mask_receipt']=target_capture.capture(data['request'])\n            trace.write(json.dumps(row,allow_nan=False)+'\\n')\n"),
      ("                if control_tick % bound['stride'] != 0:\n",
       "                if target_capture is not None and target_capture.count>=TARGET_CAP:\n                    return original_forward(obs,*args,**kwargs)\n                if control_tick % bound['stride'] != 0:\n"),
      ("        except KeyboardInterrupt:\n            return 130\n",
       "        except KeyboardInterrupt:\n            return 130\n        finally:\n            if target_capture is not None:\n                target_capture.close()\n"),
      ("def run(spec,output):\n",
       "def measure_target_stage(plan):\n    return plan['selection']['stage_ids']==['task040_1967bff4ce71'] and len(plan['units'])==1\n\n\ndef run(spec,output):\n"),
    ]
    for old,new in replacements:
        if src.count(old)!=1:
            raise ValueError('local source anchor differs: '+repr(old))
        src=src.replace(old,new,1)
    ast.parse(src)
    return src

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("--apply",action="store_true")
    a=p.parse_args()
    old=a.source.read_text()
    new=patched(old)
    if a.apply:
        a.source.write_text(new)
    else:
        import difflib
        print("".join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile=str(a.source),tofile=str(a.source))))
