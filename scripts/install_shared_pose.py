"""Apply the cloud-authored common-pose component to the verified local viewer.

No source discovery or heuristic rewrite: all anchors must match exactly.
Default dry-run. Preserve unrelated local edits. Run node --check before
writing; deployment and browser acceptance are separate steps.
"""
import argparse
import hashlib
from pathlib import Path
import re
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parents[1]
CSS="""
    #page-results #episode-common-pose{min-width:0;background:var(--wb-subtle);border-radius:6px;padding:8px 10px;display:grid;gap:5px}
    #page-results #episode-common-pose[hidden]{display:none!important}
    #episode-common-pose .diag-common-pose-head{display:flex;align-items:center;justify-content:space-between;gap:8px;font-size:12px}
    #episode-common-pose .diag-common-options{display:flex;flex-wrap:wrap;align-items:center;gap:5px 12px;font-size:11px;color:var(--muted)}
    #episode-common-pose .diag-common-options label{display:flex;align-items:center;gap:4px;cursor:pointer}
    #episode-common-pose .diag-common-options input{accent-color:var(--wb-accent)}
    #episode-common-pose .diag-common-options button{margin-left:auto;padding:3px 6px;min-height:24px;font-size:11px;background:transparent;border:0;color:var(--muted)}
    #episode-common-pose canvas{display:block;width:100%;height:auto;max-height:330px;object-fit:contain;touch-action:none;cursor:grab}
    #episode-common-pose canvas:active{cursor:grabbing}
    #episode-common-pose .diag-common-legend{display:flex;flex-wrap:wrap;gap:4px 12px;font-size:10px;color:var(--muted)}
    #episode-common-pose .diag-common-legend i{display:inline-block;width:9px;height:7px;margin-right:4px;border-radius:2px}
    #episode-common-pose .diag-common-note{font-size:10px;color:var(--muted);line-height:1.45}
    #episode-common-pose .diag-common-note:empty{display:none}
"""

def once(s,old,new):
    if s.count(old)!=1:
        raise ValueError("expected exactly one anchor: "+old[:160])
    return s.replace(old,new,1)

def between(s,start,end,fn):
    a=s.index(start)
    b=s.index(end,a+len(start))
    return s[:a]+fn(s[a:b])+s[b:]

def transform(html,js):
    if 'id="episode-common-pose"' in html:
        raise ValueError("common pose already installed; inspect existing version")
    html=once(html,'        <div class="video-panel" id="preview-panel"',
        '        <section id="episode-common-pose" aria-label="常驻机器人姿态" hidden></section>\n        <div class="video-panel" id="preview-panel"')
    html=once(html,"    #page-results .diag-r1-pose{",CSS+"\n    #page-results .diag-r1-pose{")
    def remove_old(s):
        a=s.index("    let updatePose=null;")
        b=s.index("    if(view.note)",a)
        s=s[:a]+s[b:]
        s=once(s,"      updatePose?.();\n","")
        return s
    html=between(html,"  function diagR1Quality(","  function diagR1Pose(",remove_old)
    # Replace only the retired renderer, not the already-validated 23D chart.
    html=between(html,"  function diagR1Pose(","  function renderEpisodeDiagnostic(",lambda old:js+"\n")
    html=between(html,"  function syncEpisodeDiagnostic(","  function diagnosticNumber(",lambda s:once(s,
        "    panel.hidden=!target;overview.hidden=true;overview.replaceChildren();body.replaceChildren();",
        "    panel.hidden=!target;overview.hidden=true;overview.replaceChildren();body.replaceChildren();diagCommonPoseReset();"))
    html=between(html,"  function diagnosticFromVideo(","  function updateDiagnosticVideoLabel(",lambda s:once(s,
        "    s.tick=tick;","    s.tick=tick;s.updateCommonPose?.();"))
    html=between(html,"  function renderSharedDiagnosticTimeline(","  function diagTimeline(",lambda s:once(s,
        "      s.scrubbing=true;s.tick=Number(range.value);out.textContent=",
        "      s.scrubbing=true;s.tick=Number(range.value);s.updateCommonPose?.();out.textContent="))
    def draw(s):
        s=once(s,"      if(!data.available){diagEmpty(body,data.reason||'本回合未采集');return;}",
            "      if(!data.available){diagEmpty(body,data.reason||'本回合未采集');diagCommonPoseReset();return;}")
        s=once(s,"      else diagBehavior(body,data,selection,draw);",
            "      else diagBehavior(body,data,selection,draw);\n      diagCommonPose(data,selection);")
        return s
    html=between(html,"  function renderEpisodeDiagnostic(","  async function loadEpisodeDiagnostic(",draw)
    def network(s):
        a="    const rows=p.network[s.flow],all=diagGroups.flatMap(k=>rows[k]),max=Math.max(...all,0),denom=max||1;"
        b="""    const validGroups=diagGroups.filter(k=>Array.isArray(p.network[s.flow]?.[k]));
    if(!validGroups.includes(s.poseNetworkGroup))s.poseNetworkGroup=validGroups.includes('right_arm')?'right_arm':validGroups[0];
    if(validGroups.length)diagSwitch(controls,validGroups.map(k=>[k,diagNames[k]||k]),s.poseNetworkGroup,v=>{s.poseNetworkGroup=v;s.networkAdvanced=true;draw();},'3D关联残差部件');
"""
        return once(s,a,b+a)
    html=between(html,"  function diagNetwork(","  function diagFactRow(",network)
    return html

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--apply",action="store_true")
    p.add_argument("--expect-viewer-sha",required=True,help="SHA256 of actual verified deployed viewer")
    a=p.parse_args()
    viewer=ROOT/"workbench/ui/result_viewer.html"
    source=ROOT/"workbench/ui/r1pro_shared_pose.js"
    original=viewer.read_bytes()
    if hashlib.sha256(original).hexdigest()!=a.expect_viewer_sha:
        raise ValueError("viewer changed; inspect before applying")
    result=transform(original.decode("utf-8"),source.read_text(encoding="utf-8"))
    scripts=re.findall(r'<script(?:\s[^>]*)?>([\s\S]*?)</script>',result)
    if not scripts:raise ValueError("no inline scripts")
    with tempfile.TemporaryDirectory() as td:
        for i,script in enumerate(scripts):
            if not script.strip():continue
            f=Path(td)/f"{i}.js";f.write_text(script)
            subprocess.run(["node","--check",str(f)],check=True)
    payload=result.encode("utf-8")
    print("candidate SHA256",hashlib.sha256(payload).hexdigest())
    if a.apply:
        if viewer.read_bytes()!=original:raise ValueError("viewer changed during validation")
        viewer.write_bytes(payload)
        print("applied exact cloud patch")
    else:print("dry-run passed; no files written")

if __name__=="__main__":
    main()
