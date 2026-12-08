"""Read-only Firefox acceptance of real Eval016 L2/L3; never submits jobs."""
import base64
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

from inference_evaluation_browser import Browser

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/workbench/l2-l3-ux-20261208'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    evidence = {'job_id': '0a6bbff6ca16', 'checks': [], 'screenshots': [], 'errors': []}
    with tempfile.TemporaryDirectory(prefix='l2-l3-ux-firefox-') as profile:
        proc = subprocess.Popen(['/usr/bin/firefox', '--headless', '--no-remote', '--marionette',
            '--profile', profile, '--width', '1440', '--height', '1200'],
            env={**os.environ, 'HOME': profile, 'XDG_CACHE_HOME': profile},
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(100):
                try:
                    b = Browser()
                    break
                except OSError:
                    time.sleep(.1)
            else:
                raise RuntimeError('Firefox unavailable')
            b.command('WebDriver:NewSession', {'capabilities': {}})
            b.command('WebDriver:Navigate', {'url': 'http://127.0.0.1:8765/?benchmark=b1k2026&page=results'})
            b.wait('return !!window.workbenchResults?.current()')
            b.js("window.uxErrors=[];addEventListener('error',e=>uxErrors.push(e.message));addEventListener('unhandledrejection',e=>uxErrors.push(String(e.reason)));window.uxSelected=false;window.benchmarkWorkbench.selectRun({run:'0a6bbff6ca16'}).then(()=>uxSelected=true)")
            b.wait('return window.uxSelected&&diagnosticSelection?.loaded')
            assert b.js("return diagnosticSelection.target.run==='b1k2026/0a6bbff6ca16'&&diagnosticSelection.data.identity.source_episode_id===8187")
            b.js("$('video-player').pause();$('episode-diagnostic-panel').open=true")

            def click(label):
                b.js("const label="+json.dumps(label)+";const button=[...$('episode-diagnostic-body').querySelectorAll('button')].find(e=>e.textContent===label||e.getAttribute('aria-label')===label);if(!button)throw Error('Missing button '+label);button.click()")

            def check(name, script):
                value = b.js(script)
                evidence['checks'].append({'name': name, 'value': value})
                print(name, json.dumps(value, ensure_ascii=False), flush=True)
                return value

            def shot(name):
                b.js("$('episode-diagnostic-panel').scrollIntoView({block:'start'})")
                data = b.command('WebDriver:TakeScreenshot', {'id': None, 'full': False, 'scroll': False})['value']
                p = OUT / (name+'.png')
                p.write_bytes(base64.b64decode(data))
                evidence['screenshots'].append(str(p.relative_to(ROOT)))

            for width in (1440, 1920):
                b.command('WebDriver:SetWindowRect', {'width': width, 'height': 1200})
                b.js("diagnosticSelection.tick=420;document.querySelector('[data-diag-tab=visual]').click()")
                b.wait("return [...$('episode-diagnostic-body').querySelectorAll('.diag-camera-grid img')].every(e=>e.complete&&e.naturalWidth>0)")
                state = check(f'L2_{width}', "return {count:$('episode-diagnostic-body').querySelectorAll('.diag-camera-grid figure').length,imgs:$('episode-diagnostic-body').querySelectorAll('.diag-camera-grid img').length,query:diagnosticSelection.query,mode:diagnosticSelection.mode,tick:diagnosticSelection.tick,overflow:document.documentElement.scrollWidth>innerWidth,text:$('episode-diagnostic-body').innerText}")
                assert state['count'] == state['imgs'] == 3, 'L2 must show exactly three camera cards/images'
                assert state['query'] == 'right_arm' and state['mode'] == 'fused'
                assert not state['overflow']
                before = b.js("diagnosticSelection.r1orbit={yaw:.9,pitch:.3,zoom:1.2};return {tick:diagnosticSelection.tick,time:$('video-player').currentTime,src:$('video-player').currentSrc,orbit:JSON.stringify(diagnosticSelection.r1orbit)}")
                shot(f'L2-{width}-right-end-fused')
                click('原图')
                assert b.js("return $('episode-diagnostic-body').querySelectorAll('.diag-camera-grid img').length===3&&diagnosticSelection.showOriginal===true")
                click('融合')
                click('语义')
                assert b.js("return diagnosticSelection.mode==='semantic'")
                click('融合')
                slider = b.js("return !!$('episode-diagnostic-body').querySelector('input[aria-label=热图显示强度]')")
                if slider:
                    b.js("const r=$('episode-diagnostic-body').querySelector('input[aria-label=热图显示强度]');r.value='0';r.dispatchEvent(new Event('input'))")
                    assert b.js("return [...$('episode-diagnostic-body').querySelectorAll('.diag-camera-grid img')].every(i=>i.style.opacity==='0')")
                    b.js("const r=$('episode-diagnostic-body').querySelector('input[aria-label=热图显示强度]');r.value='100';r.dispatchEvent(new Event('input'))")
                click('全局')
                b.wait("return $('episode-diagnostic-body').querySelector('[aria-label=显示内容]')?.textContent==='原图注意力'")
                assert b.js("return $('episode-diagnostic-body').querySelectorAll('.diag-camera-grid img').length===3")
                check(f'global_deduplicated_{width}', "return {tick:diagnosticSelection.tick,modes:$('episode-diagnostic-body').querySelector('[aria-label=显示内容]').textContent,cameras:$('episode-diagnostic-body').querySelectorAll('.diag-camera-grid figure').length}")
                shot(f'L2-{width}-global-deduplicated')
                click('左末端')
                assert b.js("return $('episode-diagnostic-body').querySelector('[aria-label=显示内容]').textContent==='原图语义融合'")
                click('右末端')
                after = b.js("return {tick:diagnosticSelection.tick,time:$('video-player').currentTime,src:$('video-player').currentSrc,orbit:JSON.stringify(diagnosticSelection.r1orbit)}")
                assert before == after, (before, after)
                evidence['checks'].append({'name':f'preserved_media_pose_{width}','value':after})
                b.js("document.querySelector('[data-diag-tab=network]').click()")
                state = check(f'L3_{width}', "return {summary:!!$('episode-diagnostic-body').querySelector('[data-network-summary]'),curves:$('episode-diagnostic-body').querySelectorAll('[data-network-pair] polyline').length,advanced:$('episode-diagnostic-body').querySelector('.diag-advanced').open,tick:diagnosticSelection.tick,overflow:document.documentElement.scrollWidth>innerWidth,text:$('episode-diagnostic-body').innerText}")
                assert state['summary'] and state['curves'] == 2 and not state['advanced'] and not state['overflow']
                shot(f'L3-{width}-default')
                click('右夹爪')
                assert b.js("return diagnosticSelection.poseNetworkGroup==='right_gripper'")
                b.js("$('episode-diagnostic-body').querySelector('.diag-advanced').open=true")
                click('原始残差')
                scale1 = b.js("return $('episode-diagnostic-body').querySelector('[data-network-scale]').textContent")
                click('原生流速度')
                scale2 = b.js("return $('episode-diagnostic-body').querySelector('[data-network-scale]').textContent")
                assert scale1 == scale2, (scale1, scale2)
                shot(f'L3-{width}-advanced')
                b.js("diagnosticSelection.networkAdvanced=false;diagnosticSelection.query='right_arm';diagnosticSelection.mode='fused'")

            # The same real DOM renderer: historical composite and absent data;
            # explicitly synthetic UI cases, not claimed as new episode evidence.
            check('edge_cases', """
              const scratch=document.createElement('div'),s={tick:0,query:'right_arm',mode:'fused',flow:'effective_delta',target:diagnosticSelection.target};
              diagVisual(scratch,{frames:[],presentation:[]},s,()=>{});
              if(scratch.querySelector('img')||!scratch.textContent.includes('未采集'))throw Error('Missing visual data');
              scratch.replaceChildren();diagNetwork(scratch,{frames:[],presentation:[]},s,()=>{});
              if(scratch.querySelector('svg'))throw Error('Invented network data');
              scratch.replaceChildren();diagVisual(scratch,{presentation:[],frames:[{kind:'attention',control_tick:0,id:'legacy-right_arm',label:'right_arm composite'},{kind:'attention',control_tick:0,id:'legacy-right_arm-2',label:'right_arm second'}]},s,()=>{});
              if(scratch.querySelectorAll('img').length!==1||!scratch.textContent.includes('历史复合图'))throw Error('Legacy composite');
              scratch.replaceChildren();const groups=Object.fromEntries(diagGroups.map(k=>[k,[0,0]]));
              diagNetwork(scratch,{presentation:[{control_tick:0,network:{effective_delta:groups,native_velocity:groups,raw_delta:groups}}]},s,()=>{});
              if(!scratch.textContent.includes('不可算'))throw Error('Zero denominator');return true;
            """)
            evidence['errors'] = b.js('return uxErrors')
            assert not evidence['errors'], evidence['errors']
            evidence['passed'] = True
        finally:
            (OUT/'browser-acceptance.json').write_text(json.dumps(evidence, ensure_ascii=False, indent=2)+'\n')
            try:
                b.command('Marionette:Quit', {'flags': ['eForceQuit']})
            except Exception:
                pass
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=10)


if __name__ == '__main__':
    main()
