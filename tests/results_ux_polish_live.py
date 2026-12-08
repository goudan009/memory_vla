"""Read-only real-8765 interaction acceptance of the supplied exact patch."""
import base64
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

from inference_evaluation_browser import Browser

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/workbench/results-ux-polish-20261208'


def main():
    result = {'checks': [], 'screenshots': [], 'errors': []}
    with tempfile.TemporaryDirectory(prefix='results-ux-polish-') as profile:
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
            b.js("window.polishErrors=[];addEventListener('error',e=>polishErrors.push(e.message));addEventListener('unhandledrejection',e=>polishErrors.push(String(e.reason)))")

            def select(job):
                b.js('window.polishSelected=false;window.benchmarkWorkbench.selectRun({run:'+json.dumps(job)+'}).then(()=>polishSelected=true)')
                b.wait('return polishSelected&&diagnosticSelection?.loaded')
                b.js("$('video-player').pause();$('episode-diagnostic-panel').open=true")

            def check(name, code):
                data = b.js(code)
                result['checks'].append({'name': name, 'value': data})
                print(name, json.dumps(data, ensure_ascii=False), flush=True)
                return data

            def shot(name):
                b.js("$('episode-diagnostic-panel').scrollIntoView({block:'start'})")
                data = b.command('WebDriver:TakeScreenshot', {'id': None, 'full': False, 'scroll': False})['value']
                path = OUT / (name+'.png')
                path.write_bytes(base64.b64decode(data))
                result['screenshots'].append(str(path.relative_to(ROOT)))

            def enter():
                b.command('WebDriver:PerformActions', {'actions': [{'type': 'key', 'id': 'keyboard',
                    'actions': [{'type': 'keyDown', 'value': '\ue007'}, {'type': 'keyUp', 'value': '\ue007'}]}]})

            select('0a6bbff6ca16')
            for width in (1440, 1920):
                b.command('WebDriver:SetWindowRect', {'width': width, 'height': 1200})
                b.js("document.querySelector('[data-diag-tab=visual]').click();const range=$('episode-shared-timeline').querySelector('input');range.value='420';range.dispatchEvent(new Event('input'));range.dispatchEvent(new Event('change'))")
                b.wait("return diagnosticSelection.tick===420&&!$('video-player').seeking")
                state = check(f'toolbar_timeline_{width}', """
                  const toolbar=$('episode-diagnostic-body').querySelector('.diag-visual-toolbar'),axis=$('episode-shared-timeline'),pose=$('episode-common-pose');
                  return {groups:[...toolbar.querySelectorAll('[role=group]')].map(e=>({label:e.getAttribute('aria-label'),buttons:e.textContent})),timelineCount:document.querySelectorAll('#episode-shared-timeline').length,afterVideo:axis.previousElementSibling.contains($('video-player')),beforePose:axis.nextElementSibling===pose};
                """)
                assert state['timelineCount'] == 1 and state['afterVideo'] and state['beforePose']
                assert [g['label'] for g in state['groups']] == ['关注部件', '显示内容']
                b.js("$('episode-diagnostic-body').querySelector('[data-diag-focus=\"显示内容:original\"]').focus()")
                enter()
                state = check(f'keyboard_original_{width}', "return {original:diagnosticSelection.showOriginal,focus:document.activeElement.dataset.diagFocus,mass:$('episode-diagnostic-body').querySelectorAll('.diag-camera-mass').length,scale:$('episode-diagnostic-body').querySelectorAll('.diag-gradient').length,images:$('episode-diagnostic-body').querySelectorAll('.diag-camera-grid img').length}")
                assert state == {'original': True, 'focus': '显示内容:original', 'mass': 0, 'scale': 0, 'images': 3}
                b.wait("return [...$('episode-diagnostic-body').querySelectorAll('.diag-camera-grid img')].every(e=>e.complete&&e.naturalWidth>0)")
                shot(f'polish-{width}-original')
                b.js("$('episode-diagnostic-body').querySelector('[data-diag-focus=\"显示内容:fused\"]').focus()")
                enter()
                b.js("$('episode-diagnostic-body').querySelector('[data-diag-focus=\"关注部件:global\"]').focus()")
                enter()
                b.wait("return $('episode-diagnostic-body').querySelector('[aria-label=显示内容]')?.textContent==='原图注意力'")
                state = check(f'keyboard_global_{width}', "return {focus:document.activeElement.dataset.diagFocus,tick:diagnosticSelection.tick}")
                assert state == {'focus': '关注部件:global', 'tick': 420}
                b.js("const e=$('episode-diagnostic-body').querySelector('[data-diag-focus=\"sample:next\"]');e.focus()")
                enter()
                state = check(f'keyboard_sample_{width}', "return {tick:diagnosticSelection.tick,focus:document.activeElement.dataset.diagFocus}")
                assert state == {'tick': 430, 'focus': 'sample:next'}
                b.js("document.querySelector('[data-diag-tab=network]').click();$('episode-diagnostic-body').querySelector('[data-diag-focus=\"network:left_arm\"]').focus()")
                enter()
                state = check(f'network_pose_{width}', "return {group:diagnosticSelection.poseNetworkGroup,focus:document.activeElement.dataset.diagFocus,pose:$('episode-common-pose').innerText,curves:$('episode-diagnostic-body').querySelectorAll('[data-network-pair] polyline').length}")
                assert state['group'] == 'left_arm' and state['focus'] == 'network:left_arm' and state['curves'] == 2
                assert '网络残差分组 · 左臂' in state['pose']
                shot(f'polish-{width}-network-linked')
                b.js("document.querySelector('[data-diag-tab=behavior]').click()")
                state = check(f'L1_{width}', "return {tab:diagnosticSelection.tab,tick:diagnosticSelection.tick,choices:[...$('episode-diagnostic-body').querySelectorAll('.diag-layer-choices button')].map(e=>e.textContent),charts:$('episode-diagnostic-body').querySelectorAll('svg').length}")
                assert state['tab'] == 'behavior' and state['tick'] == 430 and state['charts'] > 0
                shot(f'polish-{width}-L1')

            # Switch real episodes of an existing paired group; no fake job or API response.
            select('c6ca0e819d1c')
            episodes = check('real_group_episodes', "return mediaEpisodes(selected).map(e=>({index:e.episode_index,key:e._annotation_key,source:e.source_episode_id,run:e._diagnostic_run}))")
            assert len(episodes) >= 2
            old_index = b.js('return syncMedia(selected).episode.episode_index')
            other_index = next(e['index'] for e in episodes if e['index'] != old_index)
            b.js("document.querySelector('[data-diag-tab=network]').click();diagnosticSelection.tick=37;window.polishOld=diagnosticSelection;window.polishOldData=diagnosticSelection.data;chooseEpisode("+str(other_index)+",false);window.polishImmediate={tab:diagnosticSelection.tab,tick:diagnosticSelection.tick,hasData:!!diagnosticSelection.data,key:diagnosticSelection.key,oldKey:polishOld.key,oldObject:diagnosticSelection===polishOld}")
            immediate = check('episode_switch_immediate', 'return polishImmediate')
            assert immediate['tab'] == 'network' and immediate['tick'] == 0 and not immediate['hasData'] and not immediate['oldObject'] and immediate['key'] != immediate['oldKey']
            b.wait('return diagnosticSelection?.loaded')
            state = check('episode_switch_loaded', "return {tab:diagnosticSelection.tab,tick:diagnosticSelection.tick,sameData:diagnosticSelection.data===polishOldData,available:diagnosticSelection.data.available,body:$('episode-diagnostic-body').innerText,target:diagnosticSelection.target}")
            assert state['tab'] == 'network' and state['tick'] == 0 and not state['sameData']
            if not state['available']:
                assert not b.js("return !!$('episode-diagnostic-body').querySelector('img,svg')")
            shot('polish-historical-network')
            result['errors'] = b.js('return polishErrors')
            assert not result['errors'], result['errors']
            result['passed'] = True
        finally:
            (OUT/'interaction-acceptance.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
            try:
                b.command('Marionette:Quit', {'flags': ['eForceQuit']})
            except Exception:
                pass
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=10)


if __name__ == '__main__':
    main()
