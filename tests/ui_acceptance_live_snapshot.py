"""Read-only service/job identities before and after UI acceptance."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from urllib.request import urlopen


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('output')
    args=parser.parse_args()
    data={'service':subprocess.check_output(['systemctl','--user','show','memory-vla-web-8765.service',
        '-p','MainPID','-p','ActiveEnterTimestamp','-p','ExecMainStartTimestamp','-p','KillMode'],text=True),
        'processes':subprocess.check_output(['ps','-p','3592723,3541398','-o','pid=,ppid=,lstart=,comm='],text=True),
        'jobs':{},'assets':{}}
    paths=['/api/services','/api/launch/jobs?benchmark=b1k2026',
           '/api/training/jobs?benchmark=b1k2026&device=a100',
           '/api/inference/jobs?benchmark=b1k2026&device=a100',
           '/api/inference/jobs?benchmark=b1k2026&device=local']
    for path in paths:
        try:
            with urlopen('http://127.0.0.1:8765'+path,timeout=45) as response:
                result=json.load(response)
            if path=='/api/services':data['services']=result
            else:
                fields=('id','run','state','status','device','pid','start_ticks','host','port','step','output','checkpoint')
                data['jobs'][path]={'jobs':[{k:j[k] for k in fields if k in j} for j in result.get('jobs',[])],
                                    'device_errors':result.get('device_errors',{}),'error':result.get('error')}
        except Exception as error:data['jobs'][path]={'error':str(error)}
    for url,local in [('/', 'workbench/ui/result_viewer.html'),('/training.js','workbench/ui/training/dashboard.js'),
                      ('/unified_workbench.js','workbench/ui/unified_workbench.js'),('/registry','workbench/ui/registry_view.html')]:
        try:
            with urlopen('http://127.0.0.1:8765'+url,timeout=45) as response:body=response.read()
            expected=Path(local).read_bytes()
            if url=='/training.js':
                shared=Path('workbench/ui/training/dashboard_shared.js').read_bytes()
                expected=('window.__grootTrainingPageHTML = '+json.dumps(subprocess.check_output([sys.executable, '-m', 'workbench.ui.training_page'], text=True))+';\n').encode()+shared+expected
            data['assets'][url]={'served_sha256':hashlib.sha256(body).hexdigest(),
                                'expected_sha256':hashlib.sha256(expected).hexdigest(), 'matches':body==expected}
        except Exception as error:data['assets'][url]={'error':str(error)}
    Path(args.output).write_text(json.dumps(data,ensure_ascii=False,indent=2))
    print(json.dumps({'service':data['service'],'processes':data['processes'],
                      'jobs':{k:len(v.get('jobs',[])) for k,v in data['jobs'].items()},'assets':data['assets']},ensure_ascii=False))


if __name__=='__main__':main()
