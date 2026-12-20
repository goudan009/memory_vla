"""Detached benchmark runner: progress and reports survive dashboard restarts."""
import argparse
import json
from pathlib import Path
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from workbench.jobs.benchmarks import atomic_json, read_json, unit_summary


def _finalized_report(root, directory, plan, stage, code, log):
    """Archive final JSON through the shared registry; unit.xml stays intact."""
    from workbench.artifacts.evidence_store import EvidenceStore, MAX_READ
    name = stage['report']
    path = directory/name
    store = EvidenceStore(root)
    registered = plan.get('id') == directory.name
    xml = directory/'unit.xml'
    if stage.get('unit') and xml.is_file():
        report = unit_summary(xml,code == 0)
        if registered and name == 'unit.json' and directory.resolve() == directory:
            # This one view-only count is recoverable from the still-present
            # JUnit XML. Publish it directly rather than displacing a file.
            raw = (json.dumps(report,ensure_ascii=False,indent=2)+'\n').encode()
            try:
                store.seal_bytes('benchmark',directory.name,name,raw)
            except (OSError,ValueError):
                log.write("共享证据存储不可用，保留原生单元测试报告。\n")
                atomic_json(path,report)
            return report
        atomic_json(path,report)
    report = read_json(path,{})
    if registered and path.suffix=='.json' and path.is_file() and path.stat().st_size <= MAX_READ:
        try:
            store.seal_file('benchmark',directory.name,name,path)
        except (OSError,ValueError):
            log.write("共享证据存储不可用或未确认，保留原生报告。\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    plan = read_json(args.run/'plan.json')
    start = time.monotonic()
    state = dict(status='running', completed=0, total=len(plan['stages']), stage=None)
    child = None
    stopping = False

    def save(**changes):
        state.update(changes, elapsed_seconds=time.monotonic()-start)
        atomic_json(args.run/'state.json', state)

    def stop(signum, frame):
        nonlocal stopping
        stopping = True
        if child is not None and child.poll() is None:
            child.terminate()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    save()
    try:
        with (args.run/'run.log').open('a', buffering=1) as log:
            for index, stage in enumerate(plan['stages']):
                if stopping or (args.run/'stop_requested').exists():
                    save(status='stopped')
                    return
                save(stage=stage['name'], step=None, steps=stage.get('steps'))
                log.write('\n'+stage['name']+'\n')
                argv = [value.replace('{run}', str(args.run)) for value in stage['argv']]
                child = subprocess.Popen(argv, cwd=args.root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         text=True, bufsize=1)
                for line in child.stdout:
                    log.write(line)
                    if line.startswith('{'):
                        try:
                            row = json.loads(line)
                        except ValueError:
                            continue
                        if type(row.get('step')) is int:
                            save(step=row['step'], loss=row.get('loss'), cognitive_q_gradient=row.get('cognitive_q_gradient'))
                code = child.wait()
                if stopping:
                    save(status='stopped', returncode=code)
                    return
                report = _finalized_report(args.root,args.run,plan,stage,code,log)
                if code or report.get('passed') is not True:
                    save(status='failed', returncode=code, error='该阶段未通过，查看指标与日志')
                    return
                save(completed=index+1, step=None, steps=None)
            save(status='complete', stage='全部检查完成')
    except Exception as error:
        if child is not None and child.poll() is None:
            child.terminate()
            child.wait()
        save(status='failed', error=str(error))
        raise


if __name__ == '__main__':
    main()
