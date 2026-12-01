"""Bounded WorkBench API client for the authorized 2026-12-01 task.

Run once from the existing systemd patrol pattern. WorkBench owns every GPU
process, queue, checkpoint gate and output. No training configuration changes.
"""
from collections import Counter
from datetime import datetime, timedelta
import fcntl
import json
import math
from pathlib import Path
import subprocess
from urllib.parse import urlencode

from v21_overnight import ROOT, Workbench, now, write

BASE = ROOT / 'Output/B1k2026/v0/v00'
DIRECTORY = BASE / 'workflow/night-20261201'
RUNS = {n: f'b1k2026__v0__v00__train{n:03d}' for n in (1, 2, 3, 4, 5, 6, 7, 8)}
TRAINING_RUNS = (5, 6, 7, 8)
TERMINAL = {'complete', 'completed', 'failed', 'cancelled', 'interrupted', 'stopped', 'finished'}
UUIDS = {0: 'GPU-182f3808-2eaa-8d68-36cf-47cc6a008d70',
         1: 'GPU-a9b38e95-c9d0-2d81-d4cc-793682058936',
         2: 'GPU-996ed9bb-ef43-12e7-2d63-be949b64988b'}


def mean(values):
    values = [v for v in values if isinstance(v, (int, float)) and math.isfinite(v)]
    return sum(values) / len(values) if values else None


def summarize(detail):
    rows = detail.get('metrics', [])
    windows = []
    for end in range(1000, 6001, 1000):
        selected = [r for r in rows if end - 1000 < r['step'] <= end]
        if not selected:
            continue
        windows.append(dict(first_step=end-999, last_recorded_step=selected[-1]['step'],
            complete=selected[-1]['step'] == end, records=len(selected),
            loss=mean([r.get('loss') for r in selected]),
            flow_loss={g: mean([(r.get('flow_loss') or {}).get(g) for r in selected])
                       for g in ('total', 'base', 'torso', 'left_arm', 'right_arm', 'left_gripper', 'right_gripper')},
            samples_per_second=mean([r.get('samples_per_second') for r in selected]),
            data_wait_seconds=mean([r.get('data_wait_seconds') for r in selected]),
            peak_cuda_bytes=max((r.get('cuda_peak_bytes', 0) for r in selected), default=0)))
    config=detail.get('configuration') or {}
    return dict(job=detail['job'], provenance={k:config.get(k) for k in
        ('run_id','adapter_root','adapter_source_sha256','source_revision','batch',
         'recipe_sha256','data_manifest_sha256','training_protocol','request')},
        checkpoints=detail.get('checkpoints', []),
        validation=detail.get('validation', []), validation_jobs=detail.get('validation_jobs', []),
        epoch_progress=detail.get('epoch_progress'),
        sampling={k:v for k,v in (detail.get('sampling') or {}).items() if k != 'datasets'},
        last_metrics=rows[-1] if rows else None,
        shard_switch_observed=len({((r.get('dataset_cursor') or {}).get('epoch'),
                                    (r.get('dataset_cursor') or {}).get('shard')) for r in rows}) > 1,
        windows=windows)


def valid_results(detail, checkpoint):
    return [v for v in detail.get('validation', []) if v.get('passed') is True
            and v.get('checkpoint') == checkpoint['path']
            and v.get('checkpoint_sha256') == checkpoint['sha']]


class Patrol:
    def __init__(self, workbench, state):
        self.w, self.state = workbench, state
        self.details = {}
        self.changed = False

    def get(self, path, **query):
        return self.w.api('GET', path + ('?' + urlencode(query) if query else ''))

    def save(self):
        write(DIRECTORY / 'state.json', self.state)

    def mutate(self, key, path, body, preview=None):
        # Journal before sending; an ambiguous submission is never blindly sent again.
        if key in self.state.setdefault('actions', {}):
            return False
        if path in ('/api/training/start', '/api/inference/start'):
            self.w.api('POST', '/api/training/sync',
                       dict(device='a100', benchmark='b1k2026', once=True))
        if preview:
            result = self.w.api('POST', preview, body)
            if result.get('ready') is False:
                return False
            write(DIRECTORY / (key + '-preview.json'), result)
        self.state['actions'][key] = dict(path=path, request=body, state='sending', at=now().isoformat())
        self.save()
        try:
            result = self.w.api('POST', path, body)
        except RuntimeError as error:
            if 'code changed; synchronize and preview again' in str(error):
                self.state['actions'][key].update(state='rejected-source-sync', error=str(error))
                self.save()
            raise
        self.state['actions'][key].update(state='returned', result=result)
        write(DIRECTORY / (key + '-receipt.json'), result)
        self.changed = True
        self.save()
        return True

    def validate(self, run, detail, checkpoint):
        if valid_results(detail, checkpoint):
            return False
        # Existing failed/ambiguous attempts remain visible and require diagnosis.
        if any(j.get('config', {}).get('checkpoint') == checkpoint['path']
               for j in detail.get('validation_jobs', [])):
            return False
        allowed_gpus = ((1,) if run.startswith(RUNS[6]) else
                        (0,) if run.startswith(RUNS[8]) else (0, 2))
        gpu = next((g['index'] for g in self.resources['gpus']
                    if g['index'] in allowed_gpus and g['free_mib'] >= 20000), None)
        if gpu is None:
            return False
        request = dict(device='a100', benchmark='b1k2026', run=run,
            checkpoint=checkpoint['path'], expected_checkpoint_sha256=checkpoint['sha'], gpu=gpu,
            notes='V0.0夜间任务：已发布保存点固定验证，阶段口径独立')
        return self.mutate(f'validation-{run}-step{checkpoint["step"]}',
            '/api/training/validation-start', request, '/api/training/validation-preview')

    def tick(self):
        self.state.update(checked_at=now().isoformat(), error=None,
            next_check_at=(now()+timedelta(minutes=2)).isoformat())
        self.resources = self.w.remote(
            'import json,shutil,subprocess,math\nfrom pathlib import Path\n'
            's=subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,memory.free,memory.used,utilization.gpu",'
            '"--format=csv,noheader,nounits"],text=True)\n'
            'g=[dict(index=int(a),uuid=b.strip(),free_mib=int(c),used_mib=int(d),utilization=int(e)) '
            'for a,b,c,d,e in [x.split(",") for x in s.splitlines()]]\n'
            'proofs={}\n'
            'for n in (5,6,7,8):\n'
            ' p=Path("/nvme3/projects/memory_vla/Output/B1k2026/v0/v00")/f"train{n:03d}"/"metrics.jsonl"\n'
            ' if not p.exists():continue\n'
            ' lines=p.read_text().splitlines()\n'
            ' if not lines:continue\n'
            ' row=json.loads(lines[-1]);ranks=row.get("rank_metrics",[row])\n'
            ' proofs[str(n)]=dict(step=row["step"],ranks=[dict(rank=r["rank"],cursor=r.get("dataset_cursor"),'
            ' gradient=r.get("global_gradient_norm"),module_update_samples=r.get("module_update_samples"),'
            ' has_parameter_update=any(v>0 for v in r.get("parameter_delta",{}).values())) for r in ranks])\n'
            'print(json.dumps(dict(gpus=g,free_bytes=shutil.disk_usage("/nvme3").free,update_proofs=proofs)))\n')
        if any(g['uuid'] != UUIDS[g['index']] for g in self.resources['gpus'] if g['index'] in UUIDS):
            raise RuntimeError('GPU UUID mapping changed; no dispatch')
        jobs = self.get('/api/training/jobs', device='a100', benchmark='b1k2026')['jobs']
        for number, run in RUNS.items():
            if not any(j['id'] == run for j in jobs):
                continue
            detail = self.get('/api/training/detail', device='a100', benchmark='b1k2026', run=run)
            self.details[number] = detail
            write(DIRECTORY / f'train{number:03d}.json', summarize(detail))
            if number in TRAINING_RUNS:
                observed=self.state.setdefault('progress',{}).setdefault(str(number),{})
                if observed.get('step')!=detail['job'].get('step'):
                    observed['last_progress_at']=now().isoformat()
                observed.update(step=detail['job'].get('step'),state=detail['job']['state'])
                for row in detail.get('metrics', [])[-1:]:
                    values = [row.get('global_gradient_norm'), (row.get('flow_loss') or {}).get('total')]
                    if any(isinstance(v, (int, float)) and not math.isfinite(v) for v in values):
                        if detail['job'].get('worker_alive'):
                            self.mutate(run+'-nonfinite-stop', '/api/training/stop',
                                dict(device='a100', benchmark='b1k2026', run=run))
                        raise RuntimeError(run+': nonfinite metrics; preserve checkpoint for diagnosis')
        self.launches = self.get('/api/launch/jobs', benchmark='b1k2026')['jobs']
        self.inference = self.get('/api/inference/jobs', device='a100', benchmark='b1k2026')['jobs']
        self.state['resources'] = self.resources
        required=sum(24*2**30 for n in TRAINING_RUNS for step in (2000,4000,6000)
                     if not any(c['step']==step for c in self.details.get(n,{}).get('checkpoints',[])))+34*2**30
        self.state['remaining_checkpoint_budget_bytes']=required
        self.state['disk_budget_sufficient']=self.resources['free_bytes']>=required
        self.state['unresolved_submissions'] = [k for k,v in self.state.get('actions', {}).items() if v['state']=='sending']
        self.report()
        if 7 not in self.details:
            run = RUNS[7] + '__preflight002'
            preflight = self.get('/api/training/detail', device='a100', benchmark='b1k2026', run=run)
            if preflight['job']['state'] == 'complete':
                checkpoint = next(c for c in preflight['checkpoints'] if c['step'] == 4)
                if not valid_results(preflight, checkpoint):
                    self.validate(run, preflight, checkpoint)
                    return
                request = json.loads((BASE / 'workflow/night-20261201-last-skill-formal.json').read_text())
                self.mutate('last-skill-formal', '/api/training/start', request, '/api/training/preview')
                return
        if 8 not in self.details:
            run = RUNS[8] + '__preflight002'
            preflight = self.get('/api/training/detail', device='a100', benchmark='b1k2026', run=run)
            write(DIRECTORY/'train008-preflight.json', summarize(preflight))
            if preflight['job']['state'] == 'complete':
                checkpoint = next(c for c in preflight['checkpoints'] if c['step'] == 4)
                if not valid_results(preflight, checkpoint):
                    self.validate(run, preflight, checkpoint)
                    return
                request = json.loads((BASE/'workflow/bag-grasp-training.json').read_text())
                self.mutate('bag-grasp-formal', '/api/training/start', request, '/api/training/preview')
                return
        if 6 not in self.details:
            run = RUNS[6] + '__preflight002'
            # Only follow the already submitted, authorized matching preflight.
            if any(j['id'] == run for j in jobs):
                preflight = self.get('/api/training/detail', device='a100', benchmark='b1k2026', run=run)
                write(DIRECTORY/'train006-preflight.json', summarize(preflight))
                if preflight['job']['state'] == 'complete':
                    checkpoint = next(c for c in preflight['checkpoints'] if c['step'] == 4)
                    if not valid_results(preflight, checkpoint):
                        self.validate(run, preflight, checkpoint)
                        return
                    if self.state['disk_budget_sufficient']:
                        request = json.loads((BASE/'workflow/open-door-training.json').read_text())
                        self.mutate('open-door-formal', '/api/training/start', request, '/api/training/preview')
                        return
        for number in TRAINING_RUNS:
            if number not in self.details:
                continue
            detail = self.details[number]
            for checkpoint in sorted(detail.get('checkpoints', []), key=lambda c:c['step']):
                if checkpoint['step'] in (2000, 4000, 6000) and self.validate(RUNS[number], detail, checkpoint):
                    return
        # Release only our exact services after their recorded consumers finish.
        consumers = [(8062, '9b74a2809c8f'), (8064, 'aa3048f2f69f')]
        for step in (2000, 4000, 6000):
            action=self.state.get('actions', {}).get(f'stride8-step{step}-evaluation', {})
            result=action.get('result', {})
            if result.get('id'):
                consumers.append((8065+step//2000, result['id']))
        for port, job_id in consumers:
            consumer = next((j for j in self.launches if j['id'] == job_id), None)
            service = next((j for j in self.inference if j.get('port') == port and j.get('state') in ('ready', 'loading')), None)
            if consumer and consumer['state'] in TERMINAL and service:
                expected = str(Path(consumer['output']).parents[2] / 'checkpoint')
                if service['checkpoint'] != expected:
                    raise RuntimeError('Service checkpoint differs from completed consumer; preserve service')
                if not any(j['state'] not in TERMINAL and port in self.ports(j) for j in self.launches):
                    self.mutate(f'release-{port}', '/api/inference/stop',
                        dict(device='a100', benchmark='b1k2026', **{k:service[k] for k in ('pid','start_ticks','port','checkpoint')}))
                    return
        self.new_closed_loop()
        if not self.changed and self.all_done():
            self.state.update(status='complete',next_check_at=None)
            self.report()
            subprocess.run(['systemctl','--user','stop','memory-vla-b1k2026-night-20261201.timer'],
                           check=True,timeout=15)

    def all_done(self):
        if any(n not in self.details or self.details[n]['job']['state']!='complete' for n in TRAINING_RUNS):
            return False
        for n in TRAINING_RUNS:
            for step in (2000,4000,6000):
                cp=next((c for c in self.details[n].get('checkpoints',[]) if c['step']==step),None)
                if cp is None or not valid_results(self.details[n],cp): return False
        if any(j['state'] not in TERMINAL for j in self.launches): return False
        required_jobs=['56ac5af61a60','9b74a2809c8f','aa3048f2f69f']
        for step in (2000,4000,6000):
            action=self.state.get('actions',{}).get(f'stride8-step{step}-evaluation',{})
            if not action.get('result',{}).get('id'): return False
            required_jobs.append(action['result']['id'])
        for job_id in required_jobs:
            job=next((j for j in self.launches if j['id']==job_id),None)
            if job is None or job['state']!='complete':return False
            pairs={(m.get('instance_id'),m.get('rollout_id')) for m in job.get('native_metrics',[])
                   if type(m.get('success')) is bool and m.get('steps',0)>0}
            if len(pairs)!=10:return False
        return not any(s.get('port') in (8062,8064,8066,8067,8068) and
                       s.get('state') in ('ready','loading','stopping') for s in self.inference)

    @staticmethod
    def ports(job):
        request = job.get('request') or job.get('config') or {}
        return [e.get('port') for e in request.get('policy_endpoints', [])] + [request.get('policy_port')]

    def new_closed_loop(self):
        # Wait for existing paired evaluations; never run uncertified stage models.
        if any(j['state'] not in TERMINAL for j in self.launches):
            return
        detail = self.details.get(5)
        if not detail:
            return
        for checkpoint in sorted(detail.get('checkpoints', []), key=lambda c:c['step']):
            if checkpoint['step'] not in (2000, 4000, 6000) or not valid_results(detail, checkpoint):
                continue
            if any(j.get('checkpoint') == checkpoint['path'] or
                   checkpoint['path'] == (j.get('request') or {}).get('checkpoint') or
                   str(j.get('output', '')).startswith(str(Path(checkpoint['path']).parent / 'eval'))
                   for j in self.launches):
                continue
            key = f'stride8-step{checkpoint["step"]}'
            port = 8065 + checkpoint['step']//2000
            service = next((s for s in self.inference if s.get('port') == port and s.get('checkpoint') == checkpoint['path']), None)
            if service is None:
                gpu = next((g['index'] for g in self.resources['gpus'] if g['index'] in (0, 2) and g['free_mib'] >= 20000), None)
                if gpu is None:
                    return
                request = dict(device='a100', benchmark='b1k2026', checkpoint=checkpoint['path'],
                    gpu_index=gpu, port=port, source_dir='/nvme3/projects/GR00T/Isaac-GR00T-n1d7-ace36d9',
                    python_path='/nvme3/projects/GR00T/Isaac-GR00T-n1d7-ace36d9/.venv/bin/python',
                    task='make_microwave_popcorn', language_mode='task_description')
                self.mutate(key+'-inference', '/api/inference/start', request, '/api/inference/preview')
                return
            if service['state'] != 'ready':
                return
            request = json.loads((BASE / 'workflow/night-20261201-train002-step6000-eval.json').read_text())
            request.update(checkpoint=checkpoint['path'], checkpoint_sha256=checkpoint['sha'],
                policy_port=port, policy_endpoints=[dict(host='172.28.62.17', port=port)]*2,
                notes=f'V0.0 Train005 step{checkpoint["step"]}完整任务配对对照 TE开RTC关')
            self.mutate(key+'-evaluation', '/api/launch/start', request, '/api/launch/preview')
            return

    def report(self):
        for number, name, skill in ((6, 'open-door', '开门'), (8, 'bag-grasp', '抓袋')):
            if number not in self.details:
                continue
            detail = self.details[number]
            checkpoints = [dict(c, checkpoint_id=RUNS[number]+f'__step{c["step"]:06d}')
                           for c in detail.get('checkpoints', []) if c['step'] in (2000, 4000, 6000)]
            ready = (detail['job']['state'] == 'complete'
                     and {c['step'] for c in checkpoints} == {2000, 4000, 6000}
                     and all(valid_results(detail, c) for c in checkpoints))
            write(BASE/f'workflow/{name}-handoff.json', dict(
                updated_at=now().isoformat(), run_id=RUNS[number], state='ready' if ready else 'pending',
                job=detail['job'], checkpoints=checkpoints, priority_step=6000,
                validation=detail.get('validation', []),
                report=str(ROOT/'reports/training/runs/a100'/RUNS[number]/'baseline/training_report.md'),
                closed_loop_authorized=False, checkpoint_cleanup_authorized=False,
                note=f'{skill}专项权重交统一评估；训练完成不代表操作成功'))
        lines = ['# B1K-2026 V0.0 夜间运行报告', '', '更新时间：'+now().isoformat(), '',
            '本报告按真实工作台记录更新；运行中的任务保留6000步预算。阶段模型与完整任务验证分开统计。', '',
            '| 实验 | GPU索引（UUID见下） | 状态 | 完成步数 | 最新Checkpoint | 验证FM |',
            '| --- | --- | --- | ---: | --- | --- |']
        for n,d in self.details.items():
            j=d['job']; checkpoints=d.get('checkpoints', []); cp=max(checkpoints,key=lambda c:c['step']) if checkpoints else None
            val=valid_results(d,cp) if cp else []
            lines.append(f'| Train{n:03d} | {j.get("gpus")} | {j["state"]} | {j.get("step",0)} | {cp["path"] if cp else "尚未保存"} | {val[-1]["validation_loss"] if val else "待验证"} |')
        lines += ['', f'当前A100磁盘可用：{self.resources["free_bytes"]/2**30:.1f} GiB；剩余完整保存点预算检查：{self.state.get("disk_budget_sufficient")}。', '',
            '| GPU | UUID | 可用MiB | 利用率% |', '| --- | --- | ---: | ---: |']
        for g in self.resources['gpus']:
            lines.append(f'| {g["index"]} | {g["uuid"]} | {g["free_mib"]} | {g["utilization"]} |')
        write(DIRECTORY/'resources.json',self.resources)
        lines += ['', '全rank有限梯度、模块参数更新抽样和消费游标证据见 workflow/night-20261201/resources.json。', '',
            '## 固定验证（每条记录绑定checkpoint SHA及真实job）', '',
            '| 实验 | Step | 协议 | 样本数 | Flow Matching | 归一化MAE | 归一化MSE | Job |',
            '| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |']
        for n,d in self.details.items():
            seen=set()
            for v in d.get('validation', []):
                if v['checkpoint_sha256'] in seen: continue
                seen.add(v['checkpoint_sha256'])
                normalized=v.get('normalized_action_error', {}).get('total', {})
                lines.append(f'| Train{n:03d} | {v["step"]} | {v["protocol"]} | {v["samples"]} | {v["validation_loss"]:.8f} | {v.get("action_mae")} | {normalized.get("mse")} | {v.get("job_id",v.get("workbench_job_id"))} |')
        lines += ['', '各机构物理MAE/MSE、样本/噪声/统计量摘要及完整分组明细见 workflow/night-20261201/trainNNN.json。历史未采集项保留null；每1000步没有动作验证时不补造动作误差。', '',
            '## Step6000物理动作误差（MAE / MSE，保留各组原生单位）', '',
            '| 实验 | 底盘 | 躯干 | 左臂 | 右臂 | 左夹爪 | 右夹爪 |', '| --- | --- | --- | --- | --- | --- | --- |']
        for n,d in self.details.items():
            v=next((v for v in d.get('validation',[]) if v['step']==6000),None)
            if v is None:continue
            cells=[]
            for g in ('base','torso','left_arm','right_arm','left_gripper','right_gripper'):
                value=v.get('physical_action_error',{}).get(g,{})
                cells.append(str(value.get('mae'))+' / '+str(value.get('mse')))
            lines.append('| Train'+f'{n:03d}'+' | '+' | '.join(cells)+' |')
        lines += ['',
            '## 训练窗口与数据遍历', '', '| 实验 | 步数窗口 | 原生Loss均值 | 分组Flow总MSE | samples/s | 数据等待s | 峰值GiB |', '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
        for n,d in self.details.items():
            summary=summarize(d)
            for w in summary['windows']:
                lines.append(f'| Train{n:03d} | {w["first_step"]}–{w["last_recorded_step"]} | {w["loss"]} | {w["flow_loss"]["total"]} | {w["samples_per_second"]} | {w["data_wait_seconds"]} | {w["peak_cuda_bytes"]/2**30:.2f} |')
            ep=summary.get('epoch_progress') or {}; sa=summary['sampling']
            lines += ['', f'Train{n:03d}：已完成真实Epoch={ep.get("completed")}；当前={ep.get("current")}；样本等效Epoch={sa.get("sampling_equivalent_epoch")}；消费决策={sa.get("consumed_decisions")}；实际分片切换={summary["shard_switch_observed"]}。', '']
        lines += ['', '## 完整任务闭环', '', '| Job | Checkpoint输出 | 状态 | 去重有效回合 | 成功/成功率 | 任务进度均值 | 终止原因 |', '| --- | --- | --- | ---: | ---: | ---: | --- |']
        evaluation=[]
        for j in self.launches:
            unique={}
            for m in j.get('native_metrics') or []:
                if type(m.get('success')) is bool and m.get('steps',0)>0:
                    unique[(m.get('instance_id'),m.get('rollout_id'))]=m
            if not unique and j['state'] in TERMINAL: continue
            rows=list(unique.values())
            record=dict(job_id=j['id'],state=j['state'],output=j.get('output'),valid_rounds=len(rows),
                successes=sum(m['success'] for m in rows),rounds=rows)
            evaluation.append(record)
            rate=record['successes']/len(rows) if rows else None
            lines.append(f'| {j["id"]} | {j.get("output")} | {j["state"]} | {len(rows)} | {record["successes"]}/{rate} | {mean([m.get("task_progress") for m in rows])} | {dict(Counter(m.get("termination_reason") for m in rows))} |')
        write(DIRECTORY / 'closed-loop.json', evaluation)
        lines += ['', '终止原因timeout不自动推断具体失败技能；视频及progress时间线保留原评估目录。仅完整相同实例/seed配对结果用于横向对照，初始化/工程失败不计有效回合。现有self-trained入口仍要求engineering_only=true；本次沿用既有完整任务协议，不把这些研究对照宣称为官方Benchmark完整认证。', '',
            '## 运行与阻塞', '', '两分钟一次系统定时客户端只调用已有WorkBench接口；实际训练由原持久队列监管。预检不计正式训练。现有阶段认证和其他作业不停止。', '',
            '未返回的提交保留sending回执，不自动重复；失败不更改科学参数或无限重试。', '',
            '最近巡检错误：'+str(self.state.get('error')), '',
            '下一次检查：'+str(self.state['next_check_at'])]
        for n,d in self.details.items():
            j=d['job']
            if j.get('error'):
                lines += ['',f'Train{n:03d}阻塞/历史错误：{j["error"]}']
            for vj in d.get('validation_jobs',[]):
                if vj['status']=='failed':
                    lines += ['',f'Train{n:03d}验证失败：{vj["id"]}；保留原日志，未盲重试。']
            observation=self.state.get('progress',{}).get(str(n),{})
            last=observation.get('last_progress_at')
            if last and j.get('worker_alive') and (now()-datetime.fromisoformat(last)).total_seconds()>1800:
                lines += ['',f'Train{n:03d}超过30分钟无optimizer step推进；最后推进{last}，需核对日志及保存状态。']
        for j in self.launches:
            if j['id'] in ('9b74a2809c8f','aa3048f2f69f') and j['state'] in ('failed','interrupted'):
                lines += ['',f'闭环阻塞：{j["id"]} {j["state"]}，错误={j.get("error")}，日志={j.get("log")}。有效回合保留，不自动重复已有回合。']
        path=BASE/'night-20261201-report.md'
        content='\n'.join(lines)+'\n'
        pending=path.with_suffix('.pending'); pending.write_text(content); pending.replace(path)


def main():
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    with (DIRECTORY/'patrol.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path=DIRECTORY/'state.json'
        state=json.loads(path.read_text()) if path.exists() else {'plan':'v047'}
        patrol=Patrol(Workbench(),state)
        try:
            patrol.tick()
        except Exception as error:
            state.update(error=repr(error),checked_at=now().isoformat())
            if hasattr(patrol, 'launches'):
                patrol.report()
        patrol.save()
        print(json.dumps({k:state.get(k) for k in ('checked_at','next_check_at','error')},ensure_ascii=False))


if __name__=='__main__':
    main()
