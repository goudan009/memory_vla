"""One durable pre-dispatch registration for a new evaluation or pipeline."""
from contextvars import ContextVar
import hashlib
import json
import re
from subprocess import SubprocessError
from uuid import uuid4

from workbench.experiments.submissions import SubmissionPending, SubmissionRejected

LOCAL_FULL_THREE = 'local_full_three'
LOCAL_FULL_THREE_SHA = 'local_full_three_sha256'
_LOCAL_THREE_SCOPE = ContextVar('local_full_three_manager', default=None)
_LOCAL_THREE_GPU_NAME = 'NVIDIA GeForce RTX 4090'
_GPU_UUID = re.compile(r'GPU-[a-fA-F0-9]{8}(?:-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12}')
_QUOTAS = [4, 3, 3]
_INSTANCES = [0, 1, 2]
_SOURCES = (
    'workbench/jobs/evaluation_registration.py', 'workbench/api/server.py',
    'workbench/mcp/job_control.py', 'evaluation/scripts/groot_web_launch.py',
    'benchmarks/b1k2026/contracts.py', 'benchmarks/b1k2026/evaluation/workbench.py',
    'benchmarks/b1k2026/evaluation/runner.py', 'benchmarks/b1k2026/evaluation/parallel_specs.py',
    'benchmarks/b1k2026/evaluation/evaluator.py', 'benchmarks/b1k2026/evaluation/full_scene_protocol.py',
    'benchmarks/b1k2026/evaluation/task40_predicates.py', 'benchmarks/b1k2026/simulation/environment.py',
)


def validate_local_full_three(request):
    from benchmarks.b1k2026.contracts import B1K2026_VERSIONS
    from benchmarks.b1k2026.evaluation.full_scene_protocol import (
        PAIRED_TASK40_INSTANCE_IDS, validate_paired_instance_seeds,
    )
    from train.run_identity import canonical_version

    def exact_ints(key, values):
        items = request.get(key)
        return isinstance(items, list) and all(type(i) is int for i in items) and items == values

    gpu = request.get('gpu_index')
    seed = request.get('seed')
    endpoint = {'host': request.get('policy_host'), 'port': request.get('policy_port')}
    if (request.get(LOCAL_FULL_THREE) is not True or request.get('device', 'local') != 'local'
            or request.get('benchmark') != 'b1k2026' or request.get('protocol') != 'b1k2026_websocket'
            or canonical_version(request.get('version')) not in B1K2026_VERSIONS
            or request.get('task') != 'make_microwave_popcorn' or request.get('model_role') != 'self_trained'
            or request.get('use_existing_policy') is not True or request.get('engineering_only') is not True
            or type(seed) is not int or not 0 <= seed < 2**32
            or set(request) & {'execution_steps', 'stage_selection', 'stage_budget_steps', 'capture_job_id',
                               'door_condition', 'recovery_mode', 'benchmark_branch', 'benchmark_commit', 'stage_gripper_intervention',
                               'gripper_te_mode',
                               'resume_from', 'run', 'task40_collect', 'task40_forward', 'task40_restore',
                               'method_family', 'engineering_smoke', 'engineering_id'}
            or request.get('diagnostic_capture', False) is not False):
        raise ValueError('local_full_three requires a new manual complete Task40 evaluation with existing TE policy')
    if (type(gpu) is not int or gpu not in (0, 1) or not exact_ints('environment_gpus', [gpu] * 3)
            or type(request.get('instance')) is not int or request['instance'] != 0
            or not exact_ints('instances', _INSTANCES) or not exact_ints('environment_rollouts', _QUOTAS)
            or type(request.get('rollouts')) is not int or request['rollouts'] != 4
            or not isinstance(endpoint['host'], str) or not endpoint['host'].strip()
            or type(endpoint['port']) is not int or not 1 <= endpoint['port'] <= 65535
            or request.get('policy_endpoints') != [endpoint] * 3):
        raise ValueError('local_full_three requires 4+3+3 on one local GPU and three identical policy endpoints')
    validate_paired_instance_seeds(PAIRED_TASK40_INSTANCE_IDS, request.get('paired_instance_seeds'))


def local_full_three_binding(request, plan, resource, sources):
    from benchmarks.b1k2026.evaluation.auto_evaluation import SIM_ENV_BUDGET_MIB, SIM_OCCUPANCY_LIMIT_MIB
    from benchmarks.b1k2026.evaluation.full_scene_protocol import PAIRED_TASK40_INSTANCE_IDS, rollout_instances
    from benchmarks.b1k2026.inference.action_chunk import execution_identity

    gpu = request['gpu_index']
    workers = plan.get('parallel_environments') or []
    mapping = request['paired_instance_seeds']
    is_sha = lambda value: isinstance(value, str) and re.fullmatch(r'[a-f0-9]{64}', value)
    if (plan.get('kind') != 'b1k2026_websocket' or plan.get('task_id') != 'make_microwave_popcorn'
            or plan.get('stage_protocol') is not None or plan.get('rtc') is not False
            or plan.get('rollouts') != 10 or plan.get('instances') != {str(gpu): _INSTANCES}
            or plan.get('seed') != request['seed'] or len(workers) != 3
            or not is_sha(plan.get('checkpoint_sha256')) or plan['checkpoint_sha256'] != request.get('checkpoint_sha256')
            or not isinstance(sources, dict) or set(sources) != set(_SOURCES) or not all(map(is_sha, sources.values()))
            or not isinstance(resource, dict) or type(resource.get('index')) is not int or resource['index'] != gpu
            or resource.get('name') != _LOCAL_THREE_GPU_NAME
            or not _GPU_UUID.fullmatch(str(resource.get('uuid')))
            or type(resource.get('total_mb')) is not int or resource['total_mb'] < 45 * 1024
            or resource.get('minimum_free_mb') != 45 * 1024
            or resource.get('reserved_mb') != 3 * SIM_ENV_BUDGET_MIB
            or resource.get('occupancy_limit_mb') != SIM_OCCUPANCY_LIMIT_MIB):
        raise ValueError('invalid local_full_three native preview identity')
    service = None
    topology = []
    for slot, child in enumerate(workers):
        spec, policy = child['eval_spec'], child['serve_spec']
        process = policy.get('external_process') or {}
        data_sha = (spec.get('evaluation_data') or {}).get('sha256')
        if (child.get('instance') != slot or spec.get('instance_indices') != [slot]
                or spec.get('num_rollouts') != _QUOTAS[slot] or spec.get('seed_stride') != 3
                or spec.get('seed') != (request['seed'] + slot) % 2**32
                or spec.get('paired_instance_seeds') != mapping or spec.get('stage_plan') is not None
                or spec.get('env', {}).get('CUDA_VISIBLE_DEVICES') != str(gpu) or not is_sha(data_sha)
                or policy.get('session_isolation') != 'connection-v1' or policy.get('rtc') is not False
                or execution_identity(policy) != ('temporal_ensemble', None)
                or policy.get('gripper_te_mode') is not None
                or policy.get('checkpoint_sha256') != plan['checkpoint_sha256']
                or not plan.get('language') or policy.get('language') != plan['language']
                or type(process.get('pid')) is not int or process['pid'] <= 0
                or not str(process.get('start_ticks')).isdigit() or int(process['start_ticks']) <= 0
                or any(process.get(k) != request['policy_endpoints'][slot][k] for k in ('host', 'port'))
                or (service is not None and process != service)):
            raise ValueError('invalid local_full_three worker topology or shared TE/RTC-off service')
        service = process
        ids = [rollout_instances(PAIRED_TASK40_INSTANCE_IDS, [301 + slot], i, 3, distinct=True)[0]
               for i in range(_QUOTAS[slot])]
        topology.append(dict(slot=slot, stride=3, data_sha256=data_sha, public_ids=ids))
    payload = dict(protocol='task40-local-full-three-v1', source_sha256=sources,
                   resource=resource, workers=topology, policy=service,
                   policy_revision=plan.get('source_revision'),
                   checkpoint_sha256=plan['checkpoint_sha256'], language=plan['language'],
                   request={k: v for k, v in request.items() if k != 'device'})
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


class LocalFullThreeEvaluationMixin:
    """Open the existing complete three-worker hook only for one validated request."""

    def _parallel_environment_counts(self, stage_selection):
        if stage_selection is None and _LOCAL_THREE_SCOPE.get() is self:
            return (3,)
        return super()._parallel_environment_counts(stage_selection)

    def start(self, request, *, registration=None):
        if isinstance(request, dict) and LOCAL_FULL_THREE in request and (
                registration is None or LOCAL_FULL_THREE_SHA not in request):
            raise ValueError('local_full_three requires registered start with matching preview SHA')
        return super().start(request, registration=registration)

    def _local_full_three_resource(self, gpu):
        from benchmarks.b1k2026.evaluation.auto_evaluation import SIM_ENV_BUDGET_MIB, SIM_OCCUPANCY_LIMIT_MIB
        from benchmarks.b1k2026.simulation.single_arm_pilot import gpu_available

        preflight = self._stage_gpu_preflight(gpu, 3)
        try:
            device, uuid = gpu_available(gpu, allow_shared=True)
        except StopIteration as exc:
            raise ValueError('local_full_three GPU UUID unavailable') from exc
        if (preflight.get('name') != _LOCAL_THREE_GPU_NAME or device.get('name') != _LOCAL_THREE_GPU_NAME
                or type(device.get('index')) is not int or device['index'] != gpu
                or not _GPU_UUID.fullmatch(str(uuid))):
            raise ValueError('local_full_three GPU must report NVIDIA GeForce RTX 4090 with matching index and valid UUID')
        reserve = 3 * SIM_ENV_BUDGET_MIB
        total = device['total_mb']
        if (device['free_mb'] < preflight['minimum_free_mb'] or total != preflight['total_mb']
                or total - device['free_mb'] + reserve > min(total, SIM_OCCUPANCY_LIMIT_MIB)):
            raise ValueError('local_full_three GPU capacity exceeds 46 GiB or lacks the 45 GiB free floor')
        return dict(index=device['index'], name=device['name'], uuid=uuid, total_mb=total,
                    minimum_free_mb=preflight['minimum_free_mb'], reserved_mb=reserve,
                    occupancy_limit_mb=SIM_OCCUPANCY_LIMIT_MIB)

    def prepare(self, request):
        if not isinstance(request, dict) or LOCAL_FULL_THREE not in request:
            return super().prepare(request)
        from benchmarks.b1k2026.data.manifest import digest

        config = {k: v for k, v in request.items() if k != LOCAL_FULL_THREE_SHA}
        validate_local_full_three(config)
        resource = self._local_full_three_resource(config['gpu_index'])
        sources = {name: digest(self.root / name) for name in _SOURCES}
        token = _LOCAL_THREE_SCOPE.set(self)
        try:
            prepared = super().prepare({k: v for k, v in config.items() if k != LOCAL_FULL_THREE})
        finally:
            _LOCAL_THREE_SCOPE.reset(token)
        plan = prepared['plan']
        binding = local_full_three_binding(config, plan, resource, sources)
        if LOCAL_FULL_THREE_SHA in request and request[LOCAL_FULL_THREE_SHA] != binding:
            raise ValueError('local_full_three preview changed; obtain a fresh preview')
        plan.update(local_full_three_sha256=binding, local_full_three_resource=resource,
                    local_full_three_sources=sources)
        return prepared

    def _start_prepared(self, prepared, plan, job_id, gpus, experiment):
        if LOCAL_FULL_THREE_SHA in plan:
            # The native manager holds its launch lock here; no worker exists yet.
            expected = plan['local_full_three_resource']
            try:
                observed = self._local_full_three_resource(expected['index'])
            except (ValueError, OSError, SubprocessError) as exc:
                raise SubmissionRejected(str(exc)) from exc
            if observed != expected:
                raise SubmissionRejected('local_full_three GPU changed before spawn; obtain a fresh preview')
        return super()._start_prepared(prepared, plan, job_id, gpus, experiment)

    def _status(self, job):
        result = super()._status(job)
        if LOCAL_FULL_THREE_SHA in job['plan']:
            result[LOCAL_FULL_THREE_SHA] = job['plan'][LOCAL_FULL_THREE_SHA]
        return result

    def _native_catalog_entry(self, job, *args, **kwargs):
        result = super()._native_catalog_entry(job, *args, **kwargs)
        if LOCAL_FULL_THREE_SHA in job['plan']:
            result[LOCAL_FULL_THREE_SHA] = job['plan'][LOCAL_FULL_THREE_SHA]
        return result


def _plan_context(plan):
    policy = plan.get('policy_identity') or {}
    training = policy.get('training_identity') or {}
    config = plan.get('config') or {}
    return {key: value for key, value in {
        'task_id': plan.get('task_id', config.get('task_id')),
        'protocol': plan.get('protocol') or config.get('kind'),
        'version': plan.get('display_version') or plan.get('version'),
        'run_id': training.get('run_id') or config.get('run_id'),
        'optimizer_step': training.get('optimizer_step'),
        'checkpoint_sha256': plan.get('checkpoint_sha256'),
        'attempt': plan.get('attempt'),
        'rollouts': plan.get('rollouts'),
        'artifact_path': plan.get('artifact_path'),
        LOCAL_FULL_THREE_SHA: plan.get(LOCAL_FULL_THREE_SHA),
    }.items() if value is not None}


class EvaluationRegistration:
    """Exact direct evaluation identity; native managers call it at spawn boundary."""

    def __init__(self, register, request, *, device, benchmark, entrypoint, request_key):
        self.register = register
        self.context = dict(device=device, benchmark=benchmark, entrypoint=entrypoint)
        self.key = f'{entrypoint}.{request_key}' if request_key is not None else f'{entrypoint}.{uuid4().hex}'
        self.payload = {**self.context, 'request': request}

    def lookup(self, manager):
        try:
            return self.register.lookup('evaluation', self.key, self.payload)
        except SubmissionPending as pending:
            # Only the same keyed request can claim a verified native receipt.
            # A different key fenced by an unresolved equivalent is not a replay.
            record = self.register.describe(pending.registration_id)
            inspect = getattr(manager, 'registered_evaluation_receipt', None)
            if not record or record['request_key'] != self.key or inspect is None:
                raise
            context = record['context']
            if any(context.get(k) != v for k, v in self.context.items()):
                raise
            receipt = inspect(context)
            if receipt is None:
                raise
            return self.register.reconcile(
                'evaluation', self.key, self.payload, receipt,
                native_identity=lambda row: {'evaluation_id': row['id']},
            )

    def submit(self, plan, expected_id, launch):
        def identity(row):
            if not isinstance(row, dict) or row.get('ok') is False or row.get('error'):
                raise ValueError('未收到有效评估提交回执')
            nested = row.get('job') if isinstance(row.get('job'), dict) else {}
            observed = row.get('id') or nested.get('id')
            if (not isinstance(observed, str) or not observed or observed == 'unknown'
                    or (expected_id is not None and observed != expected_id)):
                raise ValueError('原生评估编号待核对；不会重复提交')
            return {'evaluation_id': observed}

        context = {**self.context, **_plan_context(plan)}
        if expected_id is not None:
            context['expected_evaluation_id'] = expected_id
        return self.register.submit('evaluation', self.key, self.payload, launch,
                                    context=context, native_identity=identity)


def start_evaluation(register, manager, request, *, device, benchmark,
                     request_key=None, entrypoint="direct", prepare="prepare", start="start"):
    if request.get('resume_from'):
        # This is not a new evaluation. The native continuation contract guards
        # the old evaluation ID, remaining episodes, checkpoint and seed cursor.
        return getattr(manager, start)(request)
    registration = EvaluationRegistration(register, request, device=device, benchmark=benchmark,
                                          entrypoint=entrypoint, request_key=request_key)
    previous = registration.lookup(manager)
    if previous is not None:
        return previous
    if getattr(manager, 'evaluation_registration_supported', False) and start == 'start':
        return manager.start(request, registration=registration)
    plan = getattr(manager, prepare)(request) or {}
    return registration.submit(plan.get('plan') or plan, None, lambda: getattr(manager, start)(request))


def reconcile_pipeline(register, request, row):
    """An exact pre-existing native queue receipt proves enqueue, not rollout."""
    key = request['id']
    registered_key = 'pipeline.' + key
    intent = {k: v for k, v in request.items() if k != 'id'}
    try:
        register.lookup('evaluation', registered_key, intent)
    except SubmissionPending as pending:
        record = register.describe(pending.registration_id)
        if record and record['request_key'] == registered_key and row.get('id') == key and row.get('request') == request:
            register.reconcile('evaluation', registered_key, intent, row,
                               native_identity=lambda receipt: {'pipeline_id': receipt['id']})


def matching_native_plan(context, plan, path):
    # expected_evaluation_id is randomly reserved for one attempt before
    # spawn. It is not proof alone; callers must also prove dispatch occurred.
    fields = _plan_context(plan)
    return (context.get('benchmark') == 'b1k2026' and plan.get('kind') == 'b1k2026_websocket'
            and context.get('expected_evaluation_id') and context.get('checkpoint_sha256')
            and context.get('artifact_path') == path
            and context.get(LOCAL_FULL_THREE_SHA) == fields.get(LOCAL_FULL_THREE_SHA)
            and all(fields.get(k) == context[k] for k in
                    ('task_id', 'protocol', 'run_id', 'optimizer_step', 'checkpoint_sha256')
                    if k in context))


def register_pipeline(register, request, enqueue):
    """The pipeline entry is registered before starting its inference thread."""
    key = request['id']
    evaluation = request['evaluation']
    intent = {k: v for k, v in request.items() if k != 'id'}
    context = {k: v for k, v in {
        'entrypoint': 'pipeline', 'benchmark': request['benchmark'], 'device': request['device'],
        'task': evaluation.get('task'), 'protocol': evaluation.get('protocol'),
        'checkpoint_sha256': evaluation.get('checkpoint_sha256'),
        'rollouts': evaluation.get('rollouts'),
    }.items() if v is not None}

    def identity(receipt):
        if receipt.get('id') != key:
            raise ValueError('统一启动编号待核对；不会重复提交')
        return {'pipeline_id': key}

    return register.submit('evaluation', 'pipeline.' + key, intent, enqueue,
                           context=context, native_identity=identity)
