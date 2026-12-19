"""One durable pre-dispatch registration for a new evaluation or pipeline."""
from uuid import uuid4

from workbench.experiments.submissions import SubmissionPending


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
