"""Public-test Task40 allocation and initial-scene integrity checks."""
import json
import math
import secrets
from pathlib import Path

from .clean_kitchen import inspect_background, restore_clean_kitchens

PROTOCOL = "public-task40-distinct-instances-v1"
POSITION_TOLERANCE_M = 0.05
MAX_RESET_ATTEMPTS = 3
PAIRED_TASK40_INSTANCE_IDS = tuple(range(301, 311))


def rollout_instances(public_ids, starting_ids, rollout, stride, *, distinct=False):
    ids = tuple(int(x) for x in public_ids)
    starts = [ids.index(int(x)) for x in starting_ids]
    if not ids or stride < 1 or rollout < 0:
        raise ValueError("invalid public instance allocation")
    if len(starts) != len(set(starts)) or len(starts) > stride:
        raise ValueError("overlapping public instance allocation")
    slots = [index + rollout * stride for index in starts]
    if distinct and any(slot >= len(ids) for slot in slots):
        raise ValueError("paired Task40 rollouts cannot repeat a selected public scene")
    return [ids[slot % len(ids)] for slot in slots]


def validate_mux_task40_allocation(request, *, full):
    """Validate explicit shared-policy slots; the underlying launcher owns resources."""
    endpoints = request.get('policy_endpoints')
    instances = request.get('instances')
    gpus = request.get('environment_gpus')
    quotas = request.get('environment_rollouts')
    primary = {'host': request.get('policy_host'), 'port': request.get('policy_port')}
    if (request.get('task') != 'make_microwave_popcorn'
            or request.get('model_role') != 'self_trained'
            or request.get('use_existing_policy') is not True
            or request.get('device', 'local') != 'local'):
        raise ValueError('multi-environment Action Mux requires an existing native self-trained Task40 policy')
    if endpoints is None:
        if any(k in request for k in ('instances', 'environment_gpus', 'environment_rollouts')):
            raise ValueError('Action Mux multi-environment allocation requires shared endpoints')
        n = 1
        instances = [request.get('instance', 0)]
        gpus = [request.get('gpu_index')]
        quotas = [request.get('rollouts')]
    else:
        if not isinstance(endpoints, list) or len(endpoints) not in (2, 4):
            raise ValueError('Action Mux requires two or four explicitly shared sessions')
        n = len(endpoints)
        if endpoints != [primary] * n:
            raise ValueError('Action Mux requires identical shared policy endpoints')
        if (not isinstance(instances, list) or len(instances) != n
                or any(type(i) is not int for i in instances)
                or not isinstance(gpus, list) or len(gpus) != n
                or request.get('instance', 0) != instances[0] or request.get('gpu_index') != gpus[0]):
            raise ValueError('Action Mux instance and GPU allocation must identify every slot')
        if quotas is None:
            quotas = [request.get('rollouts')] * n
    if (any(type(g) is not int or g not in (0, 1) for g in gpus)
            or any(gpus.count(g) > 2 for g in set(gpus))):
        raise ValueError('Action Mux requires at most two environments per local 4090')
    if (not isinstance(quotas, list) or len(quotas) != n
            or any(type(q) is not int or q < 1 for q in quotas)
            or request.get('rollouts') != quotas[0]):
        raise ValueError('invalid Action Mux environment rollout allocation')
    if full:
        mapping = validate_paired_instance_seeds(PAIRED_TASK40_INSTANCE_IDS, request.get('paired_instance_seeds'))
        expected = [10 // n + int(i < 10 % n) for i in range(n)]
        if instances != list(range(n)) or quotas != expected:
            raise ValueError('paired Action Mux requires ordered instances 301–310 and exact balanced quotas')
        allocated = [rollout_instances(PAIRED_TASK40_INSTANCE_IDS,
                      [301 + slot], rollout, n, distinct=True)[0]
                     for slot, count in enumerate(quotas) for rollout in range(count)]
        if sorted(allocated) != sorted(int(k) for k in mapping):
            raise ValueError('paired Action Mux instance allocation is incomplete or repeated')
    return list(gpus)


def validate_aa_evaluation(request, spec, *, stage, continuation):
    """Only an explicit, new, full ten-scene engineering run may use seeded V0.2."""
    if not is_aa_policy(spec):
        return
    from benchmarks.b1k2026.inference.server import validate_behavior_seed_spec
    validate_behavior_seed_spec(spec)
    mux = request.get('action_mux') or {}
    if (stage or continuation is not None or request.get('engineering_only') is not True
            or mux.get('enabled') is not True or mux.get('mode') != 'all_model'
            or request.get('native_diagnostics', False) is not False
            or request.get('engineering_smoke') or request.get('diagnostic_capture')):
        raise ValueError('A/A requires a new complete engineering evaluation without other diagnostics')
    return validate_mux_task40_allocation(request, full=True)


def is_aa_policy(spec):
    from benchmarks.b1k2026.inference.behavior_seed import AA_CHECKPOINT
    return isinstance(spec, dict) and spec.get('checkpoint_sha256') == AA_CHECKPOINT and 'behavior_seed' in spec


def aa_policy_identity(spec):
    """Observed service fields shared by the inventory and the native verifier."""
    if not is_aa_policy(spec):
        return None
    from benchmarks.b1k2026.inference.server import BEHAVIOR_SEED_SCHEDULE, validate_behavior_seed_spec
    validate_behavior_seed_spec(spec)
    process = spec.get('external_process') or {}
    checkpoint = spec.get('checkpoint') or {}
    if tuple(checkpoint.get(k) for k in ('model_horizon', 'max_action_dim', 'valid_action_steps',
                                         'physical_action_dim', 'raw_state_dim')) != (40, 132, 16, 23, 61):
        raise ValueError('unexpected A/A checkpoint dimensions')
    if (not all(type(process.get(k)) is int and process[k] > 0 for k in ('pid', 'start_ticks'))
            or not process.get('host') or process.get('port') != spec['port']
            or not spec.get('adapter_source') or not (spec.get('source') or {}).get('revision')
            or spec.get('host') != process['host'] or not spec.get('behavior_seed_output')
            or spec.get('behavior_seed_schedule') != BEHAVIOR_SEED_SCHEDULE):
        raise ValueError('incomplete A/A process, source or seed identity')
    keys = ('host', 'port', 'source', 'adapter_source', 'training_identity', 'checkpoint', 'checkpoint_sha256',
            'argv', 'env', 'language', 'behavior_seed', 'behavior_seed_schedule', 'action_mux', 'behavior_seed_output',
            'control_mode', 'rtc', 'execution_steps', 'session_isolation', 'task_name', 'method', 'version', 'gpu_index')
    return dict(policy={k: spec.get(k) for k in keys},
                external={k: process[k] for k in ('pid', 'start_ticks', 'host', 'port')})


def aa_service_binding(spec):
    """The resolver adds verification provenance absent from the ready inventory."""
    import hashlib
    frozen = aa_policy_identity(spec)
    if frozen is None:
        return None
    if 'external_verifier' in spec:
        verifier = spec['external_verifier']
        if (not isinstance(verifier, dict) or verifier.get('source') != spec['adapter_source']
                or not verifier.get('ssh_host') or verifier['ssh_host'].split('@')[-1] != spec['host']
                or not Path(verifier.get('project', '')).is_absolute()):
            raise ValueError('invalid A/A remote verifier identity')
        frozen['external_verifier'] = verifier
    return hashlib.sha256(json.dumps(frozen, sort_keys=True, allow_nan=False).encode()).hexdigest()


def random_rollout_seed():
    return secrets.randbits(32)


def validate_paired_instance_seeds(public_ids, mapping):
    """Validate an explicit public-instance-to-uint32 seed pairing table."""
    ids = tuple(int(x) for x in public_ids)
    if not isinstance(mapping, dict) or set(mapping) != {str(x) for x in ids}:
        raise ValueError('paired Task40 seed map must name every public instance exactly once')
    if any(type(mapping[str(instance)]) is not int or not 0 <= mapping[str(instance)] < 2**32
           for instance in ids):
        raise ValueError('paired Task40 seeds must be uint32 integers')
    return {str(instance): mapping[str(instance)] for instance in ids}


def validate_paired_resume_instances(instances, mapping=None):
    """Validate an ordered, non-empty subset of frozen paired public scenes."""
    allowed = (tuple(int(key) for key in validate_paired_instance_seeds(
        PAIRED_TASK40_INSTANCE_IDS, mapping)) if mapping is not None
        else PAIRED_TASK40_INSTANCE_IDS)
    if not isinstance(instances, (list, tuple)) or not instances:
        raise ValueError('paired resume requires at least one explicit public instance')
    if any(type(instance) is not int or instance not in allowed for instance in instances):
        raise ValueError('paired resume instances must belong to the frozen Task40 seed map')
    if len(instances) != len(set(instances)):
        raise ValueError('paired resume instances must be unique')
    return tuple(instances)


def missing_paired_instances(records, mapping):
    """Return frozen public scenes with no explicit terminal scene identity."""
    frozen = validate_paired_instance_seeds(PAIRED_TASK40_INSTANCE_IDS, mapping)
    if not isinstance(records, (list, tuple)):
        raise ValueError('paired terminal records must be a list')
    seen = set()
    for record in records:
        if not isinstance(record, dict) or type(record.get('instance_id')) is not int:
            raise ValueError('paired terminal record requires an integer instance_id')
        instance = record['instance_id']
        if str(instance) not in frozen:
            raise ValueError('paired terminal instance is outside the frozen Task40 seed map')
        if instance in seen:
            raise ValueError('duplicate paired terminal instance')
        seen.add(instance)
    return [instance for instance in PAIRED_TASK40_INSTANCE_IDS if instance not in seen]


def paired_terminal_progress(records, mapping):
    """Separate terminal completion, explicit validity and native Q outcomes."""
    validate_paired_instance_seeds(PAIRED_TASK40_INSTANCE_IDS, mapping)
    missing = missing_paired_instances(records, mapping)
    valid = sum(record.get('valid') is True for record in records)
    invalid = sum(record.get('valid') is False for record in records)
    successful = sum(record.get('success') is True for record in records)
    failed = sum(record.get('success') is False for record in records)
    q_unknown = sum(type(record.get('success')) is not bool for record in records)
    valid_successful = sum(record.get('valid') is True and record.get('success') is True
                           for record in records)
    valid_failed = sum(record.get('valid') is True and record.get('success') is False
                       for record in records)
    if any('seed' in record and record['seed'] != mapping[str(record['instance_id'])]
           for record in records):
        raise ValueError('paired terminal seed differs from the frozen instance mapping')
    return dict(
        completed_instances=tuple(record['instance_id'] for record in records),
        missing_instances=tuple(missing),
        completed_episodes=len(records),
        valid_episodes=valid,
        invalid_episodes=invalid,
        validity_unknown_episodes=len(records) - valid - invalid,
        successful_episodes=successful,
        failed_episodes=failed,
        q_unknown_episodes=q_unknown,
        valid_successful_episodes=valid_successful,
        valid_failed_episodes=valid_failed,
    )


def paired_task40_instances(native_public_ids, mapping):
    """Use the approved subset of the native 20, retaining upstream position binding."""
    if tuple(native_public_ids)[:len(PAIRED_TASK40_INSTANCE_IDS)] != PAIRED_TASK40_INSTANCE_IDS:
        raise ValueError("paired Task40 scenes no longer match the native public instance order")
    return (PAIRED_TASK40_INSTANCE_IDS,
            validate_paired_instance_seeds(PAIRED_TASK40_INSTANCE_IDS, mapping))


def paired_rollout_seed(instance_ids, mapping):
    if len(instance_ids) != 1:
        raise ValueError('paired Task40 mode requires one public instance per isolated rollout')
    instance = str(int(instance_ids[0]))
    if instance not in mapping:
        raise ValueError('paired Task40 seed map does not cover the public instance')
    return mapping[instance]


def append_receipt(output, row):
    if output is None:
        return
    path = Path(output) / "initial-scene-checks.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(protocol=PROTOCOL, **row), allow_nan=False) + "\n")


def position_error(expected, observed):
    if len(expected) != 3 or len(observed) != 3:
        raise ValueError("three-dimensional object position required")
    values = [float(x) for x in [*expected, *observed]]
    if not all(math.isfinite(x) for x in values):
        raise ValueError("nonfinite initial object position")
    return math.dist(values[:3], values[3:])


def inspect_initial_scene(evaluator, env_idx, instance):
    from omnigibson.utils.asset_utils import get_task_instance_path
    from benchmarks.b1k2026.evaluation.task40_predicates import OBJECTS

    accessor = evaluator.instance_eval_states[env_idx].env_accessor
    task = evaluator.env.task
    scene_model = task.scene_name
    name = task.get_cached_activity_scene_filename(
        scene_model=scene_model, activity_name=task.activity_name,
        activity_definition_id=task.activity_definition_id,
        activity_instance_id=instance)
    path = get_task_instance_path(scene_model,
        f"{scene_model}_task_{task.activity_name}_instances/{name}-tro_state",
        mode="public_test")
    if path is None:
        raise ValueError("official Task40 instance state unavailable")
    expected = json.loads(Path(path).read_text())
    offset = accessor.scene._scene_prim.get_position_orientation()[0].detach().cpu().tolist() if env_idx else [0., 0., 0.]
    evidence = {}
    for key, obj in accessor.object_scope.items():
        if obj is None or getattr(obj, "name", None) not in (OBJECTS["microwave"], OBJECTS["bag"]):
            continue
        root = expected[key]["root_link"]["pos"]
        target = [float(x) + float(y) for x, y in zip(root, offset)]
        current = obj.root_link.get_position_orientation()[0].detach().cpu().tolist()
        error = position_error(target, current)
        evidence[obj.name] = dict(expected=target, observed=current, position_error_m=error)
    if set(evidence) != {OBJECTS["microwave"], OBJECTS["bag"]}:
        raise ValueError("official Task40 initial object bindings missing")
    background = inspect_background(evaluator, env_idx, expected)
    return dict(instance_id=int(instance), env_index=int(env_idx), objects=evidence, background=background,
        passed=background["passed"] and all(row["position_error_m"] <= POSITION_TOLERANCE_M for row in evidence.values()))


def install_scene_guard(evaluator_class, output):
    original = evaluator_class.load_batch
    if getattr(original, "_workbench_scene_guard", False):
        return

    def load_batch(self, env_idx_to_instance, *args, **kwargs):
        env = self.env
        self._workbench_initial_scene_valid = {i: False for i in env_idx_to_instance}
        original_reset = env.reset
        # EnvWrapper forwards ordinary setattr to the underlying environment.
        # Installing a closure there that calls the wrapper's bound reset
        # would recurse wrapper -> underlying -> wrapper.
        own_reset = vars(env).get("reset")
        had_own_reset = "reset" in vars(env)
        def prepare(attempt):
            try:
                restore_clean_kitchens(self, env_idx_to_instance)
            except Exception as exc:
                # Never overlay/score after a missing or failed baseline restore.
                append_receipt(output, dict(event="initial_scene", rollout_id=self._workbench_rollout,
                    attempt=attempt, phase="before_tro", passed=False,
                    checks=[dict(env_index=int(i), instance_id=int(inst), passed=False,
                                 error=f"{type(exc).__name__}: {exc}")
                            for i, inst in sorted(env_idx_to_instance.items())]))
                raise

        # Inspect the official reset before metrics, videos or policy actions.
        def checked_reset(*reset_args, **reset_kwargs):
            for attempt in range(1, MAX_RESET_ATTEMPTS + 1):
                obs = original_reset(*reset_args, **reset_kwargs)
                rows = [inspect_initial_scene(self, i, instance)
                        for i, instance in sorted(env_idx_to_instance.items())]
                append_receipt(output, dict(event="initial_scene", rollout_id=self._workbench_rollout,
                    attempt=attempt, checks=rows, passed=all(row["passed"] for row in rows)))
                if all(row["passed"] for row in rows):
                    self._workbench_scene_attempt = attempt
                    self._workbench_initial_scene_valid = {
                        env_index: row['passed']
                        for (env_index, _), row in zip(sorted(env_idx_to_instance.items()), rows)
                    }
                    return obs
                if attempt < MAX_RESET_ATTEMPTS:
                    prepare(attempt + 1)
                    for i, instance in sorted(env_idx_to_instance.items()):
                        self._load_instance_state(instance, self.instance_eval_states[i])
                    self._settle_and_finalize(sorted(env_idx_to_instance))
            raise RuntimeError("invalid official Task40 initial scene after three resets; no policy rollout scored")

        object.__setattr__(env, "reset", checked_reset)
        try:
            prepare(1)
            return original(self, env_idx_to_instance, *args, **kwargs)
        finally:
            if had_own_reset:
                object.__setattr__(env, "reset", own_reset)
            else:
                object.__delattr__(env, "reset")

    load_batch._workbench_scene_guard = True
    evaluator_class.load_batch = load_batch
