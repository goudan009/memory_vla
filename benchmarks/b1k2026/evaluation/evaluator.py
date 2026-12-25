#!/usr/bin/env python3
"""Isolate B1K-2026 Python imports across Isaac Kit startup."""

from functools import wraps
from importlib.machinery import PathFinder
import json
import os
from pathlib import Path
import runpy
import argparse
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(PROJECT_ROOT / 'evaluation/scripts'))
from groot_live_preview import PreviewPublisher
sys.path.insert(0, str(PROJECT_ROOT))
from benchmarks.b1k2026.evaluation.progress import TaskProgressMetric, TIMEOUT_MULTIPLIER
from benchmarks.b1k2026.evaluation.performance import RolloutPerformance
from contextlib import nullcontext


def preload_numba():
    # Isaac bundles an older coverage API, while the evaluator's Numba has
    # optional integration for a newer one. Simulation does not collect code
    # coverage: load Numba without that optional integration, without changing
    # either shared installation or the coverage module used by other code.
    missing = object()
    previous = sys.modules.get('coverage', missing)
    sys.modules['coverage'] = None
    try:
        import numba
        return numba
    finally:
        if previous is missing:
            sys.modules.pop('coverage', None)
        else:
            sys.modules['coverage'] = previous


def preload_transport():
    # Kit's pip archive contains websockets 12. Import the B1K-compatible
    # implementation before SimulationApp inserts that archive into sys.path.
    import websockets
    import websockets.asyncio.server
    import websockets.sync.client

    return {"websockets": websockets.__version__, "path": websockets.__file__}


def install_action_mux_client_contract(websocket_policy_class):
    """Honor the server's explicit per-step requirement at both replay layers."""
    if getattr(websocket_policy_class, "_action_mux_client_contract_installed", False):
        return False
    original_forward = websocket_policy_class.forward

    @wraps(original_forward)
    def forward(self, obs, *args, **kwargs):
        client = getattr(self, "policy", None)
        metadata = getattr(client, "_server_metadata", None)
        outer_cached = ("need_new_action" in obs and not obs["need_new_action"]
                        and self.last_action is not None)
        chunk = getattr(client, "_action_chunk", None)
        inner_cached = (chunk is not None
                        and client._action_chunk_index < chunk.shape[-2])
        if (client is not None and metadata is None and getattr(client, "_ws", None) is None
                and not outer_cached and not inner_cached):
            # reset normally connects first. Direct-forward clients need the
            # handshake before packing their first request as well. Preserve
            # the original no-network behavior when either cache can answer.
            wait_for_server = getattr(client, "_wait_for_server", None)
            if callable(wait_for_server):
                client._ws, metadata = wait_for_server()
                client._server_metadata = metadata
        if not isinstance(metadata, dict) or metadata.get("action_mux_per_step_required") is not True:
            return original_forward(self, obs, *args, **kwargs)
        if not isinstance(obs, dict):
            raise RuntimeError("Action Mux per-step service requires an observation dict")
        client._action_chunk_size = 0
        client._chunk_requests_supported = False
        client._action_chunk = None
        client._action_chunk_index = 0
        request = dict(obs)
        request["action_mux_per_step"] = True
        self.last_action = client.act(request).detach().cpu()
        return self.last_action

    websocket_policy_class.forward = forward
    websocket_policy_class._action_mux_client_contract_installed = True
    return True


def preload_cffi():
    # B1K pins cffi==1.17.1. Reuse Isaac's matching Python/binary pair before
    # another library imports a backend from the shared dependency directory.
    isaac = Path(os.environ["ISAAC_PATH"])
    archive = isaac / "extscache" / "omni.kit.pip_archive-0.0.0+69cbf6ad.lx64.cp311" / "pip_prebundle"
    sys.path.insert(0, str(archive))
    try:
        import cffi
        import _cffi_backend

        cffi.FFI()
        if cffi.__version__ != "1.17.1" or _cffi_backend.__version__ != "1.17.1":
            raise RuntimeError("B1K-2026 requires a matched cffi 1.17.1 Python/binary pair")
        return {"cffi": cffi.__version__, "path": cffi.__file__, "backend": _cffi_backend.__file__}
    finally:
        sys.path.remove(str(archive))


def preserve_numba_imports(finder):
    original = finder.find_spec

    @classmethod
    def find_spec(cls, fullname, path=None, target=None):
        # Kit's namespace resolution must remain active for omni/isaacsim.
        # This compiled dependency pair instead uses the loaded parent path.
        if path is not None and fullname.split(".", 1)[0] in {"numba", "llvmlite"}:
            return PathFinder.find_spec(fullname, path, target)
        return original(fullname, path, target)

    finder.find_spec = find_spec


def configure_simulation_app(output, startup_profile=None):
    import isaacsim
    import numba
    import llvmlite
    from omni.ext._impl.fast_importer import FastFinder

    preserve_numba_imports(FastFinder)

    original = isaacsim.SimulationApp

    @wraps(original)
    def simulation_app(config=None, *args, **kwargs):
        with startup_profile.measure("kit_start") if startup_profile is not None else nullcontext():
            app = original(config, *args, **kwargs)
        import carb.settings

        enabled = carb.settings.get_settings().get("/app/extensions/fastImporter/enabled")
        # Exercise the same lazy Numba runtime used by the controller after
        # real Kit initialization, not just an approximation of sys.path.
        import numpy as np
        import numba
        import numba.core.runtime.context
        import llvmlite

        @numba.njit
        def copy_array(value):
            return value.copy()

        np.testing.assert_array_equal(copy_array(np.arange(3.0)), np.arange(3.0))
        evidence = {
            "fast_importer_enabled": enabled,
            "numba": numba.__version__, "numba_path": numba.__file__,
            "runtime_path": numba.core.runtime.context.__file__,
            "llvmlite": llvmlite.__version__, "jit": "passed",
        }
        (output / "import_boundary.json").write_text(json.dumps(evidence, indent=2) + "\n")
        print("V1.2 Kit import boundary: " + json.dumps(evidence), flush=True)
        return app

    isaacsim.SimulationApp = simulation_app


def configure_recording(evaluator_class, *, steps_per_frame, seed, seed_stride, seed_everything,
                        output=None, native_diagnostics=None, public_task40_ids=None,
                        paired_instance_seeds=None, startup_profile=None):
    """Sample only video writes; policy observations and simulation steps are untouched."""
    original_run = evaluator_class.run
    if public_task40_ids is not None:
        from benchmarks.b1k2026.evaluation.full_scene_protocol import install_scene_guard
        install_scene_guard(evaluator_class, output)
    original_write = evaluator_class._write_video
    original_step = getattr(evaluator_class,'_step_fn',None)
    original_load_metrics = getattr(evaluator_class, 'load_metrics', None)
    original_apply = getattr(evaluator_class, '_apply_actions', None)
    original_batch = getattr(evaluator_class, '_batch_obs', None)

    def measure(self, name, **kwargs):
        profile = getattr(self, '_workbench_performance', None)
        return profile.measure(name, **kwargs) if profile is not None else nullcontext()

    def instrument(name, method_name, profile):
        original = getattr(evaluator_class, method_name, None)
        if original is not None:
            @wraps(original)
            def observed(self, *args, **kwargs):
                with profile(self, name):
                    return original(self, *args, **kwargs)
            setattr(evaluator_class, method_name, observed)

    if startup_profile is not None:
        original_init = evaluator_class.__init__

        @wraps(original_init)
        def initialize(self, *args, **kwargs):
            with startup_profile.measure('evaluator_construction'):
                original_init(self, *args, **kwargs)
            self._workbench_startup_timing = startup_profile.snapshot()

        evaluator_class.__init__ = initialize
        instrument('cold_environment_creation', 'load_env', lambda _self, name: startup_profile.measure(name))
        instrument('policy_initialization', 'load_policy', lambda _self, name: startup_profile.measure(name))

    if output is not None:
        instrument('instance_state_load', '_load_instance_state', measure)
        instrument('physics_settle_and_finalize', '_settle_and_finalize', measure)
        original_load_batch = getattr(evaluator_class, 'load_batch', None)
        if original_load_batch is not None:
            @wraps(original_load_batch)
            def load_batch(self, *args, **kwargs):
                # The scene guard may layer its temporary env.reset on top of this
                # one; time the real reset, not the guard's checks or state reloads.
                env = self.env
                reset = env.reset
                had_override = 'reset' in vars(env)
                override = vars(env).get('reset')

                @wraps(reset)
                def timed_reset(*reset_args, **reset_kwargs):
                    with measure(self, 'environment_reset'):
                        return reset(*reset_args, **reset_kwargs)

                object.__setattr__(env, 'reset', timed_reset)
                try:
                    with measure(self, 'batch_instance_setup'):
                        return original_load_batch(self, *args, **kwargs)
                finally:
                    if had_override:
                        object.__setattr__(env, 'reset', override)
                    else:
                        object.__delattr__(env, 'reset')

            evaluator_class.load_batch = load_batch

    def load_metrics(self, env_accessor):
        metrics = original_load_metrics(self, env_accessor)
        if output is not None:
            state = self.instance_eval_states[env_accessor.env_idx]
            scene_validity = (lambda i=env_accessor.env_idx:
                getattr(self, '_workbench_initial_scene_valid', {}).get(i)) if public_task40_ids is not None else None
            metric = TaskProgressMetric(env_accessor, state, output,
                lambda: self._workbench_rollout, self.human_stats['length'],capture_motion=True,
                native_diagnostics=native_diagnostics, initial_scene_valid=scene_validity)
            metric.performance = lambda: getattr(self, '_workbench_performance', None)
            metrics.append(metric)
        return metrics

    @wraps(original_run)
    def run(self, instances_to_run, **kwargs):
        rollout = kwargs.get('rollout_id', 0)
        actual_seed = (seed + rollout * seed_stride) % 2**32
        if public_task40_ids is not None:
            from benchmarks.b1k2026.evaluation.full_scene_protocol import (
                rollout_instances, random_rollout_seed, paired_rollout_seed, append_receipt)
            instances_to_run = rollout_instances(public_task40_ids, instances_to_run, rollout, seed_stride,
                                                 distinct=paired_instance_seeds is not None)
            actual_seed = (paired_rollout_seed(instances_to_run, paired_instance_seeds)
                           if paired_instance_seeds is not None else random_rollout_seed())
            append_receipt(output, dict(event="rollout", rollout_id=rollout,
                instance_ids=list(instances_to_run), seed=actual_seed,
                seed_mode='paired_public_instance' if paired_instance_seeds is not None else 'random'))
        seed_everything(actual_seed)
        self._workbench_actual_seed = actual_seed
        self._workbench_video_steps = {}
        self._workbench_rollout = rollout
        self._workbench_publishers = {}
        self._workbench_action_steps = {}
        self._workbench_started = time.monotonic()
        kwargs['video_fps'] = 20
        self._workbench_performance = RolloutPerformance() if output is not None else None
        original_forward=None
        if (output is not None or native_diagnostics) and hasattr(getattr(self,'policy',None),'forward'):
            original_forward=self.policy.forward
            def native_forward(*args,**kw):
                with measure(self, 'policy_forward_including_transport',
                             first_as='first_policy_forward_including_transport'):
                    if native_diagnostics and len(self.instance_eval_states)==1:
                        state=self.instance_eval_states[0]
                        metric=next((m for m in getattr(state,'metrics',[]) if isinstance(m,TaskProgressMetric)),None)
                        if metric is not None and metric.native_journal is not None:
                            return metric.native_journal.forward(self.policy,original_forward,metric.steps,*args,**kw)
                    return original_forward(*args,**kw)
            self.policy.forward=native_forward
        original_policy_reset = getattr(getattr(self, 'policy', None), 'reset', None)
        if output is not None and callable(original_policy_reset):
            @wraps(original_policy_reset)
            def policy_reset(*args, **kwargs):
                # The pinned WebSocket client connects lazily here on the first
                # rollout; on later rollouts this still measures the normal reset.
                with measure(self, 'policy_reset_including_transport'):
                    return original_policy_reset(*args, **kwargs)
            self.policy.reset = policy_reset
        try:
            return original_run(self, instances_to_run, **kwargs)
        finally:
            if original_forward is not None:self.policy.forward=original_forward
            if output is not None and callable(original_policy_reset):
                self.policy.reset = original_policy_reset
            try:
                for publisher in self._workbench_publishers.values():
                    publisher.close()
            finally:
                if self._workbench_performance is not None:
                    report = self._workbench_performance.snapshot()
                    startup = getattr(self, '_workbench_startup_timing', None)
                    if rollout == 0 and startup is not None:
                        report['startup'] = startup
                    print('B1K_PERFORMANCE '+json.dumps(dict(rollout_id=rollout, final=True, **report)), flush=True)

    def step(self, active_env_indices):
        with measure(self, 'native_step', first_as='first_native_step'):
            result = original_step(self, active_env_indices)
        if output is None:
            return result
        profile = self._workbench_performance
        if profile.steps == 0:
            profile.mark('first_native_step_completed')
        with measure(self, 'preview'):
            publish_preview(self, active_env_indices)
        profile.steps += 1
        if profile.steps % 128 == 0:
            print('B1K_PERFORMANCE '+json.dumps(dict(rollout_id=self._workbench_rollout,
                final=False, **profile.snapshot())), flush=True)
        return result

    def publish_preview(self, active_env_indices):
        public = output.parent if output.name.startswith('env') and output.name[3:].isdigit() else output
        slot = int(output.name[3:]) if public != output else 0
        gpu = int(os.environ.get('CUDA_VISIBLE_DEVICES','0').split(',')[0])
        for env_idx in active_env_indices:
            state=self.instance_eval_states[env_idx]
            publisher=self._workbench_publishers.get(env_idx)
            if publisher is None:
                publisher=PreviewPublisher(public,dict(public_output_dir=str(public),gpu_index=gpu,
                    task_id=int(state.obs['task_id'].item())),slot+env_idx)
                publisher.reset(dict(instance_id=state.instance_id,
                    seed=self._workbench_actual_seed,episode_number=self._workbench_rollout+1))
                self._workbench_publishers[env_idx]=publisher
            count=self._workbench_action_steps.get(env_idx,0)+1
            self._workbench_action_steps[env_idx]=count
            progress = next((m.snapshot() for m in getattr(state, 'metrics', [])
                             if isinstance(m, TaskProgressMetric)), {})
            publisher.progress(action_steps=count,elapsed_s=time.monotonic()-self._workbench_started,
                               **{k: v for k, v in progress.items() if k not in ('action_steps', 'duration_s')})
            # Reuse the three existing policy observations; no render or sim step.
            if publisher.requested():
                observation={key:state.obs[self.robot_camera_names[name]+'::rgb'].detach().cpu().numpy()
                             for name,_,key in __import__('groot_live_preview').CAMERAS
                             if self.robot_camera_names.get(name,'')+'::rgb' in state.obs}
                publisher.publish(observation,action_steps=count,outer_steps=count)

    @wraps(original_write)
    def write(self, state):
        key = id(state)
        step = self._workbench_video_steps.get(key, 0)
        self._workbench_video_steps[key] = step + 1
        if step % steps_per_frame == 0:
            with measure(self, 'video_write'):
                return original_write(self, state)

    if original_apply is not None:
        @wraps(original_apply)
        def apply(self, *args, **kwargs):
            with measure(self, 'apply_actions_sim_render_metrics'):
                return original_apply(self, *args, **kwargs)
        evaluator_class._apply_actions = apply
    if original_batch is not None:
        @wraps(original_batch)
        def batch(self, *args, **kwargs):
            with measure(self, 'batch_observations'):
                return original_batch(self, *args, **kwargs)
        evaluator_class._batch_obs = batch

    evaluator_class.run = run
    evaluator_class._write_video = write
    if original_step is not None:
        evaluator_class._step_fn = wraps(original_step)(step)
    if original_load_metrics is not None:
        evaluator_class.load_metrics = wraps(original_load_metrics)(load_metrics)


def parse_wrapper_args(argv=None):
    """Parse local wrapper arguments before starting the simulation runtime."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--b1k2026-seed", required=True, type=int)
    parser.add_argument("--b1k2026-seed-stride", type=int, default=1)
    parser.add_argument("--b1k2026-video-steps", type=int, default=1)
    parser.add_argument("--b1k2026-paired-instance-seeds", type=json.loads)
    parser.add_argument("--native-diagnostic-spec", type=Path)
    return parser.parse_known_args(argv)


def main():
    startup = RolloutPerformance()
    wrapper, upstream_args = parse_wrapper_args()
    if not 0 <= wrapper.b1k2026_seed < 2**32:
        raise ValueError("B1K-2026 evaluation seed must be in [0, 2**32)")
    if wrapper.b1k2026_seed_stride < 1 or wrapper.b1k2026_video_steps < 1:
        raise ValueError('seed stride and video sampling interval must be positive')
    sys.argv = [sys.argv[0], *upstream_args]
    # Pin Isaac's matching CFFI Python/binary pair before OmniGibson or its
    # dependencies have a chance to import the other shared runtime's backend.
    with startup.measure('wrapper_dependency_preload'):
        print("V1.2 evaluator CFFI: " + json.dumps(preload_cffi()), flush=True)
        preload_numba()
        from omnigibson.eval.utils import eval_utils as eval_seed_module
        eval_seed_module.DEFAULT_EVAL_SEED = wrapper.b1k2026_seed
        print("V1.2 evaluator transport: " + json.dumps(preload_transport()), flush=True)
    output = Path(sys.argv[sys.argv.index("--output-dir") + 1])
    configure_simulation_app(output, startup)
    with startup.measure('native_evaluator_import'):
        from omnigibson.eval import evaluator as native_evaluator
        from omnigibson.eval import policies as native_policies
    install_action_mux_client_contract(native_policies.WebsocketPolicy)
    native_evaluator.EVAL_TIMEOUT_MULTIPLIER = TIMEOUT_MULTIPLIER
    BatchedEvaluator = native_evaluator.BatchedEvaluator
    native_diagnostics=json.loads(wrapper.native_diagnostic_spec.read_text()) if wrapper.native_diagnostic_spec else None
    task40_ids = None
    mode = upstream_args[upstream_args.index("--mode") + 1] if "--mode" in upstream_args else "public_test"
    task = upstream_args[upstream_args.index("--task-name") + 1] if "--task-name" in upstream_args else None
    if task == "make_microwave_popcorn" and mode == "public_test":
        task40_ids = tuple(int(i) for i in eval_seed_module.TEST_INSTANCE_IDS[:eval_seed_module.NUM_PUBLIC_TEST_INSTANCES])
    paired_instance_seeds = wrapper.b1k2026_paired_instance_seeds
    if paired_instance_seeds is not None:
        if task40_ids is None:
            raise ValueError('paired public-instance seeds are only supported for public Task40')
        from benchmarks.b1k2026.evaluation.full_scene_protocol import paired_task40_instances
        task40_ids, paired_instance_seeds = paired_task40_instances(task40_ids, paired_instance_seeds)
    configure_recording(BatchedEvaluator, steps_per_frame=wrapper.b1k2026_video_steps,
                        seed=wrapper.b1k2026_seed, seed_stride=wrapper.b1k2026_seed_stride,
                        seed_everything=eval_seed_module.seed_everything,output=output,
                        native_diagnostics=native_diagnostics, public_task40_ids=task40_ids,
                        paired_instance_seeds=paired_instance_seeds, startup_profile=startup)
    print(f"B1K-2026 evaluator seed: {wrapper.b1k2026_seed}", flush=True)
    runpy.run_module("omnigibson.eval.eval", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
