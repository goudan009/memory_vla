# V113 实际源码摘录（未改写，仅省略未选择的函数）

/nvme3/projects/GR00T/BEHAVIOR-1K-2026-a8247a8/OmniGibson/omnigibson/eval/policies.py:29

```python
    def forward(self, obs: dict, *args, **kwargs) -> th.Tensor:
        """
        Directly return a zero action tensor of the specified action dimension.
        """
        if self.policy is not None:
            return self.policy.act(obs).detach().cpu()
        else:
            assert self.action_dim is not None
            batch_size = None
            if obs:
                first_obs = next(iter(obs.values()))
                if isinstance(first_obs, th.Tensor) and first_obs.ndim > 0:
                    batch_size = first_obs.shape[0]
            shape = (self.action_dim,) if batch_size is None else (batch_size, self.action_dim)
            return th.zeros(shape, dtype=th.float32)

```

/nvme3/projects/GR00T/BEHAVIOR-1K-2026-a8247a8/OmniGibson/omnigibson/eval/policies.py:45

```python
    def reset(self) -> None:
        if self.policy is not None:
            self.policy.reset()

```

/nvme3/projects/GR00T/BEHAVIOR-1K-2026-a8247a8/OmniGibson/omnigibson/eval/policies.py:88

```python
    def forward(self, obs: dict, *args, **kwargs) -> th.Tensor:
        if "need_new_action" in obs and not obs["need_new_action"] and self.last_action is not None:
            return self.last_action
        self.last_action = self.policy.act(obs).detach().cpu()
        return self.last_action

```

/nvme3/projects/GR00T/BEHAVIOR-1K-2026-a8247a8/OmniGibson/omnigibson/eval/policies.py:94

```python
    def reset(self) -> None:
        if self.policy is not None:
            self.policy.reset()
        self.last_action = None

```

/nvme3/projects/GR00T/BEHAVIOR-1K-2026-a8247a8/OmniGibson/omnigibson/eval/utils/network_utils.py:298

```python
def pack_data(obj):
    if isinstance(obj, th.Tensor):
        data = obj.detach().cpu().numpy()
        return {
            b"__ndarray__": True,
            b"data": data.tobytes(),
            b"dtype": data.dtype.str,
            b"shape": data.shape,
        }

    if isinstance(obj, np.ndarray):
        if obj.dtype.kind in ("V", "O", "c"):
            raise ValueError(f"Unsupported dtype: {obj.dtype}")
        return {
            b"__ndarray__": True,
            b"data": obj.tobytes(),
            b"dtype": obj.dtype.str,
            b"shape": obj.shape,
        }

    if isinstance(obj, np.generic):
        return {
            b"__npgeneric__": True,
            b"data": obj.item(),
            b"dtype": obj.dtype.str,
        }

    return obj

```

/nvme3/projects/GR00T/BEHAVIOR-1K-2026-a8247a8/OmniGibson/omnigibson/eval/utils/network_utils.py:328

```python
def unpack_data(obj):
    if b"__ndarray__" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"])

    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])

    return obj

```

/nvme3/projects/GR00T/BEHAVIOR-1K-2026-a8247a8/OmniGibson/omnigibson/eval/utils/network_utils.py:113

```python
    def act(self, obs: Dict) -> th.Tensor:
        if self._action_chunk is not None and self._action_chunk_index < self._action_chunk.shape[-2]:
            action = self._action_chunk[..., self._action_chunk_index, :].clone()
            self._action_chunk_index += 1
            return action

        if self._ws is None:
            self._ws, self._server_metadata = self._wait_for_server()

        request = obs
        if self._chunk_requests_supported:
            request = dict(obs)
            request[ACTION_CHUNK_REQUEST_KEY] = self._action_chunk_size
        data = self._packer.pack(request)
        max_retries = 2
        response = None

        for attempt in range(max_retries + 1):
            try:
                self._ws.send(data)
                response = self._ws.recv()
                if isinstance(response, str):
                    raise RuntimeError(f"Error in inference server:\n{response}")

                action_dict = unpackb(response)
                if "action" not in action_dict:
                    if attempt < max_retries:
                        logger.warning(
                            f"Server response missing 'action' key, retrying ({attempt + 1}/{max_retries})..."
                        )
                        continue
                    raise RuntimeError(f"Server response missing 'action' key: {action_dict}")
                action = th.from_numpy(deepcopy(action_dict["action"])).to(th.float32)
                if self._chunk_requests_supported:
                    if "action_chunk" in action_dict:
                        chunk = th.from_numpy(deepcopy(action_dict["action_chunk"])).to(th.float32)
                        expected_shape = (*action.shape[:-1], self._action_chunk_size, action.shape[-1])
                        if chunk.shape != expected_shape:
                            raise RuntimeError(
                                f"Server returned action_chunk shape {tuple(chunk.shape)}, expected {expected_shape}."
                            )
                        if not th.equal(chunk[..., 0, :], action):
                            raise RuntimeError("Server action must exactly equal action_chunk[..., 0, :].")
                        self._action_chunk = chunk
                        self._action_chunk_index = 1
                    else:
                        logger.warning(
                            "Policy server does not support action chunks; falling back to one request per step."
                        )
                        self._chunk_requests_supported = False
                return action

            except websockets.exceptions.ConnectionClosedError as e:
                if self._allow_reconnect and attempt < max_retries:
                    logger.warning(f"Connection lost, reconnecting (attempt {attempt + 1}/{max_retries})...")
                    self._ws, self._server_metadata = self._wait_for_server()
                    continue
                raise RuntimeError(f"Websocket connection error: {e}")

```

/nvme3/projects/GR00T/BEHAVIOR-1K-2026-a8247a8/OmniGibson/omnigibson/eval/evaluator.py:411

```python
    def _batch_obs(self) -> dict:
        """
        Stack every instance's preprocessed observation into one ``(num_envs, ...)`` batch for a
        single policy call. Finished instances keep their last observation so the batch size remains
        fixed and the policy's per-environment state remains positionally aligned.
        """
        keys = self.instance_eval_states[0].obs.keys()
        return {
            key: th.stack([instance_eval_state.obs[key] for instance_eval_state in self.instance_eval_states], dim=0)
            for key in keys
        }

```

/nvme3/projects/GR00T/BEHAVIOR-1K-2026-a8247a8/OmniGibson/omnigibson/eval/evaluator.py:576

```python
    def _preprocess_obs(self, obs: dict, instance_eval_state: InstanceEvaluationState) -> dict:
        robot = instance_eval_state.env_accessor.robot
        obs = flatten_obs_dict(obs)
        base_pose = robot.get_position_orientation()
        cam_rel_poses = []
        # Camera extrinsics come directly from the sensor prim. Querying camera_parameters just for
        # cameraViewTransform lazily creates an annotator and forces global renders per camera.
        for camera_name in self.robot_camera_names.values():
            sensor_name = camera_name.split("::")[1]
            if sensor_name not in robot.sensors:
                continue
            camera = robot.sensors[sensor_name]
            cam_rel_poses.append(th.cat(T.relative_pose_transform(*(camera.get_position_orientation()), *base_pose)))
        if cam_rel_poses:
            obs[f"{robot.name}::cam_rel_poses"] = th.cat(cam_rel_poses, axis=-1)
        obs["task_id"] = th.tensor([TASK_NAMES_TO_INDICES[self.cfg.task.name]], dtype=th.int64)
        return obs

```

/nvme3/projects/GR00T/Isaac-GR00T-n1d7-ace36d9/gr00t/policy/websocket_b1k_server.py:132

```python
def pack_array(obj):
    if (isinstance(obj, (np.ndarray, np.generic))) and obj.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"Unsupported dtype: {obj.dtype}")

    if isinstance(obj, np.ndarray):
        return {
            b"__ndarray__": True,
            b"data": obj.tobytes(),
            b"dtype": obj.dtype.str,
            b"shape": obj.shape,
        }

    if isinstance(obj, np.generic):
        return {
            b"__npgeneric__": True,
            b"data": obj.item(),
            b"dtype": obj.dtype.str,
        }

    return obj

```

/nvme3/projects/GR00T/Isaac-GR00T-n1d7-ace36d9/gr00t/policy/websocket_b1k_server.py:154

```python
def unpack_array(obj):
    if b"__ndarray__" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"])

    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])

    return obj

```

/nvme3/projects/GR00T/Isaac-GR00T-n1d7-ace36d9/gr00t/policy/websocket_b1k_server.py:54

```python
    async def _handler(self, websocket):
        logger.info(f"Connection from {websocket.remote_address} opened")
        packer = Packer()

        await websocket.send(packer.pack(self._metadata))

        prev_total_time = None
        while True:
            try:
                start_time = time.monotonic()
                result = unpackb(await websocket.recv(), strict_map_key=False)
                if "reset" in result:
                    self._policy.reset()
                    continue

                obs = deepcopy(result)

                infer_time = time.monotonic()
                action = self._policy.act(obs)
                infer_time = time.monotonic() - infer_time

                action = {
                    "action": action.cpu().numpy(),
                }
                action["server_timing"] = {
                    "infer_ms": infer_time * 1000,
                }
                if prev_total_time is not None:
                    # We can only record the last total time since we also want to include the send time.
                    action["server_timing"]["prev_total_ms"] = prev_total_time * 1000

                await websocket.send(packer.pack(action))
                prev_total_time = time.monotonic() - start_time

            except websockets.ConnectionClosed:
                logger.info(f"Connection from {websocket.remote_address} closed")
                break
            except Exception:
                logger.error(f"Error in connection from {websocket.remote_address}:\n{traceback.format_exc()}")
                try:
                    # Try new websockets API first
                    await websocket.close(
                        code=websockets.frames.CloseCode.INTERNAL_ERROR,
                        reason="Internal server error. Traceback included in previous frame.",
                    )
                except AttributeError:
                    # Fallback for older websockets versions
                    await websocket.close(code=1011, reason="Internal server error")
                raise

```

/nvme3/projects/memory_vla/benchmarks/b1k2026/evaluation/spatial_ablation.py:23

```python
def residual_lambda(adapter, value):
    if type(value) is not int or value not in (0, 1):
        raise ValueError('diagnostic residual lambda must be exactly 0 or 1')
    if adapter.training:
        raise ValueError('diagnostic requires eval adapter')
    original = adapter.correct
    existed = 'correct' in adapter.__dict__
    previous = adapter.__dict__.get('correct')
    def correct(**kwargs):
        corrected = original(**kwargs)
        return corrected if value == 1 else kwargs['base_velocity']
    adapter.correct = correct
    try:
        yield
    finally:
        if existed:
            adapter.correct = previous
        else:
            delattr(adapter, 'correct')

```

/nvme3/projects/memory_vla/benchmarks/b1k2026/evaluation/spatial_ablation.py:91

```python
def _call(wrapper, original, obs, *, value=None, capture=False):
    """One complete actual TE act; preserve methods even when native fails."""
    import torch
    from .spatial_diagnostics import capture_spatial, capture_image_layout
    from contextlib import nullcontext
    policy=wrapper.policy
    adapter=policy.model.action_head.kinematic_spatial
    old_get=policy.get_action
    old_model_get=policy.model.get_action
    old_randn=torch.randn
    chunks=[]; traces=[]; noise=[]; signatures=[]
    def randn(*args,**kwargs):
        out=old_randn(*args,**kwargs);noise.append(_array(out));return out
    def sign_model(*args,**kwargs):
        signatures.append(_signature(kwargs if kwargs else args[0]))
        return old_model_get(*args,**kwargs)
    def get(*args,**kwargs):
        if capture:
            with capture_spatial(adapter) as trace, capture_image_layout() as layout:
                result=old_get(*args,**kwargs)
            traces.append((trace,layout))
        else:
            result=old_get(*args,**kwargs)
        target=result[0]
        chunks.append(np.concatenate([_array(target[k]) for k in wrapper.robot['action'].modality_keys],axis=-1))
        return result
    policy.get_action=get;policy.model.get_action=sign_model;torch.randn=randn
    try:
        with residual_lambda(adapter,value) if value is not None else nullcontext():
            torch.cuda.synchronize();start=time.perf_counter()
            action=original(copy.deepcopy(obs)).clone()
            torch.cuda.synchronize();seconds=time.perf_counter()-start
    finally:
        policy.get_action=old_get;policy.model.get_action=old_model_get;torch.randn=old_randn
    return dict(action=_array(action), chunks=chunks, traces=traces, noise=noise,
                signatures=signatures, seconds=seconds, post_rng=_rng())

```

/nvme3/projects/memory_vla/benchmarks/b1k2026/evaluation/spatial_ablation.py:133

```python
def install(wrapper, output, checkpoint_sha, mode):
    if mode not in MODES:
        raise ValueError('unknown isolated residual diagnostic mode')
    original=wrapper.act
    connection='connection-'+uuid.uuid4().hex
    root=Path(output)/connection
    count=0
    captures=0
    def act(incoming):
        nonlocal count,captures
        import torch
        from .spatial_runtime import observation_sha, summarize
        from .spatial_diagnostics import save_capture
        obs=dict(incoming);identity=obs.pop(KEY,None)
        # Explicit paired requests are also accepted by the isolated rollout
        # service before consumers start, avoiding a second model deployment.
        if mode=='paired' or identity is not None:
            if count or not identity or identity.get('source_episode_id') not in (8182,8187,8188):
                raise ValueError('paired mode requires one explicit preselected real observation')
            seed=identity.get('seed')
            if type(seed) is not int or seed not in (42,43,44):
                raise ValueError('registered independent paired noise seeds are 42,43,44')
            request_id=identity.get('request_id','')
            if not request_id or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for c in request_id):
                raise ValueError('explicit diagnostic request_id required; not a workbench job')
            root_pair=Path(output)/request_id
            root_pair.mkdir(parents=True,exist_ok=False)
            count+=1
            original(copy.deepcopy(obs));wrapper.reset()
            _seed(seed);initial=_rng()
            results={}
            for label,value,capture in [('native',None,False),('lambda1',1,True),('lambda0',0,True)]:
                wrapper.reset();_restore(initial)
                results[label]=_call(wrapper,original,obs,value=value,capture=capture)
            native,one,zero=(results[k] for k in ('native','lambda1','lambda0'))
            exact=(native['action'].dtype==one['action'].dtype and np.array_equal(native['action'],one['action'])
                and len(native['chunks'])==len(one['chunks'])
                and all(a.dtype==b.dtype and np.array_equal(a,b) for a,b in zip(native['chunks'],one['chunks'])))
            same_inputs=all(r['signatures']==native['signatures'] for r in results.values())
            same_noise=all(_noise_ids(r)==_noise_ids(native) for r in results.values())
            same_rng=all(torch.equal(r['post_rng'][2],native['post_rng'][2]) and all(torch.equal(a,b) for a,b in zip(r['post_rng'][3],native['post_rng'][3])) for r in results.values())
            ident=dict(identity,checkpoint_sha256=checkpoint_sha,observation_sha256=observation_sha(obs),
                       protocol='v102-residual-paired-v1',kind='direct_websocket_diagnostic_request')
            np.savez_compressed(root_pair/'raw_observation.npz',**obs)
            arrays={}
            for label,result in results.items():
                arrays[label+'_first_action']=result['action']
                for i,chunk in enumerate(result['chunks']):arrays[f'{label}_physical_chunk{i}']=chunk
                for i,noise in enumerate(result['noise']):arrays[f'{label}_initial_noise{i}']=noise
            np.savez_compressed(root_pair/'physical_chunks.npz',**arrays)
            np.savez_compressed(root_pair/'initial_rng.npz',torch=initial[2].cpu().numpy(),
                **{f'cuda{i}':s.cpu().numpy() for i,s in enumerate(initial[3])})
            node_names=[str(k)+':'+str(n) for k,n in wrapper.policy.processor.geometry_provider.nodes]+['global']
            receipts={}
            for label,result in results.items():
                calls=[]
                for i,(trace,layouts) in enumerate(result['traces']):
                    sha=save_capture(root_pair/f'{label}-call{i}.npz',trace,layouts,identity=dict(ident,lambda_value=int(label[-1]),decision_id='restore-first',native_call=i),node_names=node_names)
                    calls.append(dict(capture_sha256=sha,context_max_abs_error=trace['attention']['context_max_abs_error'],
                        flow_times=[_array(x['time']).tolist() for x in trace['flow']],
                        effective_delta_max=[float(np.abs(x['effective_delta']).max()) for x in trace['flow']]))
                receipts[label]=dict(seconds=result['seconds'],native_calls=len(result['chunks']),noise_sha256=_noise_ids(result),calls=calls)
            diff=one['chunks'][0]-zero['chunks'][0]
            receipt=dict(identity=ident,channel_order=_channels(wrapper),native_lambda1_bitwise_equal=exact,
                actual_native_inputs_identical=same_inputs,actual_initial_noises_identical=same_noise,
                torch_cuda_post_rng_equal=same_rng,results=receipts,
                native_wire_action_dtype=str(native['action'].dtype),
                lambda1_wire_action_dtype=str(one['action'].dtype),
                native_lambda1_max_abs_error=float(np.abs(native['action']-one['action']).max()),
                first_action_difference=(one['action']-zero['action']).tolist(),
                physical_chunk_difference_max_per_channel=np.abs(diff).max(axis=tuple(range(diff.ndim-1))).tolist(),
                normalized_flow_not_physical=True,unit_limit_check=None,
                note='lambda0 retains native DiT of this trained V0.1 model; not Train021. No executed physical displacement inferred.')
            (root_pair/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
            if not(exact and same_inputs and same_noise and same_rng):
                raise ValueError('real paired equality/input/noise/RNG gate failed: '+str(root_pair))
            return torch.from_numpy(one['action'])
        value=int(mode[-1]);tick=count;count+=1
        # Fixed sparse ticks are labelled as such, never guessed event labels.
        # They can be joined to actual simulator progress afterwards. No bag
        # state, mask or privileged metric is given to the policy.
        chosen=tick in (0,60,180,360,720) and captures<5
        adapter=wrapper.policy.model.action_head.kinematic_spatial
        if chosen:
            root.mkdir(parents=True,exist_ok=True)
            initial=_rng()
            normal_state=copy.deepcopy({k:getattr(wrapper,k) for k in ('batch_size','action_buffer','sequence_indices','sequence_lengths','num_active_sequences','step_counter')})
            plain=_call(wrapper,original,obs,value=value,capture=False)
            for k,v in normal_state.items():setattr(wrapper,k,copy.deepcopy(v))
            _restore(initial)
            measured=_call(wrapper,original,obs,value=value,capture=True)
            if not np.array_equal(plain['action'],measured['action']):
                raise ValueError('sparse trace changes actual rollout action')
            ident=dict(checkpoint_sha256=checkpoint_sha,connection_id=connection,decision_id=f'control-tick-{tick}',
                control_tick=tick,lambda_value=value,observation_sha256=observation_sha(obs),
                captured_epoch=time.time(),event='pre_registered_sparse_control_tick',
                unit_binding='join actual RGB/action hashes to the owning simulator job; not guessed')
            np.savez_compressed(root/f'tick{tick:04d}-raw.npz',**obs)
            for i,(trace,layouts) in enumerate(measured['traces']):
                names=[str(k)+':'+str(n) for k,n in wrapper.policy.processor.geometry_provider.nodes]+['global']
                sha=save_capture(root/f'tick{tick:04d}-call{i}.npz',trace,layouts,identity=ident,node_names=names)
                summary=summarize(root,f'tick{tick:04d}-{i}',trace,layouts,obs,wrapper)
                (root/f'tick{tick:04d}-call{i}.json').write_text(json.dumps(dict(identity=ident,summary=summary,capture_sha256=sha,
                    physical_action=measured['action'].tolist(),trace_action_error=0.0,noise_sha256=_noise_ids(measured)),indent=2)+'\n')
            captures+=1
            return torch.from_numpy(measured['action'])
        with residual_lambda(adapter,value):
            return original(obs)
    wrapper.act=act

```

/nvme3/projects/memory_vla/benchmarks/b1k2026/inference/server.py:44

```python
def session_server_class(upstream_server, wrapper_class, diagnostic=None, residual=None, behavior=None):
    behavior_metadata = {}
    if behavior is not None:
        if diagnostic or residual:
            raise ValueError('behavior seed cannot combine other diagnostics')
        behavior_metadata = _behavior_metadata(behavior)
    class SessionPolicyServer(upstream_server):
        def __init__(self, policy, host='0.0.0.0', port=8000, metadata=None):
            super().__init__(policy, host, port, dict(metadata or {},
                session_isolation=SESSION_ISOLATION, max_envs_per_service=MAX_ENVIRONMENTS,
                **behavior_metadata))
            self._connections = 0

        async def _handler(self, websocket):
            if self._connections >= MAX_ENVIRONMENTS:
                await websocket.close(code=1013, reason='All four evaluation sessions are in use')
                return
            self._connections += 1
            wrapper = None
            try:
                template = self._policy
                wrapper = wrapper_class(policy=template.policy,
                    embodiment_tag=template.policy.embodiment_tag,
                    modality_config=template.modality_config, text_prompt=template.text_prompt,
                    control_mode=template.control_mode, obs_size=template.obs_size,
                    action_horizon=template.action_horizon)
                if diagnostic:
                    from benchmarks.b1k2026.evaluation.spatial_runtime import install_observer
                    install_observer(wrapper, *diagnostic)
                if residual:
                    from benchmarks.b1k2026.evaluation.spatial_ablation import install
                    install(wrapper, *residual)
                if behavior is not None:
                    import json
                    from pathlib import Path
                    import uuid
                    from benchmarks.b1k2026.inference.behavior_seed import install
                    connection_id = 'connection-' + uuid.uuid4().hex
                    output = Path(behavior['output'])
                    output.mkdir(parents=True, exist_ok=True)
                    # Each live connection owns a fresh append-only noise receipt.
                    # No RGB, simulator state, or privileged metrics enter it.
                    path = output / (connection_id + '.jsonl')
                    with path.open('x', encoding='utf-8'):
                        pass
                    def record(row):
                        with path.open('a', encoding='utf-8') as stream:
                            stream.write(json.dumps(dict(row, connection_id=connection_id,
                                behavior_seed_schedule=BEHAVIOR_SEED_SCHEDULE), allow_nan=False) + '\n')
                    install(wrapper, behavior['checkpoint_sha256'], record, seed=behavior['seed'])
                connection = upstream_server(wrapper, self._host, self._port, self._metadata)
                await connection._handler(websocket)
            finally:
                if wrapper is not None:
                    wrapper.reset()
                self._connections -= 1

    return SessionPolicyServer

```

/nvme3/projects/memory_vla/benchmarks/b1k2026/inference/server.py:114

```python
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--official-script', required=True)
    parser.add_argument('--text-prompt')
    parser.add_argument('--kinematic-runtime')
    parser.add_argument('--spatial-diagnostics')
    parser.add_argument('--diagnostic-checkpoint-sha')
    parser.add_argument('--residual-diagnostic', choices=('paired', 'lambda0', 'lambda1'))
    parser.add_argument('--residual-diagnostic-output')
    parser.add_argument('--behavior-seed', type=int)
    parser.add_argument('--behavior-seed-output')
    args, upstream_args = parser.parse_known_args()
    behavior = None
    if args.behavior_seed is not None:
        import os
        from pathlib import Path
        # V0.0 has no geometry bootstrap to add the frozen adapter tree.
        # Resolve the behavior hook from this service's own source snapshot.
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
        gate = argparse.ArgumentParser(add_help=False)
        gate.add_argument('--port', type=int)
        gate.add_argument('--control-mode')
        native, _ = gate.parse_known_args(upstream_args)
        if (args.spatial_diagnostics or args.residual_diagnostic
                or os.environ.get('CUDA_VISIBLE_DEVICES') != '3'
                or native.port != 5586 or native.control_mode != 'temporal_ensemble'
                or not args.text_prompt or not args.behavior_seed_output):
            raise ValueError('behavior seed requires isolated GPU3/5586 original TE and no other diagnostics')
        output = Path(args.behavior_seed_output)
        if not output.is_absolute() or '..' in output.parts:
            raise ValueError('behavior seed requires an absolute registered evidence output')
        behavior = dict(seed=args.behavior_seed, checkpoint_sha256=args.diagnostic_checkpoint_sha,
                        output=str(output))
        _behavior_metadata(behavior)
    if args.spatial_diagnostics or args.residual_diagnostic:
        # Trained tree uses CUDA index_add reductions. Serialize their
        # diagnostic execution deterministically, for both ordinary and
        # hooked calls; never affect a production inference process.
        import os
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        import torch
        torch.use_deterministic_algorithms(True)
    if args.kinematic_runtime:
        import json
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
        from benchmarks.b1k2026.contracts import file_sha256
        from benchmarks.b1k2026.training.worker import prepare_geometry_source
        runtime = json.loads(args.kinematic_runtime)
        root = Path(__file__).resolve().parents[3]
        for name, sha in runtime['source_sha256'].items():
            if file_sha256(root/name) != sha:
                raise ValueError('trained geometry source changed: '+name)
        if file_sha256(Path(runtime['overlay'])/'kinematic_geometry_overlay.json') != runtime['overlay_sha256']:
            raise ValueError('trained geometry overlay changed')
        prepare_geometry_source(runtime['upstream'], runtime['overlay'], runtime['reference'], training=False)
    from gr00t.eval import eval_b1k_wrapper
    from gr00t.policy import websocket_b1k_server

    sys.argv = [args.official_script, *upstream_args]
    diagnostic = (args.spatial_diagnostics, args.diagnostic_checkpoint_sha) if args.spatial_diagnostics else None
    residual = (args.residual_diagnostic_output, args.diagnostic_checkpoint_sha, args.residual_diagnostic) if args.residual_diagnostic else None
    with isolated_sessions(websocket_b1k_server, eval_b1k_wrapper, diagnostic, residual, behavior):
        if args.text_prompt is None:
            runpy.run_path(args.official_script, run_name='__main__')
        else:
            # Reuse the existing language adapter without changing model inputs.
            from pathlib import Path
            sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
            from benchmarks.b1k2026.evaluation.server import task_language
            with task_language(eval_b1k_wrapper, args.text_prompt):
                runpy.run_path(args.official_script, run_name='__main__')

```

/nvme3/projects/memory_vla/benchmarks/b1k2026/evaluation/stage_native.py:132

```python
        def record_event(event,**data):
            nonlocal control_tick
            if event=='step':
                control_tick+=1
            row=dict(event=event,control_tick=control_tick,monotonic_s=time.monotonic(),**data)
            if event in ('restored','step'):
                row['physical_state']=physical_observation(env,control_tick)
                if measure_grasp:
                    row['grasp_kinematics']=grasp_kinematics(robot,row['physical_state'])
                    update_grasp_events(grasp_events,previous_gripper,row['grasp_kinematics'],control_tick)
            trace.write(json.dumps(row,allow_nan=False)+'\n')
            trace.flush()

```

/nvme3/projects/memory_vla/benchmarks/b1k2026/evaluation/stage_native.py:148

```python
        def initialize(unit):
            nonlocal trace,control_tick
            seed_everything(unit['seed'])
            control_tick=0
            grasp_events.clear()
            previous_gripper.clear()
            progress=output/'progress'
            progress.mkdir(exist_ok=True)
            # Preserve an interrupted attempt separately; it is not a terminal
            # unit and resume begins from its certified snapshot, with reset policy.
            trace_path=progress/(unit.get('attempt_artifact_id',unit['unit_id'])+'.jsonl')
            if trace_path.exists():
                import uuid
                interrupted=output/'interrupted'
                interrupted.mkdir(exist_ok=True)
                trace_path.rename(interrupted/(trace_path.stem+'-'+uuid.uuid4().hex+'.jsonl'))
            trace=trace_path.open('x',encoding='utf-8')
            record_event('unit_start',unit_id=unit['unit_id'],seed=unit['seed'],
                attempt=unit['attempt'],environment=output.name,
                checkpoint_sha256=plan['checkpoint_sha256'],policy_host=spec['host'],
                policy_port=spec['port'],action_source='model_prediction')
            state.instance_id=unit['source_episode_id']
            state.active=True
            if unit.get('video_ref'):
                path=output/unit['video_ref']
                path.parent.mkdir(exist_ok=True)
                if path.is_symlink():
                    raise ValueError('invalid diagnostic video path')
                if path.exists():
                    import uuid
                    interrupted=output/'interrupted'
                    interrupted.mkdir(exist_ok=True)
                    path.rename(interrupted/(path.stem+'-'+uuid.uuid4().hex+path.suffix))
                evaluator._set_video_writer(state,create_video_writer(
                    fpath=str(path),resolution=(448,672),rate=30))

```

/nvme3/projects/memory_vla/benchmarks/b1k2026/evaluation/stage_native.py:183

```python
        def finalize(unit):
            nonlocal trace
            try:
                evaluator._set_video_writer(state,None)
            finally:
                if trace is not None:
                    if measure_grasp:
                        record_event('grasp_event_summary',events=grasp_events,
                            approach_definition='first eef within 0.10m of bag origin',
                            closing_definition='first mean finger q decrease >=0.0001 from preceding control tick',
                            missing_events='not observed; never substitute a zero error')
                    record_event('unit_stop',paused=stopped)
                    trace.close()
                    trace=None

```

/nvme3/projects/memory_vla/benchmarks/b1k2026/evaluation/isaac_stage_backend.py:82

```python
    def infer_chunk(self, observation, prompt):
        def infer():
            import torch
            if prompt != self.task_prompt:
                raise InvalidStageState('native policy prompt mismatch')
            actions = self.evaluator.policy.forward(obs=observation)
            if isinstance(actions, torch.Tensor) and actions.ndim == 1:
                actions = actions.unsqueeze(0)
            if (not isinstance(actions, torch.Tensor) or tuple(actions.shape) != (1, 23)
                    or not torch.isfinite(actions).all()):
                raise InvalidStageState('expected one finite native R1Pro control action')
            self.record_event('model_action', action=actions[0].detach().cpu().tolist())
            # Query on each control tick; the official policy owns temporal
            # ensembling/history. Never replay an inferred chunk as extra ticks.
            return [actions[0]]
        return self._call(infer)

```

/nvme3/projects/memory_vla/benchmarks/b1k2026/evaluation/isaac_stage_backend.py:99

```python
    def step(self, action):
        def step():
            import torch
            if tuple(action.shape) != (23,) or not torch.isfinite(action).all():
                raise InvalidStageState('invalid R1Pro action')
            terminated, truncated, _ = self.evaluator._apply_actions(action.unsqueeze(0), [0])
            state = self.evaluator.instance_eval_states[0]
            if state.video_writer is not None:
                self.evaluator._write_video(state)
            done = bool(terminated[0] or truncated[0])
            self.record_event('step', action=action.detach().cpu().tolist(),
                              terminated=bool(terminated[0]), truncated=bool(truncated[0]))
            return done
        return self._call(step)

```

/nvme3/projects/memory_vla/benchmarks/b1k2026/evaluation/isaac_stage_backend.py:100

```python
        def step():
            import torch
            if tuple(action.shape) != (23,) or not torch.isfinite(action).all():
                raise InvalidStageState('invalid R1Pro action')
            terminated, truncated, _ = self.evaluator._apply_actions(action.unsqueeze(0), [0])
            state = self.evaluator.instance_eval_states[0]
            if state.video_writer is not None:
                self.evaluator._write_video(state)
            done = bool(terminated[0] or truncated[0])
            self.record_event('step', action=action.detach().cpu().tolist(),
                              terminated=bool(terminated[0]), truncated=bool(truncated[0]))
            return done

```
