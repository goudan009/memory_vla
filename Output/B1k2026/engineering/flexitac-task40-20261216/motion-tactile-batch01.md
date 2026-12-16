# Motion–tactile batch 01 (Task40)
Target: 10 successful expert trajectories and 10 failed policy trajectories; count trajectories, not frames. First collect contact-rich grasp windows using the existing native source interface; then extend to opening/placement. The 200 original demonstrations (180 train / 20 validation) remain read-only.
 
## Verified pilot
- Job 20261216-204749-43c39fa2: TRAIN8000 original replay, 295 actions/296 states, 27/21 right-pad positive frames, SHA256 d6e7697020f9894b7602b0f021433945887a36f8126ad75af44950766b4416f7.
- Eng037 cf46d1583771: VAL8180 failure, 400 actions/401 states, 83/86 right-pad positive frames, SHA256 b56e4b7da10f4947817fcce2029da0287947ea2638684d5fe7b54d05164ead65. Validation-only; never train on this episode or scene. Failed rollout is not a per-frame anomaly label.
- FlexiTac V2 sensor commit 8ca5f86ca853f675188bdb26c4eab7d3ef33a887; 4x12x32, fixed 2 mm, 30 Hz.

## Collection
- Select nine additional distinct training sources before observing physics outcomes, using existing control_scope_sources.batch_plan scene-diversity ordering. Keep failed restoration attempts in the audit, not as accepted expert data. Use control_scope_source with phase=motion_tactile and exact episode/split/seed. No per-step state injection during native execution. 
- Collect failed rollouts with the same sensor on training-source scenes for training; held-out Eng037 is a validation example only. Do not convert older sensor schemas or zero-fill missing tactile. Ten failures is an initial target, not guaranteed by ten attempts. Freeze checkpoint, initial scene, seed, stage and termination evidence.
- Save each sidecar HDF5 separately, then index by original split, episode, stage, source frame, run and content hash. Store N actions and N+1 actual synchronized states (joint state/velocity, EEF pose, 1536 tactile values, support mask, physics truth). Action[t] advances state[t] to state[t+1]. No inferred EEF target or tracking error until the native controller mapping is verified. Keep replay images separate unless state alignment is independently validated.
- Before training: validate provenance, timing, masks, sensor schema, split by original scene, and annotate actual local events (free motion, intended contact, blockage, grasp loss) using independent physical evidence.
- Current status: pilot verified; generic source interface committed 23c1ae61c6f57b51bfff4f61ef78cfc8e1775d30. Batch physics not launched: both local GPUs have other compute consumers. Isolated test runtimes lack numpy or h5py; no full batch acceptance yet. Do not stop other users' processes or start an automation.
