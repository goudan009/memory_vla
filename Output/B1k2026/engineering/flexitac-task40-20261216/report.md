# FlexiTac Task40 signed-SDF engineering validation

Reference: https://github.com/binghao-huang/FlexiTac-IsaacSim-Simulation/blob/main/Isaacsim_tactile_env/aloha_tactile_cfg.py

12×32 per pad, nominal 2 mm pitch, four pads, stiffness 5000 N/m, max force 10 N, virtual plane 1.4 mm outside finger face. Signed collision-mesh distance, normalized spring response. R1Pro placement inferred from collision geometry, effective pitch recorded; multiple external meshes combined by max. Not identical ALOHA geometry or hardware calibration. No PhysX-force image synthesis. Engineering only, 1 rollout, 400 controls. Native GPU validation pending.
