# A100 engineering performance evidence

Authorization: user requested short single/dual training measurements; formal Train005 and Train001 additive phase remain paused. Plans v037/v039/v040, V_0_0, generic GR00T-N1.7, upstream ace36d935b376fbf25cd56371e23877b95407c40. Task40 train180/validation20, stride8 phase0, native71 shards/72645 anchors, shard1024, episode sampling0.1, Batch64, LR1e-4/cosine6000/warmup0.05, seed42, fused AdamW, BF16/TF32. No validation/closed-loop capability claim from these tests.

Comparison uses identical optimizer steps3–50, including shard waits. Initial steps1/2 and strict-reload steps51/52 are excluded from steady-state measurements. All-step startup/reload/save costs are separate. Every candidate pauses at50, restores full state and actually updates afterwards. The first three candidates have100-update caps; subsequent candidates60. Scheduler horizon stays6000. Native data ordering differs with rank partitioning, so single/dual timing windows cover the same number of decisions but different shard assignments.

| Candidate | Ranks × micro × accum | Checkpointing | Peak allocated GiB | Mean seconds/step3–50 | decisions/s3–50 | Status |
| --- | --- | --- | ---: | ---: | ---: | --- |
| preflight001 | 1×16×4 | on | 36.440 | 3.9704 | 16.119 | Complete100; strict50→100; archived/cleaned |
| preflight002 | 1×32×2 | on | 40.525 | 3.9707 | 16.118 | Complete100; strict50→100; archived/cleaned |
| preflight003 | 1×64×1 | on | 42.766 | 3.5170 | 18.197 | Final save100; strict50→100 updates observed |
| preflight004 | 1×64×1 | off | pending | pending | pending | Queued |
| preflight005 | 2×16×2 | on | pending | pending | pending | Waiting for dedicated GPUs |
| preflight006 | 2×32×1 | on | pending | pending | pending | Waiting for dedicated GPUs |

At micro16, compute-only mean1.614s/step versus data wait2.357s/step; first-cycle boundaries16/32/48 produce32–36s stalls. At micro32 compute falls to1.424s, but data wait2.547s eliminates the aggregate gain. Maximum memory use alone is not the objective. Do not claim a throughput winner from these two virtually identical aggregate rates.

Pinned upstream DiT declares checkpointing support/flags but its active forward loop calls blocks directly; grep finds no checkpoint wrapper in that implementation. Frozen backbone further limits expected recomputation benefit. The on/off candidate is required before making a practical claim; do not patch upstream architecture to force this optimization.

Hardware isolation: GPU0/1 external jobs PIDs1249265/1221060 untouched. GPU2 is training target. GPU3 was initially idle but an independent Workbench Task Progress validation service later occupied it; dual candidates require79000MiB free per GPU and wait for that service's owning session to release it. Cancelled only the waiting preflight005 temporarily to avoid FIFO head blocking the remaining single-card test; same identity can be requeued through Workbench resume after single-card candidates. Never stop that inference service from this task.

Raw100-row baseline metrics, resume events, source/config/manifests and generated report are in reports/training/runs/a100/b1k2026__v0__v00__train005__preflight001/baseline. Archive verifier passed3907 payload files/55 evaluations at this point. Protected cleanup permanently removed only preflight001 temporary weights after archiving; acceptance SHA256b3626158f4d8e9497c1308d70b0381c9e327863a2406e5012845f6076f8bae2a; cleanup token d431566135ae4040742429d466484915f2e5547e159a4a7b9174d2d614e09cb5. Remote evidence ZIP remains under frozen snapshot a5b88f51cc9baa6b0afb9aa66cebddad7e04efe64fe49bd193ebdd12255eb5c5/outputs/b1k2026_test_archive/.

Engineering fixes discovered by actual tests: deployment manifest now includes package markers required by queue entrypoint (initial failure occurred before updates); pending Agent submissions can be reconciled only after exact binding equality and authoritative backend absence checks, preserving failed receipt history; explicit archive refresh can select an engineering run while ordinary archival continues filtering formal/additive records. Focused regressions passed31 submission/queue/deployment tests and21 archive tests.

Recommendations remain pending later candidates. No test loss is evidence of closed-loop success; short-run stability does not establish6000-step stability or fixed-validation memory peaks.
