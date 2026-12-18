# Fixed Train002 gradient diagnostics (A100, read-only)

This recipe is disabled until both hosts are provisioned by the service operator. Do not use the general isolated script route to grant file access.

- (4090 MCP host) Install a root-owned, non-group/world-writable `/etc/memory-vla/train002-gradient-policy-v1.json` with exactly `branch`, `commit` (the reviewed, immutable full 40-char commit containing the audit and pinned adapter bytes), and `bindings_sha256` (the exact SHA-256 of the A100 manifest below). Replacing the allowlisted commit or manifest invalidates existing previews.
- (A100) Install a root-owned, non-group/world-writable `/etc/memory-vla/train002-gradient-v1.json` with exact keys `upstream`, `overlay`, `geometry`, `urdf`, `usd`, `camera_intrinsics`, `cosmos_cache` (single pinned model cache directory, not the entire Hugging Face home). Each resolves to the registered native validation view/pinned isolated source trees or a specific verified geometry asset. Do not point to whole project, dataset or user directories. The qnext and original native validation paths and published Train002 checkpoint files are fixed in code. Only the canonical receipts and audited normalization JSONs are mounted from training metadata. The three subsequently changed adapters are restored from their exact Train002 bytes inside the disposable bundle only. Optimizer, RNG and trainer state are not mounted.
- Serve the reviewed workbench change, then use `engineering_action(action="test",suite="isolated",diagnostic_id="train002_gradient_1",branch=...,expected_commit=...,data_split="validation",request_id=...,preview=true)`. Submit the identical operation with the returned preview digest and `preview=false`. Inspect the receipt and require `window_count=1` plus matching weight/dataset hashes before scheduling `train002_gradient_24` with a distinct request ID.
- A transport or synthetic test does not certify 02B. Do not launch 03 from this route. Do not expose raw batches, weights or arbitrary files through the output.

The fixed mount grant is available only to this reviewed CPU entrypoint, for either 1 or 24 windows and the named JSON artifact; the generic A100 route still rejects data mounts. No change to training or evaluation defaults.

## A100 offline Cosmos dependency and readiness

The registered cache is `/nvme3/models/.hf-cache/hub/models--nvidia--Cosmos-Reason2-2B`. Its main revision is pinned to `9ce19a195e423419c349abfc86fd07178b230561`, which is an absolute symlink to `/nvme3/models/Cosmos-Reason2-2B` on A100. The runner checks this identity, then binds only the ten named model/processor files and the one revision ref, at both known lookup paths. It does not mount an entire Hugging Face cache or the model directory. No download is needed.

A preview error saying “not provisioned on 4090” means the MCP host administrator policy has not been installed; a missing A100 binding manifest is a separate operator error. Do not retry by loosening the sandbox. Use a dedicated reviewed release branch with a stable HEAD when pinning the policy (the existing isolated runner requires exact branch HEAD, not merely an ancestor of a moving branch).

## Validation media and measured runtime

The pinned qnext validation view contains exactly four absolute video links. Only their certified canonical file targets are mounted. No validation videos are exported. In the CPU-only audit the in-memory attention setting does not request a CUDA-only FlashAttention kernel; the loaded backend is recorded in the artifact. Model weights and training settings on disk are untouched.

A run loads the reviewed model once. FK and LP share all six perturbation evaluations per window without changing seeds, gradient calculations, or finite-difference values. Export, hashing, model load and per-window forward/backward/finite-difference timing are reported separately. Do not promise a runtime or increase the standard cap from synthetic tests; use the first actual window as the planning measurement.

TorchCodec 0.4.0 uses the installed A100 FFmpeg 4. In the offline CPU sandbox the loader cannot follow the host's `/etc/alternatives` BLAS/LAPACK symlinks. Only this fixed Train002 recipe adds the two verified system library search paths from the already mounted `/usr` tree; no new directory mounts, package upgrade, decoder replacement or administrator re-registration is needed.
