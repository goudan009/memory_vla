"""Matched A100 training; detached Episode memory persists across 32-decision steps."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from transformers.feature_extraction_utils import BatchFeature

from .first_training import (cache_sequence, slice_features, seeded, write_json,
                             gradient_norms, bank_trace)
from .task21_diagnostic import load_model, head_hash, append_record, action_predictions
from v1_groot_memoryvla.data.dataset.episode_windows import EpisodeWindows
from v1_groot_memoryvla.model.gr00t_n1d6.processing_gr00t_n1d6 import Gr00tN1d6Processor


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial.json")
    write_json(temporary, value)
    temporary.replace(path)


def window_context(seq, start, end):
    return {"mode": "train_sequence", "sequence_start": seq["episode_start"] and start == 0,
            "sequence_end": seq["episode_end"] and end == 32,
            "episode_keys": [seq["episode_key"]] * (end-start),
            "timesteps": seq["timesteps"][start:end]}


@contextmanager
def isolated_validation(model):
    """Swap runtime dictionaries, retaining the exact live training bank objects."""
    state = []
    if model.memory is not None:
        for bank in (model.memory.perceptual, model.memory.cognitive):
            state.append((bank, bank.bank, bank.last_written, bank.merge_count))
            bank.bank, bank.last_written, bank.merge_count = {}, {}, {}
    try:
        yield
    finally:
        for bank, history, last, merges in state:
            bank.bank, bank.last_written, bank.merge_count = history, last, merges


def fused_window(model, seq, noise, backward=False, microbatch=4, collect=False):
    total, outputs, trace = 0., [], []
    for start in range(0, 32, microbatch):
        end = min(start+microbatch, 32)
        features = slice_features(seq["features"], start, end)
        actions = slice_features(seq["actions"], start, end)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if model.memory is not None:
                with bank_trace(model.memory) as events:
                    features = model.memory(features, seq["input_ids"][start:end].cuda(),
                                            window_context(seq, start, end))
                if collect:
                    trace.extend(events)
            seeded(noise + start)  # shared action RNG, after the memory operations
            loss = model.action_head(features, actions)["loss"]
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite action loss")
        total += float(loss.detach()) * (end-start)/32
        if backward:
            (loss * (end-start)/32).backward()
        if collect:
            outputs.append({k: v.detach().cpu() for k, v in features.items() if k != "visual_features"})
    combined = {k: torch.cat([v[k] for v in outputs]) for k in outputs[0]} if collect else None
    return total, combined, trace


@torch.no_grad()
def wrong_features(model, target, warm, donor, trace):
    """Use another training Episode's content in the target's exact ToMe time slots."""
    adapter, key = model.memory, "wrong-history-control"
    adapter.reset([key])
    banks = (adapter.perceptual, adapter.cognitive)

    def stream(seq, i, t):
        return adapter(slice_features(seq["features"], i, i+1), seq["input_ids"][i:i+1].cuda(),
                       {"mode": "stream", "episode_keys": [key], "timesteps": [t]})

    result = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(32):
            stream(warm, i, i)
        times = {label: [e["read_timesteps"] for e in trace if e["bank"] == label]
                 for label in ("perceptual", "cognitive")}
        for i, t in enumerate(target["timesteps"]):
            previous = [(list(b.bank[key]), b.last_written[key], b.merge_count.get(key, 0)) for b in banks]
            for label, b in zip(("perceptual", "cognitive"), banks):
                assert len(times[label][i]) == len(b.bank[key]) == 16
                b.bank[key] = [(s, f) for s, (_, f) in zip(times[label][i], b.bank[key])]
                b.last_written[key] = t-1
            out = stream(target, i, t)
            result.append({k: v.detach().cpu() for k, v in out.items()})
            for b, (history, last, merges) in zip(banks, previous):
                b.bank[key], b.last_written[key], b.merge_count[key] = history, last, merges
            stream(donor, i, 32+i)
    adapter.reset([key])
    return {k: torch.cat([v[k] for v in result]) for k in result[0]}


@torch.no_grad()
def action_metrics(model, seq, normal, wrong, root, step, arm, donor_episode):
    empty = {k: v for k, v in seq["features"].items() if k != "visual_features"}
    conditions = {"normal": normal, "empty": empty, "wrong": wrong} if model.memory else {"normal": empty}
    seed = 909 + seq["episode"] * 100
    predictions = {name: action_predictions(model, f, seq, seed) for name, f in conditions.items()}
    if model.memory is None:
        predictions.update(empty=predictions["normal"], wrong=predictions["normal"])
    target = seq["actions"]["action"][:, :32, :23].float().numpy()
    rows = []
    for name, pred in predictions.items():
        error = np.abs(pred-target)
        row = {"step": step, "arm": arm, "episode": seq["episode"], "condition": name,
               "unique_observations": 32, "noise_seed": seed, "donor_episode": donor_episode,
               "scope": "fixed middle 32-decision panel with full preceding Episode memory",
               "mae_first8": float(error[:, :8].mean()), "mae_horizon32": float(error.mean()),
               "normal_empty_action_shift": float(np.abs(predictions["normal"]-predictions["empty"]).mean()),
               "normal_wrong_action_shift": float(np.abs(predictions["normal"]-predictions["wrong"]).mean())}
        append_record(root / "metrics/action_by_episode.jsonl", row)
        rows.append(row)
    np.savez_compressed(root / f"diagnostics/actions/step{step:06d}_episode{seq['episode']}.npz",
        **predictions, target=target, frames=np.asarray(seq["frame_indices"]))
    return rows


@torch.no_grad()
def validate(model, processor, train, validation, args, root, step):
    model.eval()
    episode_results, action_rows = {}, []
    tick = time.monotonic()
    with isolated_validation(model):
        for eid, indices in sorted(validation.by_episode.items()):
            losses = []
            middle = len(indices)//2
            for w, index in enumerate(indices):
                seq = cache_sequence(model, processor, validation, index, args.microbatch)
                loss, normal, trace = fused_window(model, seq, 100000+eid*10000+w*100,
                    microbatch=args.microbatch, collect=w == middle)
                losses.append(loss)
                if w == 0 or (w+1) % 10 == 0 or w+1 == len(indices):
                    progress = {"status": "validating", "checkpoint_step": step, "arm": args.arm,
                        "episode": eid, "completed_episodes": len(episode_results),
                        "total_episodes": len(validation.by_episode), "episode_windows_done": w+1,
                        "episode_windows_total": len(indices), "loss_so_far": float(np.mean(losses)),
                        "seconds": time.monotonic()-tick, "pid": os.getpid()}
                    atomic_json(root / "validation_status.json", progress)
                    print(json.dumps({"validation_progress": progress}), flush=True)
                if w == middle:
                    donor_eid = sorted(train.by_episode)[eid % len(train.by_episode)]
                    donors = train.by_episode[donor_eid]
                    donor_w = max(1, min(len(donors)-1, round(w/len(indices)*len(donors))))
                    wrong = None
                    if model.memory is not None:
                        warm = cache_sequence(model, processor, train, donors[donor_w-1], args.microbatch)
                        donor = cache_sequence(model, processor, train, donors[donor_w], args.microbatch)
                        wrong = wrong_features(model, seq, warm, donor, trace)
                    action_rows.extend(action_metrics(model, seq, normal, wrong, root, step, args.arm, donor_eid))
            episode_results[str(eid)] = float(np.mean(losses))
            row = {"step": step, "episode": eid, "windows": len(indices),
                   "decisions": 32*len(indices), "loss": episode_results[str(eid)]}
            append_record(root / "metrics/validation_by_episode.jsonl", row)
            print(json.dumps({"validation_episode": row}), flush=True)
        if model.memory is not None:
            assert not model.memory.cognitive.bank and not model.memory.perceptual.bank
    result = {"kind": "eval", "arm": args.arm, "step": step,
              "validation_loss": float(np.mean(list(episode_results.values()))),
              "validation_by_episode": episode_results,
              "action_mae": {c: float(np.mean([r["mae_horizon32"] for r in action_rows if r["condition"] == c]))
                             for c in ("normal", "empty", "wrong")},
              "action_mae_scope": "one fixed middle window per independent validation Episode",
              "seconds": time.monotonic()-tick}
    append_record(root / "metrics/metrics.jsonl", result)
    return result


def save_model(model, processor, directory):
    model.save_pretrained(directory, max_shard_size="5GB")
    processor.save_pretrained(directory)


def memory_runtime(model, device="cpu"):
    runtime = []
    if model.memory is not None:
        for b in (model.memory.perceptual, model.memory.cognitive):
            runtime.append({"bank": {k: [(t, f.detach().to(device)) for t, f in history]
                                     for k, history in b.bank.items()},
                            "last_written": dict(b.last_written), "merge_count": dict(b.merge_count)})
    return runtime


def restore_memory_runtime(model, runtime, device):
    assert len(runtime) == (2 if model.memory is not None else 0)
    if model.memory is not None:
        for b, state in zip((model.memory.perceptual, model.memory.cognitive), runtime):
            b.bank = {k: [(t, f.detach().to(device)) for t, f in history]
                      for k, history in state["bank"].items()}
            b.last_written, b.merge_count = dict(state["last_written"]), dict(state["merge_count"])


def save_checkpoint(model, processor, optimizer, root, step, epoch, position):
    directory = root / f"checkpoints/step-{step:06d}"
    save_model(model, processor, directory)
    temporary = root / "checkpoints/latest_training_state.partial.pt"
    torch.save({"step": step, "epoch": epoch, "position": position,
        "checkpoint": str(directory), "optimizer": optimizer.state_dict(),
        "memory_runtime": memory_runtime(model)}, temporary)
    temporary.replace(root / "checkpoints/latest_training_state.pt")
    return directory


def initialize(args, checkpoint=None):
    torch.set_num_threads(4)
    checkpoint = checkpoint or args.checkpoint
    processor = Gr00tN1d6Processor.from_pretrained(checkpoint)
    processor.eval()
    split = json.loads((args.output / "config/data_split.json").read_text())
    assert len(split["train"]) == 180 and len(split["validation"]) == 20
    assert not set(split["train"]) & set(split["validation"])
    train = EpisodeWindows(args.dataset, processor, split["train"])
    validation = EpisodeWindows(args.dataset, processor, split["validation"])
    model = load_model(checkpoint, args.arm == "memory_v1", args.seed)
    model.backbone.cuda().eval()
    return processor, train, validation, model


def train_worker(args):
    root = args.output / args.arm
    for directory in ("config", "metrics", "diagnostics/actions", "checkpoints"):
        (root / directory).mkdir(parents=True, exist_ok=True)
    state = None
    if args.resume_step:
        state = torch.load(root / "checkpoints/latest_training_state.pt", map_location="cpu", weights_only=False)
        assert state["step"] == args.resume_step
    processor, train, validation, model = initialize(args, state["checkpoint"] if state else None)
    frozen = {n: p.requires_grad for n, p in model.action_head.named_parameters()}
    initial = {"action_head_sha256": head_hash(model), "action_head_freezing": frozen,
               "frozen_eagle": not any(p.requires_grad for p in model.backbone.parameters()),
               "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
               "windows_per_epoch": len(train), "gpu": torch.cuda.get_device_name(0)}
    if not state:
        atomic_json(root / "config/initialization.json", initial)
    else:
        original = json.loads((root / "config/initialization.json").read_text())
        assert initial["action_head_freezing"] == original["action_head_freezing"]
        assert initial["frozen_eagle"] == original["frozen_eagle"]
    other = "baseline" if args.arm == "memory_v1" else "memory_v1"
    peer = args.output / other / "config/initialization.json"
    while not peer.exists():
        time.sleep(2)
    paired = json.loads(peer.read_text())
    if not state:
        assert initial["action_head_sha256"] == paired["action_head_sha256"]
    assert initial["action_head_freezing"] == paired["action_head_freezing"]
    assert initial["frozen_eagle"] and paired["frozen_eagle"]
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.learning_rate, weight_decay=.01, foreach=False)
    best, stale, epoch, position = float("inf"), 0, 0, 0
    if state:
        optimizer.load_state_dict(state["optimizer"])
        restore_memory_runtime(model, state["memory_runtime"], "cuda")
        epoch, position = state["epoch"], state["position"]
        best = json.loads((root / "checkpoints/best.json").read_text())["validation_loss"]
        stale = json.loads((root / f"metrics/round-{args.resume_step:06d}.json").read_text())["stale_rounds"]
        steps = {int(v["step"].item()) for v in optimizer.state.values() if "step" in v}
        assert steps == {args.resume_step}
        report = {"step": args.resume_step, "epoch": epoch, "position": position,
                  "optimizer_steps": sorted(steps), "checkpoint_interval": args.checkpoint_interval,
                  "memory_episodes": len(model.memory.cognitive.bank) if model.memory else 0,
                  "memory_last_written": dict(model.memory.cognitive.last_written) if model.memory else {},
                  "action_head_sha256": initial["action_head_sha256"], "pid": os.getpid()}
        atomic_json(root / f"config/resume-{args.resume_step:06d}.json", report)
        print(json.dumps({"resumed": report}), flush=True)
        del state
    order = train.order(args.seed+epoch)
    for step in range(args.resume_step+1, args.steps+1):
        if position == len(order):
            epoch, position = epoch+1, 0
            order = train.order(args.seed+epoch)
            if model.memory:
                assert not model.memory.cognitive.bank
        model.train()
        model.backbone.eval()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        tick = time.monotonic()
        seq = cache_sequence(model, processor, train, order[position], args.microbatch)
        loss, _, _ = fused_window(model, seq, args.seed+1000*(step-1), backward=True,
                                  microbatch=args.microbatch)
        gradients = gradient_norms(model) if model.memory else {}
        norm = torch.nn.utils.clip_grad_norm_(params, 1.)
        assert torch.isfinite(norm)
        optimizer.step()
        torch.cuda.synchronize()
        seconds = time.monotonic()-tick
        row = {"kind": "train", "arm": args.arm, "step": step, "loss": loss,
               "episode": seq["episode"], "window": seq["window"], "epoch": epoch,
               "frame_start": seq["frame_indices"][0], "episode_start": seq["episode_start"],
               "episode_end": seq["episode_end"], "seconds": seconds,
               "decisions_per_second_end_to_end": 32/seconds,
               "peak_allocated_gib": torch.cuda.max_memory_allocated()/2**30,
               "peak_reserved_gib": torch.cuda.max_memory_reserved()/2**30,
               "gradient_norm": float(norm), "memory_gradients": gradients}
        append_record(root / "metrics/metrics.jsonl", row)
        print(json.dumps({k: v for k, v in row.items() if k != "memory_gradients"}), flush=True)
        position += 1
        atomic_json(root / "status.json", {"status": "training", "step": step,
                    "episode": seq["episode"], "pid": os.getpid(), "last_step_seconds": seconds})
        if step % args.eval_interval == 0 or step == args.steps:
            optimizer.zero_grad(set_to_none=True)
            atomic_json(root / "status.json", {"status": "validating", "step": step, "pid": os.getpid()})
            evaluation = validate(model, processor, train, validation, args, root, step)
            periodic = step % args.checkpoint_interval == 0 or step == args.steps
            checkpoint = save_checkpoint(model, processor, optimizer, root, step, epoch, position) if periodic else None
            # Keep the absolute minimum checkpoint; patience uses a 0.1% relative threshold.
            if evaluation["validation_loss"] < best:
                if checkpoint is None:
                    checkpoint = root / "checkpoints/best"
                    save_model(model, processor, checkpoint)
                atomic_json(root / "checkpoints/best.json", {"step": step, "path": str(checkpoint),
                            "validation_loss": evaluation["validation_loss"]})
            improved = evaluation["validation_loss"] < best * (1-args.min_relative_improvement)
            stale = 0 if improved else stale+1
            best = min(best, evaluation["validation_loss"])
            evaluation.update(stale_rounds=stale, checkpoint=str(checkpoint) if checkpoint else None,
                              periodic_checkpoint=periodic, best_loss=best)
            atomic_json(root / f"metrics/round-{step:06d}.json", evaluation)
            atomic_json(root / "status.json", {"status": "paired_validation_barrier", "step": step,
                                               "pid": os.getpid()})
            decision = args.output / f"metrics/decision-{step:06d}.json"
            while not decision.exists():
                time.sleep(2)
            if json.loads(decision.read_text())["stop"]:
                if not periodic:
                    save_checkpoint(model, processor, optimizer, root, step, epoch, position)
                break
    atomic_json(root / "status.json", {"status": "completed", "step": step,
                "best": json.loads((root / "checkpoints/best.json").read_text())})


def check_continuation(args):
    """One real 96-decision check, including boundaries 32/64 and another Episode."""
    args.arm = "memory_v1"
    processor, train, _, model = initialize(args)
    eid = sorted(train.by_episode)[0]
    sequences = [cache_sequence(model, processor, train, i, args.microbatch)
                 for i in train.by_episode[eid][:3]]
    features = {k: torch.cat([s["features"][k] for s in sequences]) for k in sequences[0]["features"]}
    ids = torch.cat([s["input_ids"] for s in sequences])
    adapter, key = model.memory, "long-sequence-check"
    all_outputs = []
    boundary_state = None
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for mode in ("stream", "train_sequence"):
            adapter.reset()
            outputs = []
            stride = 1 if mode == "stream" else args.microbatch
            for start in range(0, 96, stride):
                end = min(start+stride, 96)
                if start in (32, 64):
                    assert adapter.cognitive.last_written[key] == start-1
                    assert adapter.cognitive.merge_count[key] == start-16
                    if mode == "train_sequence" and start == 64:
                        boundary_state = [(list(b.bank[key]), b.last_written[key], b.merge_count[key])
                                          for b in (adapter.perceptual, adapter.cognitive)]
                context = {"mode": mode, "sequence_start": start == 0, "sequence_end": False,
                    "episode_keys": [key]*(end-start), "timesteps": list(range(start, end))}
                out = adapter(slice_features(features, start, end), ids[start:end].cuda(), context)
                outputs.append(out["backbone_features"].cpu())
                if mode == "train_sequence" and end in (32, 64):
                    before = list(adapter.cognitive.bank[key])
                    adapter(slice_features(features, 0, 1), ids[:1].cuda(),
                        {"mode": "train_sequence", "sequence_start": True, "sequence_end": True,
                         "episode_keys": ["other-episode"], "timesteps": [0]})
                    assert all(t == u and x is y for (t, x), (u, y) in zip(before, adapter.cognitive.bank[key]))
                for b in (adapter.perceptual, adapter.cognitive):
                    assert all(not f.requires_grad and f.grad_fn is None for _, f in b.bank[key])
            all_outputs.append(torch.cat(outputs))
            assert adapter.cognitive.merge_count[key] == 80
        torch.testing.assert_close(*all_outputs, rtol=0, atol=0)
    # Backpropagate the first genuine observation after the second window.
    for b, (history, last, merges) in zip((adapter.perceptual, adapter.cognitive), boundary_state):
        b.bank[key], b.last_written[key], b.merge_count[key] = history, last, merges
    model.train()
    model.backbone.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        fused = adapter(slice_features(features, 64, 65), ids[64:65].cuda(),
            {"mode": "train_sequence", "sequence_start": False, "sequence_end": False,
             "episode_keys": [key], "timesteps": [64]})
        delta = float((fused["backbone_features"]-features["backbone_features"][64:65].cuda()).abs().mean())
        loss = model.action_head(fused, slice_features(sequences[-1]["actions"], 0, 1))["loss"]
    loss.backward()
    gradients = gradient_norms(model)
    assert delta > 0
    result = {"passed": True, "real_episode": eid, "decisions": 96, "window": 32,
              "training_stream_max_abs": float((all_outputs[0]-all_outputs[1]).abs().max()),
              "merges_after_96_writes": 80, "detached_history": True,
              "interleaved_episode_reset_isolated": True, "current_loss": float(loss),
              "history_feature_delta": delta, "memory_gradients": gradients}
    atomic_json(args.output / "diagnostics/long_sequence_check.json", result)
    print(json.dumps(result), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "checkpoint", "output"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--arm", choices=("baseline", "memory_v1"), default="memory_v1")
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--eval-interval", type=int, default=500)
    p.add_argument("--checkpoint-interval", type=int, default=1000)
    p.add_argument("--resume-step", type=int, default=0)
    p.add_argument("--microbatch", type=int, default=4)
    p.add_argument("--learning-rate", type=float, default=1e-5)
    p.add_argument("--min-relative-improvement", type=float, default=.001)
    args = p.parse_args()
    assert args.checkpoint_interval > 0 and args.checkpoint_interval % args.eval_interval == 0
    if args.check_only:
        check_continuation(args)
    else:
        train_worker(args)


if __name__ == "__main__":
    main()
