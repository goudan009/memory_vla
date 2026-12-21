"""Reusable numerical checks for Task40 output-space gradient diagnostics.

This is a small calculation layer, not a model loader and not evidence about a
checkpoint. A caller with the verified native model/loss closures can use
directional_check() for 02B and conflict_metrics() for 03. --self-test checks
only the numerical machinery on a closed-form CPU example.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Callable

import torch


def directional_check(
    objective: Callable[[torch.Tensor], torch.Tensor],
    point: torch.Tensor,
    direction: torch.Tensor,
    epsilons=(1e-2, 3e-3, 1e-3, 3e-4),
):
    """Compare autograd directional derivative with symmetric differences."""
    if point.shape != direction.shape or not point.is_floating_point():
        raise ValueError("point/direction must be shape-matched floating tensors")
    if not torch.isfinite(point).all() or not torch.isfinite(direction).all():
        raise ValueError("point and direction must be finite")
    norm = direction.norm()
    if not torch.isfinite(norm) or norm <= 0:
        raise ValueError("direction must be nonzero")
    x = point.detach().clone().requires_grad_(True)
    y = objective(x)
    if y.numel() != 1 or not torch.isfinite(y).all():
        raise ValueError("objective must return one finite scalar")
    grad, = torch.autograd.grad(y, x)
    unit = direction / norm
    autodiff = float((grad * unit).sum().detach())
    rows = []
    for eps in epsilons:
        if not math.isfinite(float(eps)) or eps <= 0:
            raise ValueError("epsilons must be positive finite values")
        with torch.no_grad():
            plus = objective(point + eps * unit)
            minus = objective(point - eps * unit)
        if plus.numel() != 1 or minus.numel() != 1 or not torch.isfinite(plus + minus):
            raise ValueError("finite-difference objective became invalid")
        numeric = float(((plus - minus) / (2 * eps)).item())
        denom = max(abs(autodiff), abs(numeric), 1e-12)
        rows.append({"epsilon": float(eps), "autodiff": autodiff,
                     "central_difference": numeric,
                     "relative_error": abs(autodiff - numeric) / denom})
    return rows


def conflict_metrics(g_fm: torch.Tensor, g_fk: torch.Tensor, g_margin: torch.Tensor):
    """Output-space gradient alignment and requested projection/conflict rates."""
    grads = (g_fm, g_fk, g_margin)
    if any(g.shape != g_fm.shape or not g.is_floating_point() or not torch.isfinite(g).all()
           for g in grads):
        raise ValueError("gradients must be finite, floating, and shape matched")
    f, k, m = (g.detach().double().reshape(-1) for g in grads)
    f2 = float(torch.dot(f, f))
    result = {"fm_norm": math.sqrt(f2), "fk_norm": float(k.norm()),
              "margin_norm": float(m.norm()), "zero_fm_gradient": f2 <= 1e-24}
    pairs = {"fm_fk": (f, k), "fm_margin": (f, m), "fk_margin": (k, m)}
    for name, (a, b) in pairs.items():
        an, bn = float(a.norm()), float(b.norm())
        dot = float(torch.dot(a, b))
        result[name + "_cosine"] = dot / (an * bn) if an > 0 and bn > 0 else None
        result[name + "_negative_inner_product"] = dot < 0 if an > 0 and bn > 0 else None
    result["projection_minus_fm_dot_margin_over_fm_norm2"] = (
        -float(torch.dot(f, m)) / f2 if f2 > 1e-24 else None)
    combined = f + k + m
    result["fm_dot_combined_negative"] = (
        float(torch.dot(f, combined)) < 0 if f2 > 1e-24 else None)
    result["combined_norm"] = float(combined.norm())
    return result


def probe_native_output_losses(prediction: torch.Tensor, direction: torch.Tensor,
                               loss_closures: dict[str, Callable[[torch.Tensor], torch.Tensor]]):
    """Probe native scalar losses against perturbations of the first H x 23 output.

    Each closure must capture the *same* real window, noisy action, time,
    decoder/geometry and explicit LP indices on every call. It should compute
    one scalar using the native FM, FK, LP, or joint implementation.
    """
    if tuple(prediction.shape) != (8, 23) or direction.shape != prediction.shape:
        raise ValueError("prediction/direction must be the 8x23 Task40 model-output prefix")
    if not loss_closures:
        raise ValueError("provide at least one native loss closure")
    return {name: directional_check(fn, prediction, direction)
            for name, fn in loss_closures.items()}


def output_gradients(prediction: torch.Tensor,
                     loss_closures: dict[str, Callable[[torch.Tensor], torch.Tensor]]):
    """Get per-loss gradients w.r.t. the same Hx23 model-output tensor."""
    if tuple(prediction.shape) != (8, 23):
        raise ValueError("prediction must be the 8x23 Task40 model-output prefix")
    output = {}
    for name, fn in loss_closures.items():
        point = prediction.detach().clone().requires_grad_(True)
        value = fn(point)
        if value.numel() != 1 or not torch.isfinite(value).all():
            raise ValueError(f"{name} loss must be one finite scalar")
        grad, = torch.autograd.grad(value, point)
        output[name] = grad.detach()
    if not {"fm", "fk", "margin"}.issubset(output):
        raise ValueError("03 requires separately named fm, fk, and margin losses")
    return output


def _self_test():
    x = torch.tensor([0.7, -1.2, 2.0], dtype=torch.float64)
    d = torch.tensor([1.0, 2.0, -1.0], dtype=torch.float64)
    A = torch.tensor([[2.0, .2, 0.0], [.2, 3.0, .1], [0.0, .1, 1.0]], dtype=x.dtype)
    q = directional_check(lambda z: .5 * z @ A @ z, x, d)
    assert max(row["relative_error"] for row in q) < 1e-8
    c = conflict_metrics(torch.tensor([1., 0.]), torch.tensor([0., 1.]),
                         torch.tensor([-0.5, 0.]))
    assert c["fm_norm"] == 1.0 and c["fm_margin_cosine"] == -1.0
    assert c["projection_minus_fm_dot_margin_over_fm_norm2"] == .5
    p = torch.zeros((8, 23), dtype=torch.float64)
    checks = probe_native_output_losses(p, torch.ones_like(p),
        {"joint": lambda z: .5 * (z * z).sum()})
    assert all(row["relative_error"] == 0 for row in checks["joint"])
    return {"scope": "math-only closed-form CPU self-test; no Task40 data/model",
            "finite_difference": q, "gradient_metrics": c,
            "optimizer_updates": 0, "gpu_used": False}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.self_test:
        parser.error("this module requires an importing model adapter; use --self-test for math validation")
    result = _self_test()
    rendered = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
