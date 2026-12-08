"""Fit the JST local velocity field with the official Gaussian Fluids basis.

The semantic/depth-derived source and solid mask remain authoritative.  This
script replaces only the coarse velocity samples with samples from a learned
continuous Gaussian field and appends the fitted basis for audit/runtime use.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np


V1_MAGIC = b"JSTWMF1\0"
V2_MAGIC = b"JSTWMF2\0"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_v1(path: Path) -> dict[str, object]:
    payload = path.read_bytes()
    if payload[:8] != V1_MAGIC:
        raise RuntimeError("input is not JSTWMF1")
    version, nx, ny, nz, _ = struct.unpack_from("<5I", payload, 8)
    if version != 1:
        raise RuntimeError(f"unsupported input version {version}")
    low = np.asarray(struct.unpack_from("<3f", payload, 28), np.float32)
    high = np.asarray(struct.unpack_from("<3f", payload, 40), np.float32)
    pool_y, cell_diag = struct.unpack_from("<2f", payload, 52)
    count = nx * ny * nz
    offset = 60
    fluid = np.frombuffer(payload, np.uint8, count, offset).copy().reshape(nx, ny, nz)
    offset += count
    source = np.frombuffer(payload, "<f4", count, offset).copy().reshape(nx, ny, nz)
    offset += 4 * count
    velocity = np.frombuffer(payload, "<f4", 3 * count, offset).copy().reshape(nx, ny, nz, 3)
    offset += 12 * count
    potential = np.frombuffer(payload, "<f4", count, offset).copy().reshape(nx, ny, nz)
    offset += 4 * count
    solid_distance = np.frombuffer(payload, "<f4", count, offset).copy().reshape(nx, ny, nz)
    if offset + 4 * count != len(payload):
        raise RuntimeError("JSTWMF1 byte length mismatch")
    return {
        "shape": (nx, ny, nz), "low": low, "high": high,
        "pool_y": pool_y, "cell_diag": cell_diag, "fluid": fluid,
        "source": source, "velocity": velocity, "potential": potential,
        "solid_distance": solid_distance,
    }


def divergence_l2(velocity: np.ndarray, fluid: np.ndarray, spacing: np.ndarray) -> float:
    div = np.zeros(fluid.shape, np.float32)
    div[1:-1, 1:-1, 1:-1] = (
        (velocity[2:, 1:-1, 1:-1, 0] - velocity[:-2, 1:-1, 1:-1, 0]) / (2 * spacing[0])
        + (velocity[1:-1, 2:, 1:-1, 1] - velocity[1:-1, :-2, 1:-1, 1]) / (2 * spacing[1])
        + (velocity[1:-1, 1:-1, 2:, 2] - velocity[1:-1, 1:-1, :-2, 2]) / (2 * spacing[2])
    )
    core = fluid.astype(bool).copy()
    core[[0, -1], :, :] = False
    core[:, [0, -1], :] = False
    core[:, :, [0, -1]] = False
    return float(np.sqrt(np.mean(np.square(div[core])))) if np.any(core) else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--official-repository", type=Path, required=True)
    parser.add_argument("--official-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--epochs", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--maximum-gaussians", type=int, default=4096)
    args = parser.parse_args()

    field = read_v1(args.input)
    input_manifest = json.loads(args.input_manifest.read_text(encoding="utf-8"))
    if input_manifest.get("output_sha256") != sha256(args.input):
        raise RuntimeError("input field manifest hash mismatch")
    shape = np.asarray(field["shape"], np.int32)
    low = np.asarray(field["low"], np.float32)
    high = np.asarray(field["high"], np.float32)
    fluid = np.asarray(field["fluid"], np.uint8)
    target_velocity = np.asarray(field["velocity"], np.float32)
    spacing = (high - low) / (shape - 1)
    indices = np.stack(np.meshgrid(*(np.arange(v) for v in shape), indexing="ij"), -1)
    points = (low + indices * spacing).reshape(-1, 3).astype(np.float32)
    targets = target_velocity.reshape(-1, 3)
    fluid_flat = fluid.reshape(-1).astype(bool)

    fluid_ids = np.flatnonzero(fluid_flat)
    if len(fluid_ids) < 128:
        raise RuntimeError("insufficient fluid support")
    if len(fluid_ids) > args.maximum_gaussians:
        # Deterministic farthest-in-index stratification; no random phase or
        # hand-authored spatial box is introduced.
        pick = np.linspace(0, len(fluid_ids) - 1, args.maximum_gaussians).round().astype(np.int64)
        gaussian_positions = points[fluid_ids[pick]]
    else:
        gaussian_positions = points[fluid_ids]

    official_3d = args.official_repository.resolve() / "3D"
    if not (official_3d / "GSR.py").is_file():
        raise RuntimeError("official Gaussian Fluids 3D code is missing")
    if not args.official_checkpoint.is_file():
        raise RuntimeError("official baseline checkpoint is missing")
    official_commit = subprocess_commit(args.official_repository)
    if official_commit != "1aaa0e9656d95f1d34730c12fb46f2b72df66e65":
        raise RuntimeError("official repository commit changed")

    original_argv = sys.argv[:]
    sys.argv = ["fit_jst_gaussian_velocity.py", "--device", args.device, "--dir", str(args.output.parent)]
    sys.path.insert(0, str(official_3d))
    try:
        import torch
        import torch.nn.functional as functional
        from GSR import GaussianSplatting3DFast, device
    finally:
        sys.argv = original_argv

    torch.manual_seed(42)
    model = GaussianSplatting3DFast(
        *[float(v) for v in (low[0], high[0], low[1], high[1], low[2], high[2])],
        gaussian_positions, dim=3,
    )
    model.initialize_optimizers(patience=100)
    torch_points = torch.as_tensor(points, dtype=torch.float32, device=device)
    torch_targets = torch.as_tensor(targets, dtype=torch.float32, device=device)
    sample_weights = torch.as_tensor(np.where(fluid_flat, 1.0, 0.35), dtype=torch.float32, device=device)

    history: list[dict[str, float]] = []
    generator = torch.Generator(device=device).manual_seed(42)
    for epoch in range(args.epochs):
        chosen = torch.randint(0, len(points), (args.batch_size,), generator=generator, device=device)
        x = torch_points[chosen]
        reference = torch_targets[chosen]
        predicted, gradient = model.get_losses(x, ref_val=reference, weight_val=1.0, weight_div=0.02)
        weights = sample_weights[chosen, None]
        value_loss = (weights * torch.abs(predicted - reference)).mean()
        divergence = gradient.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        divergence_loss = torch.mean(torch.square(divergence))
        # Gradients for value/divergence are accumulated by the official
        # Taichi kernel. This scalar is the scheduler metric, as upstream does.
        metric = value_loss + 0.02 * divergence_loss
        model.step(metric)
        if epoch % 100 == 0 or epoch + 1 == args.epochs:
            row = {
                "epoch": epoch,
                "value_l1": float(value_loss.detach().cpu()),
                "divergence_l2": float(torch.sqrt(divergence_loss).detach().cpu()),
            }
            history.append(row)
            print(json.dumps(row), flush=True)

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(args.checkpoint))
    sampled_parts = []
    with torch.no_grad():
        for start in range(0, len(points), args.batch_size):
            sampled_parts.append(model(torch_points[start:start + args.batch_size]).cpu().numpy())
    fitted = np.concatenate(sampled_parts, axis=0).astype(np.float32)
    fitted[~fluid_flat] = 0
    fitted = fitted.reshape(tuple(shape) + (3,))

    with torch.no_grad():
        positions = model.positions.detach().cpu().numpy().astype(np.float32)
        precision = model.get_variances().detach().cpu().numpy().astype(np.float32)
        values = model.values.detach().cpu().numpy().astype(np.float32)
    if not np.isfinite(fitted).all() or not np.isfinite(precision).all():
        raise RuntimeError("non-finite Gaussian velocity output")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as handle:
        handle.write(V2_MAGIC)
        handle.write(struct.pack("<5I", 2, *shape.tolist(), len(positions)))
        handle.write(struct.pack("<3f", *low))
        handle.write(struct.pack("<3f", *high))
        handle.write(struct.pack("<2f", float(field["pool_y"]), float(field["cell_diag"])))
        handle.write(fluid.astype(np.uint8).tobytes())
        handle.write(np.asarray(field["source"], dtype="<f4").tobytes())
        handle.write(fitted.astype("<f4").tobytes())
        handle.write(np.asarray(field["potential"], dtype="<f4").tobytes())
        handle.write(np.asarray(field["solid_distance"], dtype="<f4").tobytes())
        gaussian_records = np.concatenate(
            (positions, precision.reshape(-1, 9), values), axis=1
        ).astype("<f4")
        handle.write(gaussian_records.tobytes())

    fluid_error = fitted.reshape(-1, 3)[fluid_flat] - targets[fluid_flat]
    solid_speed = np.linalg.norm(fitted.reshape(-1, 3)[~fluid_flat], axis=1)
    report = {
        "format": "JSTWMF2", "version": 2,
        "method": "official Gaussian Fluids continuous Gaussian velocity fit plus semantic/depth boundaries",
        "official_repository": "https://github.com/xjr01/Gaussian-Fluids-Code.git",
        "official_commit": official_commit,
        "official_baseline_checkpoint_sha256": sha256(args.official_checkpoint),
        "input_sha256": sha256(args.input), "output_sha256": sha256(args.output),
        "semantic_sha256": input_manifest.get("semantic_sha256"),
        "impact_mask_sha256": input_manifest.get("impact_mask_sha256"),
        "trajectoryflownet_transport_sha256": input_manifest.get("trajectoryflownet_transport_sha256"),
        "checkpoint_sha256": sha256(args.checkpoint),
        "grid": shape.tolist(), "gaussian_count": len(positions),
        "epochs": args.epochs, "batch_size": args.batch_size,
        "fluid_velocity_rmse": float(np.sqrt(np.mean(np.square(fluid_error)))),
        "maximum_solid_speed": float(solid_speed.max(initial=0.0)),
        "divergence_l2": divergence_l2(fitted, fluid, spacing),
        "source_in_solid_cells": int(np.count_nonzero(np.asarray(field["source"])[~fluid_flat.reshape(fluid.shape)])),
        "hand_authored_boundary": False,
        "visible_lagrangian_particles": False,
        "history": history,
    }
    args.manifest.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def subprocess_commit(repository: Path) -> str:
    import subprocess
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repository, text=True
    ).strip()


if __name__ == "__main__":
    main()
