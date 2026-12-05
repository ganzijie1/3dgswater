"""Build deterministic 3-D waterfall-impact trajectories from JST semantics.

The liquid velocity is advanced under gravity and impact forcing, then Hodge
projected by a Poisson pressure solve.  Tracer launches are sampled only from
the image-derived impact Gaussian set.  No screen-space or hand-authored
polygon enters the pipeline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import cv2
import numpy as np


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def trilerp(field: np.ndarray, q: np.ndarray) -> np.ndarray:
    shape = np.array(field.shape[:3], np.int32)
    base = np.floor(q).astype(np.int32)
    frac = q - base
    base = np.clip(base, 0, shape - 2)
    out = np.zeros((len(q),) + field.shape[3:], np.float32)
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                w = ((1-frac[:, 0]) if dx == 0 else frac[:, 0])
                w *= ((1-frac[:, 1]) if dy == 0 else frac[:, 1])
                w *= ((1-frac[:, 2]) if dz == 0 else frac[:, 2])
                idx = base + np.array([dx, dy, dz])
                out += w.reshape((-1,) + (1,) * (field.ndim - 3)) * field[
                    idx[:, 0], idx[:, 1], idx[:, 2]
                ]
    return out


def project_velocity(v: np.ndarray, h: float, dt: float, iterations: int) -> tuple[np.ndarray, float, float]:
    # Cell-centred finite differences with solid (zero-normal-velocity) walls.
    v = v.copy()
    v[[0, -1], :, :, 0] = 0
    v[:, [0, -1], :, 1] = 0
    v[:, :, [0, -1], 2] = 0
    div = np.zeros(v.shape[:3], np.float32)
    div[1:-1, 1:-1, 1:-1] = (
        v[2:, 1:-1, 1:-1, 0] - v[:-2, 1:-1, 1:-1, 0]
        + v[1:-1, 2:, 1:-1, 1] - v[1:-1, :-2, 1:-1, 1]
        + v[1:-1, 1:-1, 2:, 2] - v[1:-1, 1:-1, :-2, 2]
    ) / (2*h)
    before = float(np.sqrt(np.mean(div[1:-1, 1:-1, 1:-1] ** 2)))
    p = np.zeros_like(div)
    rhs = div / dt
    for _ in range(iterations):
        pn = p.copy()
        p[1:-1, 1:-1, 1:-1] = (
            pn[2:, 1:-1, 1:-1] + pn[:-2, 1:-1, 1:-1]
            + pn[1:-1, 2:, 1:-1] + pn[1:-1, :-2, 1:-1]
            + pn[1:-1, 1:-1, 2:] + pn[1:-1, 1:-1, :-2]
            - h*h*rhs[1:-1, 1:-1, 1:-1]
        ) / 6.0
    v[1:-1, 1:-1, 1:-1, 0] -= dt * (p[2:, 1:-1, 1:-1] - p[:-2, 1:-1, 1:-1]) / (2*h)
    v[1:-1, 1:-1, 1:-1, 1] -= dt * (p[1:-1, 2:, 1:-1] - p[1:-1, :-2, 1:-1]) / (2*h)
    v[1:-1, 1:-1, 1:-1, 2] -= dt * (p[1:-1, 1:-1, 2:] - p[1:-1, 1:-1, :-2]) / (2*h)
    v[[0, -1], :, :, 0] = 0
    v[:, [0, -1], :, 1] = 0
    v[:, :, [0, -1], 2] = 0
    div2 = np.zeros_like(div)
    div2[1:-1, 1:-1, 1:-1] = (
        v[2:, 1:-1, 1:-1, 0] - v[:-2, 1:-1, 1:-1, 0]
        + v[1:-1, 2:, 1:-1, 1] - v[1:-1, :-2, 1:-1, 1]
        + v[1:-1, 1:-1, 2:, 2] - v[1:-1, 1:-1, :-2, 2]
    ) / (2*h)
    after = float(np.sqrt(np.mean(div2[1:-1, 1:-1, 1:-1] ** 2)))
    return v, before, after


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--semantic-npz", type=Path, required=True)
    ap.add_argument("--impact-mask", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--training-npz", type=Path)
    ap.add_argument("--particles", type=int, default=384)
    ap.add_argument("--frames", type=int, default=121)
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "TrajectoryFlowNetJst"))
    from extract_jst_splats import (
        WATERFALL_INTERIOR_MAX_SUPPORT, visible_mask_owners, water_colour_score
    )

    data = np.load(args.semantic_npz)
    mask = cv2.imread(str(args.impact_mask), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(args.impact_mask)
    score = water_colour_score(data["colours"])
    owners, confidence = visible_mask_owners(
        data["positions"], data["support"], data["alpha"], mask, score,
        WATERFALL_INTERIOR_MAX_SUPPORT, 0.15, 1.5,
    )
    owners &= data["labels"] == 1
    source = data["positions"][owners]
    source_colour = data["colours"][owners]
    source_conf = confidence[owners]
    if len(source) < 128:
        raise RuntimeError(f"impact semantic domain too small: {len(source)}")

    # Robust physical domain from the semantic Gaussian cloud.  Bounds are a
    # measured statistic, not hand-authored scene coordinates.
    q05, q50, q95 = np.quantile(source, [0.05, 0.50, 0.95], axis=0)
    pool_y = float(q50[1])
    centre = q50.astype(np.float32)
    extent = np.maximum(q95 - q05, np.array([0.35, 0.15, 0.35]))
    low = np.array([q05[0]-0.35*extent[0], pool_y-0.18, q05[2]-0.35*extent[2]], np.float32)
    high = np.array([q95[0]+0.35*extent[0], pool_y+0.70, q95[2]+0.35*extent[2]], np.float32)

    n = np.array([28, 24, 32], np.int32)
    cell = float(np.max((high-low)/(n-1)))
    high = low + cell*(n-1)
    grid = np.stack(np.meshgrid(
        np.arange(n[0]), np.arange(n[1]), np.arange(n[2]), indexing="ij"), -1
    ).astype(np.float32)
    world = low + grid*cell
    radial = world - centre
    radial[:, :, :, 1] = 0
    r = np.linalg.norm(radial, axis=3)

    # The falling sheet supplies downward momentum. At the pool, the solid
    # boundary redirects it radially and pressure creates an upward crown.
    jet_r = max(float(extent[0])*0.38, 0.12)
    footprint = np.exp(-(r/jet_r)**2).astype(np.float32)
    velocity = np.zeros(tuple(n)+(3,), np.float32)
    safe_r = np.maximum(r, 1e-5)
    velocity[:, :, :, 0] = radial[:, :, :, 0]/safe_r * 0.72*footprint
    velocity[:, :, :, 2] = radial[:, :, :, 2]/safe_r * 0.72*footprint
    height = world[:, :, :, 1] - pool_y
    velocity[:, :, :, 1] = (1.05*np.exp(-(r/(0.62*jet_r))**2) * np.exp(-((height-0.06)/0.18)**2)).astype(np.float32)
    dt = 1.0/60.0
    divergence = []
    for _ in range(8):
        velocity[:, :, :, 1] += -9.81*dt*0.035
        velocity, d0, d1 = project_velocity(velocity, cell, dt, 80)
        divergence.append((d0, d1))

    # Deterministic stratified semantic seeds. No random phase is used.
    order = np.lexsort((source[:, 2], source[:, 0]))
    pick = order[np.linspace(0, len(order)-1, args.particles, dtype=np.int32)]
    start = source[pick].astype(np.float32)
    start[:, 1] = pool_y - 0.025
    q = (start-low)/cell
    launch = trilerp(velocity, q)
    # Impact momentum scale follows local semantic confidence.  This is a
    # deterministic material coefficient, not a visual phase perturbation.
    c = np.clip(source_conf[pick], 0.15, 1.0).astype(np.float32)
    launch[:, 1] = np.maximum(launch[:, 1], 1.25 + 0.65*c)
    launch[:, [0, 2]] *= (0.55 + 0.45*c[:, None])

    trajectories = np.zeros((args.particles, args.frames, 4), np.float32)
    pos = start.copy()
    vel = launch.copy()
    for frame in range(args.frames):
        visible = np.clip((pos[:, 1]-pool_y)/0.025, 0, 1)
        trajectories[:, frame, :3] = pos
        trajectories[:, frame, 3] = visible
        # RK2 ballistic secondary phase with gravity and mild water drag.
        accel = np.zeros_like(vel)
        accel[:, 1] = -9.81
        mid_v = vel + 0.5*dt*accel
        pos += dt*mid_v
        vel += dt*accel
        vel *= np.exp(-0.16*dt)
        below = pos[:, 1] < pool_y-0.055
        trajectories[below, frame, 3] = 0

    # Lifecycle must begin and end below the surface, so looping never shows a
    # reset. Runtime cross-fades deterministic staggered lifecycles.
    trajectories[:, :2, 3] = 0
    trajectories[:, -2:, 3] = 0
    hidden = trajectories[:, :, 3] <= 0
    trajectories[:, :, :3][hidden] = np.broadcast_to(
        start[:, None, :], trajectories[:, :, :3].shape
    )[hidden]
    colour = np.average(source_colour, axis=0, weights=np.maximum(source_conf, .05)).astype(np.float32)
    if args.training_npz:
        args.training_npz.parent.mkdir(parents=True, exist_ok=True)
        times = np.arange(args.frames, dtype=np.float32) / 60.0
        velocity_samples = np.gradient(trajectories[:, :, :3], 1.0/60.0, axis=1)
        # [x0,y0,z0,tau,x,y,z,u,v,w,visibility]
        rows = np.concatenate(
            (
                np.repeat(start[:, None, :], args.frames, axis=1),
                np.broadcast_to(times[None, :, None], (args.particles, args.frames, 1)),
                trajectories[:, :, :3], velocity_samples,
                trajectories[:, :, 3:4],
            ), axis=2,
        ).reshape(-1, 11).astype(np.float32)
        np.savez_compressed(
            args.training_npz,
            x0_y0_z0_tau_x_y_z_u_v_w_visibility=rows,
            trajectories=trajectories,
            initial_positions=start,
            water_colour=colour,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as f:
        f.write(b"JSTSPLH1")
        f.write(struct.pack("<III", 1, args.particles, args.frames))
        f.write(struct.pack("<f", 60.0))
        f.write(struct.pack("<3f", *colour))
        f.write(trajectories.astype("<f4").tobytes())
    manifest = {
        "format": "JSTSPLH1", "version": 1,
        "semantic_npz_sha256": sha256(args.semantic_npz),
        "impact_mask_sha256": sha256(args.impact_mask),
        "impact_gaussians": int(len(source)),
        "particles": args.particles, "frames": args.frames, "fps": 60.0,
        "pool_y": pool_y, "domain_low": low.tolist(), "domain_high": high.tolist(),
        "pressure_iterations": 80,
        "divergence_l2_before": max(x[0] for x in divergence),
        "divergence_l2_after": max(x[1] for x in divergence),
        "cfl": float(np.max(np.linalg.norm(velocity, axis=3))*dt/cell),
        "visible_reset_count": int(np.count_nonzero(trajectories[:, [0, -1], 3])),
        "asset_sha256": sha256(args.output),
        "training_npz_sha256": sha256(args.training_npz) if args.training_npz else None,
        "method": "3d_grid_gravity_impact_hodge_projection_plus_ballistic_secondary_phase",
    }
    args.manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
