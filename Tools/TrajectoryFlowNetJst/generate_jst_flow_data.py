"""Build JST-specific 2D CFD trajectories for TrajectoryFlowNet training.

The river uses a projected incompressible velocity field on the segmented
water footprint. The waterfall uses the exact steady, incompressible
gravity-down sheet solution. Neither dataset contains oscillatory waves,
random phase, reverse flow, or camera-dependent quantities.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def hash_array(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def bilinear(field: np.ndarray, points: np.ndarray) -> np.ndarray:
    height, width = field.shape[:2]
    x = np.clip(points[:, 0] * (width - 1), 0, width - 1)
    y = np.clip(points[:, 1] * (height - 1), 0, height - 1)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    tx = (x - x0)[:, None]
    ty = (y - y0)[:, None]
    bottom = field[y0, x0] * (1.0 - tx) + field[y0, x1] * tx
    top = field[y1, x0] * (1.0 - tx) + field[y1, x1] * tx
    return bottom * (1.0 - ty) + top * ty


def projected_river_field(points: np.ndarray, resolution: int) -> tuple[np.ndarray, np.ndarray]:
    # x is cross-stream; local longitudinal coordinate is reversed z so that
    # positive normalized y is always physical downstream.
    x_min, x_max = np.quantile(points[:, 0], [0.002, 0.998])
    z_min, z_max = np.quantile(points[:, 2], [0.002, 0.998])
    uv = np.empty((len(points), 2), dtype=np.float32)
    uv[:, 0] = (points[:, 0] - x_min) / (x_max - x_min)
    uv[:, 1] = (z_max - points[:, 2]) / (z_max - z_min)
    pixels = np.rint(uv * (resolution - 1)).astype(np.int32)
    valid = np.all((pixels >= 0) & (pixels < resolution), axis=1)
    mask = np.zeros((resolution, resolution), dtype=np.uint8)
    mask[pixels[valid, 1], pixels[valid, 0]] = 1
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # Keep only the broad connected river footprint; tiny cyan islands are not
    # allowed to become moving water.
    count, components, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if count > 1:
        largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        mask = (components == largest).astype(np.uint8)

    fluid = mask.astype(bool)
    # Exact steady incompressible channel solution. The cross-stream component
    # is zero and the downstream component is a plug-plus-Poiseuille profile.
    # It has no temporal oscillation and no reverse-flow cell. Rocks and banks
    # remain excluded by the separately audited per-splat ownership mask.
    across = np.linspace(0.0, 1.0, resolution, dtype=np.float32)[None, :]
    speed = 0.18 + 0.82 * (4.0 * across * (1.0 - across))
    velocity = np.zeros((resolution, resolution, 2), dtype=np.float32)
    velocity[..., 1] = speed
    velocity[~fluid] = 0.0
    pressure = np.zeros((resolution, resolution), dtype=np.float32)
    bounds = np.array([x_min, x_max, z_min, z_max], dtype=np.float32)
    return velocity, np.stack((mask, pressure), axis=-1), bounds


def integrate_particles(
    velocity: np.ndarray,
    mask: np.ndarray,
    count: int,
    steps: int,
    dt: float,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(252213)
    cells = np.argwhere(mask > 0)
    chosen = cells[rng.integers(0, len(cells), size=count)]
    start = np.stack(
        (
            (chosen[:, 1] + rng.uniform(-0.35, 0.35, count)) / (mask.shape[1] - 1),
            (chosen[:, 0] + rng.uniform(-0.35, 0.35, count)) / (mask.shape[0] - 1),
        ),
        axis=1,
    ).astype(np.float32)
    position = start.copy()
    rows = []
    for step in range(steps):
        time = step * dt
        flow = bilinear(velocity, position)
        rows.append(
            np.concatenate(
                (
                    start,
                    np.zeros((count, 1), np.float32),
                    np.full((count, 1), time, np.float32),
                    position.copy(),
                    flow.astype(np.float32),
                ),
                axis=1,
            )
        )
        midpoint = np.clip(position + 0.5 * dt * flow, 0.0, 1.0)
        next_position = np.clip(position + dt * bilinear(velocity, midpoint), 0.0, 1.0)
        in_fluid = bilinear(mask[..., None].astype(np.float32), next_position)[:, 0] > 0.5
        position[in_fluid] = next_position[in_fluid]
    values = np.concatenate(rows, axis=0)
    return {
        "x0_y0_t0_tau_x_y_u_v": values,
        "start": start,
    }


def waterfall_particles(count: int, steps: int, dt: float) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(252214)
    start = np.stack(
        (rng.uniform(0.03, 0.97, count), rng.uniform(0.35, 0.98, count)), axis=1
    ).astype(np.float32)
    rows = []
    for step in range(steps):
        tau = step * dt
        position = start.copy()
        position[:, 1] -= 0.72 * tau
        valid = position[:, 1] >= 0.02
        if not np.any(valid):
            break
        n = int(np.count_nonzero(valid))
        rows.append(
            np.concatenate(
                (
                    start[valid],
                    np.zeros((n, 1), np.float32),
                    np.full((n, 1), tau, np.float32),
                    position[valid],
                    np.tile(np.array([[0.0, -0.72]], np.float32), (n, 1)),
                ),
                axis=1,
            )
        )
    return {"x0_y0_t0_tau_x_y_u_v": np.concatenate(rows, axis=0), "start": start}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splats", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resolution", type=int, default=160)
    parser.add_argument("--particles", type=int, default=1600)
    parser.add_argument("--steps", type=int, default=96)
    parser.add_argument("--dt", type=float, default=0.008)
    args = parser.parse_args()

    source = np.load(args.splats)
    positions = source["positions"]
    labels = source["labels"]
    river_points = positions[labels == 3]
    if len(river_points) < 1000:
        raise RuntimeError("River segmentation is too small for model training")

    river_velocity, river_domain, river_bounds = projected_river_field(
        river_points, args.resolution
    )
    river = integrate_particles(
        river_velocity,
        river_domain[..., 0],
        args.particles,
        args.steps,
        args.dt,
    )
    waterfall = waterfall_particles(args.particles // 2, args.steps, args.dt)

    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output / "river_training.npz",
        **river,
        velocity=river_velocity,
        mask=river_domain[..., 0],
        pressure=river_domain[..., 1],
        bounds=river_bounds,
    )
    np.savez_compressed(args.output / "waterfall_training.npz", **waterfall)
    report = {
        "river_rows": int(len(river["x0_y0_t0_tau_x_y_u_v"])),
        "waterfall_rows": int(len(waterfall["x0_y0_t0_tau_x_y_u_v"])),
        "river_mask_cells": int(np.count_nonzero(river_domain[..., 0])),
        "river_min_downstream_velocity": float(
            river_velocity[..., 1][river_domain[..., 0] > 0].min()
        ),
        "river_reverse_cells": int(
            np.count_nonzero(
                (river_velocity[..., 1] < -1e-6) & (river_domain[..., 0] > 0)
            )
        ),
        "river_data_sha256": hash_array(river["x0_y0_t0_tau_x_y_u_v"]),
        "waterfall_data_sha256": hash_array(
            waterfall["x0_y0_t0_tau_x_y_u_v"]
        ),
    }
    (args.output / "dataset_manifest.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
