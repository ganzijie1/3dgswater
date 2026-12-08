"""Build the JST local whitewater source and Eulerian mist domain.

The domain is derived from the depth-aware impact semantic projection.  The
existing TrajectoryFlowNet transport graph supplies water momentum.  Static
Gaussian support supplies a conservative solid exclusion distance.  No screen
rectangle or hand-authored world-space silhouette is used.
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
from scipy.spatial import cKDTree


MAGIC = b"JSTWMF1\0"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalized(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, np.float32)
    lo, hi = np.quantile(values, [0.02, 0.98])
    return np.clip((values - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0)


def divergence_l2(velocity: np.ndarray, h: np.ndarray, fluid: np.ndarray) -> float:
    div = np.zeros(fluid.shape, np.float32)
    div[1:-1, 1:-1, 1:-1] = (
        (velocity[2:, 1:-1, 1:-1, 0] - velocity[:-2, 1:-1, 1:-1, 0]) / (2*h[0])
        + (velocity[1:-1, 2:, 1:-1, 1] - velocity[1:-1, :-2, 1:-1, 1]) / (2*h[1])
        + (velocity[1:-1, 1:-1, 2:, 2] - velocity[1:-1, 1:-1, :-2, 2]) / (2*h[2])
    )
    interior = fluid.copy()
    interior[[0, -1], :, :] = False
    interior[:, [0, -1], :] = False
    interior[:, :, [0, -1]] = False
    return float(np.sqrt(np.mean(div[interior] ** 2))) if np.any(interior) else 0.0


def project_velocity(velocity: np.ndarray, fluid: np.ndarray, h: np.ndarray, iterations: int = 600) -> np.ndarray:
    """Cell-centred Hodge projection with closed solid/domain boundaries."""
    v = velocity.copy()
    v[~fluid] = 0
    div = np.zeros(fluid.shape, np.float32)
    div[1:-1, 1:-1, 1:-1] = (
        (v[2:, 1:-1, 1:-1, 0] - v[:-2, 1:-1, 1:-1, 0]) / (2*h[0])
        + (v[1:-1, 2:, 1:-1, 1] - v[1:-1, :-2, 1:-1, 1]) / (2*h[1])
        + (v[1:-1, 1:-1, 2:, 2] - v[1:-1, 1:-1, :-2, 2]) / (2*h[2])
    )
    p = np.zeros(fluid.shape, np.float32)
    denom = 2.0 * np.sum(1.0 / (h*h))
    for _ in range(iterations):
        old = p.copy()
        neighbours = (
            (old[2:, 1:-1, 1:-1] + old[:-2, 1:-1, 1:-1]) / (h[0]*h[0])
            + (old[1:-1, 2:, 1:-1] + old[1:-1, :-2, 1:-1]) / (h[1]*h[1])
            + (old[1:-1, 1:-1, 2:] + old[1:-1, 1:-1, :-2]) / (h[2]*h[2])
        )
        candidate = (neighbours - div[1:-1, 1:-1, 1:-1]) / denom
        core = fluid[1:-1, 1:-1, 1:-1]
        updated = p[1:-1, 1:-1, 1:-1]
        updated[core] = candidate[core]
        p[1:-1, 1:-1, 1:-1] = updated
    v[1:-1, 1:-1, 1:-1, 0] -= (p[2:, 1:-1, 1:-1] - p[:-2, 1:-1, 1:-1]) / (2*h[0])
    v[1:-1, 1:-1, 1:-1, 1] -= (p[1:-1, 2:, 1:-1] - p[1:-1, :-2, 1:-1]) / (2*h[1])
    v[1:-1, 1:-1, 1:-1, 2] -= (p[1:-1, 1:-1, 2:] - p[1:-1, 1:-1, :-2]) / (2*h[2])
    v[~fluid] = 0
    v[[0, -1], :, :] = 0
    v[:, [0, -1], :] = 0
    v[:, :, [0, -1]] = 0
    return v


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--semantic-npz", type=Path, required=True)
    parser.add_argument("--impact-mask", type=Path, required=True)
    parser.add_argument("--transport", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--static-mist-mask", type=Path)
    parser.add_argument("--grid", type=int, nargs=3, default=(28, 20, 32))
    args = parser.parse_args()

    tools = Path(__file__).resolve().parents[1] / "TrajectoryFlowNetJst"
    sys.path.insert(0, str(tools))
    from extract_jst_splats import WATERFALL_INTERIOR_MAX_SUPPORT, visible_mask_owners, water_colour_score

    data = np.load(args.semantic_npz)
    positions = data["positions"].astype(np.float32)
    labels = data["labels"].astype(np.uint8)
    mask = cv2.imread(str(args.impact_mask), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(args.impact_mask)
    score = water_colour_score(data["colours"])
    owners, confidence = visible_mask_owners(
        positions, data["support"], data["alpha"], mask, score,
        WATERFALL_INTERIOR_MAX_SUPPORT, 0.15, 1.5,
    )
    source_ids = np.flatnonzero(owners & np.isin(labels, (1, 3)))
    if len(source_ids) < 128:
        raise RuntimeError(f"impact domain has only {len(source_ids)} visible water Gaussians")

    static_mist_mask = np.zeros(len(positions), np.uint8)
    static_mist_mask[source_ids] = 1
    if args.static_mist_mask is not None:
        args.static_mist_mask.parent.mkdir(parents=True, exist_ok=True)
        with args.static_mist_mask.open("wb") as handle:
            handle.write(b"JSTMIST1")
            handle.write(struct.pack("<II", 1, len(static_mist_mask)))
            handle.write(static_mist_mask.tobytes())

    payload = args.transport.read_bytes()
    if payload[:8] != b"JSTFLOW2":
        raise RuntimeError("wrong TrajectoryFlowNet transport format")
    version, count = struct.unpack_from("<II", payload, 8)
    if version != 1 or count != len(positions):
        raise RuntimeError("transport/semantic count mismatch")
    records = np.frombuffer(payload, dtype="<u4", offset=16).reshape(count, 4)
    upstream = records[:, 0]
    speed = records[:, 2].view("<f4")
    delta = positions[upstream[source_ids]] - positions[source_ids]
    direction = delta / np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 1e-6)
    source_velocity = direction * np.abs(speed[source_ids, None])
    waterfall = labels[source_ids] == 1
    source_velocity[waterfall, 1] = -np.maximum(np.abs(source_velocity[waterfall, 1]), 0.35)
    waterfall_ids = np.flatnonzero(waterfall)
    source_velocity[np.ix_(waterfall_ids, (0, 2))] *= 0.15

    source_points = positions[source_ids]
    q02, q50, q98 = np.quantile(source_points, (0.02, 0.50, 0.98), axis=0)
    span = np.maximum(q98 - q02, np.array((0.25, 0.12, 0.25), np.float32))
    pool_y = float(np.quantile(source_points[:, 1], 0.35))
    low = np.array((q02[0] - .35*span[0], pool_y - .18*span[1], q02[2] - .35*span[2]), np.float32)
    high = np.array((q98[0] + .35*span[0], pool_y + 2.2*span[1], q98[2] + .35*span[2]), np.float32)
    n = np.asarray(args.grid, np.int32)
    h = (high-low)/(n-1)
    grid_index = np.stack(np.meshgrid(*(np.arange(x) for x in n), indexing="ij"), -1)
    world = low + grid_index*h
    flat_world = world.reshape(-1, 3)

    source_tree = cKDTree(source_points)
    source_distance, nearest_source = source_tree.query(flat_world, k=1, workers=-1)
    nearby_static = (labels == 0) & np.all((positions >= low-2*h) & (positions <= high+2*h), axis=1)
    static_points = positions[nearby_static]
    if len(static_points) < 128:
        raise RuntimeError("insufficient static support for solid exclusion")
    solid_distance, _ = cKDTree(static_points).query(flat_world, k=1, workers=-1)
    cell_diag = float(np.linalg.norm(h))
    source_radius = max(float(np.quantile(source_distance[source_distance > 0], 0.12)), cell_diag*1.4)
    solid_margin = max(float(np.quantile(data["support"][nearby_static], 0.55)), cell_diag*0.55)
    local_radius = max(float(np.linalg.norm(span[[0, 2]])*0.78), cell_diag*3.0)
    fluid = (solid_distance > solid_margin) & (source_distance < local_radius)
    fluid &= flat_world[:, 1] >= pool_y - .12*span[1]
    fluid = fluid.reshape(tuple(n))

    nearest_v = source_velocity[nearest_source]
    centre = np.average(source_points, axis=0, weights=np.maximum(confidence[source_ids], .05))
    radial = flat_world-centre
    radial[:, 1] = 0
    radial /= np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-6)
    source_kernel = np.exp(-0.5*(source_distance/source_radius)**2).astype(np.float32)
    raw_velocity = .20*nearest_v + (.34*source_kernel)[:, None]*radial
    raw_velocity[:, 1] += .24*source_kernel - .12
    velocity = raw_velocity.reshape(tuple(n)+(3,)).astype(np.float32)
    velocity[~fluid] = 0

    curl = np.zeros_like(velocity)
    curl[1:-1, 1:-1, 1:-1, 0] = (
        (velocity[1:-1, 2:, 1:-1, 2]-velocity[1:-1, :-2, 1:-1, 2])/(2*h[1])
        - (velocity[1:-1, 1:-1, 2:, 1]-velocity[1:-1, 1:-1, :-2, 1])/(2*h[2]))
    curl[1:-1, 1:-1, 1:-1, 1] = (
        (velocity[1:-1, 1:-1, 2:, 0]-velocity[1:-1, 1:-1, :-2, 0])/(2*h[2])
        - (velocity[2:, 1:-1, 1:-1, 2]-velocity[:-2, 1:-1, 1:-1, 2])/(2*h[0]))
    curl[1:-1, 1:-1, 1:-1, 2] = (
        (velocity[2:, 1:-1, 1:-1, 1]-velocity[:-2, 1:-1, 1:-1, 1])/(2*h[0])
        - (velocity[1:-1, 2:, 1:-1, 0]-velocity[1:-1, :-2, 1:-1, 0])/(2*h[1]))
    kinetic = normalized(.5*np.sum(velocity*velocity, axis=3))
    vorticity = normalized(np.linalg.norm(curl, axis=3))
    impact = source_kernel.reshape(tuple(n))*np.exp(-((world[..., 1]-pool_y)/max(.45*span[1], 1e-3))**2)
    impact = normalized(impact)
    potential = np.clip(.42*kinetic + .33*vorticity + .25*impact, 0, 1).astype(np.float32)
    potential[~fluid] = 0
    source_density = (potential*np.exp(-0.5*(source_distance.reshape(tuple(n))/source_radius)**2)).astype(np.float32)
    source_density[~fluid] = 0
    source_density /= max(float(source_density.max()), 1e-6)

    before = divergence_l2(velocity, h, fluid)
    velocity = project_velocity(velocity, fluid, h)
    after = divergence_l2(velocity, h, fluid)
    boundary_source = int(np.count_nonzero(source_density[~fluid]))
    if boundary_source != 0 or not np.isfinite(velocity).all() or after > before*1.10 + 1e-5:
        raise RuntimeError(f"whitewater field failed boundary/projection validation: before={before}, after={after}, solidSource={boundary_source}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as handle:
        handle.write(MAGIC)
        handle.write(struct.pack("<5I", 1, *n.tolist(), 512))
        handle.write(struct.pack("<3f", *low))
        handle.write(struct.pack("<3f", *high))
        handle.write(struct.pack("<2f", pool_y, cell_diag))
        handle.write(fluid.astype(np.uint8).tobytes())
        handle.write(source_density.astype("<f4").tobytes())
        handle.write(velocity.astype("<f4").tobytes())
        handle.write(potential.astype("<f4").tobytes())
        handle.write(solid_distance.reshape(tuple(n)).astype("<f4").tobytes())

    report = {
        "format": "JSTWMF1", "version": 1,
        "method": "Ihmsen-style kinetic-vorticity-impact source plus local Hodge-projected two-continua seed field",
        "semantic_sha256": sha256(args.semantic_npz),
        "impact_mask_sha256": sha256(args.impact_mask),
        "trajectoryflownet_transport_sha256": sha256(args.transport),
        "output_sha256": sha256(args.output),
        "grid": n.tolist(), "domain_low": low.tolist(), "domain_high": high.tolist(),
        "pool_y": pool_y, "impact_gaussians": int(len(source_ids)),
        "waterfall_impact_gaussians": int(np.count_nonzero(waterfall)),
        "river_impact_gaussians": int(np.count_nonzero(~waterfall)),
        "fluid_cells": int(np.count_nonzero(fluid)),
        "solid_cells": int(fluid.size-np.count_nonzero(fluid)),
        "source_cells": int(np.count_nonzero(source_density > .01)),
        "source_in_solid_cells": boundary_source,
        "divergence_l2_before": before, "divergence_l2_after": after,
        "potential_min": float(potential[fluid].min()),
        "potential_max": float(potential[fluid].max()),
        "solid_margin": solid_margin, "source_radius": source_radius,
        "hand_authored_boundary": False,
    }
    args.manifest.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
