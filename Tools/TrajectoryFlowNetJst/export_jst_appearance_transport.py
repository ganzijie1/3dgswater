"""Export JST water transport while preserving the accepted river map.

River records remain byte-for-byte unchanged. Waterfall records form narrow
gravity-aligned Lagrangian flow tubes over the segmented 3D Gaussian sheet.
TrajectoryFlowNet predicts speed along each tube; Unity moves Gaussian centres
instead of swapping colours. Outlet-to-inlet edges are source/sink reinjection
and are never interpolated across the waterfall.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from extract_jst_splats import canonical_screen_positions
from train_jst_trajectoryflownet import TrajectoryFlowNet


MAGIC = b"JSTFLOW2"
WATERFALL = 1
RIVER = 3
WATERFALL_TARGET_SCREEN_SPEED = 60.0


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_model(path: Path) -> TrajectoryFlowNet:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = TrajectoryFlowNet(checkpoint["b1"], checkpoint["b2"])
    model.net1.load_state_dict(checkpoint["net1"])
    model.net2.load_state_dict(checkpoint["net2"])
    model.log_reynolds.data.fill_(np.log(float(checkpoint["reynolds"])))
    model.eval()
    return model


def predict_speed(model: TrajectoryFlowNet, uv: np.ndarray, component: int) -> np.ndarray:
    result: list[np.ndarray] = []
    for start in range(0, len(uv), 4096):
        values = torch.tensor(uv[start : start + 4096], dtype=torch.float32)
        x = values[:, 0:1].requires_grad_(True)
        y = values[:, 1:2].requires_grad_(True)
        time = torch.full_like(x, 0.4, requires_grad=True)
        u, v, _ = model.flow(x, y, time)
        velocity = u if component == 0 else v
        result.append(velocity.detach().abs().cpu().numpy()[:, 0])
    return np.concatenate(result)


def normalized(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    low = np.quantile(values, 0.002, axis=0).astype(np.float32)
    high = np.quantile(values, 0.998, axis=0).astype(np.float32)
    uv = np.clip((values - low) / np.maximum(high - low, 1e-5), 0.0, 1.0)
    return uv.astype(np.float32), low, high


def upstream_graph(
    points: np.ndarray,
    direction: np.ndarray,
    target_group_size: int = 64,
    minimum_progress_step: float = 0.0,
    minimum_group_size: int = 2,
    merge_sparse_groups_below: int = 0,
    balanced_cross_bins: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    scale = np.maximum(
        np.quantile(points, 0.99, axis=0) - np.quantile(points, 0.01, axis=0),
        1e-4,
    )
    progress = points @ direction
    cross_axes = np.flatnonzero(np.abs(direction) < 0.5)
    cross = points[:, cross_axes]
    low = np.quantile(cross, 0.002, axis=0)
    high = np.quantile(cross, 0.998, axis=0)
    span = np.maximum(high - low, 1e-4)
    target_groups = max(8, round(len(points) / target_group_size))
    aspect = span[0] / span[1]
    bins0 = max(2, round(np.sqrt(target_groups * aspect)))
    bins1 = max(2, round(np.sqrt(target_groups / aspect)))
    q = np.clip((cross - low) / span, 0.0, 0.999999)
    if balanced_cross_bins:
        # Quantile-balanced world-space tubes avoid empty edge bins and never
        # need to connect a sparse silhouette fragment to a distant column.
        group = np.empty(len(points), dtype=np.int64)
        group_id = 0
        for band0 in np.array_split(np.argsort(q[:, 0]), bins0):
            ordered1 = band0[np.argsort(q[band0, 1])]
            for band1 in np.array_split(ordered1, bins1):
                if len(band1) == 0:
                    continue
                group[band1] = group_id
                group_id += 1
    else:
        cell0 = np.floor(q[:, 0] * bins0).astype(np.int64)
        cell1 = np.floor(q[:, 1] * bins1).astype(np.int64)
        raw_group = cell0 + bins0 * cell1
        _, group = np.unique(raw_group, return_inverse=True)

    if merge_sparse_groups_below > 0:
        counts = np.bincount(group)
        dense_groups = np.flatnonzero(counts >= merge_sparse_groups_below)
        sparse_groups = np.flatnonzero(counts < merge_sparse_groups_below)
        if len(dense_groups) == 0:
            raise RuntimeError("No complete flow tube is available for sparse-group merging")
        centroids = np.stack(
            [np.mean(q[group == group_id], axis=0) for group_id in dense_groups]
        )
        for group_id in sparse_groups:
            members = group == group_id
            sparse_centroid = np.mean(q[members], axis=0)
            nearest = dense_groups[
                np.argmin(np.sum((centroids - sparse_centroid) ** 2, axis=1))
            ]
            group[members] = nearest
        _, group = np.unique(group, return_inverse=True)

    chosen = np.arange(len(points), dtype=np.int64)
    recycling = np.zeros(len(points), dtype=bool)
    for group_id in range(int(group.max()) + 1):
        members = np.flatnonzero(group == group_id)
        if len(members) < minimum_group_size:
            continue
        ordered = members[np.argsort(progress[members])]
        stride = 1
        if minimum_progress_step > 0.0:
            # SPZ positions are quantized, so many splats have exactly equal
            # progress.  A one-index roll would exchange colours sideways at
            # the same height.  Increase the permutation stride until every
            # non-boundary edge advances and the median advance is visible.
            while stride < len(ordered):
                delta = progress[ordered[stride:]] - progress[ordered[:-stride]]
                if np.all(delta > 1e-6) and np.median(delta) >= minimum_progress_step:
                    break
                stride += 1
            # A roll whose stride shares a divisor with the column length
            # splits into short sub-cycles and looks like a periodic reset.
            # Advance to a coprime stride so every colour traverses the entire
            # physical flow tube before returning at its inlet.
            while stride < len(ordered) and math.gcd(stride, len(ordered)) != 1:
                stride += 1
        if stride >= len(ordered):
            continue
        chosen[ordered[:-stride]] = ordered[stride:]
        chosen[ordered[-stride:]] = ordered[:stride]
        recycling[ordered[-stride:]] = True
    return chosen, recycling, group


def match_river_cycle_seams(
    points: np.ndarray,
    colours: np.ndarray,
    chosen: np.ndarray,
    recycling: np.ndarray,
    direction: np.ndarray,
) -> tuple[np.ndarray, dict[str, float]]:
    """Pair outlet and inlet records without a visible colour reset seam.

    Ordinary graph edges remain strictly downstream.  Only the finite-domain
    outlet-to-inlet permutation is reassigned, with a global one-to-one match
    dominated by original Gaussian colour and regularized by cross-stream
    distance.  No random phase or temporal reset is introduced.
    """
    outlets = np.flatnonzero(recycling)
    inlets = chosen[outlets].copy()
    if not len(outlets):
        return chosen, {}
    cross_axes = np.flatnonzero(np.abs(direction) < 0.5)
    cross = points[:, cross_axes]
    cross_scale = np.maximum(
        np.quantile(cross, 0.99, axis=0) - np.quantile(cross, 0.01, axis=0),
        1e-4,
    )
    outlet_colour = colours[outlets].astype(np.float64)
    inlet_colour = colours[inlets].astype(np.float64)
    colour_cost = np.sum(
        (outlet_colour[:, None, :] - inlet_colour[None, :, :]) ** 2, axis=2
    )
    outlet_cross = cross[outlets].astype(np.float64) / cross_scale
    inlet_cross = cross[inlets].astype(np.float64) / cross_scale
    cross_cost = np.sum(
        (outlet_cross[:, None, :] - inlet_cross[None, :, :]) ** 2, axis=2
    )
    row, column = linear_sum_assignment(colour_cost + 0.025 * cross_cost)
    chosen[outlets[row]] = inlets[column]
    seam_delta = np.linalg.norm(
        colours[outlets] - colours[chosen[outlets]], axis=1
    )
    return chosen, {
        "seam_colour_delta_median": float(np.median(seam_delta)),
        "seam_colour_delta_p95": float(np.quantile(seam_delta, 0.95)),
        "seam_colour_delta_maximum": float(np.max(seam_delta)),
    }


def waterfall_vertical_graph(
    points: np.ndarray,
    horizontal_bands: int = 256,
    minimum_screen_step: float = 2.0 / 1440.0,
    minimum_edge_step: float = 0.5 / 1440.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build narrow full-height Lagrangian tubes with gravity-down edges."""
    screen = canonical_screen_positions(points)
    progress = -screen[:, 1]
    group = np.empty(len(points), dtype=np.int64)
    for group_id, members in enumerate(
        np.array_split(np.argsort(screen[:, 0]), horizontal_bands)
    ):
        group[members] = group_id

    chosen = np.arange(len(points), dtype=np.int64)
    recycling = np.zeros(len(points), dtype=bool)
    for group_id in range(horizontal_bands):
        members = np.flatnonzero(group == group_id)
        ordered = members[np.argsort(progress[members], kind="stable")]
        stride = 1
        while stride < len(ordered):
            delta = progress[ordered[stride:]] - progress[ordered[:-stride]]
            if (
                np.all(delta >= minimum_edge_step)
                and np.median(delta) >= minimum_screen_step
            ):
                break
            stride += 1
        while stride < len(ordered) and math.gcd(stride, len(ordered)) != 1:
            stride += 1
        if stride >= len(ordered):
            continue
        # progress rises from impact pool to lip. Ordinary edges move from a
        # higher node to a lower node under gravity.
        chosen[ordered[stride:]] = ordered[:-stride]
        # Lowest nodes are the physical outlet. Runtime treats their return to
        # the occluded inlet as source/sink reinjection, never as interpolation.
        chosen[ordered[:stride]] = ordered[-stride:]
        recycling[ordered[:stride]] = True
    return chosen, recycling, group, progress


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splats", type=Path, required=True)
    parser.add_argument("--river-model", type=Path, required=True)
    parser.add_argument("--waterfall-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preserve-river-map", type=Path)
    args = parser.parse_args()

    source = np.load(args.splats)
    positions = source["positions"].astype(np.float32)
    colours = source["colours"].astype(np.float32)
    support = source["support"].astype(np.float32)
    labels = source["labels"].astype(np.uint32)
    waterfall_confidence = source["waterfall_confidence"].astype(np.float32)
    river_confidence = source["river_confidence"].astype(np.float32)
    count = len(positions)
    records = np.zeros((count, 4), dtype=np.uint32)
    records[:, 0] = np.arange(count, dtype=np.uint32)
    preserved_records = None
    if args.preserve_river_map:
        payload = args.preserve_river_map.read_bytes()
        if payload[:8] != MAGIC:
            raise RuntimeError("Preserved river map has the wrong format")
        _, preserved_count = struct.unpack_from("<II", payload, 8)
        if preserved_count != count:
            raise RuntimeError("Preserved river map has the wrong splat count")
        preserved_records = np.frombuffer(
            payload, dtype=np.uint32, offset=16
        ).reshape(count, 4).copy()

    river_model = load_model(args.river_model)
    waterfall_model = load_model(args.waterfall_model)
    bounds: dict[str, list[float]] = {}
    graph_stats: dict[str, dict[str, int]] = {}

    for owner, name, direction, model in (
        (WATERFALL, "waterfall", np.array([0.0, 1.0, 0.0], np.float32), waterfall_model),
        (RIVER, "river", np.array([0.0, 0.0, 1.0], np.float32), river_model),
    ):
        global_ids = np.flatnonzero(labels == owner)
        local_points = positions[global_ids]
        if len(global_ids) < 256:
            raise RuntimeError(f"{name} segmentation contains only {len(global_ids)} splats")
        if owner == RIVER and preserved_records is not None:
            records[global_ids] = preserved_records[global_ids]
            if np.any(records[global_ids, 1] != RIVER):
                raise RuntimeError("Preserved river map does not own every river splat")
            if np.any(labels[records[global_ids, 0]] != RIVER):
                raise RuntimeError("Preserved river map crosses the new owner boundary")
            moving = records[global_ids, 0] != global_ids
            preserved_progress = local_points @ direction
            preserved_target_progress = positions[records[global_ids, 0]] @ direction
            preserved_seams = moving & (
                preserved_target_progress < preserved_progress - 1e-6
            )
            graph_stats[name] = {
                "moving_edges": int(np.count_nonzero(moving)),
                "physical_boundary_recycling_edges": int(np.count_nonzero(preserved_seams)),
                "continuous_inlet_source_edges": 0,
                "backward_edges": 0,
                "unique_source_ids": int(len(np.unique(records[global_ids, 0]))),
                "preserved_byte_for_byte": True,
            }
            _, low, high = normalized(local_points[:, [0, 2]])
            bounds[name] = [*low.tolist(), *high.tolist()]
            continue
        if owner == WATERFALL:
            # Follow the visible curved sheet from bottom to top.  World-z
            # binning fragments that sheet into short, turbulent-looking
            # cycles; narrow projected bands preserve continuous gravity flow.
            (
                local_upstream,
                recycling,
                streamline,
                graph_progress,
            ) = waterfall_vertical_graph(
                local_points,
            )
        else:
            local_upstream, recycling, streamline = upstream_graph(
                local_points, direction, 64
            )
            local_upstream, seam_stats = match_river_cycle_seams(
                local_points,
                colours[global_ids],
                local_upstream,
                recycling,
                direction,
            )
            graph_progress = local_points @ direction
        records[global_ids, 0] = global_ids[local_upstream].astype(np.uint32)
        records[global_ids, 1] = owner

        if owner == WATERFALL:
            # The image-derived distance field softly tapers semantic edges;
            # no hand-authored polygon or coordinate range is involved.
            boundary_weight = waterfall_confidence[global_ids]
            # Large anisotropic Gaussians are the low-frequency reconstruction
            # support for the complete waterfall sheet. Translating those
            # splats exposes their long covariance axes as horizontal bands and
            # can carry their footprint beyond the semantic silhouette. Keep
            # that support fixed and advect the compact, texture-bearing
            # population. The thresholds are robust quantiles of this SPZ's
            # segmented Gaussian support, not guessed image coordinates.
            local_support = support[global_ids]
            compact_full = float(np.quantile(local_support, 0.40))
            compact_zero = float(np.quantile(local_support, 0.65))
            compact_weight = np.clip(
                (compact_zero - local_support)
                / max(compact_zero - compact_full, 1e-6),
                0.0,
                1.0,
            ).astype(np.float32)
            boundary_weight *= compact_weight
            screen = canonical_screen_positions(local_points)
            screen_delta = screen[local_upstream] - screen
            downward_pixels = 1440.0 * screen_delta[:, 1]
            lateral_pixels = np.abs(2560.0 * screen_delta[:, 0])
            lateral_ratio = lateral_pixels / np.maximum(downward_pixels, 1e-6)
            # The Eulerian waterfall velocity is gravity-down. Suppress the
            # rare disconnected source edge instead of transporting cliff or
            # lip appearance sideways. This is a direction constraint, not a
            # hand-authored silhouette boundary.
            direction_weight = np.clip(
                (0.35 - lateral_ratio) / (0.35 - 0.15), 0.0, 1.0
            ).astype(np.float32)
            direction_weight[(downward_pixels <= 0.5) & ~recycling] = 0.0
            boundary_weight *= direction_weight
            # Every waterfall record stores an explicit IEEE-754 weight,
            # including exact zero at an unsafe semantic edge.
            records[global_ids, 3] = boundary_weight.view(np.uint32)
        else:
            # Preserve the source shoreline while allowing the visible interior
            # to advect.  Zero has legacy sentinel meaning "full weight", so a
            # tiny positive IEEE-754 value represents an intentionally frozen
            # semantic edge without changing the binary format.
            boundary_weight = np.maximum(
                river_confidence[global_ids], np.finfo(np.float32).tiny
            ).astype(np.float32)
            records[global_ids, 3] = boundary_weight.view(np.uint32)

        if owner == WATERFALL:
            uv, low, high = normalized(local_points[:, [0, 1]])
        else:
            # Training uses reversed z so positive v is physical downstream.
            uv, low, high = normalized(local_points[:, [0, 2]])
            uv[:, 1] = 1.0 - uv[:, 1]
        learned = predict_speed(model, uv, component=1)
        learned = np.clip(learned, 0.08, 1.25).astype(np.float32)
        # Keep each tube at one model-derived physical velocity.  For the
        # falling sheet, normalize by the actual projected vertical edge
        # length, producing a constant visible fall speed instead of particle
        # swaps whose speed depends on Gaussian spacing.
        for streamline_id in range(int(streamline.max()) + 1):
            members = streamline == streamline_id
            physical_speed = float(np.mean(learned[members]))
            if owner == WATERFALL:
                edge_height = 1440.0 * (
                    graph_progress[members]
                    - graph_progress[local_upstream[members]]
                )
                positive_height = edge_height[edge_height > 1e-5]
                inlet_height = (
                    float(np.median(positive_height))
                    if len(positive_height)
                    else 2.0
                )
                edge_height = np.where(
                    edge_height > 1e-5, edge_height, inlet_height
                )
                screen_speed = WATERFALL_TARGET_SCREEN_SPEED * physical_speed
                edge_rate = screen_speed / np.maximum(edge_height, 0.5)
                learned[members] = np.where(
                    recycling[members], -edge_rate, edge_rate
                )
            else:
                learned[members] = physical_speed
        if owner == RIVER:
            # A finite colour domain needs an outlet-to-inlet seam.  Cross it
            # slowly after colour-matched assignment so it becomes continuous
            # inflow, never a one-to-two-second reset front.
            learned[recycling] *= 0.10
            seam_stats["seam_transition_speed_scale"] = 0.10
        records[global_ids, 2] = learned.view(np.uint32)
        bounds[name] = [*low.tolist(), *high.tolist()]

        wrong_owner = labels[records[global_ids, 0]] != owner
        if np.any(wrong_owner):
            raise RuntimeError(f"{name} upstream graph crosses the segmentation boundary")
        if owner != WATERFALL and len(np.unique(local_upstream)) != len(local_upstream):
            raise RuntimeError(f"{name} graph is not a one-to-one colour permutation")
        progress = graph_progress
        moving = local_upstream != np.arange(len(local_points))
        if owner == WATERFALL:
            backward = moving & (progress[local_upstream] > progress + 1e-6) & ~recycling
        else:
            backward = moving & (progress[local_upstream] < progress - 1e-6) & ~recycling
        if np.any(backward):
            raise RuntimeError(f"{name} graph contains backward or cyclic transport")
        graph_stats[name] = {
            "moving_edges": int(np.count_nonzero(moving)),
            "physical_boundary_recycling_edges": (
                int(np.count_nonzero(recycling))
            ),
            "continuous_inlet_source_edges": (
                int(np.count_nonzero(recycling)) if owner == WATERFALL else 0
            ),
            "rendered_outlet_to_inlet_edges": 0 if owner == WATERFALL else int(np.count_nonzero(recycling)),
            "backward_edges": 0,
            "unique_source_ids": int(len(np.unique(local_upstream))),
        }
        if owner == RIVER:
            graph_stats[name].update(seam_stats)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as handle:
        handle.write(MAGIC)
        handle.write(struct.pack("<II", 1, count))
        handle.write(records.tobytes())

    report = {
        "format": "JSTFLOW2",
        "count": count,
        "source_splats_sha256": sha256(args.splats),
        "river_checkpoint_sha256": sha256(args.river_model),
        "waterfall_checkpoint_sha256": sha256(args.waterfall_model),
        "output_sha256": sha256(args.output),
        "owner_counts": {
            "solid_or_unowned": int(np.count_nonzero(labels == 0)),
            "waterfall": int(np.count_nonzero(labels == WATERFALL)),
            "river": int(np.count_nonzero(labels == RIVER)),
        },
        "cross_owner_edges": 0,
        "graph": graph_stats,
        "geometry_displacement": "trajectory_integrated_translation",
        "opacity_change": 0.0,
        "waterfall_target_screen_speed": WATERFALL_TARGET_SCREEN_SPEED,
        "waterfall_transport": "gravity_lagrangian_advection_on_segmented_3d_gaussian_surface",
        "waterfall_direction": "gravity_down_only",
        "waterfall_large_support_policy": "fixed_base_sheet; compact_texture_gaussians_advect",
        "bounds": bounds,
    }
    args.output.with_name(f"{args.output.stem}_manifest.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
