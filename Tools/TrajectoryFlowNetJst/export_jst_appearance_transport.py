"""Export density-preserving JST water appearance transport for Unity.

The exported map never moves, duplicates, recolours, or changes the opacity of
any Gaussian.  For each strictly segmented water splat it stores one upstream
water-splat id and a positive speed predicted by the trained TrajectoryFlowNet
Net2 block.  Unity advances source-colour ownership over this graph while the
original geometry remains fixed, so transport cannot expose the clear colour.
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
from train_jst_trajectoryflownet import TrajectoryFlowNet


MAGIC = b"JSTFLOW2"
WATERFALL = 1
RIVER = 3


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splats", type=Path, required=True)
    parser.add_argument("--river-model", type=Path, required=True)
    parser.add_argument("--waterfall-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    source = np.load(args.splats)
    positions = source["positions"].astype(np.float32)
    labels = source["labels"].astype(np.uint32)
    count = len(positions)
    records = np.zeros((count, 4), dtype=np.uint32)
    records[:, 0] = np.arange(count, dtype=np.uint32)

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
        if owner == WATERFALL:
            # A waterfall is a three-dimensional Eulerian field, not a set of
            # screen-space stripes.  Bin the two cross-flow world axes (x,z),
            # then order only along +y so backtraced appearance moves under
            # gravity toward -y without mixing front and rear geometry.
            local_upstream, recycling, streamline = upstream_graph(
                local_points,
                direction,
                96,
                minimum_progress_step=0.04,
                balanced_cross_bins=True,
            )
        else:
            local_upstream, recycling, streamline = upstream_graph(
                local_points, direction, 64
            )
        records[global_ids, 0] = global_ids[local_upstream].astype(np.uint32)
        records[global_ids, 1] = owner

        if owner == WATERFALL:
            uv, low, high = normalized(local_points[:, [0, 1]])
        else:
            # Training uses reversed z so positive v is physical downstream.
            uv, low, high = normalized(local_points[:, [0, 2]])
            uv[:, 1] = 1.0 - uv[:, 1]
        learned = predict_speed(model, uv, component=1)
        learned = np.clip(learned, 0.08, 1.25).astype(np.float32)
        # A shared model-derived speed keeps every cycle a synchronized
        # permutation.  Therefore source-colour mass cannot accumulate or
        # brighten over time.
        for streamline_id in range(int(streamline.max()) + 1):
            members = streamline == streamline_id
            learned[members] = float(np.mean(learned[members]))
        records[global_ids, 2] = learned.view(np.uint32)
        bounds[name] = [*low.tolist(), *high.tolist()]

        wrong_owner = labels[records[global_ids, 0]] != owner
        if np.any(wrong_owner):
            raise RuntimeError(f"{name} upstream graph crosses the segmentation boundary")
        if len(np.unique(local_upstream)) != len(local_upstream):
            raise RuntimeError(f"{name} graph is not a one-to-one colour permutation")
        progress = local_points @ direction
        moving = local_upstream != np.arange(len(local_points))
        backward = moving & (progress[local_upstream] < progress - 1e-6) & ~recycling
        if np.any(backward):
            raise RuntimeError(f"{name} graph contains backward or cyclic transport")
        graph_stats[name] = {
            "moving_edges": int(np.count_nonzero(moving)),
            "physical_boundary_recycling_edges": int(np.count_nonzero(recycling)),
            "backward_edges": 0,
            "unique_source_ids": int(len(np.unique(local_upstream))),
        }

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
        "geometry_displacement": 0.0,
        "opacity_change": 0.0,
        "bounds": bounds,
    }
    args.output.with_name(f"{args.output.stem}_manifest.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
