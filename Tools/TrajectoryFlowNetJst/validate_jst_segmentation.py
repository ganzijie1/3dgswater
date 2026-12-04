"""Audit depth-aware JST water ownership and its TrajectoryFlowNet graph."""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import cv2
import numpy as np

from extract_jst_splats import canonical_screen_positions, panorama_positions


def quantiles(values: np.ndarray) -> dict[str, float]:
    if not len(values):
        return {}
    return {
        name: float(value)
        for name, value in zip(
            ("minimum", "p05", "median", "p95", "maximum"),
            np.quantile(values, (0.0, 0.05, 0.5, 0.95, 1.0)),
        )
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splats", type=Path, required=True)
    parser.add_argument("--transport", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--waterfall-mask", type=Path, required=True)
    parser.add_argument("--river-mask", type=Path, required=True)
    parser.add_argument("--overlay", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    data = np.load(args.splats)
    positions = data["positions"].astype(np.float32)
    labels = data["labels"].astype(np.uint32)
    waterfall_confidence = data["waterfall_confidence"].astype(np.float32)
    river_confidence = data["river_confidence"].astype(np.float32)
    image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    waterfall_mask = cv2.imread(str(args.waterfall_mask), cv2.IMREAD_GRAYSCALE)
    river_mask = cv2.imread(str(args.river_mask), cv2.IMREAD_GRAYSCALE)
    if image is None or waterfall_mask is None or river_mask is None:
        raise FileNotFoundError("Audit images are missing")

    height, width = waterfall_mask.shape
    uv = panorama_positions(positions)
    x = np.clip((uv[:, 0] * width).astype(np.int32), 0, width - 1)
    y = np.clip((uv[:, 1] * height).astype(np.int32), 0, height - 1)
    waterfall_ids = np.flatnonzero(labels == 1)
    river_ids = np.flatnonzero(labels == 3)
    waterfall_outside = int(
        np.count_nonzero(waterfall_mask[y[waterfall_ids], x[waterfall_ids]] == 0)
    )
    river_outside = int(
        np.count_nonzero(river_mask[y[river_ids], x[river_ids]] == 0)
    )

    payload = args.transport.read_bytes()
    if payload[:8] != b"JSTFLOW2":
        raise RuntimeError("Transport magic is invalid")
    version, count = struct.unpack_from("<II", payload, 8)
    if version != 1 or count != len(labels):
        raise RuntimeError("Transport/SPZ count mismatch")
    records = np.frombuffer(payload, np.uint32, offset=16).reshape(count, 4)
    upstream = records[:, 0]
    owner = records[:, 1]
    speed = records[:, 2].view(np.float32)
    weight = records[:, 3].view(np.float32)
    owner_mismatch = int(np.count_nonzero(owner != labels))
    cross_owner = int(np.count_nonzero(labels[upstream] != labels))

    screen = canonical_screen_positions(positions)
    ordinary_waterfall = waterfall_ids[speed[waterfall_ids] >= 0.0]
    waterfall_down_pixels = 1440.0 * (
        screen[upstream[ordinary_waterfall], 1]
        - screen[ordinary_waterfall, 1]
    )
    waterfall_not_down = int(np.count_nonzero(waterfall_down_pixels <= 0.5))
    river_forward = positions[upstream[river_ids], 2] - positions[river_ids, 2]
    river_seam = river_forward < -1e-6
    river_backward = int(
        np.count_nonzero((speed[river_ids] > 0.0) & (river_forward < -1e-6) & ~river_seam)
    )
    river_seam_colour_delta = np.linalg.norm(
        data["colours"][upstream[river_ids[river_seam]]]
        - data["colours"][river_ids[river_seam]],
        axis=1,
    )

    owner_raster = np.zeros((height, width), np.uint8)
    owner_raster[y[river_ids], x[river_ids]] = 1
    owner_raster[y[waterfall_ids], x[waterfall_ids]] = 2
    river_pixels = cv2.dilate((owner_raster == 1).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    waterfall_pixels = cv2.dilate((owner_raster == 2).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    overlay = image.copy()
    overlay[river_pixels] = (
        0.35 * overlay[river_pixels] + 0.65 * np.array([255, 80, 30])
    ).astype(np.uint8)
    overlay[waterfall_pixels] = (
        0.35 * overlay[waterfall_pixels] + 0.65 * np.array([30, 30, 255])
    ).astype(np.uint8)
    args.overlay.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.overlay), overlay)

    report = {
        "count": int(count),
        "owner_counts": {
            "static": int(np.count_nonzero(labels == 0)),
            "waterfall": int(len(waterfall_ids)),
            "river": int(len(river_ids)),
        },
        "waterfall_outside_semantic_mask": waterfall_outside,
        "river_outside_semantic_mask": river_outside,
        "owner_record_mismatch": owner_mismatch,
        "cross_owner_edges": cross_owner,
        "waterfall_non_downward_edges": waterfall_not_down,
        "river_backward_edges": river_backward,
        "river_cycle_seam_edges": int(np.count_nonzero(river_seam)),
        "river_cycle_seam_colour_delta": quantiles(river_seam_colour_delta),
        "waterfall_downward_pixels_per_edge": quantiles(waterfall_down_pixels),
        "waterfall_confidence": quantiles(waterfall_confidence[waterfall_ids]),
        "river_confidence": quantiles(river_confidence[river_ids]),
        "transport_waterfall_weight": quantiles(weight[waterfall_ids]),
        "transport_river_weight": quantiles(weight[river_ids]),
    }
    failures = {
        key: value
        for key, value in (
            ("waterfall_outside_semantic_mask", waterfall_outside),
            ("river_outside_semantic_mask", river_outside),
            ("owner_record_mismatch", owner_mismatch),
            ("cross_owner_edges", cross_owner),
            ("waterfall_non_downward_edges", waterfall_not_down),
            ("river_backward_edges", river_backward),
        )
        if value != 0
    }
    report["status"] = "pass" if not failures else "fail"
    report["failures"] = failures
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if failures:
        raise RuntimeError(f"Segmentation audit failed: {failures}")


if __name__ == "__main__":
    main()
