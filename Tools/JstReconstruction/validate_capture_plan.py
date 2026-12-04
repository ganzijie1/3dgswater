#!/usr/bin/env python3
"""Fail-closed validation for the JST calibrated multiview capture plan."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import median


def distance(a: list[float], b: list[float]) -> float:
    return math.sqrt(sum((left - right) ** 2 for left, right in zip(a, b)))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("plan", type=Path)
    parser.add_argument("--require-captured-files", action="store_true")
    args = parser.parse_args()

    payload = json.loads(args.plan.read_text(encoding="utf-8"))
    errors: list[str] = []
    warnings: list[str] = []

    if payload.get("schema") != "jst.multiview.capture-plan.v1":
        errors.append("unexpected schema")
    if payload.get("status") == "verified":
        errors.append("a capture plan must not claim verified reconstruction status")

    intrinsics = payload.get("intrinsics", {})
    for name in ("width", "height", "fx", "fy", "cx", "cy"):
        if not isinstance(intrinsics.get(name), (int, float)) or intrinsics[name] <= 0:
            errors.append(f"invalid intrinsic {name}")

    stations = payload.get("stations", [])
    frames = payload.get("frames", [])
    if len(stations) < 2:
        errors.append("fewer than two translated camera stations")
    if len(frames) != payload.get("frame_count"):
        errors.append("frame_count does not match frames array")
    if len(stations) != payload.get("station_count"):
        errors.append("station_count does not match stations array")

    centers = [station.get("camera_position_unity", []) for station in stations]
    if any(len(center) != 3 for center in centers):
        errors.append("invalid station camera position")
    else:
        unique_centers = {tuple(round(value, 6) for value in center) for center in centers}
        if len(unique_centers) < 2:
            errors.append("all cameras share one center; no translational baseline")
        nearest: list[float] = []
        for index, center in enumerate(centers):
            candidates = [distance(center, other) for other_index, other in enumerate(centers) if other_index != index]
            if candidates:
                nearest.append(min(candidates))
        if nearest and median(nearest) <= 1e-4:
            errors.append("median nearest-station baseline is zero")

    frame_ids: set[str] = set()
    train_stations: set[int] = set()
    eval_stations: set[int] = set()
    dataset_root = args.plan.parent
    for frame in frames:
        frame_id = frame.get("frame_id")
        if not frame_id or frame_id in frame_ids:
            errors.append(f"missing or duplicate frame id: {frame_id}")
        frame_ids.add(frame_id)
        split = frame.get("split")
        station_id = frame.get("station_id")
        if split == "train":
            train_stations.add(station_id)
        elif split == "eval":
            eval_stations.add(station_id)
        else:
            errors.append(f"invalid split for {frame_id}: {split}")
        for convention in ("unity_c2w", "nerfstudio_c2w", "opencv_c2w"):
            matrix = frame.get("transforms", {}).get(convention)
            if not isinstance(matrix, list) or len(matrix) != 16 or not all(math.isfinite(value) for value in matrix):
                errors.append(f"invalid {convention} for {frame_id}")
        if args.require_captured_files:
            for field in ("rgb_path", "depth_path", "static_mask_path", "dynamic_mask_path"):
                relative = frame.get(field)
                if not relative or not (dataset_root / relative).is_file():
                    errors.append(f"missing {field} for {frame_id}")

    if train_stations & eval_stations:
        errors.append("train/eval leakage: a station occurs in both splits")
    if not train_stations or not eval_stations:
        warnings.append("train or eval split is empty")

    visual_status = payload.get("source", {}).get("visual_source_status")
    if visual_status != "approved_translation_consistent":
        warnings.append("visual source is not yet approved; training must remain disabled")

    report = {
        "valid_plan": not errors,
        "captured_files_required": args.require_captured_files,
        "station_count": len(stations),
        "frame_count": len(frames),
        "train_station_count": len(train_stations),
        "eval_station_count": len(eval_stations),
        "median_nearest_baseline": median(nearest) if len(stations) >= 2 and nearest else None,
        "errors": errors,
        "warnings": warnings,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
