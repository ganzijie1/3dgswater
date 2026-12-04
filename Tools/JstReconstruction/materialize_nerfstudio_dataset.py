#!/usr/bin/env python3
"""Validate captured JST frames and emit a Nerfstudio transforms.json.

This script is deliberately fail-closed: a route-only plan, missing frame,
wrong image size, train/eval station leakage, or unapproved visual source stops
the conversion instead of silently training on invalid data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

from PIL import Image


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError("capture plan must be a JSON object")
    return value


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    temporary.replace(path)


def relative_posix(path: Path, root: Path) -> str:
    return Path(os.path.relpath(path, root)).as_posix()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def matrix4(values: Any, frame_id: str) -> list[list[float]]:
    if not isinstance(values, list) or len(values) != 16:
        raise ValueError(f"{frame_id}: invalid nerfstudio_c2w matrix")
    floats = [float(value) for value in values]
    if not all(math.isfinite(value) for value in floats):
        raise ValueError(f"{frame_id}: non-finite camera matrix")
    return [floats[index : index + 4] for index in range(0, 16, 4)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--include-depth", action="store_true")
    parser.add_argument("--skip-image-size-check", action="store_true")
    args = parser.parse_args()

    plan = read_json(args.plan)
    root = args.plan.parent.resolve()
    output = (args.output or (root / "transforms.json")).resolve()
    source = plan.get("source", {})
    if source.get("visual_source_status") != "approved_translation_consistent":
        raise RuntimeError("visual source is not approved_translation_consistent")
    if plan.get("status") != "capture_validated":
        raise RuntimeError(f"capture plan status is {plan.get('status')!r}, not capture_validated")

    water_manifest_path = root / "water_mask_manifest.json"
    if not water_manifest_path.is_file():
        raise FileNotFoundError("approved water_mask_manifest.json is missing")
    water_manifest = read_json(water_manifest_path)
    if water_manifest.get("schema") != "jst.water-segmentation.dataset.v1":
        raise RuntimeError("unexpected water mask manifest schema")
    if water_manifest.get("status") != "approved_after_visual_review" or not water_manifest.get("training_ready"):
        raise RuntimeError("water masks have not passed explicit visual review")
    if water_manifest.get("capture_plan_sha256") != sha256(args.plan):
        raise RuntimeError("water mask manifest does not match the capture plan")
    water_frames = {entry["frame_id"]: entry for entry in water_manifest.get("frames", [])}

    intrinsics = plan.get("intrinsics", {})
    width = int(intrinsics["width"])
    height = int(intrinsics["height"])
    frames_out: list[dict[str, Any]] = []
    train_files: list[str] = []
    eval_files: list[str] = []
    train_stations: set[int] = set()
    eval_stations: set[int] = set()
    hashes: dict[str, str] = {}

    for source_frame in plan.get("frames", []):
        frame_id = str(source_frame.get("frame_id", ""))
        split = source_frame.get("split")
        station_id = int(source_frame["station_id"])
        if split not in {"train", "eval"}:
            raise ValueError(f"{frame_id}: unsupported split {split!r}")
        rgb = (root / source_frame["rgb_path"]).resolve()
        mask = (root / source_frame["static_mask_path"]).resolve()
        if not rgb.is_file():
            raise FileNotFoundError(f"{frame_id}: missing RGB frame {rgb}")
        if not mask.is_file():
            raise FileNotFoundError(f"{frame_id}: missing static-valid mask {mask}")
        water_frame = water_frames.get(frame_id)
        if water_frame is None or water_frame.get("static_mask_sha256") != sha256(mask):
            raise RuntimeError(f"{frame_id}: static mask is missing from or differs from approved manifest")
        if not args.skip_image_size_check:
            with Image.open(rgb) as image:
                if image.size != (width, height):
                    raise ValueError(f"{frame_id}: RGB size {image.size} != {(width, height)}")
            with Image.open(mask) as image:
                if image.size != (width, height):
                    raise ValueError(f"{frame_id}: mask size {image.size} != {(width, height)}")

        rgb_relative = relative_posix(rgb, output.parent)
        frame = {
            "file_path": rgb_relative,
            "mask_path": relative_posix(mask, output.parent),
            "transform_matrix": matrix4(
                source_frame.get("transforms", {}).get("nerfstudio_c2w"), frame_id
            ),
        }
        if args.include_depth:
            depth = (root / source_frame["depth_path"]).resolve()
            if not depth.is_file():
                raise FileNotFoundError(f"{frame_id}: missing depth frame {depth}")
            frame["depth_file_path"] = relative_posix(depth, output.parent)
        frames_out.append(frame)
        hashes[rgb_relative] = sha256(rgb)
        if split == "train":
            train_files.append(rgb_relative)
            train_stations.add(station_id)
        else:
            eval_files.append(rgb_relative)
            eval_stations.add(station_id)

    if not frames_out or not train_files or not eval_files:
        raise RuntimeError("dataset requires non-empty frames, train split, and eval split")
    if train_stations & eval_stations:
        raise RuntimeError("train/eval leakage: one or more camera stations occur in both splits")

    transforms = {
        "camera_model": "OPENCV",
        "fl_x": float(intrinsics["fx"]),
        "fl_y": float(intrinsics["fy"]),
        "cx": float(intrinsics["cx"]),
        "cy": float(intrinsics["cy"]),
        "w": width,
        "h": height,
        "k1": 0.0,
        "k2": 0.0,
        "p1": 0.0,
        "p2": 0.0,
        "orientation_override": "none",
        "frames": frames_out,
        "train_filenames": train_files,
        "val_filenames": eval_files,
        "test_filenames": eval_files,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, transforms)
    manifest = {
        "schema": "jst.nerfstudio.dataset-manifest.v1",
        "capture_plan": relative_posix(args.plan.resolve(), output.parent),
        "capture_plan_sha256": sha256(args.plan),
        "transforms": output.name,
        "frame_count": len(frames_out),
        "train_frame_count": len(train_files),
        "eval_frame_count": len(eval_files),
        "rgb_sha256": hashes,
        "dynamic_water_policy": "excluded by static-valid masks; animated separately with TrajectoryFlowNet",
        "ready_for_training": True,
    }
    write_json(output.parent / "dataset_manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (KeyError, ValueError, RuntimeError, OSError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
