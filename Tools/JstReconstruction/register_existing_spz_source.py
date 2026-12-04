#!/usr/bin/env python3
"""Register an existing 3DGS SPZ only after a translated-view parallax test.

This does not claim that the recovered asset was produced by a known model.  It
records the missing generator provenance explicitly, renders a deterministic
translated pair, and only approves the asset as a *translation-consistent 3D
source* when a fundamental model explains the matches substantially better
than a single homography.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np


SCHEMA = "jst.visual-source.v1"
UNITY_TO_SPLAT_WORKING = [
    1.0, 0.0, 0.0, 0.0,
    0.0, -1.0, 0.0, 0.0,
    0.0, 0.0, -1.0, 0.0,
    0.0, 0.0, 0.0, 1.0,
]
IDENTITY = [
    1.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 1.0, 0.0,
    0.0, 0.0, 0.0, 1.0,
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_render(tool: Path, gpu: str, spz: Path, output: Path, x: float) -> list[str]:
    command = [
        str(tool), "-g", gpu, str(spz), str(output),
        "--camera-pos", f"{x},0,0",
        "--camera-target", f"{x},0,-1",
        "--camera-up", "0,-1,0",
        "--camera-fov", "60",
        "--resolution", "960x540",
        "--background", "0.18,0.23,0.30,1",
        "--overwrite", "--no-tty",
    ]
    subprocess.run(command, check=True)
    if not output.is_file() or output.stat().st_size < 1024:
        raise RuntimeError(f"SPZ smoke render is missing or empty: {output}")
    return command


def parallax_metrics(left_path: Path, right_path: Path) -> dict:
    left = cv2.imread(str(left_path), cv2.IMREAD_COLOR)
    right = cv2.imread(str(right_path), cv2.IMREAD_COLOR)
    if left is None or right is None or left.shape != right.shape:
        raise RuntimeError("parallax images are missing or have different dimensions")
    sift = cv2.SIFT_create(nfeatures=5000)
    key_left, desc_left = sift.detectAndCompute(left, None)
    key_right, desc_right = sift.detectAndCompute(right, None)
    if desc_left is None or desc_right is None:
        raise RuntimeError("SIFT found no descriptors in the translated render pair")
    matches = cv2.BFMatcher().knnMatch(desc_left, desc_right, k=2)
    good = [first for first, second in matches if first.distance < 0.72 * second.distance]
    if len(good) < 30:
        raise RuntimeError(f"translated render pair has only {len(good)} reliable matches")
    source = np.float32([key_left[item.queryIdx].pt for item in good])
    target = np.float32([key_right[item.trainIdx].pt for item in good])
    homography, homography_mask = cv2.findHomography(source, target, cv2.RANSAC, 2.0)
    fundamental, fundamental_mask = cv2.findFundamentalMat(
        source, target, cv2.FM_RANSAC, 1.5, 0.999
    )
    if homography is None or homography_mask is None or fundamental is None or fundamental_mask is None:
        raise RuntimeError("could not fit homography/fundamental models to the translated pair")
    projected = cv2.perspectiveTransform(source[:, None, :], homography)[:, 0, :]
    residual = np.linalg.norm(projected - target, axis=1)
    flow = target - source
    metrics = {
        "keypoints_left": len(key_left),
        "keypoints_right": len(key_right),
        "good_matches": len(good),
        "homography_inlier_ratio": float(homography_mask.mean()),
        "homography_median_residual_px": float(np.median(residual)),
        "homography_p90_residual_px": float(np.quantile(residual, 0.9)),
        "fundamental_inlier_ratio": float(fundamental_mask.mean()),
        "median_flow_x_px": float(np.median(flow[:, 0])),
        "flow_x_iqr_px": float(np.quantile(flow[:, 0], 0.75) - np.quantile(flow[:, 0], 0.25)),
    }
    metrics["passed"] = bool(
        metrics["good_matches"] >= 30
        and metrics["fundamental_inlier_ratio"] >= 0.65
        and metrics["homography_inlier_ratio"] <= 0.75
        and metrics["homography_p90_residual_px"] >= 3.0
    )
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spz", type=Path, required=True)
    parser.add_argument("--planning-geometry", type=Path, required=True)
    parser.add_argument("--collision-asset", type=Path, required=True)
    parser.add_argument("--splat-transform", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke-dir", type=Path, required=True)
    parser.add_argument("--gpu", default="1")
    args = parser.parse_args()

    for path in (args.spz, args.planning_geometry, args.collision_asset, args.splat_transform):
        if not path.is_file():
            raise FileNotFoundError(path)
    args.smoke_dir.mkdir(parents=True, exist_ok=True)
    left = args.smoke_dir / "parallax_x000.webp"
    right = args.smoke_dir / "parallax_x050.webp"
    left_command = run_render(args.splat_transform, args.gpu, args.spz, left, 0.0)
    right_command = run_render(args.splat_transform, args.gpu, args.spz, right, 0.5)
    metrics = parallax_metrics(left, right)
    if not metrics["passed"]:
        raise RuntimeError(f"translated-view parallax gate failed: {metrics}")

    payload = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "visual_source_status": "approved_translation_consistent",
        "source_type": "recovered_existing_3dgs",
        "generator_model": "unknown_unverifiable_from_recovered_snapshot",
        "provenance_status": "asset_hash_and_git_snapshot_verified_generator_unknown",
        "source_scene_spz": str(args.spz.resolve()),
        "source_scene_spz_sha256": sha256(args.spz),
        "source_scene_spz_bytes": args.spz.stat().st_size,
        "planning_geometry": str(args.planning_geometry.resolve()),
        "normalized_collision_mesh_sha256": sha256(args.planning_geometry),
        "collision_asset": str(args.collision_asset.resolve()),
        "collision_asset_sha256": sha256(args.collision_asset),
        "spz_unity_root_transform": IDENTITY,
        "offline_renderer_unity_to_working_matrix": UNITY_TO_SPLAT_WORKING,
        "coordinate_evidence": {
            "spz_loader_implicit_transform": "Rz(180 degrees) for PLY/SPZ working coordinates",
            "collision_generation_transform": "Rx(180 degrees) after the implicit SPZ transform",
            "unity_to_offline_working": "Rx(180 degrees), derived exactly from the two recorded transforms",
        },
        "metric_scale_status": "candidate_metric_scale_inherited_from_validated_collision_pipeline",
        "parallax_gate": {
            "baseline_world_units": 0.5,
            "vertical_fov_degrees": 60.0,
            "resolution": [960, 540],
            "left_image": str(left.resolve()),
            "left_sha256": sha256(left),
            "right_image": str(right.resolve()),
            "right_sha256": sha256(right),
            "metrics": metrics,
            "left_command": left_command,
            "right_command": right_command,
        },
        "limitations": [
            "The original generator/model identity is not recoverable from the snapshot.",
            "Approval proves translated multi-depth rendering, not real-world photographic provenance.",
            "Baked water must be excluded from the new static 3DGS with reviewed masks.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
