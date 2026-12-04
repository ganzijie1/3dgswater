#!/usr/bin/env python3
"""Convert an approved JST capture plan into a splat-transform camera track."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def matrix4(values: list[float], label: str) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.size != 16 or not np.isfinite(matrix).all():
        raise ValueError(f"{label} is not a finite 4x4 matrix")
    return matrix.reshape(4, 4)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    if plan.get("schema") != "jst.multiview.capture-plan.v1":
        raise RuntimeError("unexpected capture plan schema")
    source = plan.get("source", {})
    if source.get("visual_source_status") != "approved_translation_consistent":
        raise RuntimeError("capture plan source has not passed translated-view approval")
    source_manifest_path = Path(source["normalized_source_manifest"])
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    if source_manifest.get("schema") not in {"jst.visual-source.v1", "jst.hy_world.normalized-source.v1"}:
        raise RuntimeError("unsupported source manifest schema")
    if sha256(source_manifest_path) != source["normalized_source_manifest_sha256"]:
        raise RuntimeError("source manifest hash differs from capture plan")
    unity_to_working = matrix4(
        source_manifest.get("offline_renderer_unity_to_working_matrix"),
        "offline_renderer_unity_to_working_matrix",
    )
    rotation = unity_to_working[:3, :3]
    translation = unity_to_working[:3, 3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6):
        raise RuntimeError("Unity-to-working transform is not orthonormal")

    fov = float(plan["intrinsics"]["vertical_fov_degrees"])
    track_frames = []
    frame_map = []
    for index, frame in enumerate(plan.get("frames", [])):
        c2w = matrix4(frame["transforms"]["unity_c2w"], frame["frame_id"])
        position = rotation @ c2w[:3, 3] + translation
        forward = rotation @ c2w[:3, 2]
        up = rotation @ c2w[:3, 1]
        if np.linalg.norm(forward) < 0.99 or np.linalg.norm(up) < 0.99:
            raise RuntimeError(f"{frame['frame_id']}: degenerate camera basis")
        track_frames.append(
            {
                "position": position.tolist(),
                "target": (position + forward).tolist(),
                "up": up.tolist(),
                "fov": fov,
            }
        )
        frame_map.append(
            {
                "track_index": index,
                "frame_id": frame["frame_id"],
                "rgb_path": frame["rgb_path"],
                "split": frame["split"],
                "station_id": frame["station_id"],
            }
        )
    if not track_frames:
        raise RuntimeError("capture plan has no frames")

    track = {"frameRate": 1, "frames": track_frames}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(track, separators=(",", ":")), encoding="utf-8")
    manifest_path = args.manifest or args.output.with_name(args.output.stem + "_manifest.json")
    manifest = {
        "schema": "jst.splat-transform.capture-track.v1",
        "capture_plan": str(args.plan.resolve()),
        "capture_plan_sha256": sha256(args.plan),
        "source_manifest": str(source_manifest_path.resolve()),
        "source_manifest_sha256": sha256(source_manifest_path),
        "track": str(args.output.resolve()),
        "track_sha256": sha256(args.output),
        "frame_count": len(track_frames),
        "width": int(plan["intrinsics"]["width"]),
        "height": int(plan["intrinsics"]["height"]),
        "vertical_fov_degrees": fov,
        "frames": frame_map,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({key: manifest[key] for key in manifest if key != "frames"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
