#!/usr/bin/env python3
"""Build a calibrated JST multiview plan from the water-filtered collision source.

This produces camera stations and metadata only.  It intentionally cannot
approve or fabricate RGB supervision.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import trimesh


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def matrix_for(position: np.ndarray, yaw_degrees: float) -> np.ndarray:
    angle = math.radians(yaw_degrees)
    sine, cosine = math.sin(angle), math.cos(angle)
    result = np.array(
        [
            [cosine, 0.0, sine, position[0]],
            [0.0, 1.0, 0.0, position[1]],
            [-sine, 0.0, cosine, position[2]],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return result


def flatten(matrix: np.ndarray) -> list[float]:
    return [float(value) for value in matrix.reshape(-1)]


def read_source_manifest(path: Path, planning_geometry: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") not in {"jst.hy_world.normalized-source.v1", "jst.visual-source.v1"}:
        raise RuntimeError("unexpected visual source manifest schema")
    if payload.get("normalized_collision_mesh_sha256") != sha256(planning_geometry):
        raise RuntimeError("planning geometry hash does not match normalized source manifest")
    visual = Path(payload["source_scene_spz"])
    if not visual.is_file() or payload.get("source_scene_spz_sha256") != sha256(visual):
        raise RuntimeError("visual SPZ is missing or does not match normalized source manifest")
    if payload.get("visual_source_status") != "approved_translation_consistent":
        raise RuntimeError("visual source manifest has not approved the visual source")
    return payload


def build_plan(
    planning_geometry: Path,
    collision_asset: Path,
    output: Path,
    source_manifest: Path | None = None,
) -> dict:
    loaded = trimesh.load(planning_geometry, force="scene")
    mesh = loaded.to_geometry()
    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    extent = bounds[1] - bounds[0]
    spacing = float(np.clip(max(extent[0], extent[2]) / 56.0, 0.35, 0.8))
    layer_spacing = spacing * 0.5
    camera_height = float(np.clip(extent[1] * 0.09, 1.35, 1.8))
    max_slope_degrees = 48.0
    max_height_delta = spacing * math.tan(math.radians(max_slope_degrees))
    minimum_up = math.cos(math.radians(max_slope_degrees))

    normals = np.asarray(mesh.face_normals)
    upward_faces = np.nonzero(normals[:, 1] >= minimum_up)[0]
    if upward_faces.size == 0:
        raise RuntimeError("collision source contains no upward walkable faces")

    triangles = np.asarray(mesh.triangles)[upward_faces]
    face_normals = normals[upward_faces]
    centers = triangles.mean(axis=1)
    points = np.concatenate((centers, triangles.reshape(-1, 3)), axis=0)
    point_normals = np.concatenate((face_normals, np.repeat(face_normals, 3, axis=0)), axis=0)

    sampled: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]] = {}
    for point, normal in zip(points, point_normals):
        key = (
            int(round(point[0] / spacing)),
            int(round(point[2] / spacing)),
            int(round(point[1] / layer_spacing)),
        )
        previous = sampled.get(key)
        if previous is None or point[1] > previous[0][1]:
            sampled[key] = (point.copy(), normal.copy())

    keys = list(sampled)
    positions = [sampled[key][0] for key in keys]
    surface_normals = [sampled[key][1] for key in keys]
    by_xz: dict[tuple[int, int], list[int]] = defaultdict(list)
    for index, key in enumerate(keys):
        by_xz[(key[0], key[1])].append(index)

    neighbors: list[list[int]] = [[] for _ in keys]
    for index, key in enumerate(keys):
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            for candidate in by_xz.get((key[0] + dx, key[1] + dz), ()):  # vertical layers retained
                if abs(positions[candidate][1] - positions[index][1]) <= max_height_delta:
                    neighbors[index].append(candidate)

    visited = np.zeros(len(keys), dtype=bool)
    components: list[list[int]] = []
    for start in range(len(keys)):
        if visited[start]:
            continue
        queue: deque[int] = deque((start,))
        visited[start] = True
        members: list[int] = []
        while queue:
            current = queue.popleft()
            members.append(current)
            for neighbor in neighbors[current]:
                if not visited[neighbor]:
                    visited[neighbor] = True
                    queue.append(neighbor)
        if len(members) >= 12:
            components.append(members)
    components.sort(key=len, reverse=True)

    station_candidates: list[tuple[int, int]] = []
    for component_id, members in enumerate(components):
        ordered = sorted(
            members,
            key=lambda index: (
                keys[index][1],
                keys[index][0] if keys[index][1] % 2 == 0 else -keys[index][0],
            ),
        )
        station_candidates.extend((component_id, index) for index in ordered)

    station_spacing = max(0.8, spacing * 1.75)
    accepted_positions: dict[int, dict[tuple[int, int], list[np.ndarray]]] = defaultdict(lambda: defaultdict(list))
    stations: list[dict] = []
    for component_id, index in station_candidates:
        gx, gz, _ = keys[index]
        ground = positions[index]
        bucket_x = math.floor(ground[0] / station_spacing)
        bucket_z = math.floor(ground[2] / station_spacing)
        too_close = False
        for neighbor_x in range(bucket_x - 1, bucket_x + 2):
            for neighbor_z in range(bucket_z - 1, bucket_z + 2):
                for accepted in accepted_positions[component_id].get((neighbor_x, neighbor_z), ()):
                    if np.linalg.norm(accepted - ground) < station_spacing:
                        too_close = True
                        break
                if too_close:
                    break
            if too_close:
                break
        if too_close:
            continue
        accepted_positions[component_id][(bucket_x, bucket_z)].append(ground)
        camera = ground + np.array((0.0, camera_height, 0.0))
        stations.append(
            {
                "station_id": len(stations),
                "component_id": component_id,
                "ground_position_unity": ground.tolist(),
                "camera_position_unity": camera.tolist(),
                "surface_normal_unity": surface_normals[index].tolist(),
                "grid_x": gx,
                "grid_z": gz,
            }
        )

    width, height = 1280, 720
    vertical_fov = 60.0
    fy = height / (2.0 * math.tan(math.radians(vertical_fov * 0.5)))
    frames: list[dict] = []
    for station in stations:
        position = np.asarray(station["camera_position_unity"])
        split = "eval" if station["station_id"] % 10 == 0 else "train"
        for yaw in (0.0, 90.0, 180.0, 270.0):
            unity_c2w = matrix_for(position, yaw)
            nerfstudio_c2w = unity_c2w @ np.diag((1.0, 1.0, -1.0, 1.0))
            opencv_c2w = unity_c2w @ np.diag((1.0, -1.0, 1.0, 1.0))
            frame_id = f"s{station['station_id']:05d}_y{round(yaw):03d}"
            frames.append(
                {
                    "frame_id": frame_id,
                    "split": split,
                    "station_id": station["station_id"],
                    "component_id": station["component_id"],
                    "position_unity": position.tolist(),
                    "yaw_degrees": yaw,
                    "pitch_degrees": 0.0,
                    "transforms": {
                        "unity_c2w": flatten(unity_c2w),
                        "nerfstudio_c2w": flatten(nerfstudio_c2w),
                        "opencv_c2w": flatten(opencv_c2w),
                    },
                    "rgb_path": f"images/{frame_id}.png",
                    "depth_path": f"depth/{frame_id}.exr",
                    "static_mask_path": f"masks_static/{frame_id}.png",
                    "dynamic_mask_path": f"masks_dynamic/{frame_id}.png",
                }
            )

    normalized_source = read_source_manifest(source_manifest, planning_geometry) if source_manifest else None
    source = {
        "collision_asset": str(collision_asset),
        "collision_sha256": sha256(collision_asset),
        "planning_geometry": str(planning_geometry),
        "planning_geometry_sha256": sha256(planning_geometry),
        "collision_role": "candidate navigation/collision proxy only; never a visual training target",
        "visual_source_status": "missing",
        "visual_source_requirement": "HY-World 2.1 or equivalent real translated 3D source world",
    }
    if normalized_source:
        source.update(
            {
                "visual_source": normalized_source["source_scene_spz"],
                "visual_source_sha256": normalized_source["source_scene_spz_sha256"],
                "visual_source_status": "approved_translation_consistent",
                "normalized_source_manifest": str(source_manifest),
                "normalized_source_manifest_sha256": sha256(source_manifest),
                "spz_unity_root_transform": normalized_source["spz_unity_root_transform"],
                "metric_scale_status": normalized_source["metric_scale_status"],
            }
        )

    status_reason = (
        "Approved translation-consistent source and calibrated route are ready; RGB/depth/masks are not captured."
        if normalized_source
        else "Collision-derived route only. RGB frames require an approved translation-consistent visual source."
    )
    plan = {
        "schema": "jst.multiview.capture-plan.v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "coordinate_system": "Unity left-handed, +X right, +Y up, +Z forward; matrices are row-major arrays",
        "status": "planned_not_captured",
        "status_reason": status_reason,
        "source": source,
        "intrinsics": {
            "width": width,
            "height": height,
            "vertical_fov_degrees": vertical_fov,
            "fx": fy,
            "fy": fy,
            "cx": width * 0.5,
            "cy": height * 0.5,
            "camera_model": "PINHOLE",
        },
        "grid_spacing_world": spacing,
        "station_spacing_world": station_spacing,
        "camera_height_world": camera_height,
        "max_walkable_slope_degrees": max_slope_degrees,
        "max_neighbor_height_delta_world": max_height_delta,
        "candidate_surface_count": len(keys),
        "retained_component_count": len(components),
        "station_count": len(stations),
        "frame_count": len(frames),
        "stations": stations,
        "frames": frames,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    source_line = (
        "The visual source passed the translated-view parallax gate.\n"
        if normalized_source
        else "A translation-consistent visual source is still missing.\n"
    )
    (output.parent / "STATUS.txt").write_text(
        "PLANNED_NOT_CAPTURED\n"
        "The route and fixed camera calibration are ready.\n"
        + source_line
        + "Do not train until RGB capture and reviewed water masks pass their gates.\n",
        encoding="utf-8",
    )
    return plan


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--planning-geometry", "--collision-glb", dest="planning_geometry", type=Path, required=True)
    parser.add_argument("--collision-asset", "--collision-fbx", dest="collision_asset", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = build_plan(args.planning_geometry, args.collision_asset, args.output, args.source_manifest)
    print(
        json.dumps(
            {
                "status": plan["status"],
                "candidate_surface_count": plan["candidate_surface_count"],
                "retained_component_count": plan["retained_component_count"],
                "station_count": plan["station_count"],
                "frame_count": plan["frame_count"],
                "output": str(args.output),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
