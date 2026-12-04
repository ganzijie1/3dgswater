#!/usr/bin/env python3
"""Normalize a downloaded Hy-World source world into Unity RUF coordinates.

TokenHub's SPZ/PLY family uses the standard 3DGS RUB storage convention unless
its file metadata says otherwise.  The bundled Unity renderer converts RUB to
Unity RUF by negating Z.  This script applies the same conversion to the
collision mesh, then uses TokenHub's position_info up/facing/center vectors to
produce one auditable rigid transform shared by the mesh and SPZ root.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import trimesh


RUB_TO_UNITY_RUF = np.diag((1.0, 1.0, -1.0, 1.0))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    temporary.replace(path)


def vector3(payload: dict[str, Any], name: str) -> np.ndarray:
    value = payload.get(name)
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            value = [part.strip() for part in value.strip("[]() ").split(",")]
    if isinstance(value, dict):
        lowered = {str(key).lower(): item for key, item in value.items()}
        value = [lowered.get("x"), lowered.get("y"), lowered.get("z")]
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"position_info.{name} must be a three-vector")
    result = np.asarray([float(item) for item in value], dtype=np.float64)
    if not np.all(np.isfinite(result)):
        raise ValueError(f"position_info.{name} contains non-finite values")
    return result


def normalized(value: np.ndarray, name: str) -> np.ndarray:
    length = float(np.linalg.norm(value))
    if length <= 1e-8:
        raise ValueError(f"{name} has zero length")
    return value / length


def flatten(matrix: np.ndarray) -> list[float]:
    return [float(value) for value in matrix.reshape(-1)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-manifest", type=Path, required=True)
    parser.add_argument("--position-info", type=Path, required=True)
    parser.add_argument("--scene-spz", type=Path, required=True)
    parser.add_argument("--collision-mesh", type=Path, required=True)
    parser.add_argument("--output-mesh", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--meters-per-source-unit", type=float, default=1.0)
    args = parser.parse_args()

    for path in (args.download_manifest, args.position_info, args.scene_spz, args.collision_mesh):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not math.isfinite(args.meters_per_source_unit) or args.meters_per_source_unit <= 0:
        raise ValueError("--meters-per-source-unit must be finite and positive")

    download = read_json(args.download_manifest)
    if download.get("schema") != "jst.hy_world.download.v1":
        raise ValueError("unexpected download manifest schema")
    files = download.get("files", {})
    expected_scene = files.get("scene_url", {}).get("sha256")
    expected_mesh = files.get("mesh_simplified_url", {}).get("sha256")
    if expected_scene != sha256(args.scene_spz):
        raise ValueError("scene SPZ hash does not match the download manifest")
    if expected_mesh != sha256(args.collision_mesh):
        raise ValueError("collision mesh hash does not match the download manifest")

    position = read_json(args.position_info)
    up_raw = vector3(position, "up_direction")
    facing_raw = vector3(position, "facing_direction")
    center_raw = vector3(position, "center_point")

    storage_to_unity = RUB_TO_UNITY_RUF.copy()
    storage_to_unity[:3, :3] *= args.meters_per_source_unit
    up_unity = normalized(RUB_TO_UNITY_RUF[:3, :3] @ up_raw, "up_direction")
    facing_unity = RUB_TO_UNITY_RUF[:3, :3] @ facing_raw
    facing_unity = facing_unity - up_unity * float(np.dot(facing_unity, up_unity))
    facing_unity = normalized(facing_unity, "facing_direction projected onto ground")
    right_unity = normalized(np.cross(up_unity, facing_unity), "right_direction")

    # Rows project Unity-converted source coordinates into canonical +X/+Y/+Z.
    orient = np.eye(4, dtype=np.float64)
    orient[:3, :3] = np.stack((right_unity, up_unity, facing_unity), axis=0)
    center_unity = (
        RUB_TO_UNITY_RUF[:3, :3] @ center_raw * args.meters_per_source_unit
    )
    orient[:3, 3] = -(orient[:3, :3] @ center_unity)
    source_storage_to_canonical_unity = orient @ storage_to_unity

    loaded = trimesh.load(args.collision_mesh, force="scene")
    mesh = loaded.to_geometry()
    if mesh.vertices.shape[0] == 0 or mesh.faces.shape[0] == 0:
        raise ValueError("collision mesh is empty")
    mesh.apply_transform(source_storage_to_canonical_unity)
    args.output_mesh.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(args.output_mesh)
    if not args.output_mesh.is_file() or args.output_mesh.stat().st_size == 0:
        raise RuntimeError("normalized collision export failed")

    determinant = float(np.linalg.det(orient[:3, :3]))
    orthogonality_error = float(
        np.max(np.abs(orient[:3, :3] @ orient[:3, :3].T - np.eye(3)))
    )
    if determinant < 0.999 or determinant > 1.001 or orthogonality_error > 1e-5:
        raise RuntimeError("derived orientation is not a proper orthonormal rotation")

    # GsplatRuntimeLoader already performs RUB -> Unity RUF.  Therefore the
    # renderer root receives only orient plus the requested metric scale.
    spz_unity_root = orient.copy()
    spz_unity_root[:3, :3] *= args.meters_per_source_unit
    manifest = {
        "schema": "jst.hy_world.normalized-source.v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_download_manifest": str(args.download_manifest.resolve()),
        "source_download_manifest_sha256": sha256(args.download_manifest),
        "source_scene_spz": str(args.scene_spz.resolve()),
        "source_scene_spz_sha256": sha256(args.scene_spz),
        "source_collision_mesh": str(args.collision_mesh.resolve()),
        "source_collision_mesh_sha256": sha256(args.collision_mesh),
        "normalized_collision_mesh": str(args.output_mesh.resolve()),
        "normalized_collision_mesh_sha256": sha256(args.output_mesh),
        "source_storage_coordinates": "RUB",
        "target_coordinates": "Unity RUF, centered at TokenHub center_point, +Z facing",
        "meters_per_source_unit": args.meters_per_source_unit,
        "metric_scale_status": (
            "declared" if args.meters_per_source_unit != 1.0 else "provisional_source_units"
        ),
        "source_storage_to_canonical_unity": flatten(source_storage_to_canonical_unity),
        "spz_unity_root_transform": flatten(spz_unity_root),
        "derived_basis": {
            "right_unity": right_unity.tolist(),
            "up_unity": up_unity.tolist(),
            "facing_unity": facing_unity.tolist(),
            "determinant": determinant,
            "orthogonality_error": orthogonality_error,
        },
        "visual_source_status": "approved_translation_consistent",
        "visual_source_role": "Hy-World source renderer for calibrated RGB supervision, not final JST 3DGS",
    }
    write_json(args.output_manifest, manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (KeyError, ValueError, RuntimeError, OSError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
