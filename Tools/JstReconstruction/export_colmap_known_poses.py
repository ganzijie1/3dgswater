#!/usr/bin/env python3
"""Export validated calibrated JST poses as a COLMAP text reconstruction.

Image IDs and camera IDs are read from COLMAP's feature database so the known
pose model can be passed directly to point_triangulator without ID drift.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def quaternion_wxyz(rotation: np.ndarray) -> tuple[float, float, float, float]:
    trace = float(np.trace(rotation))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * scale
        qx = (rotation[2, 1] - rotation[1, 2]) / scale
        qy = (rotation[0, 2] - rotation[2, 0]) / scale
        qz = (rotation[1, 0] - rotation[0, 1]) / scale
    else:
        diagonal = np.diag(rotation)
        index = int(np.argmax(diagonal))
        if index == 0:
            scale = math.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]) * 2.0
            qw = (rotation[2, 1] - rotation[1, 2]) / scale
            qx = 0.25 * scale
            qy = (rotation[0, 1] + rotation[1, 0]) / scale
            qz = (rotation[0, 2] + rotation[2, 0]) / scale
        elif index == 1:
            scale = math.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]) * 2.0
            qw = (rotation[0, 2] - rotation[2, 0]) / scale
            qx = (rotation[0, 1] + rotation[1, 0]) / scale
            qy = 0.25 * scale
            qz = (rotation[1, 2] + rotation[2, 1]) / scale
        else:
            scale = math.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]) * 2.0
            qw = (rotation[1, 0] - rotation[0, 1]) / scale
            qx = (rotation[0, 2] + rotation[2, 0]) / scale
            qy = (rotation[1, 2] + rotation[2, 1]) / scale
            qz = 0.25 * scale
    quaternion = np.asarray((qw, qx, qy, qz), dtype=np.float64)
    quaternion /= np.linalg.norm(quaternion)
    if quaternion[0] < 0:
        quaternion *= -1
    return tuple(float(value) for value in quaternion)


def database_images(database: Path) -> tuple[dict[str, tuple[int, int]], set[int]]:
    connection = sqlite3.connect(f"file:{database.as_posix()}?mode=ro", uri=True)
    try:
        rows = connection.execute("SELECT image_id, name, camera_id FROM images").fetchall()
    finally:
        connection.close()
    if not rows:
        raise RuntimeError("COLMAP database contains no images")
    images = {str(name).replace("\\", "/"): (int(image_id), int(camera_id)) for image_id, name, camera_id in rows}
    if len(images) != len(rows):
        raise RuntimeError("COLMAP database contains duplicate image names")
    return images, {camera_id for _, camera_id in images.values()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    plan = read_json(args.plan)
    if plan.get("schema") != "jst.multiview.capture-plan.v1":
        raise ValueError("unexpected capture plan schema")
    if plan.get("status") != "capture_validated":
        raise RuntimeError("capture plan status must be capture_validated")
    if plan.get("source", {}).get("visual_source_status") != "approved_translation_consistent":
        raise RuntimeError("visual source is not approved_translation_consistent")
    if not args.database.is_file():
        raise FileNotFoundError(args.database)

    database, camera_ids = database_images(args.database)
    if len(camera_ids) != 1:
        raise RuntimeError(f"expected one fixed-intrinsics COLMAP camera, found {sorted(camera_ids)}")
    camera_id = next(iter(camera_ids))
    intrinsics = plan["intrinsics"]
    width, height = int(intrinsics["width"]), int(intrinsics["height"])
    root = args.plan.parent.resolve()
    records: list[tuple[int, str, int, np.ndarray, np.ndarray]] = []

    for frame in plan.get("frames", []):
        rgb_relative = Path(frame["rgb_path"])
        try:
            database_name = rgb_relative.relative_to("images").as_posix()
        except ValueError:
            database_name = rgb_relative.name
        if database_name not in database:
            raise RuntimeError(f"frame missing from COLMAP database: {database_name}")
        image_id, frame_camera_id = database[database_name]
        if frame_camera_id != camera_id:
            raise RuntimeError(f"frame {database_name} uses unexpected camera {frame_camera_id}")
        rgb = (root / rgb_relative).resolve()
        mask = (root / frame["static_mask_path"]).resolve()
        if not rgb.is_file() or not mask.is_file():
            raise FileNotFoundError(f"missing RGB or static mask for {frame['frame_id']}")
        with Image.open(rgb) as image:
            if image.size != (width, height):
                raise ValueError(f"wrong RGB dimensions for {frame['frame_id']}: {image.size}")
        with Image.open(mask) as image:
            if image.size != (width, height):
                raise ValueError(f"wrong mask dimensions for {frame['frame_id']}: {image.size}")

        values = frame.get("transforms", {}).get("opencv_c2w")
        if not isinstance(values, list) or len(values) != 16:
            raise ValueError(f"invalid OpenCV c2w for {frame['frame_id']}")
        c2w = np.asarray(values, dtype=np.float64).reshape(4, 4)
        if not np.all(np.isfinite(c2w)):
            raise ValueError(f"non-finite OpenCV c2w for {frame['frame_id']}")
        w2c = np.linalg.inv(c2w)
        rotation = w2c[:3, :3]
        translation = w2c[:3, 3]
        if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-5):
            raise ValueError(f"non-orthonormal rotation for {frame['frame_id']}")
        records.append((image_id, database_name, camera_id, rotation, translation))

    if len(records) != len(database):
        extras = sorted(set(database) - {record[1] for record in records})
        raise RuntimeError(f"COLMAP database/plan image count mismatch; extras={extras[:10]}")
    records.sort(key=lambda record: record[0])

    args.output.mkdir(parents=True, exist_ok=True)
    cameras = (
        "# Camera list with one line of data per camera:\n"
        "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n"
        "# Number of cameras: 1\n"
        f"{camera_id} PINHOLE {width} {height} "
        f"{float(intrinsics['fx']):.17g} {float(intrinsics['fy']):.17g} "
        f"{float(intrinsics['cx']):.17g} {float(intrinsics['cy']):.17g}\n"
    )
    (args.output / "cameras.txt").write_text(cameras, encoding="utf-8", newline="\n")
    with (args.output / "images.txt").open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("# Image list with two lines of data per image:\n")
        handle.write("#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
        handle.write("#   POINTS2D[] as (X, Y, POINT3D_ID)\n")
        handle.write(f"# Number of images: {len(records)}, mean observations per image: 0\n")
        for image_id, name, record_camera_id, rotation, translation in records:
            quaternion = quaternion_wxyz(rotation)
            values = (*quaternion, *translation.tolist())
            handle.write(
                f"{image_id} " + " ".join(f"{value:.17g}" for value in values) +
                f" {record_camera_id} {name}\n\n"
            )
    (args.output / "points3D.txt").write_text(
        "# 3D point list with one line of data per point:\n"
        "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n"
        "# Number of points: 0, mean track length: 0\n",
        encoding="utf-8",
        newline="\n",
    )
    (args.output / "rigs.txt").write_text("# Number of rigs: 0\n", encoding="utf-8", newline="\n")
    (args.output / "frames.txt").write_text("# Number of frames: 0\n", encoding="utf-8", newline="\n")
    report = {
        "schema": "jst.colmap.known-poses.v1",
        "plan": str(args.plan.resolve()),
        "plan_sha256": sha256(args.plan),
        "database": str(args.database.resolve()),
        "database_sha256": sha256(args.database),
        "camera_id": camera_id,
        "image_count": len(records),
        "camera_model": "PINHOLE",
        "pose_source": "fixed calibrated OpenCV c2w from capture plan; inverted to COLMAP w2c",
        "points_status": "empty_pending_point_triangulator",
    }
    (args.output / "known_pose_manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (KeyError, ValueError, RuntimeError, OSError, sqlite3.Error, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
