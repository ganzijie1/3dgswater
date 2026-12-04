#!/usr/bin/env python3
"""Offline regression tests for the JST reconstruction data plumbing."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image


HERE = Path(__file__).resolve().parent


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ReconstructionToolsTest(unittest.TestCase):
    def test_prepare_splat_track_applies_recorded_coordinate_transform(self) -> None:
        with tempfile.TemporaryDirectory(prefix="jst-track-test-") as temporary:
            root = Path(temporary)
            scene = root / "scene.spz"
            scene.write_bytes(b"track-source")
            source_manifest = root / "source.json"
            source_manifest.write_text(
                json.dumps(
                    {
                        "schema": "jst.visual-source.v1",
                        "visual_source_status": "approved_translation_consistent",
                        "offline_renderer_unity_to_working_matrix": [
                            1, 0, 0, 0,
                            0, -1, 0, 0,
                            0, 0, -1, 0,
                            0, 0, 0, 1,
                        ],
                    }
                ),
                encoding="utf-8",
            )
            plan = root / "plan.json"
            plan.write_text(
                json.dumps(
                    {
                        "schema": "jst.multiview.capture-plan.v1",
                        "source": {
                            "visual_source_status": "approved_translation_consistent",
                            "normalized_source_manifest": str(source_manifest),
                            "normalized_source_manifest_sha256": digest(source_manifest),
                        },
                        "intrinsics": {
                            "width": 1280,
                            "height": 720,
                            "vertical_fov_degrees": 60.0,
                        },
                        "frames": [
                            {
                                "frame_id": "frame_0",
                                "rgb_path": "images/frame_0.png",
                                "split": "train",
                                "station_id": 0,
                                "transforms": {
                                    "unity_c2w": [
                                        1, 0, 0, 2,
                                        0, 1, 0, 3,
                                        0, 0, 1, 4,
                                        0, 0, 0, 1,
                                    ]
                                },
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            track = root / "track.json"
            subprocess.run(
                [
                    sys.executable,
                    str(HERE / "prepare_splat_transform_capture.py"),
                    str(plan),
                    "--output",
                    str(track),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            frame = json.loads(track.read_text(encoding="utf-8"))["frames"][0]
            np.testing.assert_allclose(frame["position"], [2.0, -3.0, -4.0])
            np.testing.assert_allclose(frame["target"], [2.0, -3.0, -5.0])
            np.testing.assert_allclose(frame["up"], [0.0, -1.0, 0.0])

    def test_hy_world_normalization_and_approved_plan(self) -> None:
        with tempfile.TemporaryDirectory(prefix="jst-reconstruction-test-") as temporary:
            root = Path(temporary)
            source_mesh = root / "collision_simplified.ply"
            scene = root / "scene.spz"
            position = root / "position_info.json"
            download = root / "download_manifest.json"
            normalized = root / "collision_normalized.glb"
            normalized_manifest = root / "normalized_source.json"
            plan = root / "capture_plan.json"

            coarse = trimesh.creation.box(extents=(10.0, 1.0, 10.0))
            vertices, faces, _ = trimesh.remesh.subdivide_to_size(
                coarse.vertices,
                coarse.faces,
                max_edge=0.6,
                max_iter=10,
                return_index=True,
            )
            mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
            mesh.apply_translation((1.0, 1.5, 3.0))
            mesh.export(source_mesh)
            scene.write_bytes(b"synthetic-spz-hash-fixture")
            position.write_text(
                json.dumps(
                    {
                        "up_direction": [0.0, 1.0, 0.0],
                        "facing_direction": [0.0, 0.0, -1.0],
                        "center_point": [1.0, 1.5, 3.0],
                    }
                ),
                encoding="utf-8",
            )
            download.write_text(
                json.dumps(
                    {
                        "schema": "jst.hy_world.download.v1",
                        "files": {
                            "scene_url": {"path": scene.name, "sha256": digest(scene)},
                            "mesh_simplified_url": {
                                "path": source_mesh.name,
                                "sha256": digest(source_mesh),
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )

            subprocess.run(
                [
                    sys.executable,
                    str(HERE / "normalize_hy_world_source.py"),
                    "--download-manifest",
                    str(download),
                    "--position-info",
                    str(position),
                    "--scene-spz",
                    str(scene),
                    "--collision-mesh",
                    str(source_mesh),
                    "--output-mesh",
                    str(normalized),
                    "--output-manifest",
                    str(normalized_manifest),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            normalized_payload = json.loads(normalized_manifest.read_text(encoding="utf-8"))
            transform = np.asarray(
                normalized_payload["source_storage_to_canonical_unity"], dtype=np.float64
            ).reshape(4, 4)
            np.testing.assert_allclose(
                transform,
                np.array(
                    [
                        [1.0, 0.0, 0.0, -1.0],
                        [0.0, 1.0, 0.0, -1.5],
                        [0.0, 0.0, -1.0, 3.0],
                        [0.0, 0.0, 0.0, 1.0],
                    ]
                ),
                atol=1e-8,
            )
            normalized_mesh = trimesh.load(normalized, force="mesh")
            np.testing.assert_allclose(normalized_mesh.bounds.mean(axis=0), np.zeros(3), atol=1e-6)

            subprocess.run(
                [
                    sys.executable,
                    str(HERE / "build_capture_plan.py"),
                    "--planning-geometry",
                    str(normalized),
                    "--collision-asset",
                    str(normalized),
                    "--source-manifest",
                    str(normalized_manifest),
                    "--output",
                    str(plan),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            plan_payload = json.loads(plan.read_text(encoding="utf-8"))
            self.assertEqual(
                plan_payload["source"]["visual_source_status"],
                "approved_translation_consistent",
            )
            self.assertGreater(plan_payload["station_count"], 1)
            self.assertGreater(plan_payload["frame_count"], 4)

    def test_colmap_known_pose_export(self) -> None:
        with tempfile.TemporaryDirectory(prefix="jst-colmap-export-test-") as temporary:
            root = Path(temporary)
            (root / "images").mkdir()
            (root / "masks_static").mkdir()
            frames = []
            for index in range(2):
                name = f"frame_{index:02d}.png"
                Image.new("RGB", (64, 48), (40 + index * 20, 80, 120)).save(root / "images" / name)
                Image.new("L", (64, 48), 255).save(root / "masks_static" / name)
                c2w = np.eye(4, dtype=np.float64)
                c2w[0, 3] = float(index)
                frames.append(
                    {
                        "frame_id": f"frame_{index:02d}",
                        "rgb_path": f"images/{name}",
                        "static_mask_path": f"masks_static/{name}",
                        "transforms": {"opencv_c2w": c2w.reshape(-1).tolist()},
                    }
                )
            plan = root / "capture_plan.json"
            plan.write_text(
                json.dumps(
                    {
                        "schema": "jst.multiview.capture-plan.v1",
                        "status": "capture_validated",
                        "source": {"visual_source_status": "approved_translation_consistent"},
                        "intrinsics": {
                            "width": 64,
                            "height": 48,
                            "fx": 50.0,
                            "fy": 50.0,
                            "cx": 32.0,
                            "cy": 24.0,
                        },
                        "frames": frames,
                    }
                ),
                encoding="utf-8",
            )
            database = root / "database.db"
            connection = sqlite3.connect(database)
            try:
                connection.execute(
                    "CREATE TABLE images(image_id INTEGER PRIMARY KEY, name TEXT UNIQUE, camera_id INTEGER)"
                )
                connection.executemany(
                    "INSERT INTO images(image_id, name, camera_id) VALUES (?, ?, ?)",
                    [(1, "frame_00.png", 7), (2, "frame_01.png", 7)],
                )
                connection.commit()
            finally:
                connection.close()
            text_model = root / "sparse_text"
            subprocess.run(
                [
                    sys.executable,
                    str(HERE / "export_colmap_known_poses.py"),
                    "--plan",
                    str(plan),
                    "--database",
                    str(database),
                    "--output",
                    str(text_model),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            images_text = (text_model / "images.txt").read_text(encoding="utf-8")
            self.assertIn("1 1 0 0 0 0 0 0 7 frame_00.png", images_text)
            self.assertIn("2 1 0 0 0 -1 0 0 7 frame_01.png", images_text)

            colmap = HERE.parents[2] / "tools" / "COLMAP-4.2.1-CUDA" / "bin" / "colmap.exe"
            if colmap.is_file():
                binary_model = root / "sparse_binary"
                binary_model.mkdir()
                subprocess.run(
                    [
                        str(colmap),
                        "model_converter",
                        "--input_path",
                        str(text_model),
                        "--output_path",
                        str(binary_model),
                        "--output_type",
                        "BIN",
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                self.assertTrue((binary_model / "cameras.bin").is_file())
                self.assertTrue((binary_model / "images.bin").is_file())


if __name__ == "__main__":
    unittest.main()
