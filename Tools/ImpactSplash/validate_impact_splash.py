"""Fail-closed validation for the exported JST impact splash asset."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--asset", type=Path, required=True)
    ap.add_argument("--training-report", type=Path, required=True)
    ap.add_argument("--runtime-source", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    with args.asset.open("rb") as f:
        magic = f.read(8)
        version, particles, frames = struct.unpack("<III", f.read(12))
        fps = struct.unpack("<f", f.read(4))[0]
        colour = struct.unpack("<3f", f.read(12))
        values = np.frombuffer(f.read(), dtype="<f4").reshape(particles, frames, 4)
    training = json.loads(args.training_report.read_text(encoding="utf-8"))
    visible = values[:, :, 3] > 0.015
    start_y = values[:, 0, 1]
    rise = np.max(values[:, :, 1], axis=1) - start_y
    runtime = args.runtime_source.read_text(encoding="utf-8")
    forbidden = [token for token in ("UnityEngine.Random", "Mathf.Repeat", "ParticleSystem", "OnRenderImage") if token in runtime]
    checks = {
        "header": magic == b"JSTSPLH1" and version == 1,
        "shape": particles == 384 and frames == 121 and fps == 60.0,
        "finite": bool(np.isfinite(values).all()),
        "bounded": bool(np.max(np.abs(values[:, :, :3])) < 10.0),
        "hidden_wrap": bool(np.all(values[:, (0, frames-1), 3] == 0)),
        "gravity_arc": bool(np.quantile(rise, 0.5) > 0.05),
        "has_visible_secondary_phase": bool(np.count_nonzero(visible) > particles),
        "trajectoryflownet_export_accepted": training.get("network_export_accepted") is True and training.get("fallback") is None,
        "training_hash_matches_asset": training.get("output_sha256") == digest(args.asset),
        "forbidden_runtime_shortcuts_absent": not forbidden,
    }
    report = {
        "passed": all(checks.values()),
        "checks": checks,
        "asset_sha256": digest(args.asset),
        "particles": particles,
        "frames": frames,
        "fps": fps,
        "water_colour": colour,
        "visible_samples": int(np.count_nonzero(visible)),
        "median_rise": float(np.median(rise)),
        "position_min": values[:, :, :3].min((0, 1)).tolist(),
        "position_max": values[:, :, :3].max((0, 1)).tolist(),
        "forbidden_tokens": forbidden,
    }
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
