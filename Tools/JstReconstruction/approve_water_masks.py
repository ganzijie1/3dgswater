#!/usr/bin/env python3
"""Validate candidate water masks and record an explicit visual-review approval."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


ACK = "I_REVIEWED_WATER_SOLID_BOUNDARIES"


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


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--visual-review-ack", required=True)
    args = parser.parse_args()
    if args.visual_review_ack != ACK:
        raise RuntimeError(f"visual review not acknowledged; expected {ACK}")

    manifest = read_json(args.manifest)
    if manifest.get("schema") != "jst.water-segmentation.dataset.v1":
        raise ValueError("unexpected water mask manifest schema")
    if manifest.get("status") != "candidate_requires_visual_review":
        raise RuntimeError(f"manifest is not a review candidate: {manifest.get('status')!r}")
    plan_path = Path(manifest["capture_plan"])
    if not plan_path.is_file() or sha256(plan_path) != manifest.get("capture_plan_sha256"):
        raise RuntimeError("capture plan is missing or changed after segmentation")
    plan = read_json(plan_path)
    plan_frames = {frame["frame_id"]: frame for frame in plan.get("frames", [])}
    root = plan_path.parent.resolve()
    entries = manifest.get("frames", [])
    if len(entries) != manifest.get("frame_count") or len(entries) != len(plan_frames):
        raise RuntimeError("water mask manifest does not cover every planned frame")

    water_frames = 0
    for entry in entries:
        frame_id = entry["frame_id"]
        frame = plan_frames.get(frame_id)
        if frame is None:
            raise RuntimeError(f"mask entry is absent from plan: {frame_id}")
        dynamic = (root / frame["dynamic_mask_path"]).resolve()
        static = (root / frame["static_mask_path"]).resolve()
        if not dynamic.is_file() or not static.is_file():
            raise FileNotFoundError(f"missing mask pair for {frame_id}")
        if sha256(dynamic) != entry["dynamic_mask_sha256"]:
            raise RuntimeError(f"dynamic mask changed after segmentation: {frame_id}")
        if sha256(static) != entry["static_mask_sha256"]:
            raise RuntimeError(f"static mask changed after segmentation: {frame_id}")
        with Image.open(dynamic) as image:
            dynamic_pixels = np.asarray(image.convert("L"), dtype=np.uint8)
        with Image.open(static) as image:
            static_pixels = np.asarray(image.convert("L"), dtype=np.uint8)
        if dynamic_pixels.shape != static_pixels.shape:
            raise RuntimeError(f"mask dimensions disagree: {frame_id}")
        if not np.all(np.isin(dynamic_pixels, (0, 255))) or not np.all(np.isin(static_pixels, (0, 255))):
            raise RuntimeError(f"masks are not binary: {frame_id}")
        if not np.all(dynamic_pixels.astype(np.uint16) + static_pixels.astype(np.uint16) == 255):
            raise RuntimeError(f"static/dynamic masks are not exact complements: {frame_id}")
        fraction = float(np.count_nonzero(dynamic_pixels) / dynamic_pixels.size)
        if fraction >= 0.95:
            raise RuntimeError(f"implausible water coverage >=95%: {frame_id}")
        water_frames += fraction > 0.0
    if water_frames == 0:
        raise RuntimeError("no frame contains any segmented water")
    review_sheet = Path(manifest["review_sheet"])
    if not review_sheet.is_file() or sha256(review_sheet) != manifest.get("review_sheet_sha256"):
        raise RuntimeError("review sheet is missing or changed")

    manifest["status"] = "approved_after_visual_review"
    manifest["training_ready"] = True
    manifest["approved_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["approval_ack"] = ACK
    manifest["validated_frame_count"] = len(entries)
    manifest["validated_water_frame_count"] = water_frames
    write_json(args.manifest, manifest)
    print(
        json.dumps(
            {
                "status": manifest["status"],
                "frame_count": len(entries),
                "water_frame_count": water_frames,
                "review_sheet": str(review_sheet),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (KeyError, ValueError, RuntimeError, OSError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
