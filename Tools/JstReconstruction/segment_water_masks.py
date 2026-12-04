#!/usr/bin/env python3
"""Create semantic water masks with NVIDIA SegFormer ADE20K.

The model has explicit water, river, sea, swimming-pool, waterfall, fountain,
and lake labels.  Masks remain candidates until the generated review sheet and
coverage report are accepted; this script never silently marks a dataset ready.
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

import cv2
import numpy as np
import torch
import torch.nn.functional as functional
from PIL import Image, ImageDraw
from transformers import AutoImageProcessor, SegformerForSemanticSegmentation


MODEL_ID = "nvidia/segformer-b5-finetuned-ade-640-640"
WATER_LABELS = (
    "water",
    "river",
    "sea",
    "swimming pool",
    "waterfall",
    "fountain",
    "lake",
)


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
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    temporary.replace(path)


def load_model(device: str, model_source: str) -> tuple[Any, Any, torch.device, dict[str, int]]:
    resolved = torch.device(device)
    processor = AutoImageProcessor.from_pretrained(model_source)
    model = SegformerForSemanticSegmentation.from_pretrained(model_source)
    model.eval().to(resolved)
    label2id = {str(name).strip().lower(): int(index) for name, index in model.config.label2id.items()}
    missing = [name for name in WATER_LABELS if name not in label2id]
    if missing:
        raise RuntimeError(f"model config is missing required water labels: {missing}")
    return processor, model, resolved, {name: label2id[name] for name in WATER_LABELS}


def segment(
    image: Image.Image,
    processor: Any,
    model: Any,
    device: torch.device,
    water_ids: dict[str, int],
    dilation_pixels: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    rgb = image.convert("RGB")
    inputs = processor(images=rgb, return_tensors="pt")
    inputs = {name: value.to(device) for name, value in inputs.items()}
    with torch.inference_mode():
        logits = model(**inputs).logits
        logits = functional.interpolate(
            logits,
            size=(rgb.height, rgb.width),
            mode="bilinear",
            align_corners=False,
        )
        probabilities = torch.softmax(logits, dim=1)
        confidence, labels = torch.max(probabilities, dim=1)
    labels_np = labels[0].cpu().numpy()
    confidence_np = confidence[0].cpu().numpy()
    dynamic = np.isin(labels_np, list(water_ids.values())).astype(np.uint8)
    raw_pixels = int(dynamic.sum())
    if dilation_pixels > 0 and raw_pixels > 0:
        diameter = dilation_pixels * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
        dynamic = cv2.dilate(dynamic, kernel, iterations=1)
    water_confidences = confidence_np[np.isin(labels_np, list(water_ids.values()))]
    per_label = {
        name: int(np.count_nonzero(labels_np == label_id)) for name, label_id in water_ids.items()
    }
    stats = {
        "width": rgb.width,
        "height": rgb.height,
        "raw_water_pixels": raw_pixels,
        "dilated_water_pixels": int(dynamic.sum()),
        "water_fraction": float(dynamic.mean()),
        "mean_water_confidence": (
            float(water_confidences.mean()) if water_confidences.size else None
        ),
        "water_pixels_by_label": per_label,
    }
    return dynamic, stats


def save_masks(image: Image.Image, dynamic: np.ndarray, dynamic_path: Path, static_path: Path) -> None:
    dynamic_path.parent.mkdir(parents=True, exist_ok=True)
    static_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(dynamic * 255, mode="L").save(dynamic_path)
    Image.fromarray((1 - dynamic) * 255, mode="L").save(static_path)


def overlay(image: Image.Image, dynamic: np.ndarray) -> Image.Image:
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    tint = np.zeros_like(rgb)
    tint[..., 0] = 255.0
    alpha = (dynamic.astype(np.float32) * 0.55)[..., None]
    result = rgb * (1.0 - alpha) + tint * alpha
    return Image.fromarray(np.clip(result, 0, 255).astype(np.uint8), mode="RGB")


def command_image(args: argparse.Namespace) -> int:
    processor, model, device, water_ids = load_model(args.device, args.model)
    local_weights = Path(args.model) / "pytorch_model.bin"
    with Image.open(args.image) as image:
        dynamic, stats = segment(image, processor, model, device, water_ids, args.dilation_pixels)
        save_masks(image, dynamic, args.dynamic_mask, args.static_mask)
        review = overlay(image, dynamic)
        args.overlay.parent.mkdir(parents=True, exist_ok=True)
        review.save(args.overlay)
    result = {
        "schema": "jst.water-segmentation.smoke.v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model": MODEL_ID,
        "model_source": str(Path(args.model).resolve()) if Path(args.model).is_dir() else args.model,
        "model_weights_sha256": sha256(local_weights) if local_weights.is_file() else None,
        "model_revision": model.config._commit_hash,
        "water_label_ids": water_ids,
        "device": str(device),
        "dilation_pixels": args.dilation_pixels,
        "input": str(args.image.resolve()),
        "input_sha256": sha256(args.image),
        "dynamic_mask": str(args.dynamic_mask.resolve()),
        "dynamic_mask_sha256": sha256(args.dynamic_mask),
        "static_mask": str(args.static_mask.resolve()),
        "static_mask_sha256": sha256(args.static_mask),
        "overlay": str(args.overlay.resolve()),
        "stats": stats,
        "status": "candidate_requires_visual_review",
    }
    if args.manifest:
        write_json(args.manifest, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def make_contact_sheet(items: list[tuple[str, Image.Image]], output: Path) -> None:
    if not items:
        raise ValueError("cannot build an empty review sheet")
    thumb_width, thumb_height = 480, 270
    columns = 3
    rows = math.ceil(len(items) / columns)
    sheet = Image.new("RGB", (columns * thumb_width, rows * (thumb_height + 28)), "#20242a")
    draw = ImageDraw.Draw(sheet)
    for index, (name, image) in enumerate(items):
        x = (index % columns) * thumb_width
        y = (index // columns) * (thumb_height + 28)
        tile = image.copy()
        tile.thumbnail((thumb_width, thumb_height), Image.Resampling.LANCZOS)
        sheet.paste(tile, (x, y))
        draw.text((x + 6, y + thumb_height + 5), name, fill="white")
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output)


def command_dataset(args: argparse.Namespace) -> int:
    plan = read_json(args.plan)
    capture = read_json(args.rgb_manifest)
    if plan.get("schema") != "jst.multiview.capture-plan.v1":
        raise ValueError("unexpected capture plan schema")
    if capture.get("schema") != "jst.multiview.rgb-capture.v1":
        raise ValueError("unexpected RGB capture manifest schema")
    if capture.get("plan_sha256") != sha256(args.plan):
        raise ValueError("RGB capture manifest does not match the capture plan")
    if capture.get("captured_frame_count") != len(capture.get("frames", [])):
        raise ValueError("RGB capture manifest frame count mismatch")

    plan_frames = {frame["frame_id"]: frame for frame in plan.get("frames", [])}
    processor, model, device, water_ids = load_model(args.device, args.model)
    local_weights = Path(args.model) / "pytorch_model.bin"
    root = args.plan.parent.resolve()
    results: list[dict[str, Any]] = []
    review_candidates: list[tuple[str, Image.Image]] = []
    captured_frames = capture["frames"]
    review_indices = set(
        np.linspace(0, max(0, len(captured_frames) - 1), min(args.review_count, len(captured_frames)), dtype=int).tolist()
    )
    for index, captured in enumerate(captured_frames):
        frame_id = captured["frame_id"]
        frame = plan_frames.get(frame_id)
        if frame is None:
            raise ValueError(f"RGB manifest frame is absent from capture plan: {frame_id}")
        rgb_path = (root / frame["rgb_path"]).resolve()
        if not rgb_path.is_file() or sha256(rgb_path) != captured["sha256"]:
            raise ValueError(f"RGB file missing or hash mismatch: {frame_id}")
        dynamic_path = (root / frame["dynamic_mask_path"]).resolve()
        static_path = (root / frame["static_mask_path"]).resolve()
        with Image.open(rgb_path) as image:
            dynamic, stats = segment(
                image, processor, model, device, water_ids, args.dilation_pixels
            )
            save_masks(image, dynamic, dynamic_path, static_path)
            if index in review_indices:
                review_candidates.append((frame_id, overlay(image, dynamic)))
        results.append(
            {
                "frame_id": frame_id,
                "rgb_path": frame["rgb_path"],
                "dynamic_mask_path": frame["dynamic_mask_path"],
                "dynamic_mask_sha256": sha256(dynamic_path),
                "static_mask_path": frame["static_mask_path"],
                "static_mask_sha256": sha256(static_path),
                "stats": stats,
            }
        )
        if (index + 1) % 25 == 0 or index + 1 == len(captured_frames):
            print(f"segmented {index + 1}/{len(captured_frames)}", file=sys.stderr)

    sheet_path = root / "water_mask_review.png"
    make_contact_sheet(review_candidates, sheet_path)
    water_fractions = [entry["stats"]["water_fraction"] for entry in results]
    frames_with_water = sum(value > 0.0 for value in water_fractions)
    manifest = {
        "schema": "jst.water-segmentation.dataset.v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "candidate_requires_visual_review",
        "model": MODEL_ID,
        "model_source": str(Path(args.model).resolve()) if Path(args.model).is_dir() else args.model,
        "model_weights_sha256": sha256(local_weights) if local_weights.is_file() else None,
        "model_revision": model.config._commit_hash,
        "water_label_ids": water_ids,
        "device": str(device),
        "dilation_pixels": args.dilation_pixels,
        "capture_plan": str(args.plan.resolve()),
        "capture_plan_sha256": sha256(args.plan),
        "rgb_manifest": str(args.rgb_manifest.resolve()),
        "rgb_manifest_sha256": sha256(args.rgb_manifest),
        "frame_count": len(results),
        "frames_with_water": frames_with_water,
        "frames_with_water_fraction": frames_with_water / len(results),
        "minimum_water_fraction": min(water_fractions),
        "median_water_fraction": float(np.median(water_fractions)),
        "maximum_water_fraction": max(water_fractions),
        "review_sheet": str(sheet_path),
        "review_sheet_sha256": sha256(sheet_path),
        "frames": results,
        "training_ready": False,
        "training_blocker": "water masks require visual boundary/coverage review",
    }
    write_json(root / "water_mask_manifest.json", manifest)
    print(json.dumps({key: value for key, value in manifest.items() if key != "frames"}, ensure_ascii=False, indent=2))
    return 0


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    sub = root.add_subparsers(dest="command", required=True)
    image = sub.add_parser("image")
    image.add_argument("--image", type=Path, required=True)
    image.add_argument("--dynamic-mask", type=Path, required=True)
    image.add_argument("--static-mask", type=Path, required=True)
    image.add_argument("--overlay", type=Path, required=True)
    image.add_argument("--manifest", type=Path)
    image.add_argument("--device", default="cpu")
    image.add_argument("--model", default=MODEL_ID)
    image.add_argument("--dilation-pixels", type=int, default=3)
    image.set_defaults(func=command_image)

    dataset = sub.add_parser("dataset")
    dataset.add_argument("--plan", type=Path, required=True)
    dataset.add_argument("--rgb-manifest", type=Path, required=True)
    dataset.add_argument("--device", default="cuda")
    dataset.add_argument("--model", default=MODEL_ID)
    dataset.add_argument("--dilation-pixels", type=int, default=3)
    dataset.add_argument("--review-count", type=int, default=12)
    dataset.set_defaults(func=command_dataset)
    return root


def main() -> int:
    args = parser().parse_args()
    if args.dilation_pixels < 0 or args.dilation_pixels > 32:
        raise ValueError("--dilation-pixels must be between 0 and 32")
    return int(args.func(args))


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (KeyError, ValueError, RuntimeError, OSError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
