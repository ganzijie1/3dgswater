"""Derive JST water masks from the source panorama without hand polygons.

The falling sheet is detected from a vertically coherent, high-confidence
cyan seed. GrabCut follows the actual image boundary. Row saturation separates
the falling sheet from the pale impact foam so the impact texture can never be
recycled into the waterfall inlet.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d


def derive_waterfall_masks(
    image: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rgb = image[:, :, ::-1].astype(np.float32) / 255.0
    red, green, blue = np.moveaxis(rgb, -1, 0)
    high_confidence = (
        (blue > 0.58)
        & (green > 0.62)
        & (green - red > 0.08)
        & ((green + 1e-3) / (blue + 1e-3) > 0.84)
    ).astype(np.uint8)

    # A waterfall is the tall, vertically coherent cyan component. Horizontal
    # sky and river structures are removed by the vertical opening itself.
    vertical = cv2.morphologyEx(
        high_confidence, cv2.MORPH_OPEN, np.ones((35, 1), np.uint8)
    )
    count, components, stats, _ = cv2.connectedComponentsWithStats(vertical, 8)
    candidates: list[tuple[float, int]] = []
    for component in range(1, count):
        _, _, width, height, area = map(int, stats[component])
        if height > width and area > 100:
            candidates.append((float(area) * height / max(width, 1), component))
    if not candidates:
        raise RuntimeError("No vertically coherent waterfall seed was found")
    seed_id = max(candidates)[1]
    core = (components == seed_id).astype(np.uint8)

    support = cv2.dilate(core, np.ones((35, 35), np.uint8))
    seed = ((high_confidence > 0) & (support > 0)).astype(np.uint8)
    seed = cv2.morphologyEx(seed, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))
    probable = cv2.dilate(seed, np.ones((51, 51), np.uint8))
    grabcut = np.full(image.shape[:2], cv2.GC_BGD, np.uint8)
    grabcut[probable > 0] = cv2.GC_PR_FGD
    grabcut[seed > 0] = cv2.GC_FGD
    background = np.zeros((1, 65), np.float64)
    foreground = np.zeros((1, 65), np.float64)
    cv2.grabCut(
        image,
        grabcut,
        None,
        background,
        foreground,
        8,
        cv2.GC_INIT_WITH_MASK,
    )
    combined = np.isin(grabcut, [cv2.GC_FGD, cv2.GC_PR_FGD]).astype(np.uint8)
    count, components, _, _ = cv2.connectedComponentsWithStats(combined, 8)
    touching = np.unique(components[core > 0])
    touching = touching[touching > 0]
    combined = np.isin(components, touching).astype(np.uint8)
    combined = cv2.morphologyEx(
        combined, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)
    )

    # Impact foam is substantially less saturated than the falling cyan sheet.
    # Find the contiguous high-saturation interval containing the peak; this is
    # an image measurement, not a hand-entered y coordinate.
    saturation = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1]
    rows = np.flatnonzero(combined.any(axis=1))
    row_saturation = np.zeros(image.shape[0], np.float32)
    for row in rows:
        row_saturation[row] = float(saturation[row, combined[row] > 0].mean())
    smooth = gaussian_filter1d(row_saturation, 5)
    peak_row = int(rows[np.argmax(smooth[rows])])
    peak_value = float(smooth[peak_row])
    sheet_rows = smooth >= 0.65 * peak_value
    _, labels, _, _ = cv2.connectedComponentsWithStats(
        sheet_rows[:, None].astype(np.uint8), 4
    )
    sheet_interval = labels[:, 0] == labels[peak_row, 0]
    interval_rows = np.flatnonzero(sheet_interval)
    start = int(interval_rows[0])
    end = int(interval_rows[-1])
    while start > rows[0] and smooth[start - 1] >= 0.45 * peak_value:
        start -= 1

    # The animated waterfall domain remains complete through the impact zone.
    # `impact` is a semantic subset used for audit; it is not cut out of the
    # downward transport, which would visibly freeze the lower third.
    sheet = combined.copy()
    sheet[:start] = 0
    impact = combined.copy()
    impact[: end + 1] = 0
    return sheet, impact, combined


def derive_river_mask(image: np.ndarray, waterfall: np.ndarray) -> np.ndarray:
    """Follow the connected cyan river surface from image evidence.

    The lower panorama half is used only to find a seed.  The final boundary is
    the connected relaxed-colour/GrabCut component touching that seed, never a
    hand-authored polygon or screen-space rectangle.
    """
    rgb = image[:, :, ::-1].astype(np.float32) / 255.0
    red, green, blue = np.moveaxis(rgb, -1, 0)
    height, width = image.shape[:2]
    rows = np.arange(height, dtype=np.int32)[:, None]
    seed_search = rows >= int(round(0.46 * height))
    high_confidence = (
        (blue > 0.56)
        & (green > 0.56)
        & (blue - red > 0.055)
        & (green - red > 0.045)
        & (np.abs(blue - green) < 0.24)
        & seed_search
        & (waterfall == 0)
    ).astype(np.uint8)
    horizontal = cv2.morphologyEx(
        high_confidence, cv2.MORPH_OPEN, np.ones((1, 31), np.uint8)
    )
    count, components, stats, centroids = cv2.connectedComponentsWithStats(
        horizontal, 8
    )
    candidates: list[tuple[float, int]] = []
    for component in range(1, count):
        _, _, component_width, component_height, area = map(
            int, stats[component]
        )
        centroid_y = float(centroids[component, 1])
        if component_width > component_height and centroid_y > 0.52 * height:
            candidates.append(
                (float(area) * component_width / max(component_height, 1), component)
            )
    if not candidates:
        raise RuntimeError("No horizontally coherent river seed was found")
    seed_id = max(candidates)[1]
    core = (components == seed_id).astype(np.uint8)

    brightness = rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    saturation = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1].astype(np.float32) / 255.0
    relaxed_water = (
        (blue > 0.45)
        & (green > 0.47)
        & (blue - red > 0.018)
        & (green - red > 0.025)
        & (rows >= int(round(0.42 * height)))
    )
    nearby = cv2.dilate(core, np.ones((61, 61), np.uint8)) > 0
    highlights = (brightness > 0.72) & (saturation < 0.34) & nearby
    candidate = (relaxed_water | highlights).astype(np.uint8)
    candidate[waterfall > 0] = 0
    candidate = cv2.morphologyEx(
        candidate, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8)
    )

    probable = cv2.dilate(core, np.ones((81, 81), np.uint8))
    grabcut = np.full(image.shape[:2], cv2.GC_BGD, np.uint8)
    grabcut[(probable > 0) & (candidate > 0)] = cv2.GC_PR_FGD
    grabcut[core > 0] = cv2.GC_FGD
    background = np.zeros((1, 65), np.float64)
    foreground = np.zeros((1, 65), np.float64)
    cv2.grabCut(
        image,
        grabcut,
        None,
        background,
        foreground,
        8,
        cv2.GC_INIT_WITH_MASK,
    )
    segmented = np.isin(
        grabcut, [cv2.GC_FGD, cv2.GC_PR_FGD]
    ).astype(np.uint8)
    segmented &= candidate
    count, components, _, _ = cv2.connectedComponentsWithStats(segmented, 8)
    touching = np.unique(components[core > 0])
    touching = touching[touching > 0]
    river = np.isin(components, touching).astype(np.uint8)
    river = cv2.morphologyEx(
        river, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)
    )
    river[waterfall > 0] = 0
    return river


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--sheet", type=Path, required=True)
    parser.add_argument("--impact", type=Path, required=True)
    parser.add_argument("--river", type=Path, required=True)
    parser.add_argument("--diagnostic", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(args.image)
    sheet, impact, waterfall = derive_waterfall_masks(image)
    river = derive_river_mask(image, waterfall)
    args.sheet.parent.mkdir(parents=True, exist_ok=True)
    args.impact.parent.mkdir(parents=True, exist_ok=True)
    args.river.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.sheet), sheet * 255)
    cv2.imwrite(str(args.impact), impact * 255)
    cv2.imwrite(str(args.river), river * 255)
    if args.diagnostic:
        diagnostic = image.copy()
        diagnostic[sheet > 0] = (
            0.35 * diagnostic[sheet > 0] + 0.65 * np.array([30, 30, 255])
        ).astype(np.uint8)
        diagnostic[impact > 0] = (
            0.35 * diagnostic[impact > 0] + 0.65 * np.array([30, 255, 255])
        ).astype(np.uint8)
        diagnostic[river > 0] = (
            0.35 * diagnostic[river > 0] + 0.65 * np.array([255, 80, 30])
        ).astype(np.uint8)
        args.diagnostic.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.diagnostic), diagnostic)
    report_path = args.report or args.river.with_suffix(".json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "source_image": str(args.image.resolve()),
        "source_sha256": sha256(args.image),
        "method": "image-derived vertical/horizontal seeds plus GrabCut connected components",
        "final_boundary": "source-image colour and connectivity; no hand polygon",
        "sheet_pixels": int(np.count_nonzero(sheet)),
        "impact_pixels": int(np.count_nonzero(impact)),
        "river_pixels": int(np.count_nonzero(river)),
        "waterfall_river_overlap_pixels": int(
            np.count_nonzero((waterfall > 0) & (river > 0))
        ),
        "sheet_sha256": sha256(args.sheet),
        "impact_sha256": sha256(args.impact),
        "river_sha256": sha256(args.river),
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"sheet_pixels={np.count_nonzero(sheet)} "
        f"impact_pixels={np.count_nonzero(impact)} "
        f"river_pixels={np.count_nonzero(river)}"
    )


if __name__ == "__main__":
    main()
