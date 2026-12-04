"""Decode JST-2 SPZ positions/colours and build an auditable water mask.

This is an offline data-preparation tool. It never edits the source SPZ.
The coordinate conversion matches PlayCanvasSpzReader's default RUB -> Unity
RUF conversion: x and y are preserved and z is negated.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import zstandard
import cv2
from scipy.ndimage import distance_transform_edt, minimum_filter


MAGIC = 0x5053474E
HEADER_SIZE = 32
SH_C0 = 0.28209479177387814
COLOR_SCALE = 0.15

WATERFALL_INTERIOR_MAX_SUPPORT = 0.80
CANONICAL_VERTICAL_FOV_DEGREES = 100.0
CANONICAL_ASPECT = 2560.0 / 1440.0
def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def smoothstep(edge0: float, edge1: float, value: np.ndarray) -> np.ndarray:
    t = np.clip((value - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def decode_fixed24(values: np.ndarray) -> np.ndarray:
    packed = (
        values[:, 0].astype(np.int32)
        | (values[:, 1].astype(np.int32) << 8)
        | (values[:, 2].astype(np.int32) << 16)
    )
    return np.where((packed & 0x800000) != 0, packed | ~0xFFFFFF, packed)


def read_spz(
    path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    with path.open("rb") as handle:
        header = handle.read(HEADER_SIZE)
        magic, version, count = struct.unpack_from("<III", header, 0)
        sh_degree, fractional_bits, flags, stream_count = struct.unpack_from(
            "<4B", header, 12
        )
        toc_offset = struct.unpack_from("<I", header, 16)[0]
        if magic != MAGIC or version != 4:
            raise ValueError("JST extractor requires an SPZ v4 NGSP container")
        if flags & 0x2:
            raise ValueError("Coordinate-system extensions must be audited explicitly")
        expected_streams = 6 if sh_degree > 0 else 5
        if stream_count != expected_streams:
            raise ValueError(f"Unexpected SPZ stream count: {stream_count}")
        handle.seek(toc_offset)
        toc = [struct.unpack("<QQ", handle.read(16)) for _ in range(stream_count)]
        streams = []
        decoder = zstandard.ZstdDecompressor()
        for compressed_size, raw_size in toc:
            compressed = handle.read(compressed_size)
            raw = decoder.decompress(compressed, max_output_size=raw_size)
            if len(raw) != raw_size:
                raise ValueError("SPZ stream decompressed to an unexpected length")
            streams.append(raw)

    raw_positions = np.frombuffer(streams[0], dtype=np.uint8).reshape(count, 9)
    xyz = np.stack(
        [
            decode_fixed24(raw_positions[:, 0:3]),
            decode_fixed24(raw_positions[:, 3:6]),
            decode_fixed24(raw_positions[:, 6:9]),
        ],
        axis=1,
    ).astype(np.float32)
    xyz /= float(1 << fractional_bits)
    xyz[:, 2] *= -1.0  # default RUB storage -> Unity RUF

    raw_color = np.frombuffer(streams[2], dtype=np.uint8).reshape(count, 3)
    dc = (raw_color.astype(np.float32) / 255.0 - 0.5) / COLOR_SCALE
    rgb = np.clip(dc * SH_C0 + 0.5, 0.0, 1.0)
    alpha = np.frombuffer(streams[1], dtype=np.uint8).astype(np.float32) / 255.0
    raw_scale = np.frombuffer(streams[3], dtype=np.uint8).reshape(count, 3)
    scales = np.exp(raw_scale.astype(np.float32) / 16.0 - 10.0)
    metadata = {
        "version": version,
        "count": count,
        "sh_degree": sh_degree,
        "fractional_bits": fractional_bits,
        "source_coordinates": "RUB (implicit)",
        "unity_coordinates": "RUF",
    }
    return xyz, rgb, alpha, scales, metadata


def water_colour_score(rgb: np.ndarray) -> np.ndarray:
    cyan = (
        smoothstep(0.14, 0.27, rgb[:, 2] - rgb[:, 0])
        * smoothstep(0.075, 0.18, rgb[:, 1] - rgb[:, 0])
        * smoothstep(-0.055, 0.025, rgb[:, 2] - rgb[:, 1])
        * smoothstep(0.40, 0.58, rgb[:, 2])
    )
    brightness = rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    foam = smoothstep(0.72, 0.91, brightness) * smoothstep(
        0.025, 0.095, np.minimum(rgb[:, 1], rgb[:, 2]) - rgb[:, 0]
    )
    return np.maximum(cyan, foam)


def inside_box(points: np.ndarray, center: np.ndarray, extents: np.ndarray) -> np.ndarray:
    return np.all(np.abs(points - center) <= extents, axis=1)


def support_inside_box(
    points: np.ndarray,
    support: np.ndarray,
    center: np.ndarray,
    extents: np.ndarray,
) -> np.ndarray:
    """Require each Gaussian's conservative 3-sigma support to stay in-domain."""
    return np.all(np.abs(points - center) + support[:, None] <= extents, axis=1)


def inside_polygon(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Vectorized even/odd screen-space polygon test."""
    x = points[:, 0]
    y = points[:, 1]
    result = np.zeros(len(points), dtype=bool)
    for start, end in zip(polygon, np.roll(polygon, -1, axis=0)):
        spans = (start[1] > y) != (end[1] > y)
        intersection = (
            (end[0] - start[0])
            * (y - start[1])
            / (end[1] - start[1] + 1e-12)
            + start[0]
        )
        result ^= spans & (x < intersection)
    return result


def polygon_edge_distance(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Return distance to the closest contour edge in normalized screen space."""
    distance = np.full(len(points), np.inf, dtype=np.float32)
    for index in range(len(polygon)):
        start = polygon[index]
        end = polygon[(index + 1) % len(polygon)]
        edge = end - start
        denominator = float(np.dot(edge, edge))
        projection = np.clip(((points - start) @ edge) / denominator, 0.0, 1.0)
        closest = start + projection[:, None] * edge
        distance = np.minimum(
            distance, np.linalg.norm(points - closest, axis=1)
        )
    return distance


def canonical_screen_positions(points: np.ndarray) -> np.ndarray:
    """Project Unity RUF points through the identity JST player camera."""
    tan_half_fov = np.tan(np.deg2rad(CANONICAL_VERTICAL_FOV_DEGREES) * 0.5)
    depth = points[:, 2]
    safe_depth = np.where(np.abs(depth) > 1e-5, depth, 1e-5)
    return np.stack(
        [
            0.5
            + 0.5
            * points[:, 0]
            / (safe_depth * tan_half_fov * CANONICAL_ASPECT),
            0.5 - 0.5 * points[:, 1] / (safe_depth * tan_half_fov),
        ],
        axis=1,
    ).astype(np.float32)


def panorama_positions(points: np.ndarray) -> np.ndarray:
    """Project Unity RUF positions into the source equirectangular panorama."""
    radius = np.maximum(np.linalg.norm(points, axis=1), 1e-6)
    return np.stack(
        [
            (np.arctan2(points[:, 0], points[:, 2]) / (2.0 * np.pi) + 0.5) % 1.0,
            0.5 - np.arcsin(np.clip(points[:, 1] / radius, -1.0, 1.0)) / np.pi,
        ],
        axis=1,
    ).astype(np.float32)


def visible_mask_owners(
    points: np.ndarray,
    support: np.ndarray,
    alpha: np.ndarray,
    mask: np.ndarray,
    appearance_score: np.ndarray,
    maximum_support: float,
    semantic_rescue_threshold: float | None,
    semantic_rescue_depth: float,
    minimum_appearance_score: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Map a semantic panorama mask to only its visible Gaussian depth layer."""
    height, width = mask.shape
    uv = panorama_positions(points)
    x = np.clip((uv[:, 0] * width).astype(np.int32), 0, width - 1)
    y = np.clip((uv[:, 1] * height).astype(np.int32), 0, height - 1)
    radius = np.linalg.norm(points, axis=1).astype(np.float32)
    nearest = np.full((height, width), np.inf, np.float32)
    np.minimum.at(nearest, (y, x), radius)
    empty = ~np.isfinite(nearest)
    indices = distance_transform_edt(
        empty, return_distances=False, return_indices=True
    )
    nearest = minimum_filter(nearest[tuple(indices)], size=7, mode="nearest")
    # A generous depth slab admitted cliff Gaussians behind the translucent
    # sheet. Their brown colours were then advected as isolated droplets. Keep
    # either the measured front layer or pixels with direct water-appearance
    # evidence; hidden non-water geometry remains static.
    depth_delta = radius - nearest[y, x]
    front_layer = depth_delta <= np.maximum(1.25 * support, 0.20)
    # A waterfall is a translucent volume, not a single opaque depth surface.
    # The former 0.45 depth cap discarded most of the lower falling sheet. The
    # measured sheet has a 1.5-unit semantic-water depth envelope; retain those
    # layers while rejecting distant sky/terrain that projects into the mask.
    semantic_water = np.zeros(len(points), dtype=bool)
    if semantic_rescue_threshold is not None:
        semantic_water = (
            (appearance_score >= semantic_rescue_threshold)
            & (depth_delta <= semantic_rescue_depth)
        )
    visible = front_layer | semantic_water
    owner = (
        (mask[y, x] > 0)
        & visible
        & (alpha > 0.01)
        & (support <= maximum_support)
    )
    if minimum_appearance_score is not None:
        owner &= appearance_score >= minimum_appearance_score
    # A centre-only mask test is insufficient for Gaussian splats: a centre
    # can be inside the measured waterfall while its visible 3-sigma support
    # crosses onto cliff or sky.  Compare the source-mask distance field with
    # each splat's conservative angular footprint.  Boundary splats remain in
    # the owner set (and therefore keep the original sheet fully covered), but
    # receive zero transported appearance until their complete footprint is
    # inside the measured semantic silhouette.
    edge_distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    angular_support = np.arctan2(support, np.maximum(radius, 1e-6))
    footprint_pixels = np.maximum(
        angular_support * width / (2.0 * np.pi),
        angular_support * height / np.pi,
    )
    containment = edge_distance[y, x] / np.maximum(footprint_pixels, 1e-6)
    confidence = smoothstep(1.0, 1.75, containment).astype(np.float32)
    return owner, confidence


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--waterfall-mask", type=Path, required=True)
    parser.add_argument("--impact-mask", type=Path, required=True)
    parser.add_argument("--river-mask", type=Path, required=True)
    args = parser.parse_args()

    positions, colours, alpha, scales, metadata = read_spz(args.input)
    support = 3.0 * np.max(scales, axis=1)
    water_score = water_colour_score(colours)
    water = water_score >= 0.55
    waterfall_mask = cv2.imread(str(args.waterfall_mask), cv2.IMREAD_GRAYSCALE)
    impact_mask = cv2.imread(str(args.impact_mask), cv2.IMREAD_GRAYSCALE)
    river_mask = cv2.imread(str(args.river_mask), cv2.IMREAD_GRAYSCALE)
    if waterfall_mask is None or impact_mask is None or river_mask is None:
        raise FileNotFoundError("Water semantic masks must exist before extraction")
    river_mask = river_mask.copy()
    river_mask[waterfall_mask > 0] = 0
    waterfall, waterfall_confidence = visible_mask_owners(
        positions,
        support,
        alpha,
        waterfall_mask,
        water_score,
        WATERFALL_INTERIOR_MAX_SUPPORT,
        0.15,
        1.5,
    )
    impact, _ = visible_mask_owners(
        positions,
        support,
        alpha,
        impact_mask,
        water_score,
        WATERFALL_INTERIOR_MAX_SUPPORT,
        0.15,
        1.5,
    )
    # The river is selected from the same authoritative panorama semantic mask
    # and its frontmost Gaussian depth layer.  No legacy asset-space box or
    # guessed surface height participates in ownership.
    river_support_limit = float(np.quantile(support, 0.995))
    river, river_confidence = visible_mask_owners(
        positions,
        support,
        alpha,
        river_mask,
        water_score,
        river_support_limit,
        None,
        0.0,
        0.15,
    )

    # Labels are exclusive by construction: 0 solid/unowned, 1 waterfall,
    # 2 reserved impact foam, 3 river. The complete waterfall mask currently
    # includes its impact subset so the lower sheet does not freeze.
    labels = np.zeros(len(positions), dtype=np.uint8)
    # Stored colour is not a reliable ownership cue for this sheet: its dark
    # vertical streaks and pale highlights are essential visible contributors.
    # Assign only Gaussian centres inside the measured waterfall silhouette.
    # This fixed owner set is camera-independent at runtime and needs no
    # screen-space fragment patch.
    # The impact mask is retained for auditing. Since it is a subset of the
    # complete waterfall mask, it does not become a competing owner.
    # The accepted river owner set is protected. At the two-pixel waterfall
    # hand-off the river keeps ownership, so repairing the sheet cannot alter
    # a single river transport record.
    waterfall &= ~river
    impact &= ~waterfall & ~river
    labels[waterfall] = 1
    labels[impact] = 2
    labels[river] = 3

    duplicate_count = int(
        np.count_nonzero(waterfall.astype(np.uint8) + impact.astype(np.uint8) + river.astype(np.uint8) > 1)
    )
    if duplicate_count:
        raise RuntimeError(f"Water ownership is not exclusive: {duplicate_count} duplicates")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        positions=positions,
        colours=colours,
        alpha=alpha,
        scales=scales,
        support=support,
        labels=labels,
        waterfall_confidence=waterfall_confidence,
        river_confidence=river_confidence,
    )
    report = {
        **metadata,
        "source_sha256": sha256(args.input),
        "output": str(args.output.resolve()),
        "label_counts": {
            "solid_or_unowned": int(np.count_nonzero(labels == 0)),
            "waterfall": int(np.count_nonzero(labels == 1)),
            "impact": int(np.count_nonzero(labels == 2)),
            "river": int(np.count_nonzero(labels == 3)),
        },
        "duplicate_ownership": duplicate_count,
        "segmentation_contract": {
            "support_sigma": 3.0,
            "waterfall_interior_max_support": WATERFALL_INTERIOR_MAX_SUPPORT,
            "waterfall_segmentation": "source_panorama_semantic_mask_plus_visible_depth_layer",
            "waterfall_transport_boundary": "three_sigma_angular_footprint_inside_source_semantic_mask",
            "waterfall_transport_containment_ramp": [1.0, 1.75],
            "visible_depth_layer": "front_1.25_support_or_0.20_world_units_plus_masked_semantic_water_within_1.5",
            "semantic_water_rescue_threshold": 0.15,
            "waterfall_mask": str(args.waterfall_mask.resolve()),
            "impact_mask": str(args.impact_mask.resolve()),
            "river_mask": str(args.river_mask.resolve()),
            "waterfall_mask_sha256": sha256(args.waterfall_mask),
            "impact_mask_sha256": sha256(args.impact_mask),
            "river_mask_sha256": sha256(args.river_mask),
            "canonical_vertical_fov_degrees": CANONICAL_VERTICAL_FOV_DEGREES,
            "canonical_aspect": CANONICAL_ASPECT,
            "river_segmentation": "source_panorama_semantic_mask_plus_front_visible_depth_layer",
            "river_minimum_water_appearance_score": 0.15,
            "river_support_limit": river_support_limit,
            "impact_transport": "semantic_subset_of_complete_open-outlet_waterfall",
        },
        "position_bounds": {
            "minimum": positions.min(axis=0).tolist(),
            "maximum": positions.max(axis=0).tolist(),
        },
    }
    report_path = args.output.with_suffix(".json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
