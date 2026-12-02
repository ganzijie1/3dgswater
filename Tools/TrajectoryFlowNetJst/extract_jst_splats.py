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


MAGIC = 0x5053474E
HEADER_SIZE = 32
SH_C0 = 0.28209479177387814
COLOR_SCALE = 0.15

WATERFALL_CENTER = np.array([-4.55, 3.5, 7.65], dtype=np.float32)
WATERFALL_EXTENTS = np.array([2.35, 4.4, 1.6], dtype=np.float32)
RIVER_CENTER = np.array([0.0, -0.15, 6.15], dtype=np.float32)
RIVER_EXTENTS = np.array([5.6, 0.75, 8.4], dtype=np.float32)
RIVER_SURFACE_Y = -0.205
RIVER_SURFACE_HALF_THICKNESS = 0.115
WATERFALL_MAX_SUPPORT = 0.30
RIVER_MAX_SUPPORT = 0.105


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    positions, colours, alpha, scales, metadata = read_spz(args.input)
    support = 3.0 * np.max(scales, axis=1)
    water = water_colour_score(colours) >= 0.55
    waterfall_volume = support_inside_box(
        positions, support, WATERFALL_CENTER, WATERFALL_EXTENTS
    )
    river_volume = support_inside_box(positions, support, RIVER_CENTER, RIVER_EXTENTS)
    river_min_y = RIVER_SURFACE_Y - RIVER_SURFACE_HALF_THICKNESS
    river_max_y = RIVER_SURFACE_Y + RIVER_SURFACE_HALF_THICKNESS

    # Labels are exclusive by construction: 0 solid/unowned, 1 waterfall,
    # 2 impact foam, 3 river. The impact band owns the hand-off region.
    labels = np.zeros(len(positions), dtype=np.uint8)
    # The compressed waterfall contains pale blue values that the earlier
    # saturated-cyan threshold discarded.  Its audited 3-D sheet volume is
    # narrow, so admit only blue-dominant bright points inside that volume.
    waterfall_colour = (
        (colours[:, 2] - colours[:, 0] > 0.05)
        & (colours[:, 1] - colours[:, 0] > 0.02)
        & (colours[:, 2] > 0.55)
        & (colours[:, 1] > 0.50)
    )
    waterfall = (
        waterfall_colour
        & waterfall_volume
        & (positions[:, 1] > river_max_y + 0.18)
        & (support <= WATERFALL_MAX_SUPPORT)
    )
    # Impact foam remains fixed until it has its own non-overlapping mask.  It
    # must never inherit the falling-sheet or river transport by proximity.
    impact = np.zeros(len(positions), dtype=bool)
    river = (
        water
        & river_volume
        & (positions[:, 1] >= river_min_y)
        & (positions[:, 1] <= river_max_y)
        & (support <= RIVER_MAX_SUPPORT)
        & ~waterfall
    )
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
            "waterfall_max_support": WATERFALL_MAX_SUPPORT,
            "river_max_support": RIVER_MAX_SUPPORT,
            "river_surface_y": RIVER_SURFACE_Y,
            "river_surface_half_thickness": RIVER_SURFACE_HALF_THICKNESS,
            "impact_transport": "disabled_pending_separate_mask",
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
