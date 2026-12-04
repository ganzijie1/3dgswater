#!/usr/bin/env python3
"""Reject translated source views containing voids or severe splat blur."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--pattern", default="*.webp")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-pass-ratio", type=float, default=0.8)
    parser.add_argument("--max-background-fraction", type=float, default=0.05)
    parser.add_argument("--max-dark-void-fraction", type=float, default=0.15)
    parser.add_argument("--min-laplacian-variance", type=float, default=10.0)
    args = parser.parse_args()

    images = sorted(args.directory.glob(args.pattern))
    if not images:
        raise FileNotFoundError(f"no {args.pattern!r} images in {args.directory}")
    rows = []
    for path in images:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"cannot decode {path}")
        maximum = image.max(axis=2)
        minimum = image.min(axis=2)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        # splat-transform background is RGB (46,59,76), represented as BGR here.
        background = np.linalg.norm(
            image.astype(np.float32) - np.array([76.0, 59.0, 46.0], dtype=np.float32), axis=2
        ) < 8.0
        # Missing splats form large, dark, low-chroma clouds rather than exact clear color.
        dark_void = (maximum < 115) & ((maximum - minimum) < 45)
        laplacian_variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        metrics = {
            "background_fraction": float(background.mean()),
            "dark_void_fraction": float(dark_void.mean()),
            "laplacian_variance": laplacian_variance,
            "gray_standard_deviation": float(gray.std()),
        }
        passed = bool(
            metrics["background_fraction"] <= args.max_background_fraction
            and metrics["dark_void_fraction"] <= args.max_dark_void_fraction
            and metrics["laplacian_variance"] >= args.min_laplacian_variance
        )
        rows.append(
            {
                "path": str(path.resolve()),
                "sha256": sha256(path),
                "width": int(image.shape[1]),
                "height": int(image.shape[0]),
                "passed": passed,
                "metrics": metrics,
            }
        )
    passed_count = sum(row["passed"] for row in rows)
    pass_ratio = passed_count / len(rows)
    report = {
        "schema": "jst.visual-source.coverage-report.v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "passed" if pass_ratio >= args.min_pass_ratio else "failed_insufficient_view_coverage",
        "thresholds": {
            "min_pass_ratio": args.min_pass_ratio,
            "max_background_fraction": args.max_background_fraction,
            "max_dark_void_fraction": args.max_dark_void_fraction,
            "min_laplacian_variance": args.min_laplacian_variance,
        },
        "image_count": len(rows),
        "passed_count": passed_count,
        "pass_ratio": pass_ratio,
        "images": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "images"}, indent=2))
    return 0 if report["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
