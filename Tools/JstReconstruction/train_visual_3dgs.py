#!/usr/bin/env python3
"""Run the gated JST Nerfstudio/gsplat training, evaluation, and PLY export."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil
import torch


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


def unity_processes() -> list[int]:
    result: list[int] = []
    for process in psutil.process_iter(("pid", "name")):
        try:
            if str(process.info["name"] or "").lower() == "unity.exe":
                result.append(int(process.info["pid"]))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return result


def executable(name: str) -> Path:
    path = Path(sys.executable).with_name(name + (".exe" if os.name == "nt" else ""))
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def run_logged(command: list[str], log: Path) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("COMMAND " + subprocess.list2cmdline(command) + "\n")
        handle.flush()
        completed = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, text=True)
    if completed.returncode != 0:
        raise RuntimeError(f"command failed with exit code {completed.returncode}; see {log}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=30000)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    dataset = args.dataset.resolve()
    output = args.output.resolve()
    transforms = dataset / "transforms.json"
    dataset_manifest_path = dataset / "dataset_manifest.json"
    water_manifest_path = dataset / "water_mask_manifest.json"
    for path in (transforms, dataset_manifest_path, water_manifest_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    dataset_manifest = read_json(dataset_manifest_path)
    water_manifest = read_json(water_manifest_path)
    if not dataset_manifest.get("ready_for_training"):
        raise RuntimeError("dataset manifest is not ready_for_training")
    if water_manifest.get("status") != "approved_after_visual_review" or not water_manifest.get("training_ready"):
        raise RuntimeError("water masks are not approved for training")
    if dataset_manifest.get("transforms") != transforms.name:
        raise RuntimeError("dataset manifest points to an unexpected transforms file")
    if args.iterations < 1000:
        raise ValueError("iterations must be at least 1000")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; refusing CPU 3DGS training")

    active_unity = unity_processes()
    if active_unity:
        raise RuntimeError(
            "Unity is still running and may exhaust RTX 3060 VRAM; close/exit Unity before training "
            f"(PIDs {active_unity})"
        )

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    experiment = "jst-independent-multiview"
    train = [
        str(executable("ns-train")),
        "splatfacto",
        "--data",
        str(dataset),
        "--output-dir",
        str(output),
        "--experiment-name",
        experiment,
        "--timestamp",
        timestamp,
        "--max-num-iterations",
        str(args.iterations),
        "--vis",
        "tensorboard",
        "--mixed-precision",
        "True",
        "--save-only-latest-checkpoint",
        "True",
        "nerfstudio-data",
        "--eval-mode",
        "filename",
        "--orientation-method",
        "none",
        "--center-method",
        "none",
        "--auto-scale-poses",
        "False",
    ]
    preflight = {
        "schema": "jst.3dgs.training-run.v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "ready_to_execute" if not args.execute else "running",
        "dataset": str(dataset),
        "dataset_manifest_sha256": sha256(dataset_manifest_path),
        "water_manifest_sha256": sha256(water_manifest_path),
        "transforms_sha256": sha256(transforms),
        "method": "nerfstudio splatfacto / gsplat",
        "iterations": args.iterations,
        "cuda_device": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "command": train,
    }
    output.mkdir(parents=True, exist_ok=True)
    run_manifest = output / f"training_run_{timestamp}.json"
    write_json(run_manifest, preflight)
    if not args.execute:
        print(json.dumps(preflight, ensure_ascii=False, indent=2))
        return 0

    train_log = output / f"training_{timestamp}.log"
    run_logged(train, train_log)
    configs = sorted(output.rglob("config.yml"), key=lambda path: path.stat().st_mtime)
    if not configs:
        raise RuntimeError("training completed but no config.yml was produced")
    config = configs[-1]
    evaluation = output / f"evaluation_{timestamp}.json"
    run_logged(
        [str(executable("ns-eval")), "--load-config", str(config), "--output-path", str(evaluation)],
        output / f"evaluation_{timestamp}.log",
    )
    export_dir = output / f"export_{timestamp}"
    run_logged(
        [
            str(executable("ns-export")),
            "gaussian-splat",
            "--load-config",
            str(config),
            "--output-dir",
            str(export_dir),
            "--output-filename",
            "jst_visual_3dgs.ply",
        ],
        output / f"export_{timestamp}.log",
    )
    ply = export_dir / "jst_visual_3dgs.ply"
    if not ply.is_file() or ply.stat().st_size == 0:
        raise RuntimeError("Nerfstudio export did not produce jst_visual_3dgs.ply")
    preflight.update(
        {
            "status": "trained_evaluated_exported_candidate",
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "config": str(config),
            "config_sha256": sha256(config),
            "evaluation": str(evaluation),
            "evaluation_sha256": sha256(evaluation),
            "export_ply": str(ply),
            "export_ply_sha256": sha256(ply),
            "train_log": str(train_log),
            "train_log_sha256": sha256(train_log),
        }
    )
    write_json(run_manifest, preflight)
    print(json.dumps(preflight, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (KeyError, ValueError, RuntimeError, OSError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
