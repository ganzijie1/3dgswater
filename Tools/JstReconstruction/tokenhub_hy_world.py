#!/usr/bin/env python3
"""Fail-closed TokenHub Hy-World 2.1 scene client.

The client never accepts a key on the command line and never writes it to disk.
Submitting a paid job requires both an injected TOKENHUB_API_KEY and an exact
cost acknowledgement string.  Preflight is always free and does not call the
remote API.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


MODEL = "hy-world2-scene"
SUBMIT_URL = "https://tokenhub.tencentmaas.com/v1/wand/hunyuan-video/world2-scene"
TASK_URL = "https://tokenhub.tencentmaas.com/v1/wand/hunyuan-video/tasks/{task_id}"
KEY_ENV = "TOKENHUB_API_KEY"
EXACT_COST_ACK = "I_AUTHORIZE_CNY_80"
RESULT_FIELDS = {
    "image_url": "preview.png",
    "super_resolution_image_url": "preview_super_resolution.png",
    "scene_url": "scene.spz",
    "point_url": "points.ply",
    "mesh_url": "collision_full.ply",
    "mesh_simplified_url": "collision_simplified.ply",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    temporary.replace(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def public_image_url(value: str) -> str:
    if not value.startswith(("https://", "http://")):
        raise ValueError("image_url must be a publicly reachable HTTP(S) URL")
    return value


def build_payload(args: argparse.Namespace) -> dict[str, str]:
    has_prompt = bool(args.prompt)
    has_image = bool(args.image_url)
    if has_prompt == has_image:
        raise ValueError("provide exactly one of --prompt or --image-url")
    payload = {"model": MODEL}
    if has_prompt:
        if len(args.prompt) > 600:
            raise ValueError("prompt exceeds the official 600-character limit")
        payload["prompt"] = args.prompt
    else:
        payload["image_url"] = public_image_url(args.image_url)
    return payload


def api_request(url: str, method: str, key: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Authorization": f"Bearer {key}", "Accept": "application/json"}
    if body is not None:
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            data = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        # Do not expose response headers or the request, which contains auth.
        detail = exc.read().decode("utf-8", errors="replace")[:1000]
        raise RuntimeError(f"TokenHub HTTP {exc.code}: {detail}") from None
    except urllib.error.URLError as exc:
        raise RuntimeError(f"TokenHub network error: {exc.reason}") from None
    value = json.loads(data)
    if not isinstance(value, dict):
        raise RuntimeError("TokenHub returned a non-object JSON response")
    return value


def require_key() -> str:
    key = os.environ.get(KEY_ENV, "").strip()
    if not key:
        raise RuntimeError(
            f"{KEY_ENV} is missing; inject it for this process only (for example via cred exec)"
        )
    return key


def cmd_preflight(args: argparse.Namespace) -> int:
    payload = build_payload(args)
    result = {
        "schema": "jst.tokenhub.hy_world.preflight.v1",
        "created_utc": utc_now(),
        "remote_call_performed": False,
        "estimated_cost_cny": 80,
        "endpoint": SUBMIT_URL,
        "request": payload,
        "api_key_environment": KEY_ENV,
        "api_key_present": bool(os.environ.get(KEY_ENV, "").strip()),
        "ready_to_submit": bool(os.environ.get(KEY_ENV, "").strip()),
        "requirements": [
            "The image URL must be public and point to JPG/JPEG/PNG/WEBP, at least 512x512 and at most 10 MB.",
            f"Paid submission requires --confirm-cost {EXACT_COST_ACK}.",
        ],
    }
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def cmd_submit(args: argparse.Namespace) -> int:
    payload = build_payload(args)
    if args.confirm_cost != EXACT_COST_ACK:
        raise RuntimeError(
            f"paid submission disabled: pass --confirm-cost {EXACT_COST_ACK} only after explicit approval"
        )
    key = require_key()
    response = api_request(SUBMIT_URL, "POST", key, payload)
    task_id = str(response.get("id", "")).strip()
    if not task_id:
        raise RuntimeError("TokenHub submission response did not contain a task id")
    state = {
        "schema": "jst.tokenhub.hy_world.task.v1",
        "submitted_utc": utc_now(),
        "estimated_cost_cny": 80,
        "endpoint": SUBMIT_URL,
        "request": payload,
        "task_id": task_id,
        "request_id": response.get("request_id"),
        "status": "submitted",
        "raw_response": response,
    }
    write_json(args.state, state)
    print(f"submitted task {task_id}; state saved to {args.state}")
    return 0


def poll_once(task_id: str, key: str) -> dict[str, Any]:
    return api_request(TASK_URL.format(task_id=task_id), "GET", key)


def cmd_poll(args: argparse.Namespace) -> int:
    state = read_json(args.state)
    task_id = str(state.get("task_id", "")).strip()
    if not task_id:
        raise RuntimeError(f"task_id missing in {args.state}")
    key = require_key()
    deadline = time.monotonic() + args.timeout_seconds
    while True:
        response = poll_once(task_id, key)
        status = str(response.get("status", "unknown"))
        state["last_polled_utc"] = utc_now()
        state["status"] = status
        state["raw_result"] = response
        write_json(args.state, state)
        print(f"{state['last_polled_utc']} status={status}")
        if status in {"succeeded", "failed", "cancelled", "unknown"}:
            return 0 if status == "succeeded" else 2
        if args.once:
            return 0
        if time.monotonic() >= deadline:
            raise TimeoutError(f"task did not finish within {args.timeout_seconds} seconds")
        time.sleep(args.interval_seconds)


def download_file(url: str, output: Path) -> dict[str, Any]:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "JST-Reconstruction/1.0"})
    with urllib.request.urlopen(request, timeout=180) as response, temporary.open("wb") as handle:
        while True:
            block = response.read(1024 * 1024)
            if not block:
                break
            handle.write(block)
    temporary.replace(output)
    return {
        "path": output.name,
        "bytes": output.stat().st_size,
        "sha256": sha256_file(output),
    }


def cmd_download(args: argparse.Namespace) -> int:
    state = read_json(args.state)
    result = state.get("raw_result")
    if state.get("status") != "succeeded" or not isinstance(result, dict):
        raise RuntimeError("task state is not succeeded; poll it before downloading")
    rows = result.get("data")
    if not isinstance(rows, list) or not rows or not isinstance(rows[0], dict):
        raise RuntimeError("successful task contains no downloadable data")
    row = rows[0]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, Any] = {}
    for field, filename in RESULT_FIELDS.items():
        url = row.get(field)
        if isinstance(url, str) and url.startswith(("https://", "http://")):
            files[field] = download_file(url, args.output_dir / filename)
    position_info = row.get("position_info")
    if isinstance(position_info, str):
        try:
            position_info = json.loads(position_info)
        except json.JSONDecodeError:
            pass
    if position_info is not None:
        write_json(args.output_dir / "position_info.json", position_info)
    manifest = {
        "schema": "jst.hy_world.download.v1",
        "downloaded_utc": utc_now(),
        "model": MODEL,
        "task_id": state.get("task_id"),
        "request_id": result.get("request_id"),
        "source_request": state.get("request"),
        "files": files,
        "position_info_path": "position_info.json" if position_info is not None else None,
        "training_status": "source_downloaded_not_yet_multiview_captured",
        "notes": [
            "The downloaded SPZ is a source world, not the final independently trained JST visual 3DGS.",
            "Build a new walkable camera plan from the downloaded collision mesh before rendering RGB supervision.",
            "Dynamic river and waterfall animation remain a separate TrajectoryFlowNet layer.",
        ],
    }
    write_json(args.output_dir / "download_manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    sub = root.add_subparsers(dest="command", required=True)

    for name in ("preflight", "submit"):
        command = sub.add_parser(name)
        group = command.add_mutually_exclusive_group(required=True)
        group.add_argument("--prompt")
        group.add_argument("--image-url")
        if name == "preflight":
            command.add_argument("--output", type=Path)
            command.set_defaults(func=cmd_preflight)
        else:
            command.add_argument("--confirm-cost", default="")
            command.add_argument("--state", type=Path, required=True)
            command.set_defaults(func=cmd_submit)

    command = sub.add_parser("poll")
    command.add_argument("--state", type=Path, required=True)
    command.add_argument("--once", action="store_true")
    command.add_argument("--interval-seconds", type=float, default=5.0)
    command.add_argument("--timeout-seconds", type=float, default=1800.0)
    command.set_defaults(func=cmd_poll)

    command = sub.add_parser("download")
    command.add_argument("--state", type=Path, required=True)
    command.add_argument("--output-dir", type=Path, required=True)
    command.set_defaults(func=cmd_download)
    return root


def main() -> int:
    try:
        args = parser().parse_args()
        return int(args.func(args))
    except (ValueError, RuntimeError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
