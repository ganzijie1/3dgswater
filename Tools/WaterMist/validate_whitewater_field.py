"""Fail-closed phase-A validation for the JST whitewater field."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path):
    raw = path.read_bytes()
    if raw[:8] not in (b"JSTWMF1\0", b"JSTWMF2\0"):
        raise RuntimeError("wrong magic")
    version, nx, ny, nz, gaussian_count = struct.unpack_from("<5I", raw, 8)
    low = np.asarray(struct.unpack_from("<3f", raw, 28), np.float32)
    high = np.asarray(struct.unpack_from("<3f", raw, 40), np.float32)
    pool_y, cell_diag = struct.unpack_from("<2f", raw, 52)
    count = nx*ny*nz
    expected = 60+25*count+(60*gaussian_count if version==2 else 0)
    if len(raw) != expected:
        raise RuntimeError("wrong payload length")
    offset = 60
    fluid = np.frombuffer(raw, np.uint8, count, offset).reshape(nx,ny,nz).copy(); offset += count
    source = np.frombuffer(raw, "<f4", count, offset).reshape(nx,ny,nz).copy(); offset += 4*count
    velocity = np.frombuffer(raw, "<f4", 3*count, offset).reshape(nx,ny,nz,3).copy(); offset += 12*count
    potential = np.frombuffer(raw, "<f4", count, offset).reshape(nx,ny,nz).copy(); offset += 4*count
    distance = np.frombuffer(raw, "<f4", count, offset).reshape(nx,ny,nz).copy(); offset += 4*count
    gaussians = None
    if version == 2:
        gaussians = np.frombuffer(raw, "<f4", gaussian_count*15, offset).copy().reshape(gaussian_count,15)
    return version, gaussian_count, low, high, pool_y, cell_diag, fluid, source, velocity, potential, distance, gaussians


def decay_test(fluid, source, steps_on=45, steps_off=120):
    density = np.zeros_like(source)
    dt, lifetime = 1/30, .85
    for _ in range(steps_on):
        density = np.maximum(0, density + .72*source*dt-density/lifetime*dt)
        density[fluid == 0] = 0
    masses = []
    for _ in range(steps_off):
        density = np.maximum(0, density-density/lifetime*dt)
        density[fluid == 0] = 0
        masses.append(float(density.sum()))
    return masses


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--asset",type=Path,required=True)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--runtime",type=Path,required=True)
    parser.add_argument("--transport",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    version,gaussian_count,low,high,pool_y,cell_diag,fluid,source,velocity,potential,distance,gaussians=load(args.asset)
    manifest=json.loads(args.manifest.read_text(encoding="utf-8"))
    runtime=args.runtime.read_text(encoding="utf-8")
    masses=decay_test(fluid,source)
    forbidden=[token for token in ("Mathf.Repeat", "Mathf.PingPong", "UnityEngine.Random", "OnRenderImage", "GsplatTrajectoryFlow.", "ImpactMist") if token in runtime]
    gaussian_finite=gaussians is not None and bool(np.isfinite(gaussians).all())
    gaussian_spd=False
    if gaussian_finite:
        precision=gaussians[:,3:12].reshape(-1,3,3)
        gaussian_spd=bool(np.max(np.abs(precision-precision.transpose(0,2,1)))<1e-3 and np.all(np.linalg.eigvalsh(precision)>0))
    checks={
        "header": version==2 and gaussian_count>=128,
        "finite": bool(np.isfinite(source).all() and np.isfinite(velocity).all() and np.isfinite(potential).all()),
        "continuous_gaussian_basis_finite": gaussian_finite,
        "continuous_gaussian_precision_spd": gaussian_spd,
        "source_exists": int(np.count_nonzero(source>.01))>=256,
        "source_excludes_solids": bool(np.all(source[fluid==0]==0)),
        "velocity_excludes_solids": bool(np.all(velocity[fluid==0]==0)),
        "domain_is_local": bool(np.linalg.norm(high-low)<4.0 and high[1]-low[1]<1.5),
        "source_off_decay_monotonic": all(b<=a+1e-6 for a,b in zip(masses,masses[1:])),
        "source_off_decay_fast": masses[-1] < .01*masses[0],
        "transport_hash_locked": manifest.get("trajectoryflownet_transport_sha256")==digest(args.transport),
        "asset_hash_locked": manifest.get("output_sha256")==digest(args.asset),
        "image_derived_boundary": manifest.get("hand_authored_boundary") is False,
        "official_gaussian_fluids_commit": manifest.get("official_commit")=="1aaa0e9656d95f1d34730c12fb46f2b72df66e65",
        "no_visible_lagrangian_particles": manifest.get("visible_lagrangian_particles") is False,
        "no_runtime_shortcut": not forbidden,
    }
    report={"passed":all(checks.values()),"checks":checks,"asset_sha256":digest(args.asset),"grid":list(fluid.shape),"gaussian_count":gaussian_count,"fluid_cells":int(np.count_nonzero(fluid)),"source_cells":int(np.count_nonzero(source>.01)),"initial_decay_mass":masses[0],"final_decay_mass":masses[-1],"forbidden_tokens":forbidden}
    args.output.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))
    if not report["passed"]: raise SystemExit(1)


if __name__=="__main__": main()
