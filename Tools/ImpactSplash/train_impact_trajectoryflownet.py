"""Train a 3-D TrajectoryFlowNet extension for the local impact domain.

Net1 learns Lagrangian parcel trajectories. Net2 uses a vector potential so
its Eulerian velocity is divergence-free by construction; pressure and the
incompressible Navier--Stokes residual remain in the training objective.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


def derivative(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return torch.autograd.grad(y, x, torch.ones_like(y), create_graph=True, retain_graph=True)[0]


class FourierMLP(nn.Module):
    def __init__(self, inputs: int, outputs: int, seed: int):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("B", torch.randn(48, inputs, generator=g))
        self.layers = nn.Sequential(
            nn.Linear(96, 96), nn.Tanh(), nn.Linear(96, 96), nn.Tanh(),
            nn.Linear(96, 64), nn.Tanh(), nn.Linear(64, outputs),
        )
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = 2*torch.pi*x@self.B.T
        return self.layers(torch.cat((torch.sin(p), torch.cos(p)), 1))


class ImpactTrajectoryFlowNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net1 = FourierMLP(4, 3, 1234)
        self.net2 = FourierMLP(4, 4, 1235)
        self.log_reynolds = nn.Parameter(torch.tensor(np.log(120.0), dtype=torch.float32))

    def trajectory(self, initial: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        return initial + self.net1(torch.cat((initial, tau), 1))

    def flow(self, x: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = x.requires_grad_(True)
        out = self.net2(torch.cat((x, t), 1))
        ax, ay, az, pressure = out.split(1, 1)
        dax, day, daz = derivative(ax, x), derivative(ay, x), derivative(az, x)
        velocity = torch.cat((daz[:, 1:2]-day[:, 2:3], dax[:, 2:3]-daz[:, 0:1], day[:, 0:1]-dax[:, 1:2]), 1)
        return velocity, pressure


def digest(path: Path) -> str:
    h = hashlib.sha256(path.read_bytes()).hexdigest()
    return h


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--output-bytes", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=900)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--warmup-steps", type=int, default=800)
    ap.add_argument("--refine-steps", type=int, default=800)
    args = ap.parse_args()
    npz = np.load(args.dataset)
    rows = npz["x0_y0_z0_tau_x_y_z_u_v_w_visibility"].astype(np.float32)
    trajectories = npz["trajectories"].astype(np.float32)
    initial = npz["initial_positions"].astype(np.float32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(252213)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(252213)
    model = ImpactTrajectoryFlowNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=8e-4)
    rng = np.random.default_rng(252213)
    history = []
    model.train()
    # Net1 warm-up is the paper's supervised trajectory stage. Keeping it
    # separate avoids paying for second derivatives before the Lagrangian map
    # is close to the measured FLIP/APIC trajectories.
    for step in range(args.warmup_steps):
        idx = rng.integers(0, len(rows), args.batch)
        b = torch.tensor(rows[idx], device=device)
        pred_x = model.trajectory(b[:, :3], b[:, 3:4])
        weights = 1.0 + 12.0*b[:, 10:11]
        loss = torch.mean(weights*(pred_x-b[:, 4:7])**2)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 0 or (step+1) % 200 == 0:
            print(json.dumps({"warmup_step": step+1, "trajectory": float(loss.detach())}), flush=True)
    for step in range(args.steps):
        idx = rng.integers(0, len(rows), args.batch)
        b = torch.tensor(rows[idx], device=device)
        x0, tau, target_x, target_u = b[:, :3], b[:, 3:4], b[:, 4:7], b[:, 7:10]
        x0 = x0.requires_grad_(True)
        tau = tau.requires_grad_(True)
        pred_x = model.trajectory(x0, tau)
        pred_u, pressure = model.flow(pred_x, tau)
        dxdt = torch.cat([derivative(pred_x[:, i:i+1], tau) for i in range(3)], 1)
        weights = 1.0 + 12.0*b[:, 10:11]
        trajectory_loss = torch.mean(weights*(pred_x-target_x)**2)
        velocity_loss = torch.mean((pred_u-target_u)**2)
        compatibility = torch.mean((dxdt-pred_u)**2)
        # Full NS residual on a small sub-batch keeps training tractable.
        u = pred_u
        ut = torch.cat([derivative(u[:, i:i+1], tau) for i in range(3)], 1)
        grad_u = [derivative(u[:, i:i+1], pred_x) for i in range(3)]
        convection = torch.cat([torch.sum(u*g, 1, keepdim=True) for g in grad_u], 1)
        grad_p = derivative(pressure, pred_x)
        inv_re = torch.exp(-model.log_reynolds)
        lap = []
        for i, g in enumerate(grad_u):
            lap.append(sum(derivative(g[:, j:j+1], pred_x)[:, j:j+1] for j in range(3)))
        laplace = torch.cat(lap, 1)
        ns = torch.mean((ut+convection+grad_p-inv_re*laplace)**2)
        loss = 80*trajectory_loss + 2*velocity_loss + .25*compatibility + .002*ns
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10)
        optimizer.step()
        if step == 0 or (step+1) % 100 == 0:
            row = {"step": step+1, "total": float(loss.detach()), "trajectory": float(trajectory_loss.detach()), "velocity": float(velocity_loss.detach()), "compatibility": float(compatibility.detach()), "navier_stokes": float(ns.detach())}
            history.append(row)
            print(json.dumps(row), flush=True)

    # A final Net1-only refinement restores trajectory accuracy after the
    # coupled physics step; Net2 and the learned Reynolds number stay fixed.
    refine_optimizer = torch.optim.Adam(model.net1.parameters(), lr=2e-4)
    for step in range(args.refine_steps):
        idx = rng.integers(0, len(rows), args.batch)
        b = torch.tensor(rows[idx], device=device)
        pred_x = model.trajectory(b[:, :3], b[:, 3:4])
        weights = 1.0 + 12.0*b[:, 10:11]
        loss = torch.mean(weights*(pred_x-b[:, 4:7])**2)
        refine_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        refine_optimizer.step()
        if step == 0 or (step+1) % 200 == 0:
            print(json.dumps({"refine_step": step+1, "trajectory": float(loss.detach())}), flush=True)

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "dataset_sha256": digest(args.dataset), "architecture": "TrajectoryFlowNet_Net1_plus_divergence_free_Net2_3D"}, args.checkpoint)
    model.eval()
    frames = trajectories.shape[1]
    fps = 60.0
    predicted = np.zeros_like(trajectories)
    with torch.no_grad():
        x0 = torch.tensor(initial, device=device)
        for frame in range(frames):
            tau = torch.full((len(initial), 1), frame/fps, device=device)
            predicted[:, frame, :3] = model.trajectory(x0, tau).cpu().numpy()
    # Visibility always comes from the physical source/sink lifecycle. Net1
    # cannot invent a visible reset or extend the semantic domain.
    predicted[:, :, 3] = trajectories[:, :, 3]
    # Reject a network that failed to learn the physical trajectory; this is
    # the automatic build-time rollback to the solver truth.
    visible = trajectories[:, :, 3] > 0
    rmse = float(np.sqrt(np.mean((predicted[:, :, :3][visible]-trajectories[:, :, :3][visible])**2)))
    accepted = bool(np.isfinite(rmse) and rmse <= 0.12)
    export = predicted if accepted else trajectories
    hidden = export[:, :, 3] <= 0
    export[:, :, :3][hidden] = np.broadcast_to(
        initial[:, None, :], export[:, :, :3].shape
    )[hidden]
    args.output_bytes.parent.mkdir(parents=True, exist_ok=True)
    colour = npz["water_colour"].astype(np.float32)
    with args.output_bytes.open("wb") as f:
        f.write(b"JSTSPLH1")
        f.write(struct.pack("<III", 1, export.shape[0], export.shape[1]))
        f.write(struct.pack("<f", fps))
        f.write(struct.pack("<3f", *colour))
        f.write(export.astype("<f4").tobytes())
    report = {"architecture": "TrajectoryFlowNet Net1 plus vector-potential Net2", "dataset_sha256": digest(args.dataset), "checkpoint_sha256": digest(args.checkpoint), "output_sha256": digest(args.output_bytes), "device": str(device), "warmup_steps": args.warmup_steps, "physics_steps": args.steps, "refine_steps": args.refine_steps, "trajectory_rmse": rmse, "network_export_accepted": accepted, "fallback": None if accepted else "physical_solver_trajectory", "history": history}
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
