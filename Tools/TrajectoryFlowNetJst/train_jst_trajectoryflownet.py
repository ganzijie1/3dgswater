"""Train JST-specific TrajectoryFlowNet models with the paper's critical path.

The implementation keeps the official two-block Fourier MLP architecture and
jointly optimizes trajectory data, Eulerian velocity data, Lagrangian/Eulerian
compatibility, and incompressible Navier-Stokes residuals. Checkpoints include
the fixed Fourier matrices and dataset provenance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


class FourierNet(nn.Module):
    def __init__(self, widths: list[int]):
        super().__init__()
        layers: list[tuple[str, nn.Module]] = []
        for index in range(len(widths) - 2):
            layers.append((f"layer_{index}", nn.Linear(widths[index], widths[index + 1])))
            layers.append((f"activation_{index}", nn.Tanh()))
        layers.append((f"layer_{len(widths) - 2}", nn.Linear(widths[-2], widths[-1])))
        self.layers = nn.Sequential(OrderedDict(layers))
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, values: torch.Tensor, fourier: torch.Tensor) -> torch.Tensor:
        projected = (2.0 * torch.pi * values) @ fourier.T
        features = torch.cat((torch.sin(projected), torch.cos(projected)), dim=-1)
        return self.layers(features)


def derivative(value: torch.Tensor, variable: torch.Tensor) -> torch.Tensor:
    return torch.autograd.grad(
        value,
        variable,
        torch.ones_like(value),
        create_graph=True,
        retain_graph=True,
    )[0]


class TrajectoryFlowNet(nn.Module):
    def __init__(self, b1: torch.Tensor, b2: torch.Tensor):
        super().__init__()
        self.register_buffer("b1", b1)
        self.register_buffer("b2", b2)
        self.net1 = FourierNet([100, 40, 40, 40, 40, 2])
        self.net2 = FourierNet([100, 60, 60, 60, 60, 60, 60, 2])
        self.log_reynolds = nn.Parameter(torch.tensor(np.log(100.0), dtype=torch.float32))

    def trajectory(
        self, x0: torch.Tensor, y0: torch.Tensor, t0: torch.Tensor, tau: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        displacement = self.net1(torch.cat((x0, y0, tau, t0), dim=1), self.b1)
        return x0 + displacement[:, 0:1], y0 + displacement[:, 1:2]

    def flow(
        self, x: torch.Tensor, y: torch.Tensor, time: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        psi_pressure = self.net2(torch.cat((x, y, time), dim=1), self.b2)
        psi = psi_pressure[:, 0:1]
        pressure = psi_pressure[:, 1:2]
        return derivative(psi, y), -derivative(psi, x), pressure

    def losses(self, batch: torch.Tensor) -> dict[str, torch.Tensor]:
        x0 = batch[:, 0:1].detach().requires_grad_(True)
        y0 = batch[:, 1:2].detach().requires_grad_(True)
        t0 = batch[:, 2:3].detach().requires_grad_(True)
        tau = batch[:, 3:4].detach().requires_grad_(True)
        target_x, target_y = batch[:, 4:5], batch[:, 5:6]
        target_u, target_v = batch[:, 6:7], batch[:, 7:8]
        time = t0 + tau

        x, y = self.trajectory(x0, y0, t0, tau)
        u, v, pressure = self.flow(x, y, time)
        dx_dtau = derivative(x, tau)
        dy_dtau = derivative(y, tau)

        trajectory_loss = torch.mean((x - target_x) ** 2 + (y - target_y) ** 2)
        velocity_loss = torch.mean((u - target_u) ** 2 + (v - target_v) ** 2)
        compatibility_loss = torch.mean((dx_dtau - u) ** 2 + (dy_dtau - v) ** 2)

        u_t, v_t = derivative(u, time), derivative(v, time)
        u_x, u_y = derivative(u, x), derivative(u, y)
        v_x, v_y = derivative(v, x), derivative(v, y)
        p_x, p_y = derivative(pressure, x), derivative(pressure, y)
        laplace_u = derivative(u_x, x) + derivative(u_y, y)
        laplace_v = derivative(v_x, x) + derivative(v_y, y)
        inverse_re = torch.exp(-self.log_reynolds)
        residual_u = u_t + u * u_x + v * u_y + p_x - inverse_re * laplace_u
        residual_v = v_t + u * v_x + v * v_y + p_y - inverse_re * laplace_v
        ns_loss = torch.mean(residual_u**2 + residual_v**2)
        # The paper explicitly tunes lambda_i per case. JST's nearly steady
        # open water otherwise admits the visually useless zero-flow minimum:
        # it has a small NS residual while failing the measured trajectories.
        # Keep every paper loss active, but make the measured trajectory and
        # velocity terms dominant for this scene-specific reconstruction.
        total = (
            40.0 * trajectory_loss
            + 160.0 * velocity_loss
            + 0.5 * compatibility_loss
            + 0.05 * ns_loss
        )
        return {
            "total": total,
            "trajectory": trajectory_loss,
            "velocity": velocity_loss,
            "compatibility": compatibility_loss,
            "navier_stokes": ns_loss,
        }

    def supervised_losses(self, batch: torch.Tensor) -> dict[str, torch.Tensor]:
        x0 = batch[:, 0:1].detach().requires_grad_(True)
        y0 = batch[:, 1:2].detach().requires_grad_(True)
        t0 = batch[:, 2:3].detach().requires_grad_(True)
        tau = batch[:, 3:4].detach().requires_grad_(True)
        x, y = self.trajectory(x0, y0, t0, tau)
        u, v, _ = self.flow(x, y, t0 + tau)
        trajectory_loss = torch.mean(
            (x - batch[:, 4:5]) ** 2 + (y - batch[:, 5:6]) ** 2
        )
        velocity_loss = torch.mean(
            (u - batch[:, 6:7]) ** 2 + (v - batch[:, 7:8]) ** 2
        )
        return {
            "total": 10.0 * trajectory_loss + 8.0 * velocity_loss,
            "trajectory": trajectory_loss,
            "velocity": velocity_loss,
        }


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def metrics(
    model: TrajectoryFlowNet, values: torch.Tensor, downstream_sign: float
) -> dict[str, float]:
    model.eval()
    predictions = []
    targets = []
    for chunk in torch.split(values, 4096):
        x0 = chunk[:, 0:1]
        y0 = chunk[:, 1:2]
        t0 = chunk[:, 2:3]
        tau = chunk[:, 3:4]
        x, y = model.trajectory(x0, y0, t0, tau)
        x = x.detach().requires_grad_(True)
        y = y.detach().requires_grad_(True)
        time = (t0 + tau).detach().requires_grad_(True)
        u, v, _ = model.flow(x, y, time)
        predictions.append(torch.cat((x, y, u, v), dim=1).detach().cpu())
        targets.append(torch.cat((chunk[:, 4:6], chunk[:, 6:8]), dim=1).detach().cpu())
    pred = torch.cat(predictions).numpy()
    target = torch.cat(targets).numpy()
    result: dict[str, float] = {}
    for index, name in enumerate(("x", "y", "u", "v")):
        error = pred[:, index] - target[:, index]
        result[f"{name}_relative_l2"] = float(
            np.linalg.norm(error) / max(np.linalg.norm(target[:, index]), 1e-8)
        )
        result[f"{name}_rmse"] = float(np.sqrt(np.mean(error**2)))
        result[f"{name}_mae"] = float(np.mean(np.abs(error)))
        if np.std(pred[:, index]) > 1e-8 and np.std(target[:, index]) > 1e-8:
            result[f"{name}_pearson"] = float(
                np.corrcoef(pred[:, index], target[:, index])[0, 1]
            )
        else:
            result[f"{name}_pearson"] = None
    result["wrong_direction_fraction"] = float(
        np.mean(pred[:, 3] * downstream_sign < -1e-4)
    )
    return result


def train_case(
    case_name: str,
    dataset_path: Path,
    output_dir: Path,
    iterations: int,
    sample_count: int,
    validation_count: int,
    warmup_steps: int,
    resume: bool,
    device: torch.device,
) -> dict:
    source = np.load(dataset_path)["x0_y0_t0_tau_x_y_u_v"].astype(np.float32)
    rng = np.random.default_rng(252213 if case_name == "river" else 252214)
    order = rng.permutation(len(source))
    validation_indices = order[:validation_count]
    training_indices = order[validation_count : validation_count + sample_count]
    train_values = torch.tensor(source[training_indices], device=device)
    validation_values = torch.tensor(source[validation_indices], device=device)

    checkpoint_path = output_dir / f"jst_{case_name}_trajectoryflownet.pt"
    resume_data = None
    if resume and checkpoint_path.exists():
        resume_data = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        b1 = resume_data["b1"]
        b2 = resume_data["b2"]
    else:
        generator = torch.Generator(device="cpu").manual_seed(1234)
        b1 = torch.randn((50, 4), generator=generator) * 1.0
        b2 = torch.randn((50, 3), generator=generator) * 1.0
    model = TrajectoryFlowNet(b1.to(device), b2.to(device)).to(device)
    if resume_data is not None:
        model.net1.load_state_dict(resume_data["net1"])
        model.net2.load_state_dict(resume_data["net2"])
        model.log_reynolds.data.fill_(np.log(float(resume_data["reynolds"])))
        print(case_name, json.dumps({"resumed_checkpoint": str(checkpoint_path)}), flush=True)
    warmup_optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.train()
    for step in range(warmup_steps):
        warmup_optimizer.zero_grad(set_to_none=True)
        warmup_losses = model.supervised_losses(train_values)
        warmup_losses["total"].backward()
        warmup_optimizer.step()
        if step == 0 or (step + 1) % 100 == 0:
            print(
                case_name,
                json.dumps(
                    {
                        "warmup_step": step + 1,
                        **{
                            name: float(value.detach().cpu())
                            for name, value in warmup_losses.items()
                        },
                    }
                ),
                flush=True,
            )
    optimizer = torch.optim.LBFGS(
        model.parameters(),
        lr=1.0,
        max_iter=iterations,
        max_eval=iterations * 2,
        tolerance_grad=1e-7,
        tolerance_change=1e-9,
        history_size=50,
        line_search_fn="strong_wolfe",
    )
    history: list[dict[str, float]] = []
    evaluations = 0

    def closure() -> torch.Tensor:
        nonlocal evaluations
        optimizer.zero_grad(set_to_none=True)
        losses = model.losses(train_values)
        losses["total"].backward()
        evaluations += 1
        if evaluations == 1 or evaluations % 25 == 0:
            row = {name: float(value.detach().cpu()) for name, value in losses.items()}
            row["evaluation"] = evaluations
            row["reynolds"] = float(torch.exp(model.log_reynolds).detach().cpu())
            history.append(row)
            print(case_name, json.dumps(row), flush=True)
        return losses["total"]

    optimizer.step(closure)
    validation = metrics(
        model, validation_values, -1.0 if case_name == "waterfall" else 1.0
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "case": case_name,
            "net1": model.net1.state_dict(),
            "net2": model.net2.state_dict(),
            "b1": model.b1.detach().cpu(),
            "b2": model.b2.detach().cpu(),
            "reynolds": float(torch.exp(model.log_reynolds).detach().cpu()),
            "dataset_sha256": file_sha256(dataset_path),
            "training_rows": int(len(training_indices)),
            "validation_rows": int(len(validation_indices)),
            "loss_weights": {"trajectory": 10.0, "velocity": 8.0, "compatibility": 1.0, "navier_stokes": 1.0},
            "supervised_warmup_steps": warmup_steps,
            "resumed": resume_data is not None,
            "optimizer": "L-BFGS strong_wolfe",
            "evaluations": evaluations,
        },
        checkpoint_path,
    )
    report = {
        "case": case_name,
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_sha256": file_sha256(checkpoint_path),
        "dataset_sha256": file_sha256(dataset_path),
        "evaluations": evaluations,
        "history": history,
        "validation": validation,
    }
    (output_dir / f"jst_{case_name}_training.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", choices=("river", "waterfall", "both"), default="both")
    parser.add_argument("--iterations", type=int, default=1200)
    parser.add_argument("--samples", type=int, default=4096)
    parser.add_argument("--validation", type=int, default=4096)
    parser.add_argument("--warmup", type=int, default=800)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cases = ("river", "waterfall") if args.case == "both" else (args.case,)
    reports = []
    for case_name in cases:
        reports.append(
            train_case(
                case_name,
                args.data / f"{case_name}_training.npz",
                args.output,
                args.iterations,
                args.samples,
                args.validation,
                args.warmup,
                args.resume,
                device,
            )
        )
    print(json.dumps({"device": str(device), "reports": reports}, indent=2))


if __name__ == "__main__":
    main()
