#!/usr/bin/env python3
"""
Controlled Nonlinear Computation Probe (Stage A & Stage B) for CerebroSpheroid V5.1.

Tests whether the 16-shell recurrent core from the preserved 8.46B-token checkpoint
(step 224876) performs and/or can learn cross-shell nonlinear integration (XOR and
continuous bilinear interaction y = x_A * x_B) when two independent variables are
injected into distinct radial shell regions (S6-S8 and S12-S14) with zero linear
separability and zero information leakage.
"""

import os
import sys
import json
import copy
import time
import math
import argparse
from typing import Dict, Any, Tuple, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if WORKSPACE_ROOT not in sys.path:
    sys.path.insert(0, WORKSPACE_ROOT)

from src.spheroid_v5 import CerebroSpheroidV5, infer_v5_config_from_state_dict
from src.jax.checkpoint import adapt_jax_to_torch_state_dict
from src.pytorch.spheroid_optimizer import SpheroidOptimizer


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_core_cycles(
    core: nn.Module,
    state: torch.Tensor,
    cycles: int = 4,
    enable_mlp: bool = True,
    enable_transport: bool = True,
    use_contract: bool = True,
    delib_decay: float = 0.75,
    preserve_shell_clamp: bool = True,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Runs `cycles` recurrent deliberation steps on `core` with explicit, leak-free
    toggles for shell-local SwiGLU (`enable_mlp`) and inter-shell transport (`enable_transport`).
    """
    B, K, D = state.shape
    init_scale = state.norm(p=2, dim=-1, keepdim=True) + 1e-8
    target_scale = init_scale if preserve_shell_clamp else init_scale.mean(dim=1, keepdim=True)

    flux_accum = {"intra_rms": 0.0, "in_rms": 0.0, "out_rms": 0.0, "shortcut_rms": 0.0}

    curr = state
    for cycle in range(cycles):
        # 1. Intra-shell SwiGLU
        if enable_mlp:
            intra_updates = []
            intra_deltas = []
            for k in range(K):
                s_k = curr[:, k, :]
                h_k = core.intra_norms[k](s_k)
                u_k = core.intra_shell_swiglu[k](h_k) * core.shell_gains[k]
                intra_deltas.append(u_k.detach())
                intra_updates.append(s_k + u_k)
            state_intra = torch.stack(intra_updates, dim=1)
            intra_delta_t = torch.stack(intra_deltas, dim=1)
            flux_accum["intra_rms"] += float(intra_delta_t.detach().pow(2).mean().sqrt().item()) / cycles
        else:
            state_intra = curr

        # 2. Inter-shell radial + shortcut transport
        if enable_transport:
            rad_scale = torch.clamp(core.radial_mix_scale, 0.01, 1.0).to(curr.dtype)
            use_laminar = (
                getattr(core, "use_laminar_transport", True)
                and hasattr(core, "laminar_in_gate")
                and core.laminar_in_gate is not None
            )
            if use_laminar:
                tau_in = 2.0 * torch.sigmoid(core.laminar_in_gate).view(1, K - 1, 1).to(curr.dtype) * rad_scale
                tau_out = 2.0 * torch.sigmoid(core.laminar_out_gate).view(1, K - 1, 1).to(curr.dtype) * rad_scale
            else:
                tau_in = rad_scale
                tau_out = rad_scale

            h_comm = core.radial_norm(state_intra)
            rad_in = core.radial_in_proj(h_comm[:, 1:, :])
            in_flux = torch.einsum("bkd,kde->bke", rad_in, core.w_radial_in)
            in_up = core.radial_up(in_flux)

            rad_out = core.radial_out_proj(h_comm[:, :-1, :])
            out_flux = torch.einsum("bkd,kde->bke", rad_out, core.w_radial_out)
            out_up = core.radial_up_out(out_flux)

            delta_in = F.pad(tau_in * in_up, (0, 0, 0, 1))
            delta_out = F.pad(tau_out * out_up, (0, 0, 1, 0))
            state_radial = state_intra + delta_in + delta_out

            conductances = torch.sigmoid(core.shortcut_gate).view(1, -1)
            src_idx = core.src_indices.to(curr.device)
            dst_idx = core.dst_indices.to(curr.device)
            src_acts = h_comm[:, src_idx, :]
            shortcut_flux = torch.einsum("btd,tde->bte", src_acts, core.shortcut_weight) * conductances.unsqueeze(-1)
            sc_scale = torch.clamp(core.shortcut_mix_scale, 0.005, 1.0).to(state_radial.dtype)
            delta_shortcut = torch.zeros_like(state_radial)
            delta_shortcut.index_add_(1, dst_idx, sc_scale * shortcut_flux)
            raw_next = state_radial + delta_shortcut

            flux_accum["in_rms"] += float(delta_in.detach().pow(2).mean().sqrt().item()) / cycles
            flux_accum["out_rms"] += float(delta_out.detach().pow(2).mean().sqrt().item()) / cycles
            flux_accum["shortcut_rms"] += float(delta_shortcut.detach().pow(2).mean().sqrt().item()) / cycles
        else:
            raw_next = state_intra

        if use_contract:
            alpha = float(delib_decay ** cycle)
            updated = curr + alpha * (raw_next - curr)
            norm_up = updated.norm(p=2, dim=-1, keepdim=True) + 1e-8
            curr = (updated / norm_up) * target_scale
        else:
            curr = raw_next

    return curr, flux_accum


class SyntheticRadialDataset:
    """Generates leak-free synthetic samples encoding (x_A, x_B) into distinct radial regions."""

    def __init__(self, K: int, D: int, device: torch.device, seed: int = 42):
        rng = torch.Generator(device="cpu").manual_seed(seed)
        # 3 mutually orthogonal unit vectors in R^D: base_vec, u_A, u_B
        mat = torch.randn(D, 3, generator=rng)
        q, _ = torch.linalg.qr(mat)
        self.base_vec = q[:, 0].to(device)
        self.u_A = q[:, 1].to(device)
        self.u_B = q[:, 2].to(device)
        self.K = K
        self.D = D
        self.device = device
        # Realistic radial profile matching CerebroSpheroidV5 initialization
        self.radial_profile = (torch.arange(1, K + 1, device=device, dtype=torch.float32) / float(K)).view(1, K, 1)
        self.region_A = [6, 7, 8]
        self.region_B = [12, 13, 14]

    def encode(self, x_A: torch.Tensor, x_B: torch.Tensor, inject_scale: float = 1.0) -> torch.Tensor:
        """
        x_A, x_B: [B] tensors.
        Returns state: [B, K, D] where S0 has only constant base_vec (zero mutual info with x_A, x_B).
        """
        B = x_A.shape[0]
        state = self.radial_profile * self.base_vec.view(1, 1, self.D).expand(B, self.K, self.D)
        state = state.clone()
        for k in self.region_A:
            state[:, k, :] = state[:, k, :] + (x_A.view(B, 1) * inject_scale * float(self.radial_profile[0, k, 0])) * self.u_A.view(1, self.D)
        for k in self.region_B:
            state[:, k, :] = state[:, k, :] + (x_B.view(B, 1) * inject_scale * float(self.radial_profile[0, k, 0])) * self.u_B.view(1, self.D)
        return state

    def sample_xor(self, n: int, split_seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
        g = torch.Generator(device="cpu").manual_seed(split_seed)
        x_A = (torch.randint(0, 2, (n,), generator=g).float() * 2.0 - 1.0).to(self.device)
        x_B = (torch.randint(0, 2, (n,), generator=g).float() * 2.0 - 1.0).to(self.device)
        # y = 1 if x_A * x_B > 0 else 0
        y = ((x_A * x_B) > 0).float().unsqueeze(-1)
        return self.encode(x_A, x_B), y

    def sample_bilinear(self, n: int, split_seed: int, mode: str = "uniform") -> Tuple[torch.Tensor, torch.Tensor]:
        g = torch.Generator(device="cpu").manual_seed(split_seed)
        if mode == "grid_train":
            vals = torch.tensor([-1.0, -0.5, 0.5, 1.0])
            idx_A = torch.randint(0, len(vals), (n,), generator=g)
            idx_B = torch.randint(0, len(vals), (n,), generator=g)
            x_A = vals[idx_A].to(self.device)
            x_B = vals[idx_B].to(self.device)
        elif mode == "grid_unseen":
            vals = torch.tensor([-0.75, -0.25, 0.25, 0.75])
            idx_A = torch.randint(0, len(vals), (n,), generator=g)
            idx_B = torch.randint(0, len(vals), (n,), generator=g)
            x_A = vals[idx_A].to(self.device)
            x_B = vals[idx_B].to(self.device)
        else:
            x_A = (torch.rand((n,), generator=g) * 2.0 - 1.0).to(self.device)
            x_B = (torch.rand((n,), generator=g) * 2.0 - 1.0).to(self.device)
        y = (x_A * x_B).unsqueeze(-1)
        return self.encode(x_A, x_B), y


def eval_task_metrics(logits_or_preds: torch.Tensor, targets: torch.Tensor, task: str) -> Dict[str, float]:
    if task == "xor":
        loss = float(F.binary_cross_entropy_with_logits(logits_or_preds, targets).item())
        acc = float(((logits_or_preds > 0.0).float() == targets).float().mean().item())
        return {"loss": loss, "acc": acc}
    else:
        mse = float(F.mse_loss(logits_or_preds, targets).item())
        var_y = float(torch.var(targets, unbiased=False).item())
        r2 = 1.0 - (mse / max(var_y, 1e-8))
        sign_acc = float(((logits_or_preds > 0.0) == (targets > 0.0)).float().mean().item())
        return {"mse": mse, "r2": r2, "sign_acc": sign_acc}


def run_stage_a(
    base_core: VolumetricSpheroidCoreV5 if False else nn.Module,
    dataset: SyntheticRadialDataset,
    task: str,
    device: torch.device,
    cycles: int = 4,
    steps: int = 250,
    seed: int = 100,
) -> Dict[str, Any]:
    """Stage A: Frozen core, trainable linear readout on S0."""
    set_seed(seed)
    D = dataset.D
    if task == "xor":
        X_tr, y_tr = dataset.sample_xor(2048, split_seed=1001)
        X_va, y_va = dataset.sample_xor(512, split_seed=1002)
        X_te, y_te = dataset.sample_xor(1024, split_seed=1003)
    else:
        X_tr, y_tr = dataset.sample_bilinear(2048, split_seed=2001, mode="grid_train")
        X_va, y_va = dataset.sample_bilinear(512, split_seed=2002, mode="uniform")
        X_te, y_te = dataset.sample_bilinear(1024, split_seed=2003, mode="grid_unseen")

    conditions = [
        ("complete", True, True),
        ("transport_only", False, True),
        ("no_transport", True, False),
    ]

    results = {}
    base_core.eval()
    for name, enable_mlp, enable_transport in conditions:
        with torch.no_grad():
            s0_tr, flux_tr = run_core_cycles(base_core, X_tr, cycles=cycles, enable_mlp=enable_mlp, enable_transport=enable_transport)
            s0_va, _ = run_core_cycles(base_core, X_va, cycles=cycles, enable_mlp=enable_mlp, enable_transport=enable_transport)
            s0_te, _ = run_core_cycles(base_core, X_te, cycles=cycles, enable_mlp=enable_mlp, enable_transport=enable_transport)
            feat_tr = s0_tr[:, 0, :]
            feat_va = s0_va[:, 0, :]
            feat_te = s0_te[:, 0, :]

        set_seed(seed)
        readout = nn.Linear(D, 1).to(device)
        opt = torch.optim.AdamW(readout.parameters(), lr=1e-2, weight_decay=1e-4)

        for _ in range(steps):
            opt.zero_grad()
            out = readout(feat_tr)
            loss = F.binary_cross_entropy_with_logits(out, y_tr) if task == "xor" else F.mse_loss(out, y_tr)
            loss.backward()
            opt.step()

        with torch.no_grad():
            m_tr = eval_task_metrics(readout(feat_tr), y_tr, task)
            m_va = eval_task_metrics(readout(feat_va), y_va, task)
            m_te = eval_task_metrics(readout(feat_te), y_te, task)

        results[name] = {
            "train": m_tr,
            "val": m_va,
            "test": m_te,
            "flux": flux_tr,
        }
    return results


def get_shell_swiglu_params(core: nn.Module, k: int) -> List[torch.Tensor]:
    m = core.intra_shell_swiglu[k]
    return [m.fc_gate.weight, m.fc_val.weight, m.fc_down.weight]


def run_stage_b(
    base_state_dict: Dict[str, torch.Tensor],
    cfg: Any,
    dataset: SyntheticRadialDataset,
    task: str,
    device: torch.device,
    cycles: int = 4,
    steps: int = 200,
    batch_size: int = 128,
    seed: int = 200,
) -> Dict[str, Any]:
    """Stage B: Unfrozen core adaptation from checkpoint, comparing Complete vs Transport-only and AdamW vs NS-5."""
    K = cfg.num_shells
    D = cfg.surface_dim

    if task == "xor":
        X_tr, y_tr = dataset.sample_xor(4096, split_seed=3001)
        X_va, y_va = dataset.sample_xor(512, split_seed=3002)
        X_te, y_te = dataset.sample_xor(1024, split_seed=3003)
    else:
        X_tr, y_tr = dataset.sample_bilinear(4096, split_seed=4001, mode="grid_train")
        X_va, y_va = dataset.sample_bilinear(512, split_seed=4002, mode="uniform")
        X_te, y_te = dataset.sample_bilinear(1024, split_seed=4003, mode="grid_unseen")

    arms = [
        ("complete_adamw", True, True, "adamw"),
        ("transport_only_adamw", False, True, "adamw"),
        ("complete_ns5", True, True, "ns5"),
        ("transport_only_ns5", False, True, "ns5"),
    ]

    results = {}
    log_steps = {0, 25, 50, 100, 150, steps}

    for arm_name, enable_mlp, enable_transport, opt_type in arms:
        set_seed(seed)
        model = CerebroSpheroidV5(cfg)
        model.load_state_dict(copy.deepcopy(base_state_dict), strict=False)
        core = model.volumetric_core.float().to(device)
        core.train()
        readout = nn.Linear(D, 1).to(device)

        # Snapshot initial shell weights for parameter-update tracking
        init_shell_weights = [
            [p.detach().clone() for p in get_shell_swiglu_params(core, k)]
            for k in range(K)
        ]

        params = list(core.parameters()) + list(readout.parameters())
        if opt_type == "adamw":
            opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=1e-4)
        else:
            opt = SpheroidOptimizer(
                params,
                lr=1e-3,
                lr_1d=2e-4,
                momentum=0.95,
                weight_decay=0.01,
                ns_steps=5,
                spectral_clamp=1.0,
            )

        trajectory = []
        N_tr = X_tr.shape[0]

        for step in range(steps + 1):
            if step in log_steps:
                core.eval()
                with torch.no_grad():
                    s_va, flux_va = run_core_cycles(core, X_va, cycles=cycles, enable_mlp=enable_mlp, enable_transport=enable_transport)
                    s_te, _ = run_core_cycles(core, X_te, cycles=cycles, enable_mlp=enable_mlp, enable_transport=enable_transport)
                    m_va = eval_task_metrics(readout(s_va[:, 0, :]), y_va, task)
                    m_te = eval_task_metrics(readout(s_te[:, 0, :]), y_te, task)

                # Measure shell-specific gradient norms on a validation batch
                core.train()
                opt.zero_grad()
                s_g, _ = run_core_cycles(core, X_va[:128], cycles=cycles, enable_mlp=enable_mlp, enable_transport=enable_transport)
                out_g = readout(s_g[:, 0, :])
                loss_g = F.binary_cross_entropy_with_logits(out_g, y_va[:128]) if task == "xor" else F.mse_loss(out_g, y_va[:128])
                loss_g.backward()

                shell_grad_norms = []
                shell_update_norms = []
                for k in range(K):
                    ps = get_shell_swiglu_params(core, k)
                    g_sq = sum(float(p.grad.detach().pow(2).sum().item()) if p.grad is not None else 0.0 for p in ps)
                    u_sq = sum(float((p.detach() - p0).pow(2).sum().item()) for p, p0 in zip(ps, init_shell_weights[k]))
                    shell_grad_norms.append(round(math.sqrt(g_sq), 6))
                    shell_update_norms.append(round(math.sqrt(u_sq), 6))

                opt.zero_grad()
                trajectory.append({
                    "step": step,
                    "val": m_va,
                    "test": m_te,
                    "flux": flux_va,
                    "shell_gains": [round(float(x), 5) for x in core.shell_gains.detach().cpu().tolist()],
                    "shell_grad_norms": shell_grad_norms,
                    "shell_update_norms": shell_update_norms,
                })

            if step == steps:
                break

            core.train()
            idx = torch.randint(0, N_tr, (batch_size,), device=device)
            xb, yb = X_tr[idx], y_tr[idx]
            opt.zero_grad()
            s_out, _ = run_core_cycles(core, xb, cycles=cycles, enable_mlp=enable_mlp, enable_transport=enable_transport)
            pred = readout(s_out[:, 0, :])
            loss = F.binary_cross_entropy_with_logits(pred, yb) if task == "xor" else F.mse_loss(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

        results[arm_name] = {
            "final": trajectory[-1],
            "trajectory": trajectory,
        }
        del model, core, readout, opt, init_shell_weights
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        default="checkpoints/parked/v5_small_step224876_nonlinear_probe_baseline.pt",
    )
    parser.add_argument(
        "--out",
        default="experiments/controlled_nonlinear_probe_results.json",
    )
    parser.add_argument("--cycles", type=int, default=4)
    parser.add_argument("--stage-a-steps", type=int, default=250)
    parser.add_argument("--stage-b-steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Checkpoint: {args.checkpoint}")

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    raw_state = ckpt.get("model", ckpt.get("model_state", ckpt))
    cfg = infer_v5_config_from_state_dict(raw_state, default_preset="v5_small")
    pt_state = adapt_jax_to_torch_state_dict(raw_state, cfg)

    base_model = CerebroSpheroidV5(cfg)
    base_model.load_state_dict(pt_state, strict=False)
    base_core = base_model.volumetric_core.float().to(device)

    dataset = SyntheticRadialDataset(K=cfg.num_shells, D=cfg.surface_dim, device=device, seed=args.seed)

    report = {
        "checkpoint": args.checkpoint,
        "step": ckpt.get("step"),
        "train_loss": ckpt.get("loss"),
        "eval_loss": ckpt.get("eval_loss"),
        "num_shells": cfg.num_shells,
        "surface_dim": cfg.surface_dim,
        "cycles": args.cycles,
        "seed": args.seed,
        "stage_a": {},
        "stage_b": {},
    }

    for task in ["xor", "bilinear"]:
        print(f"\n=== STAGE A ({task.upper()}) ===")
        sa = run_stage_a(base_core, dataset, task=task, device=device, cycles=args.cycles, steps=args.stage_a_steps, seed=args.seed)
        report["stage_a"][task] = sa
        for cond, res in sa.items():
            print(f"  [{cond:<15}] test={res['test']} | flux={res['flux']}")

    del base_model, base_core
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    for task in ["xor", "bilinear"]:
        print(f"\n=== STAGE B ({task.upper()}) ===")
        sb = run_stage_b(pt_state, cfg, dataset, task=task, device=device, cycles=args.cycles, steps=args.stage_b_steps, seed=args.seed)
        report["stage_b"][task] = sb
        for arm, res in sb.items():
            fin = res["final"]
            print(f"  [{arm:<22}] test={fin['test']} | val={fin['val']}")
            print(f"    shell_gains[:4]={fin['shell_gains'][:4]} | [6:9]={fin['shell_gains'][6:9]} | [12:15]={fin['shell_gains'][12:15]}")
            print(f"    grad_norms[:4]={fin['shell_grad_norms'][:4]} | [6:9]={fin['shell_grad_norms'][6:9]} | [12:15]={fin['shell_grad_norms'][12:15]}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved full results to {args.out}")


if __name__ == "__main__":
    main()
