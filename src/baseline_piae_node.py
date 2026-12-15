"""Baseline PI-AE-NODE: Physics-Informed Autoencoder + Latent Neural ODE (RK4) in FP64."""

from __future__ import annotations

import time
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .bos_ni_model import extract_tau_ign_batch, sample_stratified_indices
from .thermo_fp64 import ThermoFP64

torch.set_default_dtype(torch.float64)


class PIAENODEModel(nn.Module):
    """Autoencoder + Latent Neural ODE (RK4) trained with soft conservation penalties."""

    def __init__(self, n_species: int = 10, latent_dim: int = 16) -> None:
        super().__init__()
        self.n_species = n_species
        self.state_dim = n_species + 1
        self.latent_dim = latent_dim

        self.register_buffer("y_mean", torch.zeros(self.state_dim, dtype=torch.float64))
        self.register_buffer("y_std", torch.ones(self.state_dim, dtype=torch.float64))

        self.encoder = nn.Sequential(
            nn.Linear(self.state_dim, 96),
            nn.SiLU(),
            nn.Linear(96, 96),
            nn.SiLU(),
            nn.Linear(96, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 96),
            nn.SiLU(),
            nn.Linear(96, 96),
            nn.SiLU(),
            nn.Linear(96, self.state_dim),
        )
        # ODE vector field: latent_dim + 3 context dims [log10(P0/Pref), T0/2000, H0/1e6]
        self.ode_net = nn.Sequential(
            nn.Linear(latent_dim + 3, 112),
            nn.SiLU(),
            nn.Linear(112, 112),
            nn.SiLU(),
            nn.Linear(112, 112),
            nn.SiLU(),
            nn.Linear(112, latent_dim + 1),
        )

    def fit_state_stats(self, c_train: np.ndarray, T_train: np.ndarray) -> None:
        """Fit standardization strictly on train_idx trajectories."""
        c_t = torch.tensor(c_train.reshape(-1, self.n_species), dtype=torch.float64)
        T_t = torch.tensor(T_train.reshape(-1), dtype=torch.float64)
        y = self.pack_state(c_t, T_t)
        with torch.no_grad():
            self.y_mean.copy_(y.mean(dim=0))
            self.y_std.copy_(torch.clamp(y.std(dim=0), min=1e-3))

    def pack_state(self, c: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
        log_c = torch.log10(torch.clamp(c, min=0.0) + 1e-12)
        return torch.cat([log_c, (T / 2000.0).unsqueeze(-1)], dim=-1)

    def unpack_state(self, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        log_c = torch.clamp(y[..., : self.n_species], min=-18.0, max=2.0)
        c_hat = torch.pow(10.0, log_c) - 1e-12
        T_hat = 2000.0 * y[..., self.n_species]
        return c_hat, T_hat

    def encode(self, c: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
        y = self.pack_state(c, T)
        y_norm = (y - self.y_mean) / self.y_std
        return self.encoder(y_norm)

    def decode(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        y_norm = self.decoder(z)
        y = y_norm * self.y_std + self.y_mean
        c_hat, T_hat = self.unpack_state(y)
        return c_hat, T_hat, y

    def build_context(
        self, P0: torch.Tensor, T0: torch.Tensor, H0: torch.Tensor, P_ref: float = 101325.0
    ) -> torch.Tensor:
        return torch.stack(
            [torch.log10(P0 / P_ref), T0 / 2000.0, H0 / 1e6],
            dim=-1,
        )

    def dz_dt(self, z: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        out = self.ode_net(torch.cat([z, ctx], dim=-1))
        v = out[..., : self.latent_dim]
        log_rate = torch.clamp(out[..., self.latent_dim :], min=-6.0, max=22.0)
        return torch.exp(log_rate) * v

    def rk4_step(self, z: torch.Tensor, ctx: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        dt_col = dt.unsqueeze(-1)
        k1 = self.dz_dt(z, ctx)
        k2 = self.dz_dt(z + 0.5 * dt_col * k1, ctx)
        k3 = self.dz_dt(z + 0.5 * dt_col * k2, ctx)
        k4 = self.dz_dt(z + dt_col * k3, ctx)
        return z + (dt_col / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def piae_soft_loss(
    thermo: ThermoFP64,
    c_hat: torch.Tensor,
    T_hat: torch.Tensor,
    y_hat: torch.Tensor,
    y_ae: torch.Tensor,
    y_true: torch.Tensor,
    c_true: torch.Tensor,
    T_true: torch.Tensor,
    c0_ref: torch.Tensor,
    H0: torch.Tensor,
) -> torch.Tensor:
    """Kinetic + AE reconstruction + soft atomic, mass, and enthalpy penalties."""
    # Kinetic term on shifted-log species + scaled temperature
    log_true = torch.log10(torch.clamp(c_true, min=0.0) + 1e-12)
    kin = F.mse_loss(y_hat[:, :-1], log_true) + torch.mean(((T_hat - T_true) / 1000.0) ** 2)
    recon = 0.1 * F.mse_loss(y_ae, y_true)

    # Soft conservation penalties
    A = thermo.A.to(device=c_hat.device)
    mw = thermo.molecular_weights.to(device=c_hat.device)
    atom_res = (c_hat - c0_ref) @ A.T
    l_atom = 10.0 * torch.mean(torch.sum(atom_res * atom_res, dim=-1))
    l_mass = 10.0 * torch.mean((torch.sum(c_hat * mw, dim=-1) - 1.0) ** 2)

    T_safe = torch.clamp(T_hat, min=200.0, max=6000.0)
    H_hat = thermo.enthalpy(c_hat, T_safe)
    l_enth = 1.0 * torch.mean(((H_hat - H0) / torch.clamp(torch.abs(H0), min=1.0)) ** 2)
    return kin + recon + l_atom + l_mass + l_enth


@torch.no_grad()
def rollout_piae_node(
    model: PIAENODEModel,
    thermo: ThermoFP64,
    c0_init: torch.Tensor,
    T0_init: torch.Tensor,
    H0: torch.Tensor,
    P0: torch.Tensor,
    t_grid: torch.Tensor,
    T_init_cond: torch.Tensor | None = None,
) -> Dict[str, torch.Tensor]:
    """Autoregressive RK4 latent rollout from initial state."""
    B, n_pts = t_grid.shape
    c_traj = torch.zeros((B, n_pts, thermo.n_species), dtype=torch.float64, device=c0_init.device)
    T_traj = torch.zeros((B, n_pts), dtype=torch.float64, device=c0_init.device)

    T_ref = T0_init if T_init_cond is None else T_init_cond
    ctx = model.build_context(P0, T_ref, H0, P_ref=thermo.P_ref)
    z = model.encode(c0_init, T0_init)
    c_dec0, T_dec0, _ = model.decode(z)
    c_traj[:, 0] = c_dec0
    T_traj[:, 0] = T_dec0

    for k in range(n_pts - 1):
        dt_k = t_grid[:, k + 1] - t_grid[:, k]
        z = model.rk4_step(z, ctx, dt_k)
        c_k, T_k, _ = model.decode(z)
        c_traj[:, k + 1] = c_k
        T_traj[:, k + 1] = T_k

    return {"c": c_traj, "T": T_traj}


def train_piae_node(
    model: PIAENODEModel,
    thermo: ThermoFP64,
    dataset: dict,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    checkpoint_path: str,
    seed: int = 42,
    epochs_seq: int = 6,
    strat_steps: int = 300,
) -> Dict[str, float]:
    """Train PI-AE-NODE on the exact same split with comparable compute budget."""
    rng = np.random.default_rng(seed)
    c_tr = dataset["c"][train_idx]
    T_tr = dataset["T"][train_idx]
    t_tr = dataset["t"][train_idx]
    P0_tr = dataset["P0"][train_idx]
    H0_tr = dataset["H0"][train_idx]
    T0_init_tr = dataset["T0"][train_idx]

    model.fit_state_stats(c_tr, T_tr)

    c_val = torch.tensor(dataset["c"][val_idx], dtype=torch.float64)
    T_val = torch.tensor(dataset["T"][val_idx], dtype=torch.float64)
    t_val = torch.tensor(dataset["t"][val_idx], dtype=torch.float64)
    P0_val = torch.tensor(dataset["P0"][val_idx], dtype=torch.float64)
    H0_val = torch.tensor(dataset["H0"][val_idx], dtype=torch.float64)
    tau_val_np = dataset["tau_ign"][val_idx]

    c_tr_t = torch.tensor(c_tr, dtype=torch.float64)
    T_tr_t = torch.tensor(T_tr, dtype=torch.float64)
    t_tr_t = torch.tensor(t_tr, dtype=torch.float64)
    P0_tr_t = torch.tensor(P0_tr, dtype=torch.float64)
    H0_tr_t = torch.tensor(H0_tr, dtype=torch.float64)
    T0_tr_t = torch.tensor(T0_init_tr, dtype=torch.float64)
    ctx_tr_t = model.build_context(P0_tr_t, T0_tr_t, H0_tr_t, P_ref=thermo.P_ref)

    def eval_val_score() -> Tuple[float, float, float]:
        model.eval()
        out = rollout_piae_node(model, thermo, c_val[:, 0], T_val[:, 0], H0_val, P0_val, t_val)
        T_pred_np = out["T"].numpy()
        T_true_np = T_val.numpy()
        t_val_np = t_val.numpy()
        tau_pred = extract_tau_ign_batch(t_val_np, T_pred_np)
        slopes_max = np.max(np.diff(T_pred_np, axis=1) / np.diff(t_val_np, axis=1), axis=1)
        tau_errs = np.where(slopes_max > 0.0, np.abs(tau_pred - tau_val_np) / tau_val_np, 1.0)
        l2_errs = np.linalg.norm(T_pred_np - T_true_np, axis=-1) / np.linalg.norm(T_true_np, axis=-1)
        m_tau = float(np.mean(tau_errs))
        m_l2 = float(np.mean(l2_errs))
        return m_tau + 2.0 * m_l2, m_tau, m_l2

    total_updates = strat_steps + epochs_seq * ((255 + 3) // 4)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_updates, eta_min=1e-4)

    t_start = time.perf_counter()
    best_score = float("inf")
    best_tau = float("inf")
    best_l2 = float("inf")

    # Phase A: Stratified 4-step latent RK4 transitions
    for step in range(1, strat_steps + 1):
        model.train()
        B = 128
        tr_b, k_b = sample_stratified_indices(len(train_idx), B, rng, max_k=255 - 4)
        c0_b = c_tr_t[tr_b, k_b]
        T0_b = T_tr_t[tr_b, k_b]
        c_ref_b = c_tr_t[tr_b, 0]
        H0_b = H0_tr_t[tr_b]
        ctx_b = ctx_tr_t[tr_b]

        opt.zero_grad()
        z = model.encode(c0_b, T0_b)
        y0_true = model.pack_state(c0_b, T0_b)
        _, _, y0_ae = model.decode(z)
        loss = torch.tensor(0.0, dtype=torch.float64)
        for s in range(4):
            dt_s = t_tr_t[tr_b, k_b + s + 1] - t_tr_t[tr_b, k_b + s]
            z = model.rk4_step(z, ctx_b, dt_s)
            c_hat, T_hat, y_hat = model.decode(z)
            c_true_s = c_tr_t[tr_b, k_b + s + 1]
            T_true_s = T_tr_t[tr_b, k_b + s + 1]
            y_true_s = model.pack_state(c_true_s, T_true_s)
            loss = loss + piae_soft_loss(
                thermo, c_hat, T_hat, y_hat, y0_ae, y0_true, c_true_s, T_true_s, c_ref_b, H0_b
            )
        loss = loss / 4.0
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 100 == 0:
            sc, mt, ml = eval_val_score()
            print(f"  [PI-AE-NODE Phase A step {step}] val tau_err={mt*100:.2f}%, T_L2={ml*100:.2f}%")
            if sc < best_score:
                best_score, best_tau, best_l2 = sc, mt, ml
                torch.save(model.state_dict(), checkpoint_path)

    # Phase B: Sequential 4-step T-BPTT full-trajectory latent RK4 training
    chunk_len = 4
    for _ in range(epochs_seq):
        z_curr = model.encode(c_tr_t[:, 0], T_tr_t[:, 0]).detach()
        for k0 in range(0, 255, chunk_len):
            model.train()
            k1 = min(255, k0 + chunk_len)
            opt.zero_grad()
            z_step = model.encode(c_tr_t[:, 0], T_tr_t[:, 0]) if k0 == 0 else z_curr
            loss_seq = torch.tensor(0.0, dtype=torch.float64)
            for k in range(k0, k1):
                dt_k = t_tr_t[:, k + 1] - t_tr_t[:, k]
                z_step = model.rk4_step(z_step, ctx_tr_t, dt_k)
                c_hat, T_hat, y_hat = model.decode(z_step)
                c_true_k = c_tr_t[:, k + 1]
                T_true_k = T_tr_t[:, k + 1]
                y_true_k = model.pack_state(c_true_k, T_true_k)
                _, _, y_ae_k = model.decode(model.encode(c_true_k, T_true_k))
                loss_seq = loss_seq + piae_soft_loss(
                    thermo, c_hat, T_hat, y_hat, y_ae_k, y_true_k, c_true_k, T_true_k, c_tr_t[:, 0], H0_tr_t
                )
            loss_seq = loss_seq / float(k1 - k0)
            loss_seq.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            z_curr = z_step.detach()

        sc, mt, ml = eval_val_score()
        print(f"  [PI-AE-NODE Phase B epoch end] val tau_err={mt*100:.2f}%, T_L2={ml*100:.2f}%")
        if sc < best_score:
            best_score, best_tau, best_l2 = sc, mt, ml
            torch.save(model.state_dict(), checkpoint_path)

    model.load_state_dict(torch.load(checkpoint_path, weights_only=True))
    total_time = time.perf_counter() - t_start
    return {
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "total_train_time_s": float(total_time),
        "best_val_tau_rel_err": float(best_tau),
        "best_val_T_l2_rel_err": float(best_l2),
    }
