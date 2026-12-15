"""BOS-NI neural Onsager operator, stratified sampler, and rollout trainer in FP64."""

from __future__ import annotations

import math
import time
from typing import Dict, Tuple

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
import torch
import torch.nn as nn
import torch.nn.functional as F

from .prox_solver import preconditioned_hessian_phi, prox_step_batch, solve_prox_newton_batch
from .thermo_fp64 import ThermoFP64

torch.set_default_dtype(torch.float64)


def make_dataset_splits(n_id: int = 80, n_total: int = 88) -> Dict[str, np.ndarray]:
    """Stratified leak-free split: 1 phi per (P0, T0) cell -> 16 val ID, 64 train ID, 8 OOD."""
    val_mask = np.zeros(n_id, dtype=bool)
    n_cells = n_id // 5
    for cell in range(n_cells):
        phi_holdout = (cell * 2 + 1) % 5
        val_mask[cell * 5 + phi_holdout] = True
    train_idx = np.where(~val_mask)[0]
    val_idx = np.where(val_mask)[0]
    ood_idx = np.arange(n_id, n_total, dtype=np.int64)
    return {"train_idx": train_idx, "val_idx": val_idx, "ood_idx": ood_idx}


def extract_tau_ign_batch(t_np: np.ndarray, T_np: np.ndarray) -> np.ndarray:
    """Extract ignition delay time via max(dT/dt), avoiding mesh-jump spline ringing at k=192."""
    B, n_pts = t_np.shape
    taus = np.zeros(B, dtype=np.float64)
    for i in range(B):
        slopes = np.diff(T_np[i]) / np.diff(t_np[i])
        if float(np.max(slopes)) <= 0.0:
            taus[i] = float(t_np[i, -1])
            continue
        k_pk = int(np.argmax(slopes))
        if k_pk < 187 and n_pts >= 193:
            fn = CubicSpline(t_np[i, :193], T_np[i, :193])
            k_hi = min(192, k_pk + 5)
        else:
            fn = PchipInterpolator(t_np[i], T_np[i])
            k_hi = min(n_pts - 1, k_pk + 5)
        k_lo = max(0, k_pk - 4)
        t_fine = np.linspace(t_np[i, k_lo], t_np[i, k_hi], 500)
        taus[i] = float(t_fine[int(np.argmax(fn.derivative()(t_fine)))])
    return taus


def build_raw_inputs(
    c0: torch.Tensor,
    T0: torch.Tensor,
    P0: torch.Tensor,
    dt: torch.Tensor,
    P_ref: float = 101325.0,
) -> torch.Tensor:
    """Build canonical 13D input [log10(c0+1e-18), T0/2000, log10(P0/101325), log10(dt)]."""
    log_c = torch.log10(torch.clamp(c0, min=0.0) + 1e-18)
    t_s = (T0 / 2000.0).unsqueeze(-1)
    log_p = torch.log10(P0 / P_ref).unsqueeze(-1)
    log_dt = torch.log10(torch.clamp(dt, min=1e-15)).unsqueeze(-1)
    return torch.cat([log_c, t_s, log_p, log_dt], dim=-1)


def _macro_state_from_raw(x_raw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract [T_scaled, inv_T, log_rho] from canonical (N_s + 3)D raw input."""
    t_s = x_raw[:, -3:-2]
    t_safe = torch.clamp(t_s, min=0.2)
    inv_t = 1.0 / t_safe
    log_rho = x_raw[:, -2:-1] - torch.log10(t_safe)
    return t_s, inv_t, log_rho


class _ResidualBlock(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.lin = nn.Linear(hidden, hidden)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + F.silu(self.lin(self.norm(h)))


class BOSNIModel(nn.Module):
    """Residual MLP predicting positive-definite Cholesky factor L_theta -> P_theta."""

    def __init__(
        self,
        r: int = 6,
        hidden: int = 128,
        n_layers: int = 3,
        n_species: int = 10,
        low_rank: int | None = None,
    ) -> None:
        super().__init__()
        self.r = r
        self.n_species = n_species
        self.low_rank = low_rank
        self.feat_dim = n_species + 4
        self.n_tril = r * (r + 1) // 2

        self.register_buffer("feat_mean", torch.zeros(self.feat_dim, dtype=torch.float64))
        self.register_buffer("feat_std", torch.ones(self.feat_dim, dtype=torch.float64))
        self.register_buffer("state_mean", torch.zeros(2, dtype=torch.float64))
        self.register_buffer("state_std", torch.ones(2, dtype=torch.float64))
        self.register_buffer("eye_r", torch.eye(r, dtype=torch.float64))

        tril_rows, tril_cols = torch.tril_indices(r, r, offset=-1)
        self.register_buffer("tril_rows", tril_rows)
        self.register_buffer("tril_cols", tril_cols)

        # Linear physical state prior over [1/T_scaled, log10(P0/T_scaled)]
        self.prior_weight = nn.Parameter(torch.zeros((2, r), dtype=torch.float64))
        self.prior_bias = nn.Parameter(torch.zeros(r, dtype=torch.float64))

        self.in_proj = nn.Linear(self.feat_dim, hidden)
        self.blocks = nn.ModuleList([_ResidualBlock(hidden) for _ in range(n_layers)])
        head_out = (r + r * low_rank + r) if low_rank is not None else (self.n_tril + r)
        self.head = nn.Linear(hidden, head_out)

        with torch.no_grad():
            self.head.weight.mul_(0.05)
            self.head.bias.zero_()

    def _compute_features(self, x_raw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return ((N_s + 4)D physical dimensionless features, s_prior [B, r])."""
        t_s, inv_t, log_rho = _macro_state_from_raw(x_raw)
        macro_state = torch.cat([inv_t, log_rho], dim=-1)
        macro_norm = (macro_state - self.state_mean) / self.state_std
        s_prior = self.prior_bias + macro_norm @ self.prior_weight

        log_c = x_raw[:, : self.n_species]
        rho_feat = torch.tanh(log_rho / 1.5)
        xi_dt = x_raw[:, -1:] - (2.0 / math.log(10.0)) * s_prior.mean(dim=-1, keepdim=True)
        feats = torch.cat([log_c, t_s, inv_t, rho_feat, xi_dt], dim=-1)
        return feats, s_prior

    def fit_input_stats_and_prior(
        self,
        thermo: ThermoFP64,
        c_train: np.ndarray,
        T_train: np.ndarray,
        P0_train: np.ndarray,
        H0_train: np.ndarray,
        t_train: np.ndarray,
    ) -> None:
        """Fit macro-state prior and feature normalization strictly on train_idx."""
        n_tr, n_pts, _ = c_train.shape
        c0_t = torch.tensor(c_train[:, :-1, :].reshape(-1, thermo.n_species), dtype=torch.float64)
        c1_t = torch.tensor(c_train[:, 1:, :].reshape(-1, thermo.n_species), dtype=torch.float64)
        T0_t = torch.tensor(T_train[:, :-1].reshape(-1), dtype=torch.float64)
        P0_t = torch.tensor(np.repeat(P0_train[:, None], n_pts - 1, axis=1).reshape(-1), dtype=torch.float64)
        H0_t = torch.tensor(np.repeat(H0_train[:, None], n_pts - 1, axis=1).reshape(-1), dtype=torch.float64)
        T1_t = torch.tensor(T_train[:, 1:].reshape(-1), dtype=torch.float64)
        dt_t = torch.tensor(np.diff(t_train, axis=1).reshape(-1), dtype=torch.float64)

        with torch.no_grad():
            x_raw = build_raw_inputs(c0_t, T0_t, P0_t, dt_t, P_ref=thermo.P_ref)
            _, inv_t, log_rho = _macro_state_from_raw(x_raw)
            macro_state = torch.cat([inv_t, log_rho], dim=-1)
            s_mean = macro_state.mean(dim=0)
            s_std = torch.clamp(macro_state.std(dim=0), min=1e-3)
            self.state_mean.copy_(s_mean)
            self.state_std.copy_(s_std)

            grad1 = thermo.grad_phi(torch.clamp(c1_t, min=1e-30), H0_t, P0_t, T=T1_t)
            g_z = grad1 @ thermo.N
            dz = (c1_t - c0_t) @ thermo.N
            dz_norm = torch.linalg.norm(dz, dim=-1)
            gz_norm = torch.linalg.norm(g_z, dim=-1)
            valid = (dz_norm > 1e-13) & (gz_norm > 1e-13)

            macro_norm = (macro_state[valid] - s_mean) / s_std
            y_log_scale = 0.5 * torch.log(
                torch.clamp(dt_t[valid] * gz_norm[valid] / dz_norm[valid], min=1e-6, max=1e12)
            )
            y_target = y_log_scale - float(np.log(np.log(2.0)))
            X_aug = torch.cat([macro_norm, torch.ones((macro_norm.shape[0], 1), dtype=torch.float64)], dim=-1)
            reg = (0.05 * X_aug.shape[0]) * torch.eye(3, dtype=torch.float64)
            reg[-1, -1] = 0.0
            sol = torch.linalg.solve(X_aug.T @ X_aug + reg, X_aug.T @ y_target)
            self.prior_weight.copy_(sol[:-1].unsqueeze(-1).expand(2, self.r))
            self.prior_bias.copy_(sol[-1].expand(self.r))

            feats, _ = self._compute_features(x_raw)
            self.feat_mean.copy_(feats.mean(dim=0))
            self.feat_std.copy_(torch.clamp(feats.std(dim=0), min=1e-3))

    def forward_from_raw(self, x_raw: torch.Tensor) -> torch.Tensor:
        """Predict SPD Onsager operator P_theta [B, r, r] from raw input."""
        if self.low_rank is not None:
            feats, s_prior = self._compute_features(x_raw)
            feats_norm = (feats - self.feat_mean) / self.feat_std
            h = F.silu(self.in_proj(feats_norm))
            for block in self.blocks:
                h = block(h)
            out = self.head(h)
            B = x_raw.shape[0]
            k = self.low_rank
            raw_d = out[:, : self.r]
            raw_u = out[:, self.r : self.r + self.r * k].view(B, self.r, k)
            raw_s = out[:, self.r + self.r * k :]
            s_res = 9.0 * torch.tanh(raw_s / 9.0)
            scale = torch.exp(torch.clamp(s_prior + s_res, min=-11.0, max=14.0))
            d_sqrt = F.softplus(raw_d) * scale + 1e-4
            U = (4.0 * torch.tanh(raw_u / 4.0)) * (d_sqrt.unsqueeze(-1) / math.sqrt(float(k)))
            return torch.diag_embed(d_sqrt * d_sqrt) + torch.bmm(U, U.transpose(-1, -2)) + 1e-8 * self.eye_r.unsqueeze(0)
        L = self.forward_L_from_raw(x_raw)
        return torch.bmm(L, L.transpose(-1, -2)) + 1e-8 * self.eye_r.unsqueeze(0)

    def forward_L_from_raw(self, x_raw: torch.Tensor) -> torch.Tensor:
        """Predict lower-triangular Cholesky factor L_theta [B, r, r] from 13D raw input."""
        feats, s_prior = self._compute_features(x_raw)
        feats_norm = (feats - self.feat_mean) / self.feat_std

        h = F.silu(self.in_proj(feats_norm))
        for block in self.blocks:
            h = block(h)
        out = self.head(h)

        raw_diag = out[:, : self.r]
        raw_off = out[:, self.r : self.n_tril]
        raw_s = out[:, self.n_tril :]

        s_res = 9.0 * torch.tanh(raw_s / 9.0)
        scale = torch.exp(torch.clamp(s_prior + s_res, min=-11.0, max=14.0))

        B = x_raw.shape[0]
        L = torch.zeros((B, self.r, self.r), dtype=torch.float64, device=x_raw.device)
        diag_idx = torch.arange(self.r, device=x_raw.device)
        diag_vals = F.softplus(raw_diag) * scale + 1e-4
        L[:, diag_idx, diag_idx] = diag_vals
        L[:, self.tril_rows, self.tril_cols] = (
            25.0 * torch.tanh(raw_off / 25.0)
        ) * diag_vals[:, self.tril_rows]
        return L

    def forward(
        self,
        c0: torch.Tensor,
        T0: torch.Tensor,
        P0: torch.Tensor,
        dt: torch.Tensor,
        P_ref: float = 101325.0,
    ) -> torch.Tensor:
        x_raw = build_raw_inputs(c0, T0, P0, dt, P_ref=P_ref)
        return self.forward_from_raw(x_raw)


def kinetic_loss(
    c_pred: torch.Tensor,
    T_pred: torch.Tensor,
    c_true: torch.Tensor,
    T_true: torch.Tensor,
) -> torch.Tensor:
    """Pure kinetic loss (zero physics penalty terms)."""
    log_pred = torch.log10(torch.clamp(c_pred, min=0.0) + 1e-12)
    log_true = torch.log10(torch.clamp(c_true, min=0.0) + 1e-12)
    return F.mse_loss(log_pred, log_true) + torch.mean(((T_pred - T_true) / 1000.0) ** 2)


def sample_stratified_indices(
    n_traj: int,
    batch_size: int,
    rng: np.random.Generator,
    max_k: int = 254,
    P_atm_tr: np.ndarray | None = None,
    T0_tr: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Stratified transition sampling: 50% induction [0..63], 35% front [64..191], 15% relax."""
    n_ind = batch_size // 2
    n_front = int(round(batch_size * 0.35))
    n_rel = batch_size - n_ind - n_front

    # Induction: mix k=0 boundary start + general induction across trajectories
    n_k0 = max(2, n_ind // 6)
    k_ind = np.concatenate(
        [
            np.zeros(n_k0, dtype=np.int64),
            rng.integers(1, min(64, max_k + 1), size=n_ind - n_k0),
        ]
    )
    k_front = rng.integers(64, min(192, max_k + 1), size=n_front)
    k_rel = rng.integers(192, max_k + 1, size=n_rel)
    k_idx = np.concatenate([k_ind, k_front, k_rel])

    if P_atm_tr is not None and T0_tr is not None:
        hp_cold = np.where((P_atm_tr >= 5.0) & (T0_tr <= 1300.0))[0]
        other = np.where(~((P_atm_tr >= 5.0) & (T0_tr <= 1300.0)))[0]
        if len(hp_cold) > 0 and len(other) > 0:
            n_hp = n_ind // 2
            tr_ind = np.concatenate(
                [rng.choice(hp_cold, size=n_hp), rng.choice(other, size=n_ind - n_hp)]
            )
            rng.shuffle(tr_ind)
            tr_rest = rng.integers(0, n_traj, size=n_front + n_rel)
            tr_idx = np.concatenate([tr_ind, tr_rest])
        else:
            tr_idx = rng.integers(0, n_traj, size=batch_size)
    else:
        tr_idx = rng.integers(0, n_traj, size=batch_size)

    perm = rng.permutation(batch_size)
    return tr_idx[perm], k_idx[perm]


@torch.no_grad()
def rollout_bos_ni(
    model: BOSNIModel,
    thermo: ThermoFP64,
    c0_init: torch.Tensor,
    T0_init: torch.Tensor,
    H0: torch.Tensor,
    P0: torch.Tensor,
    t_grid: torch.Tensor,
    tol: float = 1e-12,
) -> Dict[str, torch.Tensor]:
    """Full autoregressive rollout from t=0 on a batch of trajectories [B, N_pts]."""
    B, n_pts = t_grid.shape
    c_traj = torch.zeros((B, n_pts, thermo.n_species), dtype=torch.float64, device=c0_init.device)
    T_traj = torch.zeros((B, n_pts), dtype=torch.float64, device=c0_init.device)
    phi_traj = torch.zeros((B, n_pts), dtype=torch.float64, device=c0_init.device)

    c_curr = c0_init.clone()
    T_curr = T0_init.clone()
    c_traj[:, 0] = c_curr
    T_traj[:, 0] = T_curr
    phi_traj[:, 0] = thermo.phi(c_curr, H0, P0, T=T_curr)

    for k in range(n_pts - 1):
        dt_k = t_grid[:, k + 1] - t_grid[:, k]
        P_theta = model(c_curr, T_curr, P0, dt_k, P_ref=thermo.P_ref)
        res = solve_prox_newton_batch(
            thermo, c_curr, P_theta, H0, P0, dt_k, T_init=T_curr, tol=tol
        )
        c_curr = res.c_star
        T_curr = res.T_star
        c_traj[:, k + 1] = c_curr
        T_traj[:, k + 1] = T_curr
        phi_traj[:, k + 1] = res.phi_star

    return {"c": c_traj, "T": T_traj, "phi": phi_traj}


def train_bos_ni(
    model: BOSNIModel,
    thermo: ThermoFP64,
    dataset: dict,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    checkpoint_path: str,
    seed: int = 42,
    stage0_steps: int = 4500,
    stage1_steps: int = 100,
    stage2_steps: int = 160,
) -> Dict[str, float]:
    """Train BOS-NI (Stage 0 preconditioned warm-start + Stage 1 1-step IFT + Stage 2 4-step rollout)."""
    rng = np.random.default_rng(seed)
    c_tr = dataset["c"][train_idx]
    T_tr = dataset["T"][train_idx]
    t_tr = dataset["t"][train_idx]
    P0_tr = dataset["P0"][train_idx]
    H0_tr = dataset["H0"][train_idx]
    P_atm_tr = dataset["P0_atm"][train_idx]
    T0_init_tr = dataset["T0"][train_idx]

    c_val = torch.tensor(dataset["c"][val_idx], dtype=torch.float64)
    T_val = torch.tensor(dataset["T"][val_idx], dtype=torch.float64)
    t_val = torch.tensor(dataset["t"][val_idx], dtype=torch.float64)
    P0_val = torch.tensor(dataset["P0"][val_idx], dtype=torch.float64)
    H0_val = torch.tensor(dataset["H0"][val_idx], dtype=torch.float64)
    tau_val_np = dataset["tau_ign"][val_idx]

    model.fit_input_stats_and_prior(thermo, c_tr, T_tr, P0_tr, H0_tr, t_tr)

    # Stage 0: Preconditioned QR-sqrt(c) linearized kinetic warm-start + Cholesky L_ex
    # Uses stride=1 across k=0..254 plus stride=2,4 in isothermal induction (k < 60) on train_idx only.
    n_pts = t_tr.shape[1]
    c0_l, c1_l, T0_l, T1_l, P0_l, H0_l, dt_l, k_l, tr_id_l = [], [], [], [], [], [], [], [], []

    # Stride 1 everywhere
    c0_l.append(c_tr[:, :-1, :].reshape(-1, thermo.n_species))
    c1_l.append(c_tr[:, 1:, :].reshape(-1, thermo.n_species))
    T0_l.append(T_tr[:, :-1].reshape(-1))
    T1_l.append(T_tr[:, 1:].reshape(-1))
    P0_l.append(np.repeat(P0_tr[:, None], n_pts - 1, axis=1).reshape(-1))
    H0_l.append(np.repeat(H0_tr[:, None], n_pts - 1, axis=1).reshape(-1))
    dt_l.append(np.diff(t_tr, axis=1).reshape(-1))
    k_l.append(np.tile(np.arange(n_pts - 1), len(train_idx)))
    tr_id_l.append(np.repeat(np.arange(len(train_idx)), n_pts - 1))

    # Strides 2 and 4 in isothermal induction (k < 60) to decouple dt from macro thermodynamic state
    for stride in (2, 4):
        n_k = 60 - stride
        c0_l.append(c_tr[:, :n_k, :].reshape(-1, thermo.n_species))
        c1_l.append(c_tr[:, stride:60, :].reshape(-1, thermo.n_species))
        T0_l.append(T_tr[:, :n_k].reshape(-1))
        T1_l.append(T_tr[:, stride:60].reshape(-1))
        P0_l.append(np.repeat(P0_tr[:, None], n_k, axis=1).reshape(-1))
        H0_l.append(np.repeat(H0_tr[:, None], n_k, axis=1).reshape(-1))
        dt_l.append((t_tr[:, stride:60] - t_tr[:, :n_k]).reshape(-1))
        k_l.append(np.tile(np.arange(n_k), len(train_idx)))
        tr_id_l.append(np.repeat(np.arange(len(train_idx)), n_k))

    c0_all = torch.tensor(np.concatenate(c0_l, axis=0), dtype=torch.float64)
    c1_all = torch.tensor(np.concatenate(c1_l, axis=0), dtype=torch.float64)
    T0_all = torch.tensor(np.concatenate(T0_l, axis=0), dtype=torch.float64)
    T1_all = torch.tensor(np.concatenate(T1_l, axis=0), dtype=torch.float64)
    P0_all = torch.tensor(np.concatenate(P0_l, axis=0), dtype=torch.float64)
    H0_all = torch.tensor(np.concatenate(H0_l, axis=0), dtype=torch.float64)
    dt_all = torch.tensor(np.concatenate(dt_l, axis=0), dtype=torch.float64)
    k_all = np.concatenate(k_l, axis=0)
    tr_id_all = np.concatenate(tr_id_l, axis=0)
    is_hp_cold = (P_atm_tr[tr_id_all] >= 5.0) & (T0_init_tr[tr_id_all] <= 1300.0)

    with torch.no_grad():
        c1_safe = torch.clamp(c1_all, min=1e-30)
        x_all = build_raw_inputs(c0_all, T0_all, P0_all, dt_all, P_ref=thermo.P_ref)
        u_all = -dt_all.unsqueeze(-1) * (thermo.grad_phi(c1_safe, H0_all, P0_all, T=T1_all) @ thermo.N)
        v_all = (c1_all - c0_all) @ thermo.N
        Hw_phi_all, U1_all, sc1_all, _ = preconditioned_hessian_phi(
            thermo, c1_safe, H0_all, P0_all, T=T1_all
        )
        M1_all = torch.einsum("sr,bsk->brk", thermo.N, sc1_all.unsqueeze(-1) * U1_all)
        w_log16 = sc1_all / (math.log(10.0) * (c1_all + 1e-16))
        h1 = thermo.h_i(T1_all)
        Cp1 = (c1_all * thermo.cp_i(T1_all)).sum(dim=-1)
        w_T = -(sc1_all * h1) / (1000.0 * Cp1.unsqueeze(-1))

        uv_all = (u_all * v_all).sum(dim=-1)
        vv_all = (v_all * v_all).sum(dim=-1)
        act_mask = (uv_all > 1e-26) & (vv_all > 1e-28)
        alp_all = (u_all.norm(dim=-1) / v_all.norm(dim=-1).clamp(min=1e-20)).clamp(1e-8, 1e12)

        eye_r = torch.eye(thermo.r, dtype=torch.float64).unsqueeze(0)
        if model.low_rank is None:
            uv_safe = torch.where(act_mask, uv_all, torch.ones_like(uv_all))
            vv_safe = torch.where(act_mask, vv_all, torch.ones_like(vv_all))
            P_ex = (
                (u_all.unsqueeze(-1) * u_all.unsqueeze(-2)) / uv_safe[:, None, None]
                + alp_all[:, None, None]
                * (eye_r - (v_all.unsqueeze(-1) * v_all.unsqueeze(-2)) / vv_safe[:, None, None])
            )
            jitter = (1e-8 + 1e-10 * alp_all)[:, None, None] * eye_r
            P_ex = torch.where(
                act_mask[:, None, None],
                0.5 * (P_ex + P_ex.transpose(-1, -2)) + jitter,
                eye_r,
            )
            L_ex, chol_info = torch.linalg.cholesky_ex(P_ex)
            chol_ok = chol_info == 0
            if not bool(chol_ok.all()):
                L_ex = torch.where(chol_ok[:, None, None], L_ex, eye_r)
                act_mask = act_mask & chol_ok
            diag_ex = torch.diagonal(L_ex, dim1=-2, dim2=-1).clamp(min=1e-4)
            off_ex = L_ex[:, model.tril_rows, model.tril_cols]
            rn_ex = torch.linalg.norm(L_ex, dim=-1).clamp(min=1e-4)

    idx_k0 = np.where(k_all == 0)[0]
    idx_ind_hpc = np.where((k_all > 0) & (k_all < 64) & is_hp_cold)[0]
    idx_ind_oth = np.where((k_all > 0) & (k_all < 64) & (~is_hp_cold))[0]
    idx_fr = np.where((k_all >= 64) & (k_all < 192))[0]
    idx_rel = np.where(k_all >= 192)[0]

    opt0 = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-4)
    sched0 = torch.optim.lr_scheduler.CosineAnnealingLR(opt0, T_max=stage0_steps, eta_min=8e-5)

    t_start = time.perf_counter()
    for s0_step in range(1, stage0_steps + 1):
        model.train()
        bi = torch.tensor(
            np.concatenate(
                [
                    rng.choice(idx_k0, size=20),
                    rng.choice(idx_ind_hpc, size=54),
                    rng.choice(idx_ind_oth, size=54),
                    rng.choice(idx_fr, size=90),
                    rng.choice(idx_rel, size=38),
                ]
            ),
            dtype=torch.long,
        )
        if model.low_rank is not None:
            P_th = model.forward_from_raw(x_all[bi])
            Lp = None
        else:
            Lp = model.forward_L_from_raw(x_all[bi])
            P_th = torch.bmm(Lp, Lp.transpose(-1, -2)) + 1e-8 * eye_r
        Mb = M1_all[bi]
        inv_dt = 1.0 / dt_all[bi]
        Hw = Hw_phi_all[bi] + inv_dt[:, None, None] * torch.einsum("bki,bkl,blj->bij", Mb, P_th, Mb)
        Hw = 0.5 * (Hw + Hw.transpose(-1, -2)) + 1e-12 * eye_r
        res_z = inv_dt.unsqueeze(-1) * (u_all[bi] - torch.einsum("bij,bj->bi", P_th, v_all[bi]))
        dw = torch.linalg.solve(Hw, torch.einsum("bji,bj->bi", Mb, res_z))
        Udw = torch.einsum("bsk,bk->bs", U1_all[bi], dw)
        loss_lin = ((w_log16[bi] * Udw) ** 2).mean() + (((w_T[bi] * Udw).sum(dim=-1)) ** 2).mean()

        act_b = act_mask[bi]
        if bool(act_b.any()):
            if model.low_rank is not None:
                Pv = torch.einsum("bij,bj->bi", P_th[act_b], v_all[bi][act_b])
                u_a = u_all[bi][act_b]
                sec_rel = ((Pv - u_a) ** 2).sum(dim=-1) / (u_a.pow(2).sum(dim=-1).clamp(min=1e-24))
                diag_p = torch.diagonal(P_th[act_b], dim1=-2, dim2=-1).clamp(min=1e-12)
                log_alp = torch.log(alp_all[bi][act_b]).unsqueeze(-1).expand_as(diag_p)
                loss_chol = torch.log1p(sec_rel).mean() + 0.1 * F.mse_loss(torch.log(diag_p), log_alp)
            else:
                dp = torch.diagonal(Lp[act_b], dim1=-2, dim2=-1)
                op = Lp[act_b][:, model.tril_rows, model.tril_cols]
                rnt = rn_ex[bi][act_b]
                loss_chol = F.mse_loss(torch.log(dp), torch.log(diag_ex[bi][act_b])) + F.mse_loss(
                    op / rnt[:, model.tril_rows], off_ex[bi][act_b] / rnt[:, model.tril_rows]
                )
        else:
            loss_chol = torch.tensor(0.0, dtype=torch.float64)

        loss0 = loss_lin + 0.05 * loss_chol
        opt0.zero_grad()
        loss0.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt0.step()
        sched0.step()
        if model.low_rank is not None and s0_step % 500 == 0:
            print(f"    [Stage 0 step {s0_step}/{stage0_steps}] loss_lin={loss_lin.item():.4f}, loss_sec={loss_chol.item():.4f}", flush=True)

    def eval_val_score() -> Tuple[float, float, float]:
        model.eval()
        out = rollout_bos_ni(model, thermo, c_val[:, 0], T_val[:, 0], H0_val, P0_val, t_val, tol=1e-8)
        T_pred_np = out["T"].numpy()
        T_true_np = T_val.numpy()
        t_val_np = t_val.numpy()
        tau_pred = extract_tau_ign_batch(t_val_np, T_pred_np)
        tau_errs = np.abs(tau_pred - tau_val_np) / tau_val_np
        l2_errs = np.linalg.norm(T_pred_np - T_true_np, axis=-1) / np.linalg.norm(T_true_np, axis=-1)
        m_tau = float(np.mean(tau_errs))
        m_l2 = float(np.mean(l2_errs))
        return m_tau + 2.0 * m_l2, m_tau, m_l2

    best_score, best_tau, best_l2 = eval_val_score()
    torch.save(model.state_dict(), checkpoint_path)
    print(
        f"  [BOS-NI Stage 0 warm-start ({time.perf_counter() - t_start:.1f}s)] "
        f"val tau_err={best_tau*100:.2f}%, T_L2={best_l2*100:.2f}%",
        flush=True,
    )

    # Stage 1: Stratified 1-step differentiable IFT kinetic training with linear warmup
    opt1 = torch.optim.AdamW(model.parameters(), lr=8e-5, weight_decay=1e-4)
    lr1_max, lr1_min, warmup1 = 8e-5, 2e-5, 15
    t_s1 = time.perf_counter()
    one_epoch_time = 0.0

    for step in range(1, stage1_steps + 1):
        if step <= warmup1:
            lr_now = 1e-5 + (lr1_max - 1e-5) * (float(step) / float(warmup1))
        else:
            prog = float(step - warmup1) / float(max(1, stage1_steps - warmup1))
            lr_now = lr1_min + 0.5 * (lr1_max - lr1_min) * (1.0 + math.cos(math.pi * prog))
        for pg in opt1.param_groups:
            pg["lr"] = lr_now

        model.train()
        B = 64
        stride = 2 if (step % 4 == 0) else 1
        tr_b, k_b = sample_stratified_indices(
            len(train_idx), B, rng, max_k=255 - stride, P_atm_tr=P_atm_tr, T0_tr=T0_init_tr
        )

        c0_b = torch.tensor(c_tr[tr_b, k_b], dtype=torch.float64)
        T0_b = torch.tensor(T_tr[tr_b, k_b], dtype=torch.float64)
        c1_b = torch.tensor(c_tr[tr_b, k_b + stride], dtype=torch.float64)
        T1_b = torch.tensor(T_tr[tr_b, k_b + stride], dtype=torch.float64)
        P0_b = torch.tensor(P0_tr[tr_b], dtype=torch.float64)
        H0_b = torch.tensor(H0_tr[tr_b], dtype=torch.float64)
        dt_b = torch.tensor(t_tr[tr_b, k_b + stride] - t_tr[tr_b, k_b], dtype=torch.float64)

        opt1.zero_grad()
        P_theta = model(c0_b, T0_b, P0_b, dt_b, P_ref=thermo.P_ref)
        c_star = prox_step_batch(c0_b, P_theta, H0_b, P0_b, dt_b, thermo, tol=1e-10, T_init=T0_b)
        T_star = thermo.solve_T_diff(c_star, H0_b, T_init=T0_b)
        loss = kinetic_loss(c_star, T_star, c1_b, T1_b)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        opt1.step()

        if step % 20 == 0 or step == stage1_steps:
            sc, mt, ml = eval_val_score()
            print(f"  [BOS-NI Stage 1 step {step}/{stage1_steps}] val tau_err={mt*100:.2f}%, T_L2={ml*100:.2f}%", flush=True)
            if sc < best_score:
                best_score, best_tau, best_l2 = sc, mt, ml
                torch.save(model.state_dict(), checkpoint_path)

    one_epoch_time = time.perf_counter() - t_s1

    # Stage 2: Stratified 4-step chained rollout fine-tuning via IFT (pure kinetic loss)
    model.load_state_dict(torch.load(checkpoint_path, weights_only=True))
    opt2 = torch.optim.AdamW(model.parameters(), lr=6e-5, weight_decay=1e-4)
    lr2_max, lr2_min, warmup2 = 6e-5, 8e-6, 10

    for step2 in range(1, stage2_steps + 1):
        if step2 <= warmup2:
            lr_now = 1e-5 + (lr2_max - 1e-5) * (float(step2) / float(warmup2))
        else:
            prog = float(step2 - warmup2) / float(max(1, stage2_steps - warmup2))
            lr_now = lr2_min + 0.5 * (lr2_max - lr2_min) * (1.0 + math.cos(math.pi * prog))
        for pg in opt2.param_groups:
            pg["lr"] = lr_now

        model.train()
        B = 48
        tr_b, k_b = sample_stratified_indices(
            len(train_idx), B, rng, max_k=255 - 4, P_atm_tr=P_atm_tr, T0_tr=T0_init_tr
        )
        c_step = torch.tensor(c_tr[tr_b, k_b], dtype=torch.float64)
        T_step = torch.tensor(T_tr[tr_b, k_b], dtype=torch.float64)
        P0_b = torch.tensor(P0_tr[tr_b], dtype=torch.float64)
        H0_b = torch.tensor(H0_tr[tr_b], dtype=torch.float64)

        opt2.zero_grad()
        loss_ms = torch.tensor(0.0, dtype=torch.float64)
        for s in range(4):
            dt_s = torch.tensor(t_tr[tr_b, k_b + s + 1] - t_tr[tr_b, k_b + s], dtype=torch.float64)
            c_true_s = torch.tensor(c_tr[tr_b, k_b + s + 1], dtype=torch.float64)
            T_true_s = torch.tensor(T_tr[tr_b, k_b + s + 1], dtype=torch.float64)
            P_theta = model(c_step, T_step, P0_b, dt_s, P_ref=thermo.P_ref)
            c_step = prox_step_batch(c_step, P_theta, H0_b, P0_b, dt_s, thermo, tol=1e-10, T_init=T_step)
            T_step = thermo.solve_T_diff(c_step, H0_b, T_init=T_step)
            loss_ms = loss_ms + kinetic_loss(c_step, T_step, c_true_s, T_true_s)
        (loss_ms / 4.0).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        opt2.step()

        if step2 % 20 == 0 or step2 == stage2_steps:
            sc, mt, ml = eval_val_score()
            print(f"  [BOS-NI Stage 2 step {step2}/{stage2_steps}] val tau_err={mt*100:.2f}%, T_L2={ml*100:.2f}%", flush=True)
            if sc < best_score:
                best_score, best_tau, best_l2 = sc, mt, ml
                torch.save(model.state_dict(), checkpoint_path)

    model.load_state_dict(torch.load(checkpoint_path, weights_only=True))
    total_time = time.perf_counter() - t_start
    return {
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "one_epoch_time_s": float(one_epoch_time),
        "total_train_time_s": float(total_time),
        "best_val_tau_rel_err": float(best_tau),
        "best_val_T_l2_rel_err": float(best_l2),
    }
