"""QR-sqrt(c) preconditioned damped Newton proximal solver and 1-line IFT backward.

Supports both scalar (1D) and vectorized batch ([B, N_s]) execution in FP64.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Tuple

import torch

from .thermo_fp64 import ThermoFP64

torch.set_default_dtype(torch.float64)


@dataclass
class ProxResult:
    """Output container for the scalar stoichiometric proximal solver."""

    z_star: torch.Tensor
    c_star: torch.Tensor
    T_star: torch.Tensor
    L_w: torch.Tensor
    M: torch.Tensor
    iters: int
    grad_norm_w: float
    grad_norm_z: float
    phi_0: float
    phi_star: float
    converged: bool


@dataclass
class BatchProxResult:
    """Output container for the batched stoichiometric proximal solver."""

    z_star: torch.Tensor       # (B, r)
    c_star: torch.Tensor       # (B, N_s)
    T_star: torch.Tensor       # (B,)
    L_w: torch.Tensor          # (B, r, r)
    M: torch.Tensor            # (B, r, r)
    iters: int
    grad_norm_w: torch.Tensor  # (B,)
    grad_norm_z: torch.Tensor  # (B,)
    phi_0: torch.Tensor        # (B,)
    phi_star: torch.Tensor     # (B,)
    converged: torch.Tensor    # (B,) bool


def stoichiometric_interior_z_init(
    thermo: ThermoFP64,
    c0: torch.Tensor,
    floor: float = 1e-14,
) -> torch.Tensor:
    """Compute minimal stoichiometric perturbation z_init so c0 + N @ z_init > 0 strictly.

    Returns exact zeros for rows already strictly positive. Preserves A @ (N @ z_init) = 0.
    """
    is_1d = c0.ndim == 1
    c0_b = c0.unsqueeze(0) if is_1d else c0
    B, n_s = c0_b.shape
    device = c0.device
    A = thermo.A.to(device=device)
    N = thermo.N.to(device=device)
    z_init = torch.zeros((B, thermo.r), dtype=torch.float64, device=device)

    needs_shift = (c0_b <= 0.0).any(dim=-1)
    if bool(needs_shift.any()):
        for b in torch.nonzero(needs_shift, as_tuple=False).squeeze(-1).tolist():
            cb = c0_b[b]
            zero_mask = cb <= 1e-15
            pos_mask = cb > 1e-8
            if not bool(pos_mask.any()):
                pos_mask = ~zero_mask
            dc = torch.zeros(n_s, dtype=torch.float64, device=device)
            dc[zero_mask] = floor - cb[zero_mask]
            rhs = -(A[:, zero_mask] @ dc[zero_mask]).unsqueeze(-1)
            sol = torch.linalg.lstsq(A[:, pos_mask], rhs).solution.squeeze(-1)
            dc[pos_mask] = sol
            z_b = N.T @ dc
            c_test = cb + N @ z_b
            if not bool((c_test > 0.0).all()):
                # Exact LP interior point fallback (handles mechanisms where |pos_mask| < rank(A), e.g. gri30.yaml)
                from scipy.optimize import linprog
                import numpy as np
                A_np = A.detach().cpu().numpy()
                cb_np = cb.detach().cpu().numpy()
                b_np = A_np @ cb_np
                lp_floor = max(float(floor), 1e-10)
                bounds = [
                    (lp_floor, lp_floor * 100.0) if bool(zero_mask[i]) else (float(0.5 * cb_np[i]), float(2.0 * cb_np[i] + 1.0))
                    for i in range(n_s)
                ]
                lp_res = linprog(np.ones(n_s), A_eq=A_np, b_eq=b_np, bounds=bounds, method="highs")
                if not lp_res.success:
                    raise RuntimeError(f"LP interior init failed: {lp_res.message}")
                dc_lp = torch.tensor(lp_res.x - cb_np, dtype=torch.float64, device=device)
                z_b = N.T @ dc_lp
            z_init[b] = z_b

    return z_init.squeeze(0) if is_1d else z_init


def qr_sqrt_c_nullspace(
    A: torch.Tensor,
    c: torch.Tensor,
    rank: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute orthonormal basis U of ker(A @ diag(sqrt(c))) via complete Householder QR."""
    sqrt_c = torch.sqrt(c)
    if c.ndim == 1:
        A_s = A * sqrt_c.unsqueeze(0)
        Q_s, _ = torch.linalg.qr(A_s.T, mode="complete")
        U = Q_s[:, rank:]
    else:
        A_s = A.unsqueeze(0) * sqrt_c.unsqueeze(1)
        Q_s, _ = torch.linalg.qr(A_s.transpose(-1, -2), mode="complete")
        U = Q_s[:, :, rank:]
    return U, sqrt_c


def preconditioned_hessian_phi(
    thermo: ThermoFP64,
    c: torch.Tensor,
    H0: torch.Tensor | float,
    P0: torch.Tensor | float,
    T: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Form H_{QR,sqrt(c)}(Phi) analytically, cancelling diag(1/c) into I_r.

    With dc = diag(sqrt(c)) @ U @ dw:
        H_{QR,sqrt(c)}(Phi) = I_r - (1/c_tot) q_1 q_1^T + (1/(R * T^2 * Cp)) q_h q_h^T
    where q_1 = U^T sqrt(c) and q_h = U^T (sqrt(c) * h(T)). Supports 1D and batched 2D inputs.
    """
    del P0
    if T is None:
        T = thermo.solve_T(c, H0)
    U, sqrt_c = qr_sqrt_c_nullspace(thermo.A.to(device=c.device), c, thermo.rank)
    c_tot = torch.sum(c, dim=-1)
    h = thermo.h_i(T)
    cp = thermo.cp_i(T)
    Cp = torch.sum(c * cp, dim=-1)

    if c.ndim == 1:
        q_1 = U.T @ sqrt_c
        q_h = U.T @ (sqrt_c * h)
        I_r = torch.eye(thermo.r, dtype=torch.float64, device=c.device)
        H_w_phi = (
            I_r
            - torch.outer(q_1, q_1) / c_tot
            + torch.outer(q_h, q_h) / (thermo.R * (T * T) * Cp)
        )
        H_w_phi = 0.5 * (H_w_phi + H_w_phi.T)
    else:
        q_1 = torch.einsum("bsr,bs->br", U, sqrt_c)
        q_h = torch.einsum("bsr,bs->br", U, sqrt_c * h)
        I_r = torch.eye(thermo.r, dtype=torch.float64, device=c.device).unsqueeze(0)
        H_w_phi = (
            I_r
            - torch.einsum("bi,bj->bij", q_1, q_1) / c_tot[:, None, None]
            + torch.einsum("bi,bj->bij", q_h, q_h) / (thermo.R * (T * T) * Cp)[:, None, None]
        )
        H_w_phi = 0.5 * (H_w_phi + H_w_phi.transpose(-1, -2))
    return H_w_phi, U, sqrt_c, T


def solve_prox_newton(
    thermo: ThermoFP64,
    c0: torch.Tensor,
    P: torch.Tensor,
    H0: torch.Tensor | float,
    P0: torch.Tensor | float,
    dt: float,
    z_init: Optional[torch.Tensor] = None,
    c_init: Optional[torch.Tensor] = None,
    tol: float = 1e-14,
    max_iter: int = 100,
) -> ProxResult:
    """Solve min_z Phi(c0 + N z; H0, P0) + (1 / (2*dt)) z^T P z via QR-sqrt(c) Newton."""
    device = c0.device
    N = thermo.N.to(device=device)
    P_sym = 0.5 * (P + P.T)
    inv_dt = 0.0 if math.isinf(float(dt)) else 1.0 / float(dt)

    if z_init is None:
        z = stoichiometric_interior_z_init(thermo, c0, floor=1e-14)
    else:
        z = z_init.to(dtype=torch.float64, device=device).clone()

    if c_init is not None and bool(torch.all(c_init > 0.0)):
        c = c_init.to(dtype=torch.float64, device=device).clone()
    else:
        c = c0 + N @ z
    if not bool(torch.all(c > 0.0)):
        raise ValueError(f"Initial composition must be strictly positive, min(c)={c.min().item():.3e}")

    T = thermo.solve_T(c, H0)
    phi_0 = thermo.phi(c0, H0, P0)
    phi_curr = thermo.phi(c, H0, P0, T=T)
    J_curr = phi_curr + 0.5 * inv_dt * torch.dot(z, P_sym @ z)

    converged = False
    iters = 0
    grad_norm_w = float("inf")
    grad_norm_z = float("inf")
    L_w = torch.eye(thermo.r, dtype=torch.float64, device=device)
    M = torch.eye(thermo.r, dtype=torch.float64, device=device)

    for it in range(max_iter):
        grad_c = thermo.grad_phi(c, H0, P0, T=T)
        H_w_phi, U, sqrt_c, T = preconditioned_hessian_phi(thermo, c, H0, P0, T=T)
        M = N.T @ (sqrt_c.unsqueeze(-1) * U)

        Pz = P_sym @ z
        g_w = U.T @ (sqrt_c * grad_c) + inv_dt * (M.T @ Pz)
        g_z = N.T @ grad_c + inv_dt * Pz

        grad_norm_w = float(torch.linalg.norm(g_w, ord=float("inf")).item())
        grad_norm_z = float(torch.linalg.norm(g_z, ord=float("inf")).item())

        H_w = H_w_phi + inv_dt * (M.T @ P_sym @ M)
        H_w = 0.5 * (H_w + H_w.T)
        L_w = _safe_batched_cholesky(H_w.unsqueeze(0)).squeeze(0)

        if grad_norm_w <= tol and grad_norm_z <= max(tol * 1e2, 1e-12):
            converged = True
            iters = it
            break

        dw = -torch.cholesky_solve(g_w.unsqueeze(-1), L_w).squeeze(-1)
        dz = M @ dw
        dc = sqrt_c * (U @ dw)

        if float(torch.linalg.norm(dw).item()) < 1e-15 * max(1.0, float(torch.linalg.norm(z).item())):
            converged = grad_norm_w <= max(tol, 1e-12)
            iters = it
            break

        # Fraction-to-the-boundary step cap (tau = 0.995)
        neg_mask = dc < 0.0
        if bool(torch.any(neg_mask)):
            ratios = -c[neg_mask] / dc[neg_mask]
            alpha_max = min(1.0, 0.995 * float(torch.min(ratios).item()))
        else:
            alpha_max = 1.0

        slope = float(torch.dot(g_w, dw).item())
        g_w_norm2 = float(torch.linalg.norm(g_w).item())
        alpha = alpha_max
        accepted = False

        for _ in range(45):
            z_trial = z + alpha * dz
            c_trial = c + alpha * dc
            if bool(torch.all(c_trial > 0.0)):
                T_trial = thermo.solve_T(c_trial, H0, T_init=float(T.item()))
                phi_trial = thermo.phi(c_trial, H0, P0, T=T_trial)
                J_trial = phi_trial + 0.5 * inv_dt * torch.dot(z_trial, P_sym @ z_trial)

                if float(J_trial.item()) <= float(J_curr.item()) + 1e-4 * alpha * slope:
                    accepted = True
                elif (
                    abs(slope) < 1e-11
                    and float(J_trial.item()) <= float(J_curr.item()) + 1e-13 * (1.0 + abs(float(J_curr.item())))
                    and float(phi_trial.item()) <= float(phi_0.item())
                ):
                    grad_c_trial = thermo.grad_phi(c_trial, H0, P0, T=T_trial)
                    U_trial, sqrt_c_trial = qr_sqrt_c_nullspace(
                        thermo.A.to(device=device), c_trial, thermo.rank
                    )
                    M_trial = N.T @ (sqrt_c_trial.unsqueeze(-1) * U_trial)
                    g_w_trial = U_trial.T @ (sqrt_c_trial * grad_c_trial) + inv_dt * (
                        M_trial.T @ (P_sym @ z_trial)
                    )
                    if float(torch.linalg.norm(g_w_trial).item()) < 0.5 * g_w_norm2:
                        accepted = True

                if accepted:
                    z = z_trial
                    c = c_trial
                    T = T_trial
                    phi_curr = phi_trial
                    J_curr = J_trial
                    break
            alpha *= 0.5

        iters = it + 1
        if not accepted:
            break

    # Finalize preconditioned Cholesky factors at z_star for IFT backward
    grad_c = thermo.grad_phi(c, H0, P0, T=T)
    H_w_phi, U, sqrt_c, T = preconditioned_hessian_phi(thermo, c, H0, P0, T=T)
    M = N.T @ (sqrt_c.unsqueeze(-1) * U)
    Pz = P_sym @ z
    g_w = U.T @ (sqrt_c * grad_c) + inv_dt * (M.T @ Pz)
    g_z = N.T @ grad_c + inv_dt * Pz
    grad_norm_w = float(torch.linalg.norm(g_w, ord=float("inf")).item())
    grad_norm_z = float(torch.linalg.norm(g_z, ord=float("inf")).item())
    H_w = H_w_phi + inv_dt * (M.T @ P_sym @ M)
    H_w = 0.5 * (H_w + H_w.T)
    L_w = torch.linalg.cholesky(H_w)
    if grad_norm_w <= tol:
        converged = True

    return ProxResult(
        z_star=z,
        c_star=c,
        T_star=T,
        L_w=L_w,
        M=M,
        iters=iters,
        grad_norm_w=grad_norm_w,
        grad_norm_z=grad_norm_z,
        phi_0=float(phi_0.item()),
        phi_star=float(phi_curr.item()),
        converged=converged,
    )


def _safe_batched_cholesky(H_w: torch.Tensor) -> torch.Tensor:
    """Factorize batched SPD matrices with adaptive diagonal jitter only if needed."""
    L_w, info = torch.linalg.cholesky_ex(H_w)
    if bool((info != 0).any()):
        eye = torch.eye(H_w.shape[-1], dtype=torch.float64, device=H_w.device).unsqueeze(0)
        H_fixed = H_w.clone()
        diag_scale = torch.clamp(torch.diagonal(H_fixed, dim1=-2, dim2=-1).abs().max(dim=-1).values, min=1.0)
        for rel_jit in (1e-12, 1e-9, 1e-6, 1e-3):
            bad = info != 0
            if not bool(bad.any()):
                break
            H_fixed[bad] = H_w[bad] + (rel_jit * diag_scale[bad])[:, None, None] * eye
            L_w, info = torch.linalg.cholesky_ex(H_fixed)
        if bool((info != 0).any()):
            L_w = torch.linalg.cholesky(H_fixed)
    return L_w


def solve_prox_newton_batch(
    thermo: ThermoFP64,
    c0: torch.Tensor,
    P: torch.Tensor,
    H0: torch.Tensor | float,
    P0: torch.Tensor | float,
    dt: torch.Tensor | float,
    z_init: Optional[torch.Tensor] = None,
    T_init: Optional[torch.Tensor | float] = None,
    tol: float = 1e-12,
    max_iter: int = 50,
) -> BatchProxResult:
    """Vectorized batched QR-sqrt(c) preconditioned damped Newton proximal solver."""
    if c0.ndim != 2:
        raise ValueError(f"Expected 2D c0 [B, N_s], got {c0.shape}")
    B = c0.shape[0]
    device = c0.device
    N = thermo.N.to(device=device)
    A = thermo.A.to(device=device)
    r = thermo.r

    if P.ndim == 2:
        P_b = P.unsqueeze(0).expand(B, r, r)
    else:
        P_b = P
    P_sym = 0.5 * (P_b + P_b.transpose(-1, -2))

    H0_t = (
        torch.broadcast_to(H0.to(dtype=torch.float64, device=device), (B,))
        if isinstance(H0, torch.Tensor)
        else torch.full((B,), float(H0), dtype=torch.float64, device=device)
    )
    P0_t = (
        torch.broadcast_to(P0.to(dtype=torch.float64, device=device), (B,))
        if isinstance(P0, torch.Tensor)
        else torch.full((B,), float(P0), dtype=torch.float64, device=device)
    )
    dt_t = (
        torch.broadcast_to(dt.to(dtype=torch.float64, device=device), (B,))
        if isinstance(dt, torch.Tensor)
        else torch.full((B,), float(dt), dtype=torch.float64, device=device)
    )
    inv_dt = torch.where(torch.isinf(dt_t), torch.zeros_like(dt_t), 1.0 / dt_t)

    if z_init is None:
        z = stoichiometric_interior_z_init(thermo, c0, floor=1e-14)
        started_interior_zero = (c0 > 0.0).all(dim=-1)
    else:
        z = z_init.to(dtype=torch.float64, device=device).clone()
        started_interior_zero = torch.zeros(B, dtype=torch.bool, device=device)

    c = c0 + torch.einsum("sr,br->bs", N, z)
    if not bool((c > 0.0).all()):
        raise ValueError(f"Initial batched composition not strictly positive: min={c.min().item():.3e}")

    T = thermo.solve_T(c, H0_t, T_init=1200.0 if T_init is None else T_init)
    phi_0 = thermo.phi(c0, H0_t, P0_t)
    phi_curr = thermo.phi(c, H0_t, P0_t, T=T)
    J_curr = phi_curr + 0.5 * inv_dt * torch.einsum("bi,bij,bj->b", z, P_sym, z)

    active = torch.ones(B, dtype=torch.bool, device=device)
    iters = 0

    for it in range(max_iter):
        grad_c = thermo.grad_phi(c, H0_t, P0_t, T=T)
        H_w_phi, U, sqrt_c, T = preconditioned_hessian_phi(thermo, c, H0_t, P0_t, T=T)
        M = torch.einsum("sr,bsk->brk", N, sqrt_c.unsqueeze(-1) * U)
        Pz = torch.einsum("bij,bj->bi", P_sym, z)
        g_w = torch.einsum("bsk,bs->bk", U, sqrt_c * grad_c) + inv_dt.unsqueeze(-1) * torch.einsum(
            "bji,bj->bi", M, Pz
        )
        gw_inf = g_w.abs().max(dim=-1).values

        # Exact 0-drift equilibrium fixed-point check when starting at interior c0 > 0
        if it == 0:
            eq_fixed = started_interior_zero & (gw_inf <= tol)
            active = active & (~eq_fixed)

        active = active & (gw_inf > tol)
        if not bool(active.any()):
            iters = it
            break

        H_w = H_w_phi + inv_dt[:, None, None] * torch.einsum("bki,bkl,blj->bij", M, P_sym, M)
        H_w = 0.5 * (H_w + H_w.transpose(-1, -2))
        L_w = _safe_batched_cholesky(H_w)

        dw = -torch.cholesky_solve(g_w.unsqueeze(-1), L_w).squeeze(-1)
        dw_norm = torch.linalg.norm(dw, dim=-1)
        z_norm = torch.clamp(torch.linalg.norm(z, dim=-1), min=1.0)
        step_floor = (dw_norm < 1e-14 * z_norm) & (gw_inf <= 1e-8)
        active = active & (~step_floor)
        if not bool(active.any()):
            iters = it
            break

        dz = torch.einsum("bij,bj->bi", M, dw)
        dc = sqrt_c * torch.einsum("bsk,bk->bs", U, dw)

        neg_mask = dc < 0.0
        safe_dc = torch.where(neg_mask, dc, -torch.ones_like(dc))
        ratios = torch.where(neg_mask, -c / safe_dc, torch.full_like(dc, float("inf")))
        alpha_max = torch.clamp(0.995 * ratios.min(dim=-1).values, max=1.0)

        slope = torch.einsum("bi,bi->b", g_w, dw)
        g_w_norm2 = torch.linalg.norm(g_w, dim=-1)
        alpha = alpha_max.clone()
        searching = active.clone()

        for _ in range(36):
            if not bool(searching.any()):
                break
            z_trial = z + alpha.unsqueeze(-1) * dz
            c_trial = c + alpha.unsqueeze(-1) * dc
            pos_ok = (c_trial > 0.0).all(dim=-1)
            c_safe = torch.where(pos_ok.unsqueeze(-1), c_trial, c)

            T_trial = thermo.solve_T(c_safe, H0_t, T_init=T)
            phi_trial = thermo.phi(c_safe, H0_t, P0_t, T=T_trial)
            J_trial = phi_trial + 0.5 * inv_dt * torch.einsum("bi,bij,bj->b", z_trial, P_sym, z_trial)

            armijo_ok = pos_ok & (J_trial <= J_curr + 1e-4 * alpha * slope)

            # Near FP64 objective ULP floor: enforce strict Second Law relative to c0
            ulp_cand = (
                searching
                & pos_ok
                & (~armijo_ok)
                & (slope.abs() < 1e-11)
                & (J_trial <= J_curr + 1e-13 * (1.0 + J_curr.abs()))
                & (phi_trial <= phi_0)
            )
            if bool(ulp_cand.any()):
                idx_u = torch.nonzero(ulp_cand, as_tuple=False).squeeze(-1)
                c_u = c_trial[idx_u]
                T_u = T_trial[idx_u]
                z_u = z_trial[idx_u]
                gc_u = thermo.grad_phi(c_u, H0_t[idx_u], P0_t[idx_u], T=T_u)
                U_u, sc_u = qr_sqrt_c_nullspace(A, c_u, thermo.rank)
                M_u = torch.einsum("sr,bsk->brk", N, sc_u.unsqueeze(-1) * U_u)
                Pz_u = torch.einsum("bij,bj->bi", P_sym[idx_u], z_u)
                gw_u = torch.einsum("bsk,bs->bk", U_u, sc_u * gc_u) + inv_dt[idx_u].unsqueeze(
                    -1
                ) * torch.einsum("bji,bj->bi", M_u, Pz_u)
                armijo_ok[idx_u] = torch.linalg.norm(gw_u, dim=-1) < 0.5 * g_w_norm2[idx_u]

            accept_now = searching & armijo_ok
            if bool(accept_now.any()):
                z = torch.where(accept_now.unsqueeze(-1), z_trial, z)
                c = torch.where(accept_now.unsqueeze(-1), c_trial, c)
                T = torch.where(accept_now, T_trial, T)
                phi_curr = torch.where(accept_now, phi_trial, phi_curr)
                J_curr = torch.where(accept_now, J_trial, J_curr)
                searching = searching & (~accept_now)

            alpha = torch.where(searching, 0.5 * alpha, alpha)

        if bool(searching.any()):
            # Stop stalled rows in batch loop so scalar fallback polishes them cleanly
            active = active & (~searching)

        iters = it + 1

    # Scalar polish fallback for any unconverged or Second-Law-borderline rows
    grad_c = thermo.grad_phi(c, H0_t, P0_t, T=T)
    H_w_phi, U, sqrt_c, T = preconditioned_hessian_phi(thermo, c, H0_t, P0_t, T=T)
    M = torch.einsum("sr,bsk->brk", N, sqrt_c.unsqueeze(-1) * U)
    Pz = torch.einsum("bij,bj->bi", P_sym, z)
    g_w = torch.einsum("bsk,bs->bk", U, sqrt_c * grad_c) + inv_dt.unsqueeze(-1) * torch.einsum(
        "bji,bj->bi", M, Pz
    )
    gw_inf = g_w.abs().max(dim=-1).values
    needs_polish = (gw_inf > tol) | (~torch.isfinite(J_curr)) | (phi_curr > phi_0)

    if bool(needs_polish.any()):
        for b in torch.nonzero(needs_polish, as_tuple=False).squeeze(-1).tolist():
            dt_b = float(dt_t[b].item())
            ok_init = (
                bool((c[b] > 0.0).all())
                and bool(torch.isfinite(z[b]).all())
                and bool(torch.isfinite(c[b]).all())
            )
            z0_b = z[b] if ok_init else None
            c0_init_b = c[b] if ok_init else None
            res_b = solve_prox_newton(
                thermo, c0[b], P_sym[b], float(H0_t[b].item()), float(P0_t[b].item()), dt_b,
                z_init=z0_b, c_init=c0_init_b, tol=tol, max_iter=200,
            )
            if not res_b.converged:
                res_b = solve_prox_newton(
                    thermo, c0[b], P_sym[b], float(H0_t[b].item()), float(P0_t[b].item()), dt_b,
                    z_init=None, c_init=None, tol=tol, max_iter=200,
                )
            z[b] = res_b.z_star
            c[b] = res_b.c_star
            T[b] = res_b.T_star
            phi_curr[b] = res_b.phi_star

    # Finalize preconditioned Cholesky factors at converged z_star for IFT backward
    grad_c = thermo.grad_phi(c, H0_t, P0_t, T=T)
    H_w_phi, U, sqrt_c, T = preconditioned_hessian_phi(thermo, c, H0_t, P0_t, T=T)
    M = torch.einsum("sr,bsk->brk", N, sqrt_c.unsqueeze(-1) * U)
    Pz = torch.einsum("bij,bj->bi", P_sym, z)
    g_w = torch.einsum("bsk,bs->bk", U, sqrt_c * grad_c) + inv_dt.unsqueeze(-1) * torch.einsum(
        "bji,bj->bi", M, Pz
    )
    g_z = torch.einsum("sr,bs->br", N, grad_c) + inv_dt.unsqueeze(-1) * Pz
    gw_inf = g_w.abs().max(dim=-1).values
    gz_inf = g_z.abs().max(dim=-1).values

    H_w = H_w_phi + inv_dt[:, None, None] * torch.einsum("bki,bkl,blj->bij", M, P_sym, M)
    H_w = 0.5 * (H_w + H_w.transpose(-1, -2))
    L_w = _safe_batched_cholesky(H_w)
    h_scale = torch.clamp(H_w.diagonal(dim1=-2, dim2=-1).max(dim=-1).values, min=1.0)
    converged = gw_inf <= torch.maximum(
        torch.full_like(gw_inf, max(tol * 10.0, 1e-11)),
        1e-14 * h_scale,
    )

    return BatchProxResult(
        z_star=z,
        c_star=c,
        T_star=T,
        L_w=L_w,
        M=M,
        iters=iters,
        grad_norm_w=gw_inf,
        grad_norm_z=gz_inf,
        phi_0=phi_0,
        phi_star=phi_curr,
        converged=converged,
    )


class ProxStepFunction(torch.autograd.Function):
    """Differentiable scalar stoichiometric proximal step with 1-line IFT backward for d(z*)/dP."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        c0: torch.Tensor,
        P: torch.Tensor,
        H0: torch.Tensor | float,
        P0: torch.Tensor | float,
        dt: float,
        thermo: ThermoFP64,
    ) -> torch.Tensor:
        res = solve_prox_newton(thermo, c0.detach(), P.detach(), H0, P0, dt)
        if not res.converged:
            raise RuntimeError(
                f"Proximal Newton did not converge: iters={res.iters}, "
                f"||g_w||_inf={res.grad_norm_w:.3e}, ||g_z||_inf={res.grad_norm_z:.3e}"
            )
        ctx.save_for_backward(res.z_star, res.M, res.L_w)
        ctx.inv_dt = 0.0 if math.isinf(float(dt)) else 1.0 / float(dt)
        return res.z_star

    @staticmethod
    def backward(ctx, grad_z: torch.Tensor):  # type: ignore[override]
        z_star, M, L_w = ctx.saved_tensors
        grad_P = (lambda u: (-0.5 * ctx.inv_dt) * (torch.outer(u, z_star) + torch.outer(z_star, u)))(
            M @ torch.cholesky_solve((M.T @ grad_z).unsqueeze(-1), L_w).squeeze(-1)
        )
        return None, grad_P, None, None, None, None


class ProxStepBatchFunction(torch.autograd.Function):
    """Differentiable batched stoichiometric proximal step with 1-line IFT backward for d(z*, c*)/dP."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        c0: torch.Tensor,
        P: torch.Tensor,
        H0: torch.Tensor,
        P0: torch.Tensor,
        dt: torch.Tensor,
        thermo: ThermoFP64,
        tol: float = 1e-12,
        T_init: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        res = solve_prox_newton_batch(
            thermo,
            c0.detach(),
            P.detach(),
            H0.detach(),
            P0.detach(),
            dt.detach(),
            T_init=None if T_init is None else T_init.detach(),
            tol=tol,
        )
        ok_batch = res.converged | (res.grad_norm_w <= max(tol * 100.0, 1e-7))
        if not bool(ok_batch.all()):
            bad = torch.nonzero(~ok_batch, as_tuple=False).squeeze(-1).tolist()
            raise RuntimeError(
                f"Batched Proximal Newton did not converge on rows {bad[:5]}: "
                f"max ||g_w||_inf={res.grad_norm_w.max().item():.3e}"
            )
        inv_dt = torch.where(torch.isinf(dt.detach()), torch.zeros_like(dt), 1.0 / dt.detach())
        ctx.save_for_backward(res.z_star, res.M, res.L_w, inv_dt)
        ctx.N = thermo.N.to(device=c0.device)
        return res.z_star, res.c_star

    @staticmethod
    def backward(ctx, grad_z: Optional[torch.Tensor], grad_c: Optional[torch.Tensor]):  # type: ignore[override]
        z_star, M, L_w, inv_dt = ctx.saved_tensors
        g_tot = torch.zeros_like(z_star)
        if grad_z is not None:
            g_tot = g_tot + grad_z
        if grad_c is not None:
            g_tot = g_tot + grad_c @ ctx.N
        grad_P = (
            lambda u: (-0.5 * inv_dt[:, None, None])
            * (u.unsqueeze(-1) * z_star.unsqueeze(-2) + z_star.unsqueeze(-1) * u.unsqueeze(-2))
        )(
            torch.einsum(
                "bij,bj->bi",
                M,
                torch.cholesky_solve(torch.einsum("bji,bj->bi", M, g_tot).unsqueeze(-1), L_w).squeeze(-1),
            )
        )
        grad_c0 = grad_c if ctx.needs_input_grad[0] else None
        return grad_c0, grad_P, None, None, None, None, None, None


def prox_step_z(
    c0: torch.Tensor,
    P: torch.Tensor,
    H0: torch.Tensor | float,
    P0: torch.Tensor | float,
    dt: float,
    thermo: ThermoFP64,
) -> torch.Tensor:
    """Return differentiable scalar stoichiometric step z* = argmin_z J(z; P)."""
    return ProxStepFunction.apply(c0, P, H0, P0, float(dt), thermo)


def prox_step(
    c0: torch.Tensor,
    P: torch.Tensor,
    H0: torch.Tensor | float,
    P0: torch.Tensor | float,
    dt: float,
    thermo: ThermoFP64,
) -> torch.Tensor:
    """Return differentiable scalar updated specific mole numbers c* = c0 + N @ z*(P)."""
    z_star = ProxStepFunction.apply(c0, P, H0, P0, float(dt), thermo)
    return c0 + thermo.N.to(device=c0.device) @ z_star


def prox_step_batch(
    c0: torch.Tensor,
    P: torch.Tensor,
    H0: torch.Tensor,
    P0: torch.Tensor,
    dt: torch.Tensor,
    thermo: ThermoFP64,
    tol: float = 1e-12,
    T_init: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Return differentiable batched updated specific mole numbers c* = c0 + z*(P) @ N^T."""
    _, c_star = ProxStepBatchFunction.apply(c0, P, H0, P0, dt, thermo, tol, T_init)
    return c_star
