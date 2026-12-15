"""Exact NASA-7 thermodynamics and adiabatic-isobaric negative-entropy potential in FP64.

Canonical state vector `c` represents specific mole numbers c_i = Y_i / W_i [kmol / kg],
which is stoichiometrically invariant under constant-pressure adiabatic evolution:
    A @ (c(t) - c(0)) = 0
    sum_i c_i * h_i(T) = H0  [J / kg]
    X_i = c_i / sum_j c_j
"""

from __future__ import annotations

from typing import Optional, Tuple

import cantera as ct
import numpy as np
import torch

torch.set_default_dtype(torch.float64)


class ThermoFP64:
    """Exact Cantera NASA-7 thermodynamic engine and negative-entropy potential in PyTorch FP64."""

    def __init__(self, mechanism: str = "h2o2.yaml") -> None:
        self.mechanism = mechanism
        self.gas = ct.Solution(mechanism)
        self.R: float = float(ct.gas_constant)  # J / (kmol * K)
        self.P_ref: float = float(ct.one_atm)   # Pa

        self.element_names: list[str] = list(self.gas.element_names)
        self.species_names: list[str] = list(self.gas.species_names)
        self.n_elements: int = self.gas.n_elements
        self.n_species: int = self.gas.n_species

        self.molecular_weights_np: np.ndarray = np.asarray(
            self.gas.molecular_weights, dtype=np.float64
        )
        self.molecular_weights: torch.Tensor = torch.tensor(
            self.molecular_weights_np, dtype=torch.float64
        )

        # Atomic composition matrix A (N_e x N_s)
        A_np = np.zeros((self.n_elements, self.n_species), dtype=np.float64)
        for e_idx in range(self.n_elements):
            for s_idx in range(self.n_species):
                A_np[e_idx, s_idx] = self.gas.n_atoms(s_idx, e_idx)

        self.A_np: np.ndarray = A_np
        self.A: torch.Tensor = torch.tensor(A_np, dtype=torch.float64)

        # Rank and orthonormal stoichiometric nullspace basis N (N_s x r) via complete Householder QR of A^T
        rank = int(np.linalg.matrix_rank(A_np))
        self.rank: int = rank
        self.r: int = self.n_species - rank
        Q_A, _ = torch.linalg.qr(self.A.T, mode="complete")
        self.N: torch.Tensor = Q_A[:, rank:].contiguous()

        # NASA-7 polynomial coefficients: coeffs[0] = T_mid, coeffs[1:8] = a_high, coeffs[8:15] = a_low
        t_mids = np.zeros(self.n_species, dtype=np.float64)
        a_high = np.zeros((self.n_species, 7), dtype=np.float64)
        a_low = np.zeros((self.n_species, 7), dtype=np.float64)
        for idx, sp in enumerate(self.gas.species()):
            if type(sp.thermo).__name__ != "NasaPoly2":
                raise TypeError(
                    f"Expected NasaPoly2 thermo for species {sp.name}, got {type(sp.thermo).__name__}"
                )
            coeffs = np.asarray(sp.thermo.coeffs, dtype=np.float64)
            if coeffs.shape != (15,):
                raise ValueError(f"Expected 15 NASA-7 coeffs for {sp.name}, got {coeffs.shape}")
            t_mids[idx] = coeffs[0]
            a_high[idx] = coeffs[1:8]
            a_low[idx] = coeffs[8:15]

        self.T_mid: torch.Tensor = torch.tensor(t_mids, dtype=torch.float64)
        self.coeffs_high: torch.Tensor = torch.tensor(a_high, dtype=torch.float64)
        self.coeffs_low: torch.Tensor = torch.tensor(a_low, dtype=torch.float64)

    def _select_coeffs(self, T: torch.Tensor) -> torch.Tensor:
        """Select NASA-7 polynomial coefficients for temperature T (T <= T_mid uses low branch).

        Uses T.real when T is complex so complex-step differentiation remains holomorphic.
        """
        T_real = T.real if T.is_complex() else T
        mask_low = (T_real.unsqueeze(-1) <= self.T_mid).unsqueeze(-1)  # (..., N_s, 1)
        a_low = self.coeffs_low.to(dtype=T.dtype, device=T.device)
        a_high = self.coeffs_high.to(dtype=T.dtype, device=T.device)
        return torch.where(mask_low, a_low, a_high)

    def _as_temp_tensor(self, T: torch.Tensor | float, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        if isinstance(T, torch.Tensor):
            return T.to(dtype=dtype) if dtype is not None else T
        return torch.tensor(T, dtype=dtype or torch.float64)

    def cp_R(self, T: torch.Tensor | float) -> torch.Tensor:
        """Dimensionless molar heat capacity cp_i(T) / R with shape (..., N_s)."""
        T_t = self._as_temp_tensor(T)
        a = self._select_coeffs(T_t)
        t = T_t.unsqueeze(-1)
        return (
            a[..., 0]
            + t * (a[..., 1] + t * (a[..., 2] + t * (a[..., 3] + t * a[..., 4])))
        )

    def h_RT(self, T: torch.Tensor | float) -> torch.Tensor:
        """Dimensionless molar enthalpy h_i(T) / (R * T) with shape (..., N_s)."""
        T_t = self._as_temp_tensor(T)
        a = self._select_coeffs(T_t)
        t = T_t.unsqueeze(-1)
        return (
            a[..., 0]
            + (a[..., 1] / 2.0) * t
            + (a[..., 2] / 3.0) * (t * t)
            + (a[..., 3] / 4.0) * (t * t * t)
            + (a[..., 4] / 5.0) * (t * t * t * t)
            + a[..., 5] / t
        )

    def s0_R(self, T: torch.Tensor | float) -> torch.Tensor:
        """Dimensionless standard-state molar entropy s0_i(T) / R with shape (..., N_s)."""
        T_t = self._as_temp_tensor(T)
        a = self._select_coeffs(T_t)
        t = T_t.unsqueeze(-1)
        return (
            a[..., 0] * torch.log(t)
            + a[..., 1] * t
            + (a[..., 2] / 2.0) * (t * t)
            + (a[..., 3] / 3.0) * (t * t * t)
            + (a[..., 4] / 4.0) * (t * t * t * t)
            + a[..., 6]
        )

    def cp_i(self, T: torch.Tensor | float) -> torch.Tensor:
        """Species molar heat capacity cp_i(T) [J / (kmol * K)]."""
        return self.R * self.cp_R(T)

    def h_i(self, T: torch.Tensor | float) -> torch.Tensor:
        """Species molar enthalpy h_i(T) [J / kmol]."""
        T_t = self._as_temp_tensor(T)
        a = self._select_coeffs(T_t)
        t = T_t.unsqueeze(-1)
        return self.R * (
            t * (
                a[..., 0]
                + t * (
                    a[..., 1] / 2.0
                    + t * (
                        a[..., 2] / 3.0
                        + t * (a[..., 3] / 4.0 + t * (a[..., 4] / 5.0))
                    )
                )
            )
            + a[..., 5]
        )

    def s0_i(self, T: torch.Tensor | float) -> torch.Tensor:
        """Species standard-state molar entropy s0_i(T) [J / (kmol * K)]."""
        return self.R * self.s0_R(T)

    # Explicit aliases for clarity
    cp_molar = cp_i
    h_molar = h_i
    s0_molar = s0_i

    def enthalpy(self, c: torch.Tensor, T: torch.Tensor | float) -> torch.Tensor:
        """Mixture specific enthalpy sum_i c_i * h_i(T) [J / kg]."""
        T_t = self._as_temp_tensor(T, dtype=c.dtype)
        return torch.sum(c * self.h_i(T_t), dim=-1)

    def heat_capacity(self, c: torch.Tensor, T: torch.Tensor | float) -> torch.Tensor:
        """Mixture specific heat capacity Cp = sum_i c_i * cp_i(T) [J / (kg * K)]."""
        T_t = self._as_temp_tensor(T, dtype=c.dtype)
        return torch.sum(c * self.cp_i(T_t), dim=-1)

    def solve_T(
        self,
        c: torch.Tensor,
        H0: torch.Tensor | float,
        T_init: torch.Tensor | float = 1200.0,
        tol: float = 1e-15,
        max_iter: int = 60,
    ) -> torch.Tensor:
        """Solve sum_i c_i * h_i(T) = H0 for temperature T(c; H0) to machine precision.

        Supports both real (float64) and holomorphic complex-step (complex128) inputs.
        Uses ULP-safe normalized enthalpy residual stopping with bisection fallback, followed
        by 2 full holomorphic Newton steps when inputs are complex.
        """
        is_complex = c.is_complex() or (isinstance(H0, torch.Tensor) and H0.is_complex())
        c_real = c.real if c.is_complex() else c
        if isinstance(H0, torch.Tensor):
            H0_real = (H0.real if H0.is_complex() else H0).to(dtype=torch.float64, device=c.device)
            H0_real = torch.broadcast_to(H0_real, c_real.shape[:-1])
        else:
            H0_real = torch.full(c_real.shape[:-1], float(H0), dtype=torch.float64, device=c.device)

        T_low = torch.full(c_real.shape[:-1], 200.0, dtype=torch.float64, device=c.device)
        T_high = torch.full(c_real.shape[:-1], 6000.0, dtype=torch.float64, device=c.device)
        if isinstance(T_init, torch.Tensor):
            T_in = (T_init.real if T_init.is_complex() else T_init).to(
                dtype=torch.float64, device=c.device
            )
            T = torch.broadcast_to(T_in, c_real.shape[:-1]).clone()
        else:
            T = torch.full(c_real.shape[:-1], float(T_init), dtype=torch.float64, device=c.device)
        T = torch.clamp(T, min=200.0, max=6000.0)

        for _ in range(max_iter):
            h_vec = self.h_i(T)
            cp_vec = self.cp_i(T)
            H_val = torch.sum(c_real * h_vec, dim=-1)
            Cp_val = torch.sum(c_real * cp_vec, dim=-1)
            f = H_val - H0_real

            H_scale = torch.maximum(
                torch.maximum(torch.abs(H0_real), torch.sum(torch.abs(c_real * h_vec), dim=-1)),
                torch.ones_like(H0_real),
            )
            rel_res = torch.abs(f) / H_scale
            converged = rel_res < tol
            if bool(torch.all(converged)):
                break

            # Tighten bracket using monotonicity of enthalpy (Cp > 0)
            T_low = torch.where(f < 0.0, torch.maximum(T_low, T), T_low)
            T_high = torch.where(f > 0.0, torch.minimum(T_high, T), T_high)

            dT = f / Cp_val
            T_new = T - dT

            # Fall back to bisection only if Newton step strictly leaves safe bracket
            out_of_bracket = (T_new < T_low) | (T_new > T_high) | (~torch.isfinite(T_new))
            T_bisect = 0.5 * (T_low + T_high)
            T_next = torch.where(out_of_bracket, T_bisect, T_new)
            T_next = torch.clamp(T_next, min=200.0, max=6000.0)
            T_next = torch.where(converged, T, T_next)

            step_rel = torch.abs(T_next - T) / torch.maximum(T, torch.ones_like(T))
            T = T_next
            if bool(torch.all(converged | ((step_rel < 1e-15) & (rel_res < 1e-13)))):
                break

        if not is_complex:
            return T

        # Lift converged real temperature into complex128 and perform 2 full holomorphic Newton steps
        if isinstance(H0, torch.Tensor):
            H0_c = torch.broadcast_to(H0.to(dtype=torch.complex128, device=c.device), c.shape[:-1])
        else:
            H0_c = torch.full(c.shape[:-1], complex(H0), dtype=torch.complex128, device=c.device)

        T_c = T.to(torch.complex128)
        for _ in range(2):
            f_c = torch.sum(c * self.h_i(T_c), dim=-1) - H0_c
            df_c = torch.sum(c * self.cp_i(T_c), dim=-1)
            T_c = T_c - f_c / df_c
        return T_c

    def solve_T_diff(
        self,
        c: torch.Tensor,
        H0: torch.Tensor | float,
        T_init: torch.Tensor | float = 1200.0,
        tol: float = 1e-15,
        max_iter: int = 60,
    ) -> torch.Tensor:
        """Differentiable T(c; H0) using exact implicit derivative dT/dc = -h(T) / Cp."""
        with torch.no_grad():
            H0_det = H0.detach() if isinstance(H0, torch.Tensor) else H0
            T_det = self.solve_T(c.detach(), H0_det, T_init=T_init, tol=tol, max_iter=max_iter)
            h_det = self.h_i(T_det)
            Cp_det = torch.sum(c.detach() * self.cp_i(T_det), dim=-1)
        return T_det - torch.sum((c - c.detach()) * h_det, dim=-1) / Cp_det

    def phi(
        self,
        c: torch.Tensor,
        H0: torch.Tensor | float,
        P0: torch.Tensor | float,
        T: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Dimensionless adiabatic negative-entropy potential Phi(c; H0, P0) [kmol / kg]."""
        if T is None:
            T = self.solve_T(c, H0)
        P0_t = self._as_temp_tensor(P0, dtype=c.dtype).to(device=c.device)
        c_tot = torch.sum(c, dim=-1, keepdim=True)
        log_p = torch.log(P0_t / self.P_ref)
        if log_p.ndim < c_tot.ndim:
            log_p = log_p.unsqueeze(-1)
        base_term = c * (-self.s0_R(T) + log_p)
        if c.is_complex():
            log_term = c * torch.log(c / c_tot)
        else:
            c_safe = torch.clamp(c, min=1e-300)
            log_term = torch.where(c > 0.0, c * torch.log(c_safe / c_tot), torch.zeros_like(c))
        return torch.sum(base_term + log_term, dim=-1)

    def grad_phi(
        self,
        c: torch.Tensor,
        H0: torch.Tensor | float,
        P0: torch.Tensor | float,
        T: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Exact analytical gradient grad_c Phi(c; H0, P0)."""
        if T is None:
            T = self.solve_T(c, H0)
        P0_t = self._as_temp_tensor(P0, dtype=c.dtype).to(device=c.device)
        c_tot = torch.sum(c, dim=-1, keepdim=True)
        h = self.h_i(T)
        s0 = self.s0_i(T)
        T_col = T.unsqueeze(-1)
        log_p = torch.log(P0_t / self.P_ref)
        if log_p.ndim < c_tot.ndim:
            log_p = log_p.unsqueeze(-1)
        return (h - T_col * s0) / (self.R * T_col) + torch.log(c / c_tot) + log_p

    def hess_phi(
        self,
        c: torch.Tensor,
        H0: torch.Tensor | float,
        P0: torch.Tensor | float,
        T: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Exact analytical Hessian hess_c Phi(c; H0, P0) (requires c > 0)."""
        del P0  # Pressure term is constant wrt c in grad_phi
        if T is None:
            T = self.solve_T(c, H0)
        c_tot = torch.sum(c, dim=-1)
        h = self.h_i(T)
        cp = self.cp_i(T)
        Cp = torch.sum(c * cp, dim=-1)

        inv_c = torch.diag_embed(1.0 / c)
        ones = torch.ones_like(c)
        rank1_tot = torch.einsum("...i,...j->...ij", ones, ones) / c_tot.unsqueeze(-1).unsqueeze(-1)
        scale_h = 1.0 / (self.R * (T * T) * Cp)
        rank1_h = torch.einsum("...i,...j->...ij", h, h) * scale_h.unsqueeze(-1).unsqueeze(-1)
        return inv_c - rank1_tot + rank1_h

    def state_from_cantera(self, gas: ct.Solution) -> Tuple[torch.Tensor, float, float, float]:
        """Extract canonical specific mole numbers c = Y / W [kmol/kg], H0 [J/kg], P0 [Pa], T [K]."""
        c_np = np.asarray(gas.Y, dtype=np.float64) / self.molecular_weights_np
        c = torch.tensor(c_np, dtype=torch.float64)
        return c, float(gas.enthalpy_mass), float(gas.P), float(gas.T)
