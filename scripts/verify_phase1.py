"""Phase 1 mandatory verification gates for BOS-NI (FP64).

Gates:
  1. h(T), s0(T), cp(T) and Newton T(c; H0) vs Cantera < 1e-13.
  2. grad_c Phi and hess_c Phi analytical vs complex-step (eps=1e-30) < 1e-13.
  3. Condition number collapse: cond(H_raw) vs cond(H_QR_sqrtc) with radicals at 1e-14.
  4. 5 proximal invariants (atomic, enthalpy, positivity, 2nd law, dt->inf equilibrium).
  5. IFT gradient dL/dP vs central finite differences < 1e-7.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cantera as ct
import numpy as np
import torch

torch.set_default_dtype(torch.float64)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.prox_solver import (  # noqa: E402
    ProxStepFunction,
    preconditioned_hessian_phi,
    prox_step,
    solve_prox_newton,
)
from src.thermo_fp64 import ThermoFP64  # noqa: E402


def make_test_gas(
    T: float,
    P_atm: float,
    phi: float = 1.0,
    radical_floor: float = 1e-6,
) -> ct.Solution:
    """Create a strictly positive H2/air mixture in Cantera with specified radical floor."""
    gas = ct.Solution("h2o2.yaml")
    gas.TP = float(T), float(P_atm) * float(ct.one_atm)
    gas.set_equivalence_ratio(
        float(phi), fuel="H2:1.0", oxidizer="O2:1.0, N2:3.7274, AR:0.0446"
    )
    X = np.asarray(gas.X, dtype=np.float64).copy()
    X = np.maximum(X, radical_floor)
    X /= np.sum(X)
    gas.TPX = float(T), float(P_atm) * float(ct.one_atm), X
    return gas


def random_spd(dim: int, rng: np.random.Generator, eig_min: float = 0.2, eig_max: float = 5.0) -> torch.Tensor:
    """Generate a well-conditioned random symmetric positive definite matrix."""
    G = rng.standard_normal((dim, dim))
    Q, _ = np.linalg.qr(G)
    eigs = rng.uniform(eig_min, eig_max, size=dim)
    P_np = (Q * eigs) @ Q.T
    P_np = 0.5 * (P_np + P_np.T)
    return torch.tensor(P_np, dtype=torch.float64)


def run_gate1(thermo: ThermoFP64) -> dict:
    """Gate 1: NASA-7 h(T), s0(T), cp(T) and Newton T(c; H0) vs Cantera < 1e-13."""
    temps = [
        300.0, 450.0, 600.0, 800.0, 999.9, 1000.0, 1000.1,
        1200.0, 1500.0, 1800.0, 2200.0, 2600.0, 2800.0, 3000.0,
    ]
    gas = ct.Solution("h2o2.yaml")

    max_err_h_RT = 0.0
    max_err_s0_R = 0.0
    max_err_cp_R = 0.0
    max_rel_h = 0.0
    max_rel_s0 = 0.0
    max_rel_cp = 0.0

    for T_val in temps:
        gas.TP = T_val, ct.one_atm
        T_t = torch.tensor(T_val, dtype=torch.float64)

        h_RT_pt = thermo.h_RT(T_t).numpy()
        s0_R_pt = thermo.s0_R(T_t).numpy()
        cp_R_pt = thermo.cp_R(T_t).numpy()

        h_pt = thermo.h_i(T_t).numpy()
        s0_pt = thermo.s0_i(T_t).numpy()
        cp_pt = thermo.cp_i(T_t).numpy()

        h_RT_ct = np.asarray(gas.standard_enthalpies_RT, dtype=np.float64)
        s0_R_ct = np.asarray(gas.standard_entropies_R, dtype=np.float64)
        cp_R_ct = np.asarray(gas.standard_cp_R, dtype=np.float64)

        h_ct = h_RT_ct * thermo.R * T_val
        s0_ct = s0_R_ct * thermo.R
        cp_ct = cp_R_ct * thermo.R

        max_err_h_RT = max(max_err_h_RT, float(np.max(np.abs(h_RT_pt - h_RT_ct))))
        max_err_s0_R = max(max_err_s0_R, float(np.max(np.abs(s0_R_pt - s0_R_ct))))
        max_err_cp_R = max(max_err_cp_R, float(np.max(np.abs(cp_R_pt - cp_R_ct))))

        max_rel_h = max(
            max_rel_h,
            float(np.max(np.abs(h_pt - h_ct) / np.maximum(np.abs(h_ct), thermo.R * T_val))),
        )
        max_rel_s0 = max(
            max_rel_s0,
            float(np.max(np.abs(s0_pt - s0_ct) / np.maximum(np.abs(s0_ct), thermo.R))),
        )
        max_rel_cp = max(
            max_rel_cp,
            float(np.max(np.abs(cp_pt - cp_ct) / np.maximum(np.abs(cp_ct), thermo.R))),
        )

    # Scalar Newton T(c; H0) vs Cantera HP across 10 states (avoiding T_mid=1000 K knot jump for unique T)
    max_T_rel_err = 0.0
    max_H_rel_res = 0.0
    for idx, T_val in enumerate([350.0, 700.0, 1005.0, 1150.0, 1450.0, 1750.0, 2100.0, 2500.0, 2850.0, 3200.0]):
        phi = 0.6 + 0.1 * idx
        g = make_test_gas(T_val, 1.0 + idx, phi=phi, radical_floor=1e-4)
        c, H0, _, T_ct = thermo.state_from_cantera(g)
        T_solved = thermo.solve_T(c, H0, T_init=1200.0)
        h_vec = thermo.h_i(T_solved)
        H_calc = float(torch.sum(c * h_vec).item())
        H_scale = max(abs(H0), float(torch.sum(torch.abs(c * h_vec)).item()), 1.0)
        H_rel_res = abs(H_calc - H0) / H_scale
        T_rel_err = abs(float(T_solved.item()) - T_ct) / T_ct
        max_H_rel_res = max(max_H_rel_res, H_rel_res)
        max_T_rel_err = max(max_T_rel_err, T_rel_err)

    passed = (
        max(
            max_err_h_RT,
            max_err_s0_R,
            max_err_cp_R,
            max_rel_h,
            max_rel_s0,
            max_rel_cp,
            max_H_rel_res,
            max_T_rel_err,
        )
        < 1e-13
    )
    return {
        "passed": bool(passed),
        "threshold": 1e-13,
        "max_abs_err_h_RT": max_err_h_RT,
        "max_abs_err_s0_R": max_err_s0_R,
        "max_abs_err_cp_R": max_err_cp_R,
        "max_rel_err_h": max_rel_h,
        "max_rel_err_s0": max_rel_s0,
        "max_rel_err_cp": max_rel_cp,
        "max_newton_H_rel_residual": max_H_rel_res,
        "max_newton_T_rel_error": max_T_rel_err,
    }


def run_gate2(thermo: ThermoFP64) -> dict:
    """Gate 2: Analytical grad_phi & hess_phi vs holomorphic complex-step (eps=1e-30) < 1e-13."""
    eps = 1e-30
    states = [
        (850.0, 1.0, 0.7),
        (1150.0, 5.0, 1.0),
        (1450.0, 10.0, 1.2),
        (1850.0, 2.0, 0.9),
        (2300.0, 20.0, 1.4),
    ]

    max_grad_abs = 0.0
    max_grad_rel = 0.0
    max_hess_abs = 0.0
    max_hess_entry_rel = 0.0
    max_hess_rel = 0.0

    for T_val, P_atm, phi in states:
        g = make_test_gas(T_val, P_atm, phi=phi, radical_floor=1e-3)
        c, H0, P0, _ = thermo.state_from_cantera(g)

        grad_ana = thermo.grad_phi(c, H0, P0)
        hess_ana = thermo.hess_phi(c, H0, P0)

        grad_cs = torch.zeros_like(grad_ana)
        hess_cs = torch.zeros_like(hess_ana)

        for k in range(thermo.n_species):
            c_cs = c.to(torch.complex128)
            c_cs[k] = c_cs[k] + 1j * eps
            T_cs = thermo.solve_T(c_cs, H0)
            phi_cs = thermo.phi(c_cs, H0, P0, T=T_cs)
            g_cs = thermo.grad_phi(c_cs, H0, P0, T=T_cs)
            grad_cs[k] = phi_cs.imag / eps
            hess_cs[:, k] = g_cs.imag / eps

        grad_diff = float(torch.max(torch.abs(grad_ana - grad_cs)).item())
        grad_rel = float(
            (torch.linalg.norm(grad_ana - grad_cs) / torch.linalg.norm(grad_cs)).item()
        )
        hess_diff = float(torch.max(torch.abs(hess_ana - hess_cs)).item())
        hess_entry_rel = float(
            torch.max(
                torch.abs(hess_ana - hess_cs) / torch.maximum(torch.abs(hess_cs), torch.ones_like(hess_cs))
            ).item()
        )
        hess_rel = float(
            (torch.linalg.norm(hess_ana - hess_cs) / torch.linalg.norm(hess_cs)).item()
        )

        max_grad_abs = max(max_grad_abs, grad_diff)
        max_grad_rel = max(max_grad_rel, grad_rel)
        max_hess_abs = max(max_hess_abs, hess_diff)
        max_hess_entry_rel = max(max_hess_entry_rel, hess_entry_rel)
        max_hess_rel = max(max_hess_rel, hess_rel)

    passed = max(max_grad_abs, max_grad_rel, max_hess_entry_rel, max_hess_rel) < 1e-13
    return {
        "passed": bool(passed),
        "threshold": 1e-13,
        "eps_complex_step": eps,
        "max_grad_abs_err": max_grad_abs,
        "max_grad_rel_err": max_grad_rel,
        "max_hess_abs_err": max_hess_abs,
        "max_hess_entry_rel_err": max_hess_entry_rel,
        "max_hess_rel_err": max_hess_rel,
    }


def run_gate3(thermo: ThermoFP64) -> dict:
    """Gate 3: Condition number collapse cond(H_raw) vs cond(H_QR_sqrtc) with radicals at 1e-14."""
    radical_names = {"H", "O", "OH", "HO2", "H2O2"}
    rad_mask = np.array([sp in radical_names for sp in thermo.species_names], dtype=bool)

    cases = [
        (1000.0, 1.0, 1.0),
        (1200.0, 10.0, 0.8),
        (1500.0, 5.0, 1.2),
        (1800.0, 20.0, 1.0),
        (2200.0, 1.0, 1.4),
    ]

    cond_raw_list = []
    cond_qr_list = []
    N = thermo.N

    for T_val, P_atm, phi in cases:
        g = make_test_gas(T_val, P_atm, phi=phi, radical_floor=1e-4)
        c, H0, P0, _ = thermo.state_from_cantera(g)
        c_np = c.numpy().copy()
        c_np[rad_mask] = 1e-14  # Force radicals strictly to 1e-14 kmol/kg
        c_rad = torch.tensor(c_np, dtype=torch.float64)
        # Recompute consistent enthalpy H0 for this composition at T_val
        H0_rad = float(thermo.enthalpy(c_rad, T_val).item())

        H_c = thermo.hess_phi(c_rad, H0_rad, P0)
        H_raw = N.T @ H_c @ N
        H_qr, _, _, _ = preconditioned_hessian_phi(thermo, c_rad, H0_rad, P0)

        cond_raw = float(torch.linalg.cond(H_raw).item())
        cond_qr = float(torch.linalg.cond(H_qr).item())
        cond_raw_list.append(cond_raw)
        cond_qr_list.append(cond_qr)

    min_cond_raw = min(cond_raw_list)
    max_cond_qr = max(cond_qr_list)
    passed = (min_cond_raw > 1e8) and (max_cond_qr <= 20.0)
    return {
        "passed": bool(passed),
        "radical_level_kmol_kg": 1e-14,
        "cond_raw_min": min_cond_raw,
        "cond_raw_max": max(cond_raw_list),
        "cond_qr_sqrtc_min": min(cond_qr_list),
        "cond_qr_sqrtc_max": max_cond_qr,
        "collapse_ratio_max": max(r / q for r, q in zip(cond_raw_list, cond_qr_list)),
        "cases_cond_raw": cond_raw_list,
        "cases_cond_qr_sqrtc": cond_qr_list,
    }


def run_gate4(thermo: ThermoFP64) -> dict:
    """Gate 4: 5 proximal invariants for random SPD P matrices and dt -> inf equilibrium."""
    rng = np.random.default_rng(42)
    radical_names = {"H", "O", "OH", "HO2", "H2O2"}
    rad_mask = np.array([sp in radical_names for sp in thermo.species_names], dtype=bool)
    dts = [1e-7, 1e-5, 1e-3, 1e-1]

    max_atomic_err = 0.0
    max_enthalpy_rel_err = 0.0
    min_c_star = float("inf")
    max_delta_phi = -float("inf")
    all_converged = True

    for trial in range(20):
        T_val = float(rng.uniform(1100.0, 2200.0))
        P_atm = float(rng.choice([1.0, 5.0, 10.0, 20.0]))
        phi = float(rng.uniform(0.6, 1.4))
        g = make_test_gas(T_val, P_atm, phi=phi, radical_floor=1e-4)
        c0, H0, P0, _ = thermo.state_from_cantera(g)

        if trial % 4 == 0:
            # Include stiff radical boundary state (radicals at 1e-14)
            c_np = c0.numpy().copy()
            c_np[rad_mask] = 1e-14
            c0 = torch.tensor(c_np, dtype=torch.float64)
            H0 = float(thermo.enthalpy(c0, T_val).item())

        P_spd = random_spd(thermo.r, rng, eig_min=0.1, eig_max=10.0)
        dt = dts[trial % len(dts)]

        res = solve_prox_newton(thermo, c0, P_spd, H0, P0, dt)
        all_converged = all_converged and res.converged

        atom_err = float(torch.linalg.norm(thermo.A @ (res.c_star - c0)).item())
        h_vec = thermo.h_i(res.T_star)
        H_calc = float(torch.sum(res.c_star * h_vec).item())
        H_scale = max(abs(H0), float(torch.sum(torch.abs(res.c_star * h_vec)).item()), 1.0)
        H_rel_err = abs(H_calc - H0) / H_scale

        max_atomic_err = max(max_atomic_err, atom_err)
        max_enthalpy_rel_err = max(max_enthalpy_rel_err, H_rel_err)
        min_c_star = min(min_c_star, float(torch.min(res.c_star).item()))
        max_delta_phi = max(max_delta_phi, res.phi_star - res.phi_0)

    # Equilibrium limit dt -> inf vs Cantera gas.equilibrate('HP')
    max_eq_c_rel_err = 0.0
    max_eq_T_rel_err = 0.0
    max_eq_kkt_inf = 0.0
    max_eq_gw_inf = 0.0
    eq_cases = [
        (1100.0, 1.0, 0.7),
        (1300.0, 10.0, 1.0),
        (1500.0, 5.0, 1.3),
        (1700.0, 20.0, 0.8),
        (1000.0, 1.0, 1.2),
        (1800.0, 10.0, 1.0),
    ]
    P_eye = torch.eye(thermo.r, dtype=torch.float64)

    for T_val, P_atm, phi in eq_cases:
        g = make_test_gas(T_val, P_atm, phi=phi, radical_floor=1e-6)
        c0, H0, P0, _ = thermo.state_from_cantera(g)

        res_eq = solve_prox_newton(thermo, c0, P_eye, H0, P0, dt=float("inf"))
        all_converged = all_converged and res_eq.converged

        atom_err = float(torch.linalg.norm(thermo.A @ (res_eq.c_star - c0)).item())
        h_vec = thermo.h_i(res_eq.T_star)
        H_calc = float(torch.sum(res_eq.c_star * h_vec).item())
        H_scale = max(abs(H0), float(torch.sum(torch.abs(res_eq.c_star * h_vec)).item()), 1.0)
        max_atomic_err = max(max_atomic_err, atom_err)
        max_enthalpy_rel_err = max(max_enthalpy_rel_err, abs(H_calc - H0) / H_scale)
        min_c_star = min(min_c_star, float(torch.min(res_eq.c_star).item()))
        max_delta_phi = max(max_delta_phi, res_eq.phi_star - res_eq.phi_0)

        # Cantera equilibrium from the exact same initial state
        g.equilibrate("HP", rtol=1e-13, max_steps=10000)
        c_ct_eq, _, _, T_ct_eq = thermo.state_from_cantera(g)

        c_rel_err = float(
            (torch.linalg.norm(res_eq.c_star - c_ct_eq) / torch.linalg.norm(c_ct_eq)).item()
        )
        T_rel_err = abs(float(res_eq.T_star.item()) - T_ct_eq) / T_ct_eq
        max_eq_c_rel_err = max(max_eq_c_rel_err, c_rel_err)
        max_eq_T_rel_err = max(max_eq_T_rel_err, T_rel_err)
        max_eq_kkt_inf = max(max_eq_kkt_inf, res_eq.grad_norm_z)
        max_eq_gw_inf = max(max_eq_gw_inf, res_eq.grad_norm_w)

    passed = (
        all_converged
        and max_atomic_err < 1e-14
        and max_enthalpy_rel_err < 1e-13
        and min_c_star > 0.0
        and max_delta_phi <= 0.0
        and max_eq_c_rel_err < 1e-9
        and max_eq_T_rel_err < 1e-10
        and max_eq_gw_inf < 1e-13
        and max_eq_kkt_inf < 1e-10
    )
    return {
        "passed": bool(passed),
        "n_prox_trials": 20,
        "n_equil_trials": len(eq_cases),
        "all_converged": bool(all_converged),
        "max_atomic_err": max_atomic_err,
        "max_enthalpy_rel_err": max_enthalpy_rel_err,
        "min_c_star": min_c_star,
        "max_delta_phi_2nd_law": max_delta_phi,
        "max_equil_c_rel_err": max_eq_c_rel_err,
        "max_equil_T_rel_err": max_eq_T_rel_err,
        "max_equil_gw_inf": max_eq_gw_inf,
        "max_equil_kkt_inf": max_eq_kkt_inf,
    }


def run_gate5(thermo: ThermoFP64) -> dict:
    """Gate 5: IFT gradient dL/dP vs central finite differences < 1e-7."""
    rng = np.random.default_rng(123)
    eps_fd = 1e-5

    cases = [
        (1200.0, 1.0, 0.8, 1e-4),
        (1400.0, 10.0, 1.0, 5e-4),
        (1550.0, 5.0, 1.2, 1e-3),
        (1700.0, 20.0, 0.9, 2e-3),
        (1300.0, 1.0, 1.3, 1e-2),
    ]

    max_abs_err = 0.0
    max_rel_frob_err = 0.0
    gradcheck_passed = True

    for idx, (T_val, P_atm, phi, dt) in enumerate(cases):
        g = make_test_gas(T_val, P_atm, phi=phi, radical_floor=1e-4)
        c0, H0, P0, _ = thermo.state_from_cantera(g)
        P_init = random_spd(thermo.r, rng, eig_min=0.5, eig_max=4.0)
        weights = torch.tensor(rng.uniform(0.5, 2.0, size=thermo.n_species), dtype=torch.float64)

        P_param = P_init.clone().detach().requires_grad_(True)
        c_star = prox_step(c0, P_param, H0, P0, dt, thermo)
        loss = torch.sum(weights * c_star) + 0.5 * torch.sum((c_star - c0) ** 2) * 1e4
        loss.backward()
        grad_ift = P_param.grad.detach().clone()

        grad_fd = torch.zeros_like(P_init)
        for i in range(thermo.r):
            for j in range(thermo.r):
                E_ij = torch.zeros_like(P_init)
                E_ij[i, j] = eps_fd
                with torch.no_grad():
                    cp = prox_step(c0, P_init + E_ij, H0, P0, dt, thermo)
                    cm = prox_step(c0, P_init - E_ij, H0, P0, dt, thermo)
                    lp = torch.sum(weights * cp) + 0.5 * torch.sum((cp - c0) ** 2) * 1e4
                    lm = torch.sum(weights * cm) + 0.5 * torch.sum((cm - c0) ** 2) * 1e4
                grad_fd[i, j] = (lp - lm) / (2.0 * eps_fd)

        abs_err = float(torch.max(torch.abs(grad_ift - grad_fd)).item())
        rel_err = float(
            (torch.linalg.norm(grad_ift - grad_fd) / torch.linalg.norm(grad_fd)).item()
        )
        max_abs_err = max(max_abs_err, abs_err)
        max_rel_frob_err = max(max_rel_frob_err, rel_err)

        if idx == 0:
            P_gc = P_init.clone().detach().requires_grad_(True)
            gradcheck_passed = bool(
                torch.autograd.gradcheck(
                    lambda P_mat: ProxStepFunction.apply(c0, P_mat, H0, P0, float(dt), thermo),
                    (P_gc,),
                    eps=1e-6,
                    atol=1e-7,
                    rtol=1e-6,
                )
            )

    passed = (max_abs_err < 1e-7) and (max_rel_frob_err < 1e-7) and gradcheck_passed
    return {
        "passed": bool(passed),
        "threshold": 1e-7,
        "eps_fd": eps_fd,
        "n_cases": len(cases),
        "max_abs_err": max_abs_err,
        "max_rel_frob_err": max_rel_frob_err,
        "torch_gradcheck_passed": bool(gradcheck_passed),
    }


def main() -> None:
    thermo = ThermoFP64("h2o2.yaml")
    outputs_dir = PROJECT_ROOT / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    # Structural sanity on A and N
    an_err = float(torch.linalg.norm(thermo.A @ thermo.N).item())
    nn_err = float(
        torch.linalg.norm(thermo.N.T @ thermo.N - torch.eye(thermo.r, dtype=torch.float64)).item()
    )

    gate1 = run_gate1(thermo)
    gate2 = run_gate2(thermo)
    gate3 = run_gate3(thermo)
    gate4 = run_gate4(thermo)
    gate5 = run_gate5(thermo)

    all_passed = all(
        g["passed"] for g in (gate1, gate2, gate3, gate4, gate5)
    ) and an_err < 1e-14 and nn_err < 1e-14

    report = {
        "mechanism": thermo.mechanism,
        "n_elements": thermo.n_elements,
        "n_species": thermo.n_species,
        "stoichiometric_rank_r": thermo.r,
        "elements": thermo.element_names,
        "species": thermo.species_names,
        "A_N_orthogonality_err": an_err,
        "N_orthonormality_err": nn_err,
        "all_gates_passed": bool(all_passed),
        "gates": {
            "gate1_thermo_vs_cantera": gate1,
            "gate2_complex_step_derivatives": gate2,
            "gate3_qr_sqrtc_conditioning": gate3,
            "gate4_prox_invariants_and_equil": gate4,
            "gate5_ift_gradient_vs_fd": gate5,
        },
    }

    report_path = outputs_dir / "phase1_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
