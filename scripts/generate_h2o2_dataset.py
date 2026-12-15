"""Generate ground-truth H2/air constant-pressure adiabatic combustion dataset from h2o2.yaml."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

import cantera as ct
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

OXIDIZER = "O2:1.0, N2:3.7274, AR:0.0446"
FUEL = "H2:1.0"
N_PTS = 256


def build_atomic_matrix(gas: ct.Solution) -> np.ndarray:
    """Return atomic matrix A of shape (N_e, N_s)."""
    A = np.zeros((gas.n_elements, gas.n_species), dtype=np.float64)
    for e_idx in range(gas.n_elements):
        for s_idx in range(gas.n_species):
            A[e_idx, s_idx] = gas.n_atoms(s_idx, e_idx)
    return A


def compute_dTdt(gas: ct.Solution) -> float:
    """Exact adiabatic constant-pressure temperature rate dT/dt [K/s]."""
    return float(
        -np.dot(gas.partial_molar_enthalpies, gas.net_production_rates)
        / (gas.density * gas.cp_mass)
    )


def build_time_grid(tau_ign: float, t_end: float, n_pts: int = N_PTS) -> np.ndarray:
    """Build strictly increasing 256-point time grid anchored to tau_ign."""
    t_pre_end = 0.85 * tau_ign
    t_front_end = min(1.25 * tau_ign, 0.9 * t_end)
    if t_front_end <= t_pre_end:
        t_front_end = min(1.1 * tau_ign, 0.95 * t_end)

    g1 = np.linspace(0.0, t_pre_end, 64, endpoint=False, dtype=np.float64)
    g2 = np.linspace(t_pre_end, t_front_end, 128, endpoint=False, dtype=np.float64)
    g3 = np.linspace(t_front_end, t_end, n_pts - 64 - 128, endpoint=True, dtype=np.float64)
    grid = np.concatenate([g1, g2, g3])
    assert grid.shape == (n_pts,), f"Unexpected grid shape {grid.shape}"
    assert np.all(np.diff(grid) > 0.0), "Time grid must be strictly increasing"
    return grid


def simulate_condition(
    P0_atm: float,
    T0: float,
    phi: float,
    t_max: float = 20.0,
) -> dict:
    """Run two-pass exact Cantera integration (Pass 1: tau_ign, Pass 2: 256-pt grid)."""
    P0_pa = float(P0_atm) * float(ct.one_atm)

    # Pass 1: adaptive CVODES steps to locate exact max(dT/dt) and post-ignition completion
    gas1 = ct.Solution("h2o2.yaml")
    gas1.TP = float(T0), P0_pa
    gas1.set_equivalence_ratio(float(phi), fuel=FUEL, oxidizer=OXIDIZER)
    H0 = float(gas1.enthalpy_mass)

    r1 = ct.IdealGasConstPressureReactor(gas1, clone=False)
    sim1 = ct.ReactorNet([r1])
    sim1.rtol = 1e-12
    sim1.atol = 1e-18

    max_dTdt = -1.0
    tau_ign = 0.0
    t_end = t_max
    while sim1.time < t_max:
        t_curr = float(sim1.step())
        dTdt = compute_dTdt(gas1)
        if dTdt > max_dTdt:
            max_dTdt = dTdt
            tau_ign = t_curr
        if (
            (gas1.T - T0) > 200.0
            and max_dTdt > 1e2
            and t_curr >= max(3.0 * tau_ign, 1e-5)
            and abs(dTdt) < 1e-4 * max_dTdt
        ):
            t_end = t_curr
            break

    if max_dTdt <= 1e2 or (gas1.T - T0) <= 200.0:
        raise RuntimeError(
            f"Condition P0={P0_atm} atm, T0={T0} K, phi={phi} did not ignite cleanly "
            f"(dT={gas1.T - T0:.2f} K, max_dTdt={max_dTdt:.3e})"
        )

    time_grid = build_time_grid(tau_ign, t_end, N_PTS)

    # Pass 2: sample exact trajectory on time_grid
    gas2 = ct.Solution("h2o2.yaml")
    gas2.TP = float(T0), P0_pa
    gas2.set_equivalence_ratio(float(phi), fuel=FUEL, oxidizer=OXIDIZER)
    mw = np.asarray(gas2.molecular_weights, dtype=np.float64)
    n_sp = gas2.n_species

    r2 = ct.IdealGasConstPressureReactor(gas2, clone=False)
    sim2 = ct.ReactorNet([r2])
    sim2.rtol = 1e-12
    sim2.atol = 1e-18

    c_traj = np.zeros((N_PTS, n_sp), dtype=np.float64)
    c_vol_traj = np.zeros((N_PTS, n_sp), dtype=np.float64)
    Y_traj = np.zeros((N_PTS, n_sp), dtype=np.float64)
    X_traj = np.zeros((N_PTS, n_sp), dtype=np.float64)
    T_traj = np.zeros(N_PTS, dtype=np.float64)
    H_traj = np.zeros(N_PTS, dtype=np.float64)
    dTdt_traj = np.zeros(N_PTS, dtype=np.float64)

    for k, tk in enumerate(time_grid):
        if k > 0:
            sim2.advance(float(tk))
        Y_k = np.asarray(gas2.Y, dtype=np.float64)
        X_k = np.asarray(gas2.X, dtype=np.float64)
        c_vol_k = np.asarray(gas2.concentrations, dtype=np.float64)
        Y_traj[k] = Y_k
        X_traj[k] = X_k
        c_traj[k] = Y_k / mw
        c_vol_traj[k] = c_vol_k
        T_traj[k] = float(gas2.T)
        H_traj[k] = float(gas2.enthalpy_mass)
        dTdt_traj[k] = compute_dTdt(gas2)

    return {
        "t": time_grid,
        "c": c_traj,
        "concentrations_vol": c_vol_traj,
        "Y": Y_traj,
        "X": X_traj,
        "T": T_traj,
        "H": H_traj,
        "dTdt": dTdt_traj,
        "tau_ign": float(tau_ign),
        "max_dTdt": float(max_dTdt),
        "P0": float(P0_pa),
        "P0_atm": float(P0_atm),
        "T0": float(T0),
        "H0": float(H0),
        "phi": float(phi),
    }


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    ref_gas = ct.Solution("h2o2.yaml")
    A = build_atomic_matrix(ref_gas)
    mw = np.asarray(ref_gas.molecular_weights, dtype=np.float64)

    print("Mechanism: h2o2.yaml")
    print("Elements:", ref_gas.element_names)
    print("Species :", ref_gas.species_names)

    # Define ID (225 trajectories across 5 pressures) and strictly unseen OOD (8 trajectories)
    conditions: List[Tuple[float, float, float, str]] = []
    for P0_atm in [1.0, 2.5, 7.5, 10.0, 15.0]:
        for T0 in [1000.0, 1050.0, 1100.0, 1200.0, 1300.0, 1400.0, 1500.0, 1600.0, 1700.0]:
            for phi in [0.6, 0.8, 1.0, 1.2, 1.4]:
                conditions.append((P0_atm, T0, phi, "id"))

    for P0_atm in [5.0, 20.0]:
        for T0 in [950.0, 1800.0]:
            for phi in [0.5, 1.5]:
                conditions.append((P0_atm, T0, phi, "ood"))

    n_traj = len(conditions)
    n_id = sum(1 for c in conditions if c[3] == "id")
    n_ood = n_traj - n_id
    n_sp = ref_gas.n_species
    print(f"Generating {n_traj} trajectories ({n_id} ID + {n_ood} OOD), {N_PTS} points each...")

    t_all = np.zeros((n_traj, N_PTS), dtype=np.float64)
    c_all = np.zeros((n_traj, N_PTS, n_sp), dtype=np.float64)
    c_vol_all = np.zeros((n_traj, N_PTS, n_sp), dtype=np.float64)
    Y_all = np.zeros((n_traj, N_PTS, n_sp), dtype=np.float64)
    X_all = np.zeros((n_traj, N_PTS, n_sp), dtype=np.float64)
    T_all = np.zeros((n_traj, N_PTS), dtype=np.float64)
    dTdt_all = np.zeros((n_traj, N_PTS), dtype=np.float64)
    tau_ign_all = np.zeros(n_traj, dtype=np.float64)
    P0_all = np.zeros(n_traj, dtype=np.float64)
    P0_atm_all = np.zeros(n_traj, dtype=np.float64)
    T0_all = np.zeros(n_traj, dtype=np.float64)
    H0_all = np.zeros(n_traj, dtype=np.float64)
    phi_all = np.zeros(n_traj, dtype=np.float64)
    is_ood_all = np.zeros(n_traj, dtype=bool)
    split_all = []

    max_atom_err = 0.0
    max_H_rel_err = 0.0

    for idx, (P0_atm, T0, phi, split) in enumerate(conditions):
        res = simulate_condition(P0_atm, T0, phi)
        t_all[idx] = res["t"]
        c_all[idx] = res["c"]
        c_vol_all[idx] = res["concentrations_vol"]
        Y_all[idx] = res["Y"]
        X_all[idx] = res["X"]
        T_all[idx] = res["T"]
        dTdt_all[idx] = res["dTdt"]
        tau_ign_all[idx] = res["tau_ign"]
        P0_all[idx] = res["P0"]
        P0_atm_all[idx] = res["P0_atm"]
        T0_all[idx] = res["T0"]
        H0_all[idx] = res["H0"]
        phi_all[idx] = res["phi"]
        is_ood_all[idx] = split == "ood"
        split_all.append(split)

        # Invariant assertions per trajectory
        dc = res["c"] - res["c"][0:1]
        atom_err = float(np.max(np.linalg.norm(dc @ A.T, axis=-1)))
        H_scale = max(abs(res["H0"]), 1.0)
        H_rel_err = float(np.max(np.abs(res["H"] - res["H0"])) / H_scale)
        max_atom_err = max(max_atom_err, atom_err)
        max_H_rel_err = max(max_H_rel_err, H_rel_err)
        assert atom_err < 1e-14, f"Atomic conservation failed on traj {idx}: {atom_err}"

    out_path = DATA_DIR / "h2o2_dataset.npz"
    np.savez(
        out_path,
        t=t_all,
        c=c_all,
        concentrations_vol=c_vol_all,
        Y=Y_all,
        X=X_all,
        T=T_all,
        dTdt=dTdt_all,
        tau_ign=tau_ign_all,
        P0=P0_all,
        P0_atm=P0_atm_all,
        T0=T0_all,
        H0=H0_all,
        phi=phi_all,
        is_ood=is_ood_all,
        split=np.array(split_all),
        species_names=np.array(ref_gas.species_names),
        element_names=np.array(ref_gas.element_names),
        molecular_weights=mw,
        A=A,
    )

    summary = {
        "dataset_path": str(out_path),
        "n_trajectories": n_traj,
        "n_id": int(np.sum(~is_ood_all)),
        "n_ood": int(np.sum(is_ood_all)),
        "n_points_per_traj": N_PTS,
        "tau_ign_min_s": float(np.min(tau_ign_all)),
        "tau_ign_max_s": float(np.max(tau_ign_all)),
        "T_final_min_K": float(np.min(T_all[:, -1])),
        "T_final_max_K": float(np.max(T_all[:, -1])),
        "max_atomic_conservation_error": max_atom_err,
        "max_enthalpy_rel_error": max_H_rel_err,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
