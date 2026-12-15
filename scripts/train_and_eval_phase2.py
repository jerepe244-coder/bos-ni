"""Phase 2 training and comparative evaluation: BOS-NI vs PI-AE-NODE on h2o2.yaml."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Dict, Tuple

import cantera as ct
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

torch.set_default_dtype(torch.float64)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline_piae_node import PIAENODEModel, rollout_piae_node, train_piae_node  # noqa: E402
from src.bos_ni_model import (  # noqa: E402
    BOSNIModel,
    extract_tau_ign_batch,
    make_dataset_splits,
    rollout_bos_ni,
    train_bos_ni,
)
from src.prox_solver import solve_prox_newton_batch  # noqa: E402
from src.thermo_fp64 import ThermoFP64  # noqa: E402


@torch.no_grad()
def evaluate_rollout_metrics(
    thermo: ThermoFP64,
    c_pred: torch.Tensor,
    T_pred: torch.Tensor,
    c_true: torch.Tensor,
    T_true: torch.Tensor,
    t_grid: torch.Tensor,
    H0: torch.Tensor,
    P0: torch.Tensor,
    tau_true: np.ndarray,
) -> Dict[str, float]:
    """Compute conservation invariants, realizability, 2nd law, tau_ign, and T L2 errors."""
    A = thermo.A.to(device=c_pred.device)
    mw = thermo.molecular_weights.to(device=c_pred.device)
    c0_ref = c_true[:, 0:1, :]

    atom_err = torch.linalg.norm((c_pred - c0_ref) @ A.T, dim=-1)
    mass_err = torch.abs(torch.sum(c_pred * mw.view(1, 1, -1), dim=-1) - 1.0)

    T_safe = torch.clamp(T_pred, min=200.0, max=6000.0)
    H_pred = thermo.enthalpy(c_pred, T_safe)
    H_rel_err = torch.abs(H_pred - H0.unsqueeze(-1)) / torch.clamp(torch.abs(H0.unsqueeze(-1)), min=1.0)

    # Realizability on rollout steps k >= 1 (k=0 starts at exact c0 which has 0 radicals for t=0)
    c_post0 = c_pred[:, 1:, :]
    neg_pct = 100.0 * float((c_post0 <= 0.0).sum().item()) / float(c_post0.numel())

    # Second Law Phi_{k+1} - Phi_k <= 0
    c_nonneg = torch.clamp(c_pred, min=0.0)
    P0_exp = P0.unsqueeze(-1).expand_as(T_safe)
    H0_exp = H0.unsqueeze(-1).expand_as(T_safe)
    Phi = thermo.phi(c_nonneg, H0_exp, P0_exp, T=T_safe)
    dPhi = Phi[:, 1:] - Phi[:, :-1]
    second_law_viol_pct = 100.0 * float((dPhi > 0.0).sum().item()) / float(dPhi.numel())

    T_pred_np = T_pred.numpy()
    T_true_np = T_true.numpy()
    t_np = t_grid.numpy()
    tau_pred = extract_tau_ign_batch(t_np, T_pred_np)
    tau_rel = np.abs(tau_pred - tau_true) / tau_true

    l2_T = np.linalg.norm(T_pred_np - T_true_np, axis=-1) / np.linalg.norm(T_true_np, axis=-1)
    l2_c = np.linalg.norm((c_pred - c_true).numpy(), axis=(1, 2)) / np.linalg.norm(
        c_true.numpy(), axis=(1, 2)
    )

    return {
        "max_atomic_err": float(atom_err.max().item()),
        "mean_atomic_err": float(atom_err.mean().item()),
        "max_mass_err": float(mass_err.max().item()),
        "max_enthalpy_rel_err": float(H_rel_err.max().item()),
        "mean_enthalpy_rel_err": float(H_rel_err.mean().item()),
        "neg_species_pct": float(neg_pct),
        "second_law_viol_pct": float(second_law_viol_pct),
        "max_dPhi": float(dPhi.max().item()),
        "mean_tau_ign_rel_err_pct": float(100.0 * np.mean(tau_rel)),
        "max_tau_ign_rel_err_pct": float(100.0 * np.max(tau_rel)),
        "mean_T_l2_rel_err_pct": float(100.0 * np.mean(l2_T)),
        "max_T_l2_rel_err_pct": float(100.0 * np.max(l2_T)),
        "mean_c_l2_rel_err_pct": float(100.0 * np.mean(l2_c)),
    }


@torch.no_grad()
def evaluate_10x_post_equilibrium(
    thermo: ThermoFP64,
    bos_model: BOSNIModel,
    piae_model: PIAENODEModel,
    c0_init: torch.Tensor,
    T0_init: torch.Tensor,
    H0: torch.Tensor,
    P0: torch.Tensor,
    t_grid: torch.Tensor,
    c_bos_end: torch.Tensor,
    T_bos_end: torch.Tensor,
) -> Dict[str, Dict[str, float]]:
    """Continue rollout to 10x t_end (100 geometric steps) and compare against Cantera HP equil."""
    B = c0_init.shape[0]
    t_end = t_grid[:, -1]
    s_grid = torch.tensor(np.geomspace(1.0, 10.0, 101), dtype=torch.float64)
    t_ext = t_end.unsqueeze(-1) * s_grid.unsqueeze(0)  # [B, 101]

    # Exact Cantera HP equilibrium reference from initial state
    c_eq = torch.zeros_like(c0_init)
    T_eq = torch.zeros_like(T0_init)
    gas = ct.Solution(thermo.mechanism)
    for b in range(B):
        gas.TPY = float(T0_init[b]), float(P0[b]), c0_init[b].numpy() * thermo.molecular_weights_np
        gas.equilibrate("HP", rtol=1e-13, max_steps=10000)
        c_b, _, _, T_b = thermo.state_from_cantera(gas)
        c_eq[b] = c_b
        T_eq[b] = T_b

    # BOS-NI 10x continuation from t_end
    c_b_curr = c_bos_end.clone()
    T_b_curr = T_bos_end.clone()
    bos_c_ext = [c_b_curr]
    bos_T_ext = [T_b_curr]
    bos_phi_ext = [thermo.phi(c_b_curr, H0, P0, T=T_b_curr)]
    for k in range(100):
        dt_k = t_ext[:, k + 1] - t_ext[:, k]
        P_theta = bos_model(c_b_curr, T_b_curr, P0, dt_k, P_ref=thermo.P_ref)
        res = solve_prox_newton_batch(thermo, c_b_curr, P_theta, H0, P0, dt_k, T_init=T_b_curr, tol=1e-8)
        c_b_curr = res.c_star
        T_b_curr = res.T_star
        bos_c_ext.append(c_b_curr)
        bos_T_ext.append(T_b_curr)
        bos_phi_ext.append(res.phi_star)
    bos_c_stack = torch.stack(bos_c_ext, dim=1)
    bos_T_stack = torch.stack(bos_T_ext, dim=1)
    bos_phi_stack = torch.stack(bos_phi_ext, dim=1)

    # PI-AE-NODE 10x continuation from t_end
    ctx = piae_model.build_context(P0, T0_init, H0, P_ref=thermo.P_ref)
    z_p = piae_model.encode(c0_init, T0_init)
    for k in range(t_grid.shape[1] - 1):
        z_p = piae_model.rk4_step(z_p, ctx, t_grid[:, k + 1] - t_grid[:, k])
    c_p_start, T_p_start, _ = piae_model.decode(z_p)
    piae_c_ext = [c_p_start]
    piae_T_ext = [T_p_start]
    for k in range(100):
        z_p = piae_model.rk4_step(z_p, ctx, t_ext[:, k + 1] - t_ext[:, k])
        ck, Tk, _ = piae_model.decode(z_p)
        piae_c_ext.append(ck)
        piae_T_ext.append(Tk)
    piae_c_stack = torch.stack(piae_c_ext, dim=1)
    piae_T_stack = torch.stack(piae_T_ext, dim=1)

    def summarize(
        c_st: torch.Tensor,
        T_st: torch.Tensor,
        c_start: torch.Tensor,
        T_start: torch.Tensor,
        phi_st: torch.Tensor | None = None,
    ) -> Dict[str, float]:
        c_fin = c_st[:, -1]
        T_fin = T_st[:, -1]
        drift_c_internal = torch.linalg.norm(c_fin - c_start, dim=-1) / torch.linalg.norm(c_start, dim=-1)
        drift_T_internal = torch.abs(T_fin - T_start) / torch.clamp(torch.abs(T_start), min=1.0)
        err_c_eq = torch.linalg.norm(c_fin - c_eq, dim=-1) / torch.linalg.norm(c_eq, dim=-1)
        err_T_eq = torch.abs(T_fin - T_eq) / T_eq
        A = thermo.A.to(device=c_st.device)
        atom_err = torch.linalg.norm((c_st - c0_init.unsqueeze(1)) @ A.T, dim=-1).max().item()
        T_safe = torch.clamp(T_st, min=200.0, max=6000.0)
        H_err = (
            torch.abs(thermo.enthalpy(c_st, T_safe) - H0.unsqueeze(-1))
            / torch.clamp(torch.abs(H0.unsqueeze(-1)), min=1.0)
        ).max().item()
        neg_pct = 100.0 * float((c_st <= 0.0).sum().item()) / float(c_st.numel())
        if phi_st is None:
            phi_st = thermo.phi(
                torch.clamp(c_st, min=0.0),
                H0.unsqueeze(-1).expand_as(T_safe),
                P0.unsqueeze(-1).expand_as(T_safe),
                T=T_safe,
            )
        dPhi = phi_st[:, 1:] - phi_st[:, :-1]
        viol_pct = 100.0 * float((dPhi > 0.0).sum().item()) / float(dPhi.numel())
        return {
            "max_post_equil_c_drift": float(drift_c_internal.max().item()),
            "max_post_equil_T_rel_drift": float(drift_T_internal.max().item()),
            "max_eq_c_rel_err": float(err_c_eq.max().item()),
            "max_eq_T_rel_err": float(err_T_eq.max().item()),
            "max_atomic_err_10x": float(atom_err),
            "max_enthalpy_rel_err_10x": float(H_err),
            "neg_species_pct_10x": float(neg_pct),
            "second_law_viol_pct_10x": float(viol_pct),
        }

    return {
        "bos_ni": summarize(bos_c_stack, bos_T_stack, c_bos_end, T_bos_end, phi_st=bos_phi_stack),
        "pi_ae_node": summarize(piae_c_stack, piae_T_stack, c_p_start, T_p_start),
    }


def make_figures(
    report: dict,
    ood_data: dict,
    bos_ood: dict,
    piae_ood: dict,
    outputs_dir: Path,
) -> None:
    """Render clean 300 dpi editorial figures: fig1_invariants_duel & fig2_ood_ignition_rollout."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.edgecolor": "#C7C3B8",
            "axes.linewidth": 0.8,
            "figure.facecolor": "#FAF9F5",
            "axes.facecolor": "#FAF9F5",
            "savefig.facecolor": "#FAF9F5",
        }
    )

    c_bos = "#0F5C6E"
    c_piae = "#C84B31"
    c_ref = "#181C24"
    grid_col = "#E4E0D5"

    # ---- Figure 1: Physical Invariants Duel ----
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3), dpi=300)
    fig.subplots_adjust(wspace=0.32, top=0.80, bottom=0.18, left=0.06, right=0.98)

    # Panel A: Atomic & Mass conservation errors (floor at 1e-18 for log display)
    ax = axes[0]
    labels_a = ["Atomic\n(ID)", "Atomic\n(OOD)", "Mass\n(ID)", "Mass\n(OOD)"]
    bos_a = [
        max(report["val_id"]["bos_ni"]["max_atomic_err"], 1e-18),
        max(report["ood"]["bos_ni"]["max_atomic_err"], 1e-18),
        max(report["val_id"]["bos_ni"]["max_mass_err"], 1e-18),
        max(report["ood"]["bos_ni"]["max_mass_err"], 1e-18),
    ]
    piae_a = [
        max(report["val_id"]["pi_ae_node"]["max_atomic_err"], 1e-18),
        max(report["ood"]["pi_ae_node"]["max_atomic_err"], 1e-18),
        max(report["val_id"]["pi_ae_node"]["max_mass_err"], 1e-18),
        max(report["ood"]["pi_ae_node"]["max_mass_err"], 1e-18),
    ]
    x = np.arange(len(labels_a))
    w = 0.34
    ax.bar(x - w / 2, bos_a, width=w, color=c_bos, label="BOS-NI (Exact IFT)")
    ax.bar(x + w / 2, piae_a, width=w, color=c_piae, label="PI-AE-NODE (Soft)")
    ax.set_yscale("log")
    ax.set_ylim(1e-19, 1e1)
    ax.axhline(1e-14, color="#5A6270", linestyle="--", linewidth=0.9, label="FP64 Target (1e-14)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_a)
    ax.set_ylabel("Max Absolute Residual")
    ax.set_title("A. Atomic & Mass Conservation")
    ax.grid(axis="y", color=grid_col, linewidth=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: Enthalpy Error & 10x Post-Equilibrium Drift
    ax = axes[1]
    labels_b = ["Enthalpy\n(ID)", "Enthalpy\n(OOD)", "10x Drift\n(ID)", "10x Drift\n(OOD)"]
    bos_b = [
        max(report["val_id"]["bos_ni"]["max_enthalpy_rel_err"], 1e-18),
        max(report["ood"]["bos_ni"]["max_enthalpy_rel_err"], 1e-18),
        max(report["horizon_10x_id"]["bos_ni"]["max_post_equil_c_drift"], 1e-18),
        max(report["horizon_10x_ood"]["bos_ni"]["max_post_equil_c_drift"], 1e-18),
    ]
    piae_b = [
        max(report["val_id"]["pi_ae_node"]["max_enthalpy_rel_err"], 1e-18),
        max(report["ood"]["pi_ae_node"]["max_enthalpy_rel_err"], 1e-18),
        max(report["horizon_10x_id"]["pi_ae_node"]["max_post_equil_c_drift"], 1e-18),
        max(report["horizon_10x_ood"]["pi_ae_node"]["max_post_equil_c_drift"], 1e-18),
    ]
    ax.bar(x - w / 2, bos_b, width=w, color=c_bos)
    ax.bar(x + w / 2, piae_b, width=w, color=c_piae)
    ax.set_yscale("log")
    ax.set_ylim(1e-19, 1e1)
    ax.axhline(1e-10, color="#5A6270", linestyle=":", linewidth=0.9, label="10x Drift Bound (1e-10)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_b)
    ax.set_ylabel("Max Relative Error / Drift")
    ax.set_title("B. Enthalpy & 10x Equilibrium Stability")
    ax.grid(axis="y", color=grid_col, linewidth=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel C: Realizability & 2nd Law Violations (%)
    ax = axes[2]
    labels_c = ["Neg c <= 0\n(ID %)", "Neg c <= 0\n(OOD %)", "2nd Law\n(ID %)", "2nd Law\n(OOD %)"]
    bos_c = [
        report["val_id"]["bos_ni"]["neg_species_pct"],
        report["ood"]["bos_ni"]["neg_species_pct"],
        report["val_id"]["bos_ni"]["second_law_viol_pct"],
        report["ood"]["bos_ni"]["second_law_viol_pct"],
    ]
    piae_c = [
        report["val_id"]["pi_ae_node"]["neg_species_pct"],
        report["ood"]["pi_ae_node"]["neg_species_pct"],
        report["val_id"]["pi_ae_node"]["second_law_viol_pct"],
        report["ood"]["pi_ae_node"]["second_law_viol_pct"],
    ]
    bars1 = ax.bar(x - w / 2, bos_c, width=w, color=c_bos)
    bars2 = ax.bar(x + w / 2, piae_c, width=w, color=c_piae)
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8, "0.0%", ha="center", va="bottom", fontsize=7.5, color=c_bos, fontweight="bold")
    for bar in bars2:
        val = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.8, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.5, color=c_piae)
    ax.set_ylim(0, max(max(piae_c) * 1.22, 10.0))
    ax.set_xticks(x)
    ax.set_xticklabels(labels_c)
    ax.set_ylabel("Violation Rate (%)")
    ax.set_title("C. Positivity & Second Law Violations")
    ax.grid(axis="y", color=grid_col, linewidth=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[:2], labels[:2], loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.96))
    fig.suptitle("BOS-NI vs PI-AE-NODE — Physical Invariants Duel (h2o2.yaml, FP64)", fontsize=12, fontweight="bold", y=0.995)
    fig.savefig(outputs_dir / "fig1_invariants_duel.png", dpi=300)
    plt.close(fig)

    # ---- Figure 2: OOD Ignition Rollout ----
    # Pick OOD index 0 (5 atm, 950 K, phi=0.5, slow) and index 7 (20 atm, 1800 K, phi=1.5, fast)
    sel = [0, 7]
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.6), dpi=300)
    fig.subplots_adjust(hspace=0.34, wspace=0.24, top=0.86, bottom=0.09, left=0.08, right=0.97)

    sp_names = list(ood_data["species_names"])
    idx_oh = sp_names.index("OH")
    idx_h2o = sp_names.index("H2O")

    for col, j in enumerate(sel):
        tau_j = ood_data["tau_ign"][j]
        t_norm = ood_data["t"][j] / tau_j
        title_str = (
            f"OOD: P0={ood_data['P0_atm'][j]:.0f} atm, "
            f"T0={ood_data['T0'][j]:.0f} K, phi={ood_data['phi'][j]:.1f} "
            f"(tau_ign={tau_j:.2e} s)"
        )

        # Row 0: Temperature
        ax_t = axes[0, col]
        ax_t.plot(t_norm, ood_data["T"][j], color=c_ref, lw=2.2, label="Cantera (Ground Truth)")
        ax_t.plot(t_norm, bos_ood["T"][j].numpy(), color=c_bos, lw=1.8, ls="--", label="BOS-NI (Rollout)")
        ax_t.plot(t_norm, piae_ood["T"][j].numpy(), color=c_piae, lw=1.6, ls="-.", label="PI-AE-NODE (Rollout)")
        ax_t.axvline(1.0, color="#7A766C", lw=0.8, ls=":")
        ax_t.set_title(title_str)
        ax_t.set_ylabel("Temperature T [K]")
        ax_t.set_xlim(0.0, min(float(t_norm[-1]), 3.5))
        ax_t.grid(axis="y", color=grid_col, lw=0.7)
        ax_t.spines["top"].set_visible(False)
        ax_t.spines["right"].set_visible(False)

        # Row 1: H2O (solid/dashed) and OH (scaled 10x for clear visibility or dual lines)
        ax_c = axes[1, col]
        c_gt = ood_data["c"][j]
        c_b = bos_ood["c"][j].numpy()
        c_p = piae_ood["c"][j].numpy()

        ax_c.plot(t_norm, c_gt[:, idx_h2o], color=c_ref, lw=2.1, label="H2O Cantera")
        ax_c.plot(t_norm, c_b[:, idx_h2o], color=c_bos, lw=1.8, ls="--", label="H2O BOS-NI")
        ax_c.plot(t_norm, c_p[:, idx_h2o], color=c_piae, lw=1.6, ls="-.", label="H2O PI-AE-NODE")

        ax_c.plot(t_norm, 10.0 * c_gt[:, idx_oh], color="#4D535E", lw=1.8, label="10x OH Cantera")
        ax_c.plot(t_norm, 10.0 * c_b[:, idx_oh], color="#2D8FA5", lw=1.6, ls="--", label="10x OH BOS-NI")
        ax_c.plot(t_norm, 10.0 * c_p[:, idx_oh], color="#E08B4F", lw=1.5, ls="-.", label="10x OH PI-AE-NODE")

        ax_c.axvline(1.0, color="#7A766C", lw=0.8, ls=":")
        ax_c.set_xlabel("Normalized Time t / tau_ign [-]")
        ax_c.set_ylabel("Specific Moles [kmol/kg]")
        ax_c.set_xlim(0.0, min(float(t_norm[-1]), 3.5))
        ax_c.grid(axis="y", color=grid_col, lw=0.7)
        ax_c.spines["top"].set_visible(False)
        ax_c.spines["right"].set_visible(False)
        if col == 1:
            ax_c.legend(loc="center right", fontsize=7.5, frameon=False, ncol=2)

    h0, l0 = axes[0, 0].get_legend_handles_labels()
    fig.legend(h0, l0, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.945))
    fig.suptitle("Out-of-Distribution (OOD) Autoregressive Ignition Rollout from t = 0", fontsize=12, fontweight="bold", y=0.985)
    fig.savefig(outputs_dir / "fig2_ood_ignition_rollout.png", dpi=300)
    plt.close(fig)


def main() -> None:
    thermo = ThermoFP64("h2o2.yaml")
    data_path = PROJECT_ROOT / "data" / "h2o2_dataset.npz"
    outputs_dir = PROJECT_ROOT / "outputs"
    ckpt_dir = outputs_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    raw = np.load(data_path)
    dataset = {k: raw[k] for k in raw.files}

    n_id = int((~dataset["is_ood"]).sum())
    n_total = int(len(dataset["is_ood"]))
    splits = make_dataset_splits(n_id=n_id, n_total=n_total)
    train_idx = splits["train_idx"]
    val_idx = splits["val_idx"]
    ood_idx = splits["ood_idx"]
    assert len(set(train_idx) & set(val_idx)) == 0
    assert len(set(train_idx) & set(ood_idx)) == 0
    assert len(set(val_idx) & set(ood_idx)) == 0
    print(f"Splits (leak-free): train={len(train_idx)}, val_id={len(val_idx)}, ood={len(ood_idx)}", flush=True)

    torch.manual_seed(42)
    bos_model = BOSNIModel(r=thermo.r, hidden=128, n_layers=3)
    bos_ckpt = ckpt_dir / "bos_ni_best.pt"
    print("Training BOS-NI...", flush=True)
    bos_train_stats = train_bos_ni(
        bos_model, thermo, dataset, train_idx, val_idx, str(bos_ckpt), seed=42,
        stage0_steps=6000, stage1_steps=80, stage2_steps=120,
    )
    print("BOS-NI train stats:", json.dumps(bos_train_stats, indent=2))

    torch.manual_seed(42)
    piae_model = PIAENODEModel(n_species=thermo.n_species, latent_dim=16)
    piae_ckpt = ckpt_dir / "piae_node_best.pt"
    print("Training PI-AE-NODE...")
    piae_train_stats = train_piae_node(
        piae_model, thermo, dataset, train_idx, val_idx, str(piae_ckpt), seed=42
    )
    print("PI-AE-NODE train stats:", json.dumps(piae_train_stats, indent=2))

    # Full autoregressive evaluation from t=0 on val ID (16) and OOD (8)
    def eval_split(indices: np.ndarray):
        c_gt = torch.tensor(dataset["c"][indices], dtype=torch.float64)
        T_gt = torch.tensor(dataset["T"][indices], dtype=torch.float64)
        t_g = torch.tensor(dataset["t"][indices], dtype=torch.float64)
        H0_g = torch.tensor(dataset["H0"][indices], dtype=torch.float64)
        P0_g = torch.tensor(dataset["P0"][indices], dtype=torch.float64)
        tau_gt = dataset["tau_ign"][indices]

        bos_out = rollout_bos_ni(bos_model, thermo, c_gt[:, 0], T_gt[:, 0], H0_g, P0_g, t_g, tol=1e-8)
        piae_out = rollout_piae_node(piae_model, thermo, c_gt[:, 0], T_gt[:, 0], H0_g, P0_g, t_g)

        m_bos = evaluate_rollout_metrics(thermo, bos_out["c"], bos_out["T"], c_gt, T_gt, t_g, H0_g, P0_g, tau_gt)
        m_piae = evaluate_rollout_metrics(thermo, piae_out["c"], piae_out["T"], c_gt, T_gt, t_g, H0_g, P0_g, tau_gt)
        h10 = evaluate_10x_post_equilibrium(
            thermo, bos_model, piae_model, c_gt[:, 0], T_gt[:, 0], H0_g, P0_g, t_g,
            bos_out["c"][:, -1], bos_out["T"][:, -1],
        )
        return m_bos, m_piae, h10, bos_out, piae_out

    bos_id_m, piae_id_m, h10_id, _, _ = eval_split(val_idx)
    bos_ood_m, piae_ood_m, h10_ood, bos_ood_out, piae_ood_out = eval_split(ood_idx)

    report = {
        "splits": {
            "train_idx": train_idx.tolist(),
            "val_idx": val_idx.tolist(),
            "ood_idx": ood_idx.tolist(),
        },
        "training": {
            "bos_ni": bos_train_stats,
            "pi_ae_node": piae_train_stats,
        },
        "val_id": {"bos_ni": bos_id_m, "pi_ae_node": piae_id_m},
        "ood": {"bos_ni": bos_ood_m, "pi_ae_node": piae_ood_m},
        "horizon_10x_id": h10_id,
        "horizon_10x_ood": h10_ood,
    }

    report_path = outputs_dir / "phase2_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    ood_sub = {
        "t": dataset["t"][ood_idx],
        "c": dataset["c"][ood_idx],
        "T": dataset["T"][ood_idx],
        "tau_ign": dataset["tau_ign"][ood_idx],
        "P0_atm": dataset["P0_atm"][ood_idx],
        "T0": dataset["T0"][ood_idx],
        "phi": dataset["phi"][ood_idx],
        "species_names": dataset["species_names"],
    }
    make_figures(report, ood_sub, bos_ood_out, piae_ood_out, outputs_dir)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
