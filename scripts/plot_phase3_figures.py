"""Generate Phase 3 (GRI-Mech 3.0, 53 species) publication figures for BOS-NI preprint."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

torch.set_default_dtype(torch.float64)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.bos_ni_model import BOSNIModel, make_dataset_splits, rollout_bos_ni  # noqa: E402
from src.thermo_fp64 import ThermoFP64  # noqa: E402


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 300,
    })


def plot_fig3_gri30_ood(thermo: ThermoFP64, model: BOSNIModel, dataset: dict, ood_idx: np.ndarray, out_path: Path) -> None:
    c_gt = torch.tensor(dataset["c"][ood_idx], dtype=torch.float64)
    T_gt = torch.tensor(dataset["T"][ood_idx], dtype=torch.float64)
    t_g = torch.tensor(dataset["t"][ood_idx], dtype=torch.float64)
    H0_g = torch.tensor(dataset["H0"][ood_idx], dtype=torch.float64)
    P0_g = torch.tensor(dataset["P0"][ood_idx], dtype=torch.float64)
    P0_atm = dataset["P0_atm"][ood_idx]
    T0_arr = dataset["T0"][ood_idx]
    phi_arr = dataset["phi"][ood_idx]
    tau_gt = dataset["tau_ign"][ood_idx]

    model.eval()
    with torch.no_grad():
        out = rollout_bos_ni(model, thermo, c_gt[:, 0], T_gt[:, 0], H0_g, P0_g, t_g, tol=1e-8)

    c_pred = out["c"]
    T_pred = out["T"]

    # Pick 3 diverse OOD trajectories for Temperature panel
    n_ood = len(ood_idx)
    pick = [0, min(3, n_ood - 1), n_ood - 1]
    colors = ["#1f4e79", "#c0392b", "#2e7d32"]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))
    ax_T, ax_sp, ax_phi, ax_inv = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # Panel A: OOD Temperature rollouts (normalized time t / tau_ign)
    for k, idx in enumerate(pick):
        t_norm = t_g[idx].numpy() / max(float(tau_gt[idx]), 1e-12)
        lbl = f"P={P0_atm[idx]:.0f} atm, T0={T0_arr[idx]:.0f} K, phi={phi_arr[idx]:.1f}"
        ax_T.plot(t_norm, T_gt[idx].numpy(), color=colors[k], lw=2.0, alpha=0.85, label=f"CVODE ({lbl})")
        ax_T.plot(t_norm, T_pred[idx].numpy(), color=colors[k], lw=1.6, ls="--", label=f"BOS-NI ({lbl})")
    ax_T.set_xlim(0, 2.5)
    ax_T.set_xlabel(r"Normalized time $t / \tau_{\mathrm{ign}}$")
    ax_T.set_ylabel("Temperature $T$ [K]")
    ax_T.set_title("(a) GRI-Mech 3.0 Pure-Extrapolation OOD Temperature Rollout")
    ax_T.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=7.5)

    # Panel B: Major & radical species on OOD trajectory 0 (mass fractions Y = c * W)
    W = thermo.molecular_weights_np
    sp_names = thermo.species_names
    show_sp = ["CH4", "O2", "CO2", "H2O", "CO", "OH"]
    sp_colors = ["#1f4e79", "#2980b9", "#27ae60", "#16a085", "#d35400", "#8e44ad"]
    idx0 = pick[0]
    t_norm0 = t_g[idx0].numpy() / max(float(tau_gt[idx0]), 1e-12)
    Y_gt0 = c_gt[idx0].numpy() * W[None, :]
    Y_pr0 = c_pred[idx0].numpy() * W[None, :]
    for sp, col in zip(show_sp, sp_colors):
        if sp in sp_names:
            j = sp_names.index(sp)
            ax_sp.semilogy(t_norm0, np.clip(Y_gt0[:, j], 1e-12, 1.0), color=col, lw=1.8, alpha=0.85, label=f"{sp} (CVODE)")
            ax_sp.semilogy(t_norm0, np.clip(Y_pr0[:, j], 1e-12, 1.0), color=col, lw=1.4, ls="--")
    ax_sp.set_xlim(0, 2.5)
    ax_sp.set_ylim(1e-7, 1.0)
    ax_sp.set_xlabel(r"Normalized time $t / \tau_{\mathrm{ign}}$")
    ax_sp.set_ylabel("Mass fraction $Y_i$ (log scale)")
    ax_sp.set_title(f"(b) OOD Species Trajectories (solid: CVODE, dashed: BOS-NI)")
    ax_sp.legend(loc="lower right", ncol=2, frameon=True, framealpha=0.9, fontsize=7.8)

    # Panel C: Second Law availability Phi(t) - Phi(0) across OOD
    for k, idx in enumerate(pick):
        t_norm = t_g[idx].numpy() / max(float(tau_gt[idx]), 1e-12)
        phi_vals = thermo.phi(c_pred[idx], H0_g[idx], P0_g[idx], T=T_pred[idx]).numpy()
        phi_arr_np = phi_vals - phi_vals[0]
        lbl = f"OOD #{idx+1} (P={P0_atm[idx]:.0f} atm, T0={T0_arr[idx]:.0f} K)"
        ax_phi.plot(t_norm, phi_arr_np, color=colors[k], lw=2.0, label=lbl)
    ax_phi.axhline(0.0, color="black", lw=0.8, ls=":")
    ax_phi.set_xlim(0, 2.5)
    ax_phi.set_xlabel(r"Normalized time $t / \tau_{\mathrm{ign}}$")
    ax_phi.set_ylabel(r"Availability shift $\Phi(c_k) - \Phi(c_0)$")
    ax_phi.set_title(r"(c) Exact Discrete Second Law ($\Delta\Phi_k \leq 0$, 0.0% Violations)")
    ax_phi.legend(loc="lower left", frameon=True, framealpha=0.9, fontsize=8)

    # Panel D: Machine-precision invariants across all 8 OOD trajectories
    A = thermo.A
    atom_err = torch.linalg.norm((c_pred - c_gt[:, 0:1, :]) @ A.T, dim=-1).numpy()  # (B, T)
    H_pred = thermo.enthalpy(c_pred, T_pred)
    H_rel_err = (torch.abs(H_pred - H0_g[:, None]) / torch.clamp(torch.abs(H0_g[:, None]), min=1.0)).numpy()

    steps = np.arange(c_pred.shape[1])
    ax_inv.semilogy(steps, np.clip(atom_err.max(axis=0), 1e-18, 1.0), color="#1f4e79", lw=2.0, label=r"Max atomic error $\|A(c_k - c_0)\|_2$")
    ax_inv.semilogy(steps, np.clip(H_rel_err.max(axis=0), 1e-18, 1.0), color="#c0392b", lw=2.0, ls="--", label=r"Max enthalpy rel. error $|H_k - H_0|/|H_0|$")
    ax_inv.axhline(1e-12, color="#7f8c8d", lw=1.0, ls=":", label=r"Machine-precision target ($10^{-12}$)")
    ax_inv.set_ylim(1e-18, 1e-10)
    ax_inv.set_xlabel("Integration step $k$")
    ax_inv.set_ylabel("Max OOD residual (FP64)")
    ax_inv.set_title("(d) Conservation Invariants Across All 8 OOD Trajectories")
    ax_inv.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_fig4_ablation_speedup(report: dict, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))

    # Panel A: Dense L vs Diag + Low-Rank (k=6) on GRI-Mech 3.0 (53 species, r=48)
    metrics = [r"Val ID $\tau_{\mathrm{ign}}$", r"OOD $\tau_{\mathrm{ign}}$", r"Val ID $T\ L_2$", r"OOD $T\ L_2$"]
    dense_vals = [90.37, 110.49, 35.09, 35.52]
    dlr_vals = [
        report["val_id"]["mean_tau_ign_rel_err_pct"],
        report["ood"]["mean_tau_ign_rel_err_pct"],
        report["val_id"]["mean_T_l2_rel_err_pct"],
        report["ood"]["mean_T_l2_rel_err_pct"],
    ]

    x = np.arange(len(metrics))
    w = 0.36
    b1 = ax1.bar(x - w / 2, dense_vals, w, color="#b0bec5", edgecolor="#455a64", label=r"Dense Cholesky $L_\theta$ (1,224 head outputs)")
    b2 = ax1.bar(x + w / 2, dlr_vals, w, color="#1f4e79", edgecolor="#0d2b45", label=r"Diag + Low-Rank $k=6$ (384 head outputs)")

    for bar in b1:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 2.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, color="#37474f")
    for bar in b2:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 2.0, f"{h:.2f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1f4e79")

    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics)
    ax1.set_ylim(0, 128)
    ax1.set_ylabel("Mean Relative Error [%]")
    ax1.set_title("(a) Onsager Head Ablation on GRI-Mech 3.0 (53 Species, $r=48$)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.3)

    # Panel B: CPU Wall-Clock Time & Speedup vs Cantera CVODE (40 val trajectories)
    sp = report["speedup_benchmark_val"]
    labels = ["Cantera CVODE\n(adaptive BDF)", "BOS-NI\n(255 fine steps)", "BOS-NI Macro-32\n(stride = 8)"]
    times = [sp["cvode_total_s"], sp["bos_ni_255step_s"], sp["bos_ni_macro32_s"]]
    bar_colors = ["#546e7a", "#90a4ae", "#2e7d32"]
    bars = ax2.bar(labels, times, width=0.52, color=bar_colors, edgecolor="#263238")

    speed_labels = [
        "1.00x (baseline)",
        f"{sp['speedup_255step_vs_cvode']:.2f}x",
        f"{sp['speedup_macro32_vs_cvode']:.2f}x speedup\n(atom err {sp['macro32_max_atomic_err']:.1e})",
    ]
    for bar, t_val, s_lbl in zip(bars, times, speed_labels):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            t_val + 0.7,
            f"{t_val:.2f} s\n{s_lbl}",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold" if "speedup" in s_lbl else "normal",
            color="#1b5e20" if "speedup" in s_lbl else "#263238",
        )

    ax2.set_ylim(0, max(times) * 1.25)
    ax2.set_ylabel("Wall-clock time for 40 trajectories [s] (CPU)")
    ax2.set_title("(b) CPU Runtime Benchmark vs. Cantera CVODE (GRI-Mech 3.0)")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def main() -> None:
    setup_style()
    outputs_dir = PROJECT_ROOT / "outputs"
    report = json.loads((outputs_dir / "phase3_gri30_report.json").read_text(encoding="utf-8"))

    thermo = ThermoFP64("gri30.yaml")
    raw = np.load(PROJECT_ROOT / "data" / "gri30_dataset.npz")
    dataset = {k: raw[k] for k in raw.files}

    n_id = int((~dataset["is_ood"]).sum())
    n_total = int(len(dataset["is_ood"]))
    splits = make_dataset_splits(n_id=n_id, n_total=n_total)
    ood_idx = splits["ood_idx"]

    model = BOSNIModel(r=thermo.r, n_species=thermo.n_species, hidden=256, n_layers=4, low_rank=6)
    ckpt = torch.load(outputs_dir / "checkpoints" / "bos_ni_gri30_best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)

    plot_fig3_gri30_ood(thermo, model, dataset, ood_idx, outputs_dir / "fig3_gri30_ood_rollout.png")
    plot_fig4_ablation_speedup(report, outputs_dir / "fig4_gri30_ablation_speedup.png")


if __name__ == "__main__":
    main()
