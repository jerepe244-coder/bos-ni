"""Phase 3 training, evaluation, and CVODE speedup benchmark on gri30.yaml (53 species)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import cantera as ct
import numpy as np
import torch

torch.set_default_dtype(torch.float64)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_and_eval_phase2 import evaluate_rollout_metrics  # noqa: E402
from src.bos_ni_model import BOSNIModel, make_dataset_splits, rollout_bos_ni, train_bos_ni  # noqa: E402
from src.thermo_fp64 import ThermoFP64  # noqa: E402


def benchmark_cvode_vs_bos_ni(
    thermo: ThermoFP64,
    bos_model: BOSNIModel,
    dataset: dict,
    indices: np.ndarray,
) -> dict:
    """Compare sequential Cantera CVODE vs batched BOS-NI rollout on the same trajectories."""
    c_gt = torch.tensor(dataset["c"][indices], dtype=torch.float64)
    T_gt = torch.tensor(dataset["T"][indices], dtype=torch.float64)
    t_g = torch.tensor(dataset["t"][indices], dtype=torch.float64)
    H0_g = torch.tensor(dataset["H0"][indices], dtype=torch.float64)
    P0_g = torch.tensor(dataset["P0"][indices], dtype=torch.float64)
    P0_atm = dataset["P0_atm"][indices]
    T0_arr = dataset["T0"][indices]
    phi_arr = dataset["phi"][indices]
    n_traj = len(indices)

    # 1. Cantera CVODE sequential baseline (single pass on fixed time grid)
    t_cv0 = time.perf_counter()
    for i in range(n_traj):
        gas = ct.Solution("gri30.yaml")
        gas.TP = float(T0_arr[i]), float(P0_atm[i]) * float(ct.one_atm)
        gas.set_equivalence_ratio(float(phi_arr[i]), fuel="CH4:1.0", oxidizer="O2:1.0, N2:3.7274, AR:0.0446")
        r = ct.IdealGasConstPressureReactor(gas, clone=False)
        sim = ct.ReactorNet([r])
        sim.rtol = 1e-10
        sim.atol = 1e-16
        t_np = dataset["t"][indices[i]]
        for tk in t_np[1:]:
            sim.advance(float(tk))
    cvode_time_s = time.perf_counter() - t_cv0

    # 2. BOS-NI batched rollout (full 255 steps)
    bos_model.eval()
    with torch.no_grad():
        t_b0 = time.perf_counter()
        _ = rollout_bos_ni(bos_model, thermo, c_gt[:, 0], T_gt[:, 0], H0_g, P0_g, t_g, tol=1e-8)
        bos_time_255_s = time.perf_counter() - t_b0

    # 3. BOS-NI macro-stepping rollout (32 coarse steps, stride=8)
    macro_idx = list(range(0, t_g.shape[1], 8))
    if macro_idx[-1] != t_g.shape[1] - 1:
        macro_idx.append(t_g.shape[1] - 1)
    t_macro = t_g[:, macro_idx]
    with torch.no_grad():
        t_m0 = time.perf_counter()
        out_m = rollout_bos_ni(bos_model, thermo, c_gt[:, 0], T_gt[:, 0], H0_g, P0_g, t_macro, tol=1e-8)
        bos_time_macro_s = time.perf_counter() - t_m0

    A = thermo.A
    macro_atom_err = float(torch.linalg.norm((out_m["c"] - c_gt[:, 0:1, :]) @ A.T, dim=-1).max().item())
    macro_neg_pct = 100.0 * float((out_m["c"][:, 1:, :] <= 0.0).sum().item()) / float(out_m["c"][:, 1:, :].numel())

    return {
        "n_trajectories": int(n_traj),
        "cvode_total_s": float(cvode_time_s),
        "bos_ni_255step_s": float(bos_time_255_s),
        "speedup_255step_vs_cvode": float(cvode_time_s / max(bos_time_255_s, 1e-9)),
        "bos_ni_macro32_s": float(bos_time_macro_s),
        "speedup_macro32_vs_cvode": float(cvode_time_s / max(bos_time_macro_s, 1e-9)),
        "macro32_max_atomic_err": macro_atom_err,
        "macro32_neg_species_pct": macro_neg_pct,
    }


def main() -> None:
    thermo = ThermoFP64("gri30.yaml")
    data_path = PROJECT_ROOT / "data" / "gri30_dataset.npz"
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
    print(f"GRI-3.0 Splits: train={len(train_idx)}, val_id={len(val_idx)}, ood={len(ood_idx)}", flush=True)

    torch.manual_seed(42)
    bos_model = BOSNIModel(r=thermo.r, n_species=thermo.n_species, hidden=256, n_layers=4, low_rank=6)
    bos_ckpt = ckpt_dir / "bos_ni_gri30_best.pt"
    print("Training BOS-NI (Diag + Low-Rank k=6) on gri30.yaml (53 species, r=48)...", flush=True)
    train_stats = train_bos_ni(
        bos_model, thermo, dataset, train_idx, val_idx, str(bos_ckpt), seed=42,
        stage0_steps=3000, stage1_steps=40, stage2_steps=40,
    )
    print("BOS-NI GRI-3.0 train stats:", json.dumps(train_stats, indent=2), flush=True)

    def eval_split(indices: np.ndarray) -> dict:
        c_gt = torch.tensor(dataset["c"][indices], dtype=torch.float64)
        T_gt = torch.tensor(dataset["T"][indices], dtype=torch.float64)
        t_g = torch.tensor(dataset["t"][indices], dtype=torch.float64)
        H0_g = torch.tensor(dataset["H0"][indices], dtype=torch.float64)
        P0_g = torch.tensor(dataset["P0"][indices], dtype=torch.float64)
        tau_gt = dataset["tau_ign"][indices]
        with torch.no_grad():
            bos_out = rollout_bos_ni(bos_model, thermo, c_gt[:, 0], T_gt[:, 0], H0_g, P0_g, t_g, tol=1e-8)
        return evaluate_rollout_metrics(thermo, bos_out["c"], bos_out["T"], c_gt, T_gt, t_g, H0_g, P0_g, tau_gt)

    val_m = eval_split(val_idx)
    ood_m = eval_split(ood_idx)
    speed_val = benchmark_cvode_vs_bos_ni(thermo, bos_model, dataset, val_idx)

    report = {
        "mechanism": "gri30.yaml",
        "n_species": int(thermo.n_species),
        "r": int(thermo.r),
        "training": train_stats,
        "val_id": val_m,
        "ood": ood_m,
        "speedup_benchmark_val": speed_val,
    }
    report_path = outputs_dir / "phase3_gri30_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
