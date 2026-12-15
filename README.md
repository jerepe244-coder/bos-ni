# BOS-NI: Bregman–Onsager Stoichiometric Neural Integrator

**Exact-conservation, strictly positive, Second-Law-consistent neural integrator for stiff chemical kinetics in FP64.**

> 📄 **Preprint PDF (v1.0.0):** [Download from GitHub Releases](https://github.com/jerepe244-coder/bos-ni/releases/tag/v1.0.0) · **LaTeX Source:** [`paper/main.tex`](paper/main.tex)

BOS-NI learns a symmetric positive-definite (SPD) Onsager dissipation metric $P_\theta(c, T, P_0, \Delta t)$ inside a strictly convex stoichiometric proximal step on $\ker(A)$, solving the resulting implicit variational step via a `QR-sqrt(c)`-preconditioned damped Newton solver with 1-line Implicit Function Theorem (IFT) backpropagation.

Instead of soft physics penalties, BOS-NI enforces **hard physical invariants** by construction:
- **Atomic & Mass Conservation:** $A(c_k - c_0) = 0$ to machine precision ($\sim 10^{-16}$).
- **Adiabatic Isobaric Enthalpy:** $\sum_i c_i h_i(T_k) = H_0$ to $\sim 10^{-15}$ relative error.
- **Strict Positivity:** $c_k > 0$ (0.0% negative species across all steps and mechanisms).
- **Second Law & Exact Gibbs Equilibrium:** $\Phi(c_{k+1}) \le \Phi(c_k)$ and convergence to Cantera's exact HP equilibrium at $10\times t_{\text{end}}$.

---

## Key Verified Results

### 1. Condition-Number Collapse (`h2o2.yaml` & `gri30.yaml`)
Using the analytical `QR-sqrt(c)` coordinate change $\Delta c = \mathrm{diag}(\sqrt{c}) U \Delta w$ cancels the $\mathrm{diag}(1/c)$ singularity as trace radicals approach $10^{-14}\text{ kmol/kg}$:
- `h2o2.yaml` ($N_s=10, r=6$): $\kappa(H_{\text{raw}}) \approx 1.18\times 10^9 \longrightarrow \kappa(H_{\text{QR},\sqrt{c}}) \in [1.004, 1.023]$ (**$1.17 \times 10^9$× collapse**).
- `gri30.yaml` ($N_s=53, r=48$): $\kappa(H_{\text{QR},\sqrt{c}}) = 1.000$.

### 2. Phase 2: H₂/Air (`h2o2.yaml`, 233 Trajectories) vs. PI-AE-NODE
Pure-extrapolation OOD test ($`P_0 \in \{5, 20\}\text{ atm}`$, $`T_0 \in \{950, 1800\}\text{ K}`$, $`\phi \in \{0.5, 1.5\}`$):

| Metric | BOS-NI (Ours) | PI-AE-NODE (Soft Baseline) |
| :--- | :---: | :---: |
| **`val_id` $\tau_{\text{ign}}$ rel. error** | **3.07%** | 432.08% |
| **`val_id` $T$ $L_2$ rel. error** | **5.75%** | 30.84% |
| **`OOD` $\tau_{\text{ign}}$ rel. error** | **4.62%** | 203.07% |
| **`OOD` $T$ $L_2$ rel. error** | **8.47%** | 29.86% |
| **Max atomic residual (ID / OOD)** | **7.63e-17 / 5.68e-17** | 0.026 / 0.029 |
| **Max enthalpy rel. error (ID / OOD)** | **3.59e-15 / 1.97e-15** | 28.8% / 38.0% |
| **Second Law violations (OOD)** | **0.0%** | 25.0% |
| **10× post-equilibrium error (`c` / `T`, OOD)** | **1.81e-8 / 4.58e-9** | 45.2% / 59.8% (54.2% 2nd Law viol.) |

![Physical Invariants Duel](outputs/fig1_invariants_duel.png)
![OOD Ignition Rollout](outputs/fig2_ood_ignition_rollout.png)

### 3. Phase 3: Scaling to GRI-Mech 3.0 (`gri30.yaml`, 53 Species, $r = 48$)
Parameterizing $P_\theta = \mathrm{diag}(d_\theta^2) + U_\theta U_\theta^\top$ (`low_rank=6`, $378,896$ params) with secant supervision eliminates the $O(r^2)$ dense Cholesky bottleneck:

| Metric (`gri30.yaml`, 53 species) | Dense $L_\theta$ ($r=48$) | `Diag + Low-Rank (k=6)` |
| :--- | :---: | :---: |
| **`val_id` $\tau_{\text{ign}}$ / $T$ $L_2$ error** | 90.37% / 35.09% | **3.24%** / **8.01%** |
| **`OOD` $\tau_{\text{ign}}$ / $T$ $L_2$ error** | 110.49% / 35.52% | **7.30%** / **10.67%** |
| **Max atomic / enthalpy error (OOD)** | 1.01e-16 / 1.07e-15 | **1.11e-16 / 1.92e-15** |
| **Negative species / 2nd Law violations** | 0.0% / 0.0% | **0.0% / 0.0%** |
| **CPU Speedup vs. Cantera CVODE (40 trajs)** | 0.47× (255 steps) | **1.30× faster (7.41s vs 9.66s)** via 32 macro-steps |

---

## Repository Structure

```text
bos-ni/
├── src/
│   ├── thermo_fp64.py         # Differentiable & holomorphic NASA-7 FP64 thermodynamics
│   ├── prox_solver.py         # QR-sqrt(c) damped Newton proximal solver, LP init, 1-line IFT
│   ├── bos_ni_model.py        # BOS-NI Onsager operator (Dense L & Diag+Low-Rank), 3-stage trainer
│   └── baseline_piae_node.py  # Soft-constrained PI-AE-NODE baseline
├── scripts/
│   ├── verify_phase1.py       # 5 mandatory FP64 mathematical verification gates
│   ├── generate_h2o2_dataset.py
│   ├── train_and_eval_phase2.py
│   ├── generate_gri30_dataset.py
│   ├── train_and_eval_gri30.py
│   └── plot_phase3_figures.py
├── outputs/
│   ├── phase1_report.json
│   ├── phase2_report.json
│   ├── phase3_gri30_report.json
│   ├── fig1_invariants_duel.png
│   ├── fig2_ood_ignition_rollout.png
│   ├── fig3_gri30_ood_rollout.png
│   ├── fig4_gri30_ablation_speedup.png
│   └── checkpoints/
├── paper/
│   ├── main.tex               # arXiv-ready LaTeX preprint
│   ├── references.bib         # Verified BibTeX bibliography
│   └── figures/               # High-res 300 DPI figures (fig1-fig4)
└── PAPER_DRAFT.md             # Concise Markdown summary
```

### Phase 3 Figures (`GRI-Mech 3.0`, 53 Species)
![GRI-Mech 3.0 OOD Rollout](outputs/fig3_gri30_ood_rollout.png)
![GRI-Mech 3.0 Ablation and CPU Speedup](outputs/fig4_gri30_ablation_speedup.png)

---

## Quickstart & Reproduction

```bash
pip install -r requirements.txt

# 1. Verify FP64 thermodynamics, QR-sqrt(c) conditioning, and IFT gradients (5/5 gates)
python scripts/verify_phase1.py

# 2. Generate H2/air dataset (233 trajectories) and run Phase 2 duel vs. PI-AE-NODE
python scripts/generate_h2o2_dataset.py
python scripts/train_and_eval_phase2.py

# 3. Generate GRI-Mech 3.0 dataset (208 trajectories, 53 species) and run Phase 3 + CVODE benchmark
python scripts/generate_gri30_dataset.py
python scripts/train_and_eval_gri30.py
```

## License
MIT License — see [LICENSE](LICENSE).
