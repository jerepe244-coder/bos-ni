# BOS-NI: Bregman–Onsager Stoichiometric Neural Integrators for Stiff Chemical Kinetics

**Author:** Jeremías Peralta  
**Repository:** `bos-ni` (FP64 PyTorch + Cantera)

---

## Abstract
Neural surrogates for stiff chemical kinetics typically suffer from atomic mass drift, negative species concentrations, enthalpy violations, and instability under long-horizon or out-of-distribution (OOD) rollouts. We introduce **BOS-NI** (*Bregman–Onsager Stoichiometric Neural Integrator*), a variational neural integrator that parameterizes a state-dependent symmetric positive-definite (SPD) Onsager dissipation operator $P_\theta(c, T, P_0, \Delta t)$ inside a strictly convex stoichiometric proximal step over the atomic nullspace $\ker(A)$. To resolve the extreme ill-conditioning ($\kappa \sim 10^9$) caused by trace radicals near $10^{-14}\text{ kmol/kg}$, we derive an analytical `QR-sqrt(c)` coordinate transformation that collapses the Hessian condition number to $\mathcal{O}(1)$ and yields a 1-line Implicit Function Theorem (IFT) backward pass. On $H_2/\text{air}$ (`h2o2.yaml`, 233 trajectories), BOS-NI achieves $3.07\%$ in-distribution and $4.62\%$ pure-extrapolation OOD ignition delay ($\tau_{\text{ign}}$) error—outperforming a physics-informed autoencoder Neural ODE (`PI-AE-NODE`: $432.08\%$ ID, $203.07\%$ OOD)—while preserving atomic conservation to $5.68\times 10^{-17}$, enthalpy to $1.97\times 10^{-15}$, $0.0\%$ negative species, $0.0\%$ OOD Second Law violations, and $1.81\times 10^{-8}$ equilibrium accuracy at $10\times t_{\text{end}}$. On the 53-species `GRI-Mech 3.0` (`gri30.yaml`, $r = 48$), a Diagonal + Low-Rank ($k=6$) Onsager parameterization reduces $\tau_{\text{ign}}$ error from $90.37\%$ (dense Cholesky) to $3.24\%$ ID ($7.30\%$ OOD) and achieves a $1.30\times$ wall-clock speedup over Cantera CVODE on CPU via 32-step macro-integration with zero invariant violations.

---

## 1. Introduction
Stiff chemical reaction networks span time scales from nanoseconds (radical initiation) to milliseconds or seconds (thermal runaway and equilibrium). While classical implicit BDF solvers such as CVODE guarantee conservation and accuracy, they require small adaptive time steps across steep ignition fronts. Conversely, unconstrained or softly regularized neural ODEs violate stoichiometric conservation, produce non-physical negative concentrations, or diverge at $t \gg \tau_{\text{ign}}$.

BOS-NI resolves this trade-off by embedding thermodynamic structure directly into the discrete time-stepper: the neural network never predicts species derivatives directly, but instead predicts the **Onsager dissipation metric** $P_\theta \succ 0$ of a discrete JKO / Bregman proximal step.

---

## 2. Variational Bregman–Onsager Formulation
Let $c \in \mathbb{R}^{N_s}_{>0}$ denote specific moles ($c_i = Y_i / W_i$, $\text{kmol/kg}$) and $A \in \mathbb{R}^{N_e \times N_s}$ the atomic composition matrix with rank $d = \operatorname{rank}(A)$ and stoichiometric nullspace basis $N \in \mathbb{R}^{N_s \times r}$ ($r = N_s - d$, $AN = 0$, $N^\top N = I_r$). For adiabatic constant-pressure $(H_0, P_0)$ evolution, the dimensionless Helmholtz-like availability potential is:
$$\Phi(c; H_0, P_0) = \sum_{i=1}^{N_s} c_i \left( \frac{g_i^\circ(T(c))}{R T(c)} + \ln \frac{c_i}{c_{\text{tot}}} + \ln \frac{P_0}{P_{\text{ref}}} \right),$$
where $T(c)$ solves $\sum_i c_i h_i(T) = H_0$. Given $c_k$, BOS-NI advances $c_{k+1} = c_k + N z^*$ by solving:
$$z^* = \arg\min_{z \in \mathbb{R}^r:\, c_k + N z > 0} \Phi(c_k + N z; H_0, P_0) + \frac{1}{2\Delta t_k} z^\top P_\theta(c_k, T_k, P_0, \Delta t_k) z.$$

By strict convexity of $\Phi$ on $\ker(A)$ and $P_\theta \succ 0$, every step satisfies:
1. $A(c_{k+1} - c_k) = A N z^* = 0$ (exact atomic and mass conservation),
2. $c_{k+1} > 0$ (strict realizability via fraction-to-the-boundary damping $\tau = 0.995$),
3. $\Phi(c_{k+1}) \le \Phi(c_k) - \frac{1}{2\Delta t_k} {z^*}^\top P_\theta z^* \le \Phi(c_k)$ (discrete Second Law).

---

## 3. `QR-sqrt(c)` Preconditioning & Implicit Differentiation
Near $t = 0$, trace radicals ($c_i \sim 10^{-14}$) cause $\nabla_c^2 \Phi \sim \operatorname{diag}(1/c)$ to reach condition numbers $\kappa \sim 10^9$. We factor $A \operatorname{diag}(\sqrt{c})$ via complete Householder QR to obtain an orthonormal basis $U \in \mathbb{R}^{N_s \times r}$ of $\ker(A \operatorname{diag}(\sqrt{c}))$. Setting $\Delta c = \operatorname{diag}(\sqrt{c}) U \Delta w$ cancels $\operatorname{diag}(1/c)$ analytically into $I_r$:
$$H_{w,\Phi} = I_r - \frac{1}{c_{\text{tot}}} q_1 q_1^\top + \frac{1}{R T^2 C_p} q_h q_h^\top, \qquad q_1 = U^\top \sqrt{c},\; q_h = U^\top(\sqrt{c} \odot h(T)).$$
On `h2o2.yaml`, this collapses $\kappa$ from $1.18 \times 10^9$ to $[1.004, 1.023]$; on `gri30.yaml` ($53$ species), $\kappa = 1.000$.

For mechanisms where initial reactants span fewer species than elements (e.g., `CH4, O2, N2, AR` vs. $5$ elements in `gri30.yaml`), we initialize $z_0$ using a HiGHS linear program (`linprog`) to guarantee a strictly positive stoichiometric interior point. Differentiating the KKT stationarity condition yields an exact 1-line IFT backward pass through the converged Cholesky factor $L_w$ of $H_w = H_{w,\Phi} + \frac{1}{\Delta t} M^\top P_\theta M$ without unrolling Newton iterations.

---

## 4. Scalable Diagonal + Low-Rank Onsager Parameterization
For $N_s = 53$ ($r = 48$), a dense lower-triangular Cholesky head $L_\theta$ requires $r(r+1)/2 + r = 1,224$ outputs, leading to severe optimization stiffness ($90.37\%$ $\tau_{\text{ign}}$ error). We replace it with a **Diagonal + Low-Rank** SPD parameterization:
$$P_\theta = \operatorname{diag}(d_\theta^2) + U_\theta U_\theta^\top + 10^{-8} I_r, \qquad U_\theta \in \mathbb{R}^{r \times k}\; (k=6),$$
reducing the head to $384$ well-conditioned outputs and training Stage 0 directly against the secant residual $P_\theta v - u$ and linearized step error.

---

## 5. Experimental Results

### 5.1 Phase 1 Verification Gates (`h2o2.yaml`, FP64)
All 5 mathematical gates pass (`outputs/phase1_report.json`):
- **Gate 1 (NASA-7 & $T(c; H_0)$ vs. Cantera):** relative error $\le 7.83\times 10^{-16}$, $T$ residual $1.62\times 10^{-16}$.
- **Gate 2 ($\nabla \Phi, \nabla^2 \Phi$ vs. complex-step $\epsilon = 10^{-30}$):** gradient rel. err $2.80\times 10^{-16}$, Hessian rel. err $3.27\times 10^{-16}$.
- **Gate 3 (Preconditioning):** $\kappa(H_{\text{raw}}) \approx 1.18\times 10^9 \to \kappa(H_{\text{QR},\sqrt{c}}) \in [1.004, 1.023]$.
- **Gate 4 (Proximal & Equilibrium Invariants):** atomic $1.18\times 10^{-17}$, enthalpy $9.32\times 10^{-16}$, equilibrium $c_{\text{eq}}$ $1.10\times 10^{-14}$.
- **Gate 5 (IFT Gradient Check):** relative Frobenius error $2.69\times 10^{-9}$ vs. central finite differences.

### 5.2 Phase 2: $H_2/\text{Air}$ Ignition Duel (`h2o2.yaml`, 233 Trajectories)
Evaluated on 45 in-distribution validation trajectories and 8 strictly unseen OOD trajectories ($P_0 \in \{5, 20\}\text{ atm}$, $T_0 \in \{950, 1800\}\text{ K}$, $\phi \in \{0.5, 1.5\}$):
- **BOS-NI:** $3.07\%$ ID / $4.62\%$ OOD $\tau_{\text{ign}}$ error; $5.75\%$ ID / $8.47\%$ OOD $T$ $L_2$ error; atomic residual $\le 7.63\times 10^{-17}$; enthalpy rel. error $\le 3.59\times 10^{-15}$; $0.0\%$ negative species; $0.0\%$ OOD Second Law violations; $1.81\times 10^{-8}$ ($c$) / $4.58\times 10^{-9}$ ($T$) error at $10\times t_{\text{end}}$ equilibrium.
- **PI-AE-NODE:** $432.08\%$ ID / $203.07\%$ OOD $\tau_{\text{ign}}$ error; $0.029$ atomic error; $38.0\%$ enthalpy error; $25.0\%$ ($54.25\%$ at $10\times$) Second Law violations.

### 5.3 Phase 3: GRI-Mech 3.0 (`gri30.yaml`, 53 Species, $r = 48$)
Evaluated across 208 $\text{CH}_4/\text{air}$ trajectories ($160$ train / $40$ val / $8$ pure-extrapolation OOD):
- **Accuracy & Physics (`Diag + Low-Rank, k=6`):** $3.24\%$ ID / $7.30\%$ OOD $\tau_{\text{ign}}$ error; $8.01\%$ ID / $10.67\%$ OOD $T$ $L_2$ error; atomic error $1.45\times 10^{-16}$ (ID) / $1.11\times 10^{-16}$ (OOD); enthalpy error $4.02\times 10^{-15}$ (ID) / $1.92\times 10^{-15}$ (OOD); $0.0\%$ negative species; $0.0\%$ Second Law violations.
- **CPU Speedup vs. Cantera CVODE (40 trajectories):** Cantera CVODE takes $9.66\text{ s}$; BOS-NI with 32 coarse macro-steps (`stride=8`) completes in **$7.41\text{ s}$ ($1.30\times$ speedup on CPU)** with $7.28\times 10^{-17}$ atomic error and $0.0\%$ negative species.

---

## 6. Conclusion
BOS-NI demonstrates that embedding exact stoichiometric geometry and Bregman–Onsager variational structure inside an implicit neural step eliminates conservation drift and non-physical oscillations even on 53-species combustion mechanisms and under pure out-of-distribution extrapolation, while enabling coarse macro-stepping faster than CVODE on CPU.
