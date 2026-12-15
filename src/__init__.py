"""BOS-NI Phase 1 & Phase 2: Thermodynamic-Variational Core and Models in FP64."""

from .thermo_fp64 import ThermoFP64
from .prox_solver import (
    BatchProxResult,
    ProxResult,
    ProxStepBatchFunction,
    ProxStepFunction,
    preconditioned_hessian_phi,
    prox_step,
    prox_step_batch,
    prox_step_z,
    qr_sqrt_c_nullspace,
    solve_prox_newton,
    solve_prox_newton_batch,
    stoichiometric_interior_z_init,
)

__all__ = [
    "ThermoFP64",
    "BatchProxResult",
    "ProxResult",
    "ProxStepBatchFunction",
    "ProxStepFunction",
    "preconditioned_hessian_phi",
    "prox_step",
    "prox_step_batch",
    "prox_step_z",
    "qr_sqrt_c_nullspace",
    "solve_prox_newton",
    "solve_prox_newton_batch",
    "stoichiometric_interior_z_init",
]
