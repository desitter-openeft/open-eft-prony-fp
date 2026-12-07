"""
open_eft_prony_fp.py
====================

Open-source companion numerical solver for Paper 5 (v2.1) of the
Open-EFT Cosmology Series:

    "Covariant Non-Markovian Open Effective Field Theory in Quasi-de Sitter
    Spacetime: Standard Model Higgs Stability, Conformal Dark-Sector Portals,
    Exact First-Passage Solvers, and Analogue Quantum Simulators"
    [aiXiv:261204.000006 | https://aixiv.science/abs/aixiv.261204.000006]

Implements the three core numerical engines described in Sections 2 and 6:

1. 1D Overdamped Staggered-Grid Fokker-Planck Solver & Log-Space Pontryagin MFPT
   - Symmetric positive-semidefinite tridiagonal operator
     H_FP = Q^T diag(D_{i+1/2}) Q with exact zero mode psi_0 = exp(-U/2).
   - Supports both kinetic (isothermal, Gibbs-preserving: U = beta * V) and
     naive Ito (U = beta * V - ln Gamma) multiplicative friction Gamma(x).
   - Cross-checked against an overflow-safe log-sum-exp Pontryagin MFPT integral.

2. 3D Single-Prony Multiplicative Brinkman-Hermite Sparse Operator (Eq. 6.1)
   - Exact zero-spurious-drift spectral operator in a real trigonometric
     Fourier-collocation x Hermite-ladder (v, z) representation:
         L_tilde = sqrt(T_bg) (a_v Q_x^dag - a_v^dag Q_x)
                   + sqrt(c_0) g(x) (a_v a_z^dag - a_v^dag a_z)
                   - gamma_bg(x) N_v
                   - nu [N_z - (r_T - 1) (a_z^dag)^2]
   - Supports arbitrary smooth periodic 1D potentials V(x), field-dependent
     multiplicative couplings g(x), spatially varying background friction
     gamma_bg(x), bath memory time tau_m = 1/nu, and non-equilibrium
     noise-temperature ratio r_T = T_mem / T_bg.
   - Automatically exploits exact Z_2 phase-space parity (x, v, z) -> (-x, -v, -z)
     for symmetric potentials/couplings to halve matrix dimension, with seamless
     fallback to the full operator for asymmetric potentials.
   - Multi-mode Prony extension (M >= 2): For K(dt) = sum_{j=1}^M c_j exp(-nu_j |dt|),
     Eq. (6.1) generalizes directly by taking Kronecker sums over M auxiliary
     Hermite ladders (a_{z_j}, a_{z_j}^dag, N_{z_j}). For large grids
     (DoFs > 10^4), assemble L_tilde as a matrix-free scipy.sparse.linalg.LinearOperator
     using O(N_dof) tensor contractions (or compiled C++/Cython/Numba kernels)
     and solve via shift-invert Krylov/Arnoldi (eigs with iterative GMRES/BiCGSTAB
     inner solves) to avoid sparse-LU fill-in.

3. Section 2 Covariant 3x3 Lyapunov ODE Solver (Eq. 2.7 & Eq. 2.8)
   - Integrates the exact bath-dressed sub-horizon covariance matrix C(t) = <y_k y_k^dag>
     for y_k = (phi_k, v_k, Z_k)^T using an exact analytic Jacobian from deep
     sub-horizon p_i >> H to horizon crossing p = sigma * H, yielding the
     renormalized diffusion tensor D_eff(sigma; eta, tau_m, T), exact
     non-Markovian freeze-out momentum p_{fo,NM}, and warm-inflation Anti-Zeno
     effective barriers B_eff.

Explicit Defaults for Implicit Section 6 Benchmark Inputs
---------------------------------------------------------
Where Paper 5 (v2.1) leaves specific auxiliary benchmark parameters implicit,
the verification suite uses and documents the following physically consistent
defaults:
  - Table 5 (rows 1-2, 1D multiplicative friction): symmetric quartic double
    well V(x) = (x^2 - 1)^2 on x in [-2.2, 2.2] with Gamma(x) = 1 + 4x^2,
    B = 6.0, Nx = 200.
  - Section 6.2 3D convergence & Table 5 (rows 3-4, 3D KMS const./mult.):
    periodic double well V(x) = 4(1/2 - cos x)^2 with background friction
    gamma_bg = 1.0 (gamma_bg = 0.5 was checked and yields 3.62158e-4 rather
    than 4.05079e-4, so gamma_bg = 1.0 is retained as the clean documented
    baseline).
  - Table 5 (rows 7-8, Cold Switch (i)): V(x) = 4(1/2 - cos x)^2 with
    gamma_bg = gamma_mem = 3.0 (matching both published rates and slopes to
    all reported digits).

Opt-In Rescaled-z Basis (PR feature/rescaled-z-basis; Paper 5 v2.2 Remark 6.1):
  - Passing z_scale != 1.0 (or z_scale='auto' via recommend_z_scale) rescales
    the auxiliary Hermite basis width to T_basis = z_scale^2 * T_bg using the
    exact isospectral, Z_2-parity-preserving similarity transform L_tilde(alpha).
  - Default z_scale=1.0 is bit-for-bit identical to the v2.1.0 main baseline.

CLI Usage:
  python3 open_eft_prony_fp.py                   # Full 6-suite verification
  python3 open_eft_prony_fp.py --fast            # Quick smoke suite (< 10 s)
  python3 open_eft_prony_fp.py --test-rescaled-z # Rescaled-z stress suite

Dependencies: Python 3.9+, numpy, scipy (pure ASCII, zero external dependencies).
"""

from __future__ import annotations

import argparse
import time
from typing import Callable, Dict, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp
from scipy.linalg import eigvalsh_tridiagonal
from scipy.sparse.linalg import eigs

Func1D = Callable[[np.ndarray], np.ndarray]


# ---------------------------------------------------------------------------
# Standard benchmark potentials and helper analytics
# ---------------------------------------------------------------------------

def periodic_double_well_V(x: np.ndarray) -> np.ndarray:
    """Periodic double-well benchmark potential V(x) = 4 (1/2 - cos x)^2.

    Minima at x = +/- pi/3 (V = 0, omega_well = sqrt(6));
    barrier at x = 0 (Delta V = 1, omega_top = 2.0);
    outer barrier at x = +/- pi (V = 9).
    """
    return 4.0 * (0.5 - np.cos(x)) ** 2


def periodic_double_well_dV(x: np.ndarray) -> np.ndarray:
    """Derivative V'(x) = 8 (1/2 - cos x) sin x of the periodic double well."""
    return 8.0 * (0.5 - np.cos(x)) * np.sin(x)


def quartic_double_well_V(x: np.ndarray) -> np.ndarray:
    """Symmetric quartic double well V(x) = (x^2 - 1)^2 (Delta V = 1, x_min = +/-1)."""
    return (x ** 2 - 1.0) ** 2


def grote_hynes_rate(
    B: float,
    omega_well: float,
    omega_top: float,
    gamma_bg: float,
    gamma_mem: float,
    tau_m: float,
) -> float:
    """Analytic Grote-Hynes barrier-crossing rate for a single-Prony bath.

    Solves lambda_GH^2 + [gamma_bg + gamma_mem / (1 + tau_m * lambda_GH)] * lambda_GH
    - omega_top^2 = 0 for its unique positive root lambda_GH, returning
    Gamma_GH = (omega_well / (2 pi)) * (lambda_GH / omega_top) * exp(-B).
    """
    nu = 1.0 / tau_m
    c0 = gamma_mem * nu
    coeffs = [
        1.0,
        gamma_bg + nu,
        gamma_bg * nu + c0 - omega_top ** 2,
        -nu * (omega_top ** 2),
    ]
    roots = np.roots(coeffs)
    pos_real = [r.real for r in roots if abs(r.imag) < 1e-10 and r.real > 0.0]
    lam_gh = max(pos_real)
    return (omega_well / (2.0 * np.pi)) * (lam_gh / omega_top) * np.exp(-B)


# ---------------------------------------------------------------------------
# 1. 1D Overdamped Staggered-Grid Fokker-Planck & Log-Space Pontryagin MFPT
# ---------------------------------------------------------------------------

def solve_1d_overdamped_fp(
    V_func: Func1D,
    gamma_func: Func1D,
    beta: float,
    x_min: float = -2.2,
    x_max: float = 2.2,
    Nx: int = 200,
    convention: str = "kinetic",
    symmetric_double_well: bool = True,
) -> Dict[str, float]:
    """Solve the 1D overdamped Fokker-Planck eigenproblem with multiplicative friction.

    Discretizes the similarity-transformed symmetric operator
        H_FP = Q^T diag(D_{i+1/2}) Q
    on a uniform grid x_i in [x_min, x_max], where D(x) = [beta * Gamma(x)]^{-1},
    U(x) = beta * V(x) in the kinetic (isothermal, Gibbs-preserving) convention,
    and U(x) = beta * V(x) - ln Gamma(x) in the naive Ito convention.
    Using quarter-step differences dU_q = (U_{i+1} - U_i) / 4 in Q guarantees
    that psi_0(x_i) = exp(-U(x_i)/2) is an exact nullvector (Lambda_0 = 0 to
    machine precision).

    Also evaluates the exact log-space Pontryagin mean first-passage time (MFPT)
    from the left minimum to the central barrier (x = 0) as an independent check.
    """
    if convention not in ("kinetic", "ito"):
        raise ValueError(f"Unsupported convention '{convention}'; expected 'kinetic' or 'ito'.")

    x = np.linspace(x_min, x_max, Nx)
    dx = x[1] - x[0]
    V = np.asarray(V_func(x), dtype=float)
    Gamma = np.asarray(gamma_func(x), dtype=float)
    D = 1.0 / (beta * Gamma)

    U = beta * V if convention == "kinetic" else beta * V - np.log(Gamma)

    x_mid = 0.5 * (x[:-1] + x[1:])
    Gamma_mid = np.asarray(gamma_func(x_mid), dtype=float)
    D_mid = 1.0 / (beta * Gamma_mid)

    dU_q = 0.25 * (U[1:] - U[:-1])
    a_m = np.exp(-dU_q) / dx
    a_p = np.exp(+dU_q) / dx

    diag = np.zeros(Nx, dtype=float)
    diag[:-1] += D_mid * (a_m ** 2)
    diag[1:] += D_mid * (a_p ** 2)
    off = -D_mid * a_m * a_p  # equals -D_mid / dx^2

    evals = eigvalsh_tridiagonal(diag, off, select="i", select_range=(0, 1))
    lam0, lam1 = float(evals[0]), float(evals[1])
    gamma_fp = 0.5 * lam1 if symmetric_double_well else lam1

    # Independent log-space Pontryagin MFPT (left well minimum -> barrier at x ~ 0)
    idx_bar = int(np.argmin(np.abs(x)))
    idx_L = int(np.argmin(V[:idx_bar]))
    U_shift = U - np.min(U)
    f_in = np.exp(-U_shift)
    I_in = np.zeros(idx_bar + 1, dtype=float)
    I_in[1:] = np.cumsum(0.5 * (f_in[:idx_bar] + f_in[1 : idx_bar + 1]) * dx)

    log_I = np.log(np.maximum(I_in[idx_L : idx_bar + 1], 1e-300))
    log_term = U_shift[idx_L : idx_bar + 1] - np.log(D[idx_L : idx_bar + 1]) + log_I
    m_log = float(np.max(log_term))
    outer = np.exp(log_term - m_log)
    trapz_fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    T_mfpt = float(np.exp(m_log) * trapz_fn(outer, x[idx_L : idx_bar + 1]))
    gamma_mfpt = (0.5 / T_mfpt) if symmetric_double_well else (1.0 / T_mfpt)

    return {
        "lambda0": lam0,
        "lambda1": lam1,
        "gamma_fp": gamma_fp,
        "gamma_mfpt": gamma_mfpt,
        "mfpt_over_fp": gamma_mfpt / gamma_fp,
    }


# ---------------------------------------------------------------------------
# 2. 3D Single-Prony Multiplicative Brinkman-Hermite Operator (Eq. 6.1)
# ---------------------------------------------------------------------------

def _hermite_ladder(
    N: int,
) -> Tuple[sparse.csc_matrix, sparse.csc_matrix, sparse.csc_matrix, sparse.csc_matrix]:
    """Return (a, a^dag, N_op, I) sparse operators on an N-state Hermite ladder."""
    a = sparse.diags(np.sqrt(np.arange(1, N, dtype=float)), 1, shape=(N, N), format="csc")
    a_dag = a.T.tocsc()
    n_op = sparse.diags(np.arange(N, dtype=float), 0, shape=(N, N), format="csc")
    ident = sparse.eye(N, format="csc")
    return a, a_dag, n_op, ident


def _build_trig_spatial_ops(
    Nx: int,
    beta: float,
    dV_func: Func1D,
    g_func: Optional[Func1D] = None,
    gamma_bg: Union[float, Func1D] = 1.0,
    domain: Tuple[float, float] = (-np.pi, np.pi),
    drop_tol: float = 1e-13,
) -> Tuple[sparse.csc_matrix, sparse.csc_matrix, sparse.csc_matrix, np.ndarray]:
    """Build real-trigonometric spectral operators (Q_x, G, Gamma_bg, parity_x).

    Uses the orthogonal real Fourier basis {1/sqrt(Nx), sqrt(2/Nx) cos(m k x),
    sqrt(2/Nx) sin(m k x)} on a periodic domain of length L = x_max - x_min
    with odd Nx = 2M + 1. This is unitarily equivalent to real-space Fourier
    collocation while keeping all sparse operators strictly real and compact.
    """
    if Nx % 2 != 1 or Nx < 3:
        raise ValueError(f"Nx must be an odd integer >= 3 for symmetric Fourier basis; got {Nx}.")

    x_min, x_max = domain
    L_dom = x_max - x_min
    k0 = 2.0 * np.pi / L_dom
    M = (Nx - 1) // 2
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    x_shifted = x - 0.5 * (x_min + x_max)

    Bmat = np.zeros((Nx, Nx), dtype=float)
    Bmat[:, 0] = 1.0 / np.sqrt(Nx)
    for m in range(1, M + 1):
        Bmat[:, 2 * m - 1] = np.sqrt(2.0 / Nx) * np.cos(m * k0 * x_shifted)
        Bmat[:, 2 * m] = np.sqrt(2.0 / Nx) * np.sin(m * k0 * x_shifted)

    Dx_trig = np.zeros((Nx, Nx), dtype=float)
    for m in range(1, M + 1):
        Dx_trig[2 * m, 2 * m - 1] = -float(m) * k0
        Dx_trig[2 * m - 1, 2 * m] = float(m) * k0

    def to_trig_op(vals: np.ndarray) -> sparse.csc_matrix:
        op = (Bmat.T * vals) @ Bmat
        op[np.abs(op) < drop_tol] = 0.0
        return sparse.csc_matrix(op)

    Qx = (sparse.csc_matrix(Dx_trig) + to_trig_op(0.5 * beta * np.asarray(dV_func(x), dtype=float))).tocsc()
    G_op = sparse.eye(Nx, format="csc") if g_func is None else to_trig_op(np.asarray(g_func(x), dtype=float))
    if callable(gamma_bg):
        Gam_op = to_trig_op(np.asarray(gamma_bg(x), dtype=float))
    else:
        Gam_op = float(gamma_bg) * sparse.eye(Nx, format="csc")

    # Spatial parity (+1 for cos modes, -1 for sin modes)
    px = np.ones(Nx, dtype=int)
    px[2::2] = -1
    return Qx, G_op, Gam_op, px


def recommend_z_scale(
    gamma_bg: float,
    gamma_mem: float,
    tau_m: float,
    r_T: float,
    g_ref: float = 1.0,
    alpha_min: float = 0.25,
    alpha_max: float = 4.0,
) -> float:
    """Compute the optimal rescaled-z basis width alpha_opt = sqrt(T_basis / T_bg).

    Derived from the exact local linear (v, z) stationary Lyapunov balance
    (Paper 5 v2.2 Eq. 6.4):
        alpha_opt^2 = <z^2>_lin / (c_0 * T_bg)
                    = [g^2*gbg*gmem + r_T*(g^2*gmem*nu + gbg*(gbg + nu))]
                      / [g^2*gbg*gmem + g^2*gmem*nu + gbg*(gbg + nu)]
    Reduces identically to 1.0 at KMS equilibrium (r_T = 1) and is clamped to
    [alpha_min, alpha_max] for numerical safety in extreme r_T -> 0 limits.
    """
    if tau_m <= 0.0:
        raise ValueError(f"tau_m must be positive; got {tau_m}.")
    if r_T < 0.0:
        raise ValueError(f"r_T must be non-negative; got {r_T}.")
    if r_T == 1.0:
        return 1.0
    nu = 1.0 / float(tau_m)
    g2 = float(g_ref) ** 2
    gbg = float(gamma_bg)
    gmem = float(gamma_mem)
    num = g2 * gbg * gmem + float(r_T) * (g2 * gmem * nu + gbg * (gbg + nu))
    den = g2 * gbg * gmem + g2 * gmem * nu + gbg * (gbg + nu)
    if den <= 0.0:
        return 1.0
    alpha = float(np.sqrt(max(num / den, 0.0)))
    return float(np.clip(alpha, alpha_min, alpha_max))


def _resolve_z_scale(
    z_scale: Union[float, str],
    gamma_bg: Union[float, Func1D],
    gamma_mem: float,
    tau_m: float,
    r_T: float,
    g_func: Optional[Func1D],
    domain: Tuple[float, float],
) -> float:
    """Resolve numeric or 'auto' z_scale into a validated positive float."""
    if isinstance(z_scale, str):
        if z_scale.lower() != "auto":
            raise ValueError(f"Unsupported z_scale={z_scale!r}; expected positive float or 'auto'.")
        x_mid = np.array([0.5 * (domain[0] + domain[1])], dtype=float)
        gbg_ref = float(np.asarray(gamma_bg(x_mid), dtype=float)[0]) if callable(gamma_bg) else float(gamma_bg)
        g_ref = float(np.asarray(g_func(x_mid), dtype=float)[0]) if g_func is not None else 1.0
        return recommend_z_scale(gbg_ref, gamma_mem, tau_m, r_T, g_ref=g_ref)
    alpha = float(z_scale)
    if not np.isfinite(alpha) or alpha <= 0.0:
        raise ValueError(f"z_scale must be a positive finite float or 'auto'; got {z_scale!r}.")
    return alpha


def build_brinkman_hermite_prony_operator(
    Nx: int,
    Nv: int,
    Nz: int,
    B: float,
    gamma_bg: Union[float, Func1D],
    gamma_mem: float,
    tau_m: float,
    r_T: float = 1.0,
    dV_func: Func1D = periodic_double_well_dV,
    g_func: Optional[Func1D] = None,
    domain: Tuple[float, float] = (-np.pi, np.pi),
    z_scale: Union[float, str] = 1.0,
) -> Tuple[sparse.csc_matrix, np.ndarray]:
    """Assemble the exact 3D single-Prony multiplicative Brinkman-Hermite operator (Eq. 6.1).

    Parameters
    ----------
    Nx, Nv, Nz : int
        Spatial Fourier modes (odd Nx) and Hermite ladder truncations for v and z.
    B : float
        Inverse background temperature beta = 1 / T_bg (for Delta V = 1, B is barrier height).
    gamma_bg : float or callable
        Background Markovian friction gamma_bg(x).
    gamma_mem : float
        Static memory-bath friction gamma_mem = c_0 / nu (local friction is gamma_mem * g(x)^2).
    tau_m : float
        Exponential memory correlation time tau_m = 1 / nu > 0.
    r_T : float
        Noise-temperature ratio T_mem / T_bg (r_T = 1 enforces exact KMS equilibrium).
    dV_func : callable
        Derivative V'(x) of the 1D periodic metastable potential.
    g_func : callable or None
        Multiplicative coupling profile g(x) = f'(x); None corresponds to g(x) = 1.
    domain : tuple of float
        Periodic spatial interval (x_min, x_max), default (-pi, pi).
    z_scale : float or 'auto'
        Auxiliary Hermite basis width scaling alpha = sqrt(T_basis / T_bg).
        Default 1.0 recovers Eq. (6.1) identically; 'auto' calls
        recommend_z_scale(...) to suppress Hermite tail clipping under strong
        non-equilibrium detuning while preserving Z_2 phase-space parity.

    Returns
    -------
    L_tilde : scipy.sparse.csc_matrix
        Sparse (Nx*Nv*Nz, Nx*Nv*Nz) similarity-transformed Fokker-Planck operator.
    ptot : np.ndarray
        Total Z_2 phase-space parity vector (+1 even, -1 odd) in (x, v, z) ordering.

    Notes
    -----
    For M >= 2 Prony modes K(dt) = sum_{j=1}^M c_j exp(-nu_j |dt|), replace the
    single (a_z, a_z^dag, N_z) ladder with M Kronecker-summed ladders. When
    total DoFs exceed ~10^4, apply L_tilde matrix-free via tensor contractions
    inside a LinearOperator to avoid sparse-LU fill-in.
    """
    T_bg = 1.0 / B
    beta = B
    Qx, G_op, Gam_op, px = _build_trig_spatial_ops(
        Nx=Nx, beta=beta, dV_func=dV_func, g_func=g_func, gamma_bg=gamma_bg, domain=domain
    )
    Qx_dag = Qx.T.tocsc()

    av, av_dag, Nv_op, Iv = _hermite_ladder(Nv)
    az, az_dag, Nz_op, Iz = _hermite_ladder(Nz)
    Ix = sparse.eye(Nx, format="csc")

    nu = 1.0 / tau_m
    c0 = gamma_mem * nu
    alpha = _resolve_z_scale(z_scale, gamma_bg, gamma_mem, tau_m, r_T, g_func, domain)

    if alpha == 1.0:
        vz_coupling = np.sqrt(c0) * (
            sparse.kron(sparse.kron(G_op, av), az_dag)
            - sparse.kron(sparse.kron(G_op, av_dag), az)
        )
        sq_coeff = r_T - 1.0
    else:
        inv_alpha = 1.0 / alpha
        vz_coupling = np.sqrt(c0) * (
            inv_alpha * sparse.kron(sparse.kron(G_op, av), az_dag)
            - alpha * sparse.kron(sparse.kron(G_op, av_dag), az)
            + (inv_alpha - alpha) * sparse.kron(sparse.kron(G_op, av_dag), az_dag)
        )
        sq_coeff = r_T / (alpha * alpha) - 1.0

    L_tilde = (
        np.sqrt(T_bg) * (
            sparse.kron(sparse.kron(Qx_dag, av), Iz)
            - sparse.kron(sparse.kron(Qx, av_dag), Iz)
        )
        + vz_coupling
        - sparse.kron(sparse.kron(Gam_op, Nv_op), Iz)
        - nu * sparse.kron(sparse.kron(Ix, Iv), Nz_op - sq_coeff * (az_dag @ az_dag))
    ).tocsc()

    pv = np.where(np.arange(Nv) % 2 == 0, 1, -1)
    pz = np.where(np.arange(Nz) % 2 == 0, 1, -1)
    ptot = np.kron(np.kron(px, pv), pz)
    return L_tilde, ptot


def solve_3d_prony_escape_rate(
    Nx: int,
    Nv: int,
    Nz: int,
    B: float,
    gamma_bg: Union[float, Func1D],
    gamma_mem: float,
    tau_m: float,
    r_T: float = 1.0,
    dV_func: Func1D = periodic_double_well_dV,
    g_func: Optional[Func1D] = None,
    domain: Tuple[float, float] = (-np.pi, np.pi),
    symmetric_double_well: bool = True,
    compute_lambda0: bool = True,
    sigma_shift: float = 1e-8,
    tol: float = 1e-9,
    z_scale: Union[float, str] = 1.0,
) -> Dict[str, float]:
    """Compute the lowest eigenvalues and escape rate of the 3D Prony operator.

    Automatically detects exact Z_2 phase-space parity symmetry: when the even
    and odd parity blocks decouple to < 1e-12, solves the odd sector (lowest
    relaxation mode Lambda_1) and, optionally, the even sector (stationary mode
    Lambda_0) independently for a ~2x-4x speedup. For asymmetric potentials or
    couplings, seamlessly falls back to the full operator.
    """
    alpha = _resolve_z_scale(z_scale, gamma_bg, gamma_mem, tau_m, r_T, g_func, domain)
    L_tilde, ptot = build_brinkman_hermite_prony_operator(
        Nx=Nx,
        Nv=Nv,
        Nz=Nz,
        B=B,
        gamma_bg=gamma_bg,
        gamma_mem=gamma_mem,
        tau_m=tau_m,
        r_T=r_T,
        dV_func=dV_func,
        g_func=g_func,
        domain=domain,
        z_scale=alpha,
    )

    # O(nnz) exact Z_2 parity check via COO row/col parity comparison
    L_coo = L_tilde.tocoo()
    mask_diff = ptot[L_coo.row] != ptot[L_coo.col]
    off_norm = float(np.max(np.abs(L_coo.data[mask_diff]))) if np.any(mask_diff) else 0.0

    if off_norm < 1e-12:
        odd_idx = np.where(ptot == -1)[0]
        L_odd = L_tilde[odd_idx, :][:, odd_idx].tocsc()
        v0_odd = np.ones(L_odd.shape[0], dtype=float)
        lam1 = float(
            eigs(
                L_odd, k=1, sigma=sigma_shift, which="LM", ncv=6, v0=v0_odd,
                return_eigenvectors=False, tol=tol
            )[0].real
        )
        lam0 = 0.0
        if compute_lambda0:
            even_idx = np.where(ptot == 1)[0]
            L_even = L_tilde[even_idx, :][:, even_idx].tocsc()
            v0_even = np.ones(L_even.shape[0], dtype=float)
            lam0 = float(
                eigs(
                    L_even, k=1, sigma=sigma_shift, which="LM", ncv=6, v0=v0_even,
                    return_eigenvectors=False, tol=tol
                )[0].real
            )
    else:
        v0_full = np.ones(L_tilde.shape[0], dtype=float)
        vals = eigs(
            L_tilde, k=2, sigma=sigma_shift, which="LM", ncv=8, v0=v0_full,
            return_eigenvectors=False, tol=tol
        )
        vals_sorted = np.sort(vals.real)[::-1]
        lam0, lam1 = float(vals_sorted[0]), float(vals_sorted[1])

    gamma_esc = -0.5 * lam1 if symmetric_double_well else -lam1
    return {
        "dofs": int(Nx * Nv * Nz),
        "lambda0": lam0,
        "lambda1": lam1,
        "gamma_esc": gamma_esc,
        "parity_decoupled": bool(off_norm < 1e-12),
        "parity_off_norm": off_norm,
        "z_scale": alpha,
    }


# ---------------------------------------------------------------------------
# 3. Section 2 Covariant 3x3 Lyapunov ODE Solver (Eq. 2.7 & Eq. 2.8)
# ---------------------------------------------------------------------------

def nonmarkovian_freezeout_momentum(eta: float, tau_m: float, H: float = 1.0) -> float:
    """Exact non-Markovian freeze-out momentum p_{fo,NM} (Eq. 2.8)."""
    p_fo_nm_sq = (3.0 * eta * H) / (1.0 + np.sqrt(1.0 + 6.0 * eta * H * (tau_m ** 2)))
    return float(np.sqrt(p_fo_nm_sq))


def solve_covariant_lyapunov_diffusion(
    eta: float,
    tau_m: float,
    T: float,
    H: float = 1.0,
    m: float = 0.0,
    sigma: float = 0.05,
    p_i: float = 80.0,
    bd_init: str = "adiabatic",
    rtol: float = 1e-7,
    atol: float = 1e-12,
) -> Dict[str, float]:
    """Integrate the exact 3x3 covariant Lyapunov ODE (Eq. 2.7) to horizon crossing.

    Evolves the bath-dressed sub-horizon covariance matrix C(t) = <y_k y_k^dag>
    for y_k = (phi_k, v_k, Z_k)^T from deep sub-horizon p(t_i) = p_i to
    p(t_f) = sigma * H, using adaptive stiff/non-stiff LSODA integration (with exact analytic Jacobian option),
    and separates the damped Bunch-Davies vacuum contribution D_BD from the
    bath-noise-driven thermal contribution D_th.
    """
    k = p_i * H
    t_f = float(np.log(p_i / sigma) / H)
    nu = (1.0 / tau_m) if (tau_m > 0.0 and eta > 0.0) else 0.0
    c = eta * nu
    nu_eff = (nu + 1.5 * H) if c > 0.0 else 0.0
    m2 = m * m
    three_H = 3.0 * H

    # 3x3 homogeneous Bunch-Davies dressed mode (real/imag decoupled in real 3-vector A(t))
    if bd_init == "exact_free":
        u0 = (H / np.sqrt(2.0 * (k ** 3))) * (1.0 - 1j * p_i)
        v0 = -(k ** 2) / np.sqrt(2.0 * (k ** 3)) + 0.0j
        Z0 = (c * v0 / (nu_eff - 1j * k)) if c > 0.0 else 0.0j
    elif bd_init == "adiabatic":
        u0 = 1.0 / np.sqrt(2.0 * k) + 0.0j
        v0 = (-H - 1j * k) * u0
        Z0 = (c * v0 / (nu_eff - 1j * k)) if c > 0.0 else 0.0j
    else:
        raise ValueError(f"Unknown bd_init='{bd_init}'.")

    # Solve real and imaginary parts as a 6-vector with exact block-diagonal 6x6 Jacobian
    def rhs_mode(t: float, y: np.ndarray) -> np.ndarray:
        p = k * np.exp(-H * t)
        w2 = p * p + m2
        return np.array([
            y[1],
            -w2 * y[0] - three_H * y[1] - y[2],
            c * y[1] - nu_eff * y[2],
            y[4],
            -w2 * y[3] - three_H * y[4] - y[5],
            c * y[4] - nu_eff * y[5],
        ])

    J_mode = np.zeros((6, 6), dtype=float)
    J_mode[0, 1] = 1.0
    J_mode[1, 1] = -three_H
    J_mode[1, 2] = -1.0
    J_mode[2, 1] = c
    J_mode[2, 2] = -nu_eff
    J_mode[3, 4] = 1.0
    J_mode[4, 4] = -three_H
    J_mode[4, 5] = -1.0
    J_mode[5, 4] = c
    J_mode[5, 5] = -nu_eff

    def jac_mode(t: float, y: np.ndarray) -> np.ndarray:
        p = k * np.exp(-H * t)
        w2 = -(p * p + m2)
        J_mode[1, 0] = w2
        J_mode[4, 3] = w2
        return J_mode

    y0_bd = np.array([u0.real, v0.real, Z0.real, u0.imag, v0.imag, Z0.imag], dtype=float)
    sol_bd = solve_ivp(
        rhs_mode, (0.0, t_f), y0_bd, method="LSODA", jac=jac_mode, rtol=rtol, atol=atol
    )
    yf = sol_bd.y[:, -1]
    uf, vf = yf[0] + 1j * yf[3], yf[1] + 1j * yf[4]
    pref = H * (k ** 3) / (2.0 * np.pi ** 2)
    D_bd_pp = float(pref * (abs(uf) ** 2))
    D_bd_ppi = float(pref * np.real(uf * np.conj(vf)))
    D_bd_pipi = float(pref * (abs(vf) ** 2))

    # Thermal noise-driven 3x3 Lyapunov ODE: y = [C00, C01, C02, C11, C12, C22]
    if eta > 0.0 and T > 0.0 and c > 0.0:
        q_coeff = 2.0 * c * nu * T
        J_lyap = np.array([
            [0.0, 2.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, -three_H, -1.0, 1.0, 0.0, 0.0],
            [0.0, c, -nu_eff, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, -2.0 * three_H, -2.0, 0.0],
            [0.0, 0.0, 0.0, c, -(three_H + nu_eff), -1.0],
            [0.0, 0.0, 0.0, 0.0, 2.0 * c, -2.0 * nu_eff],
        ], dtype=float)

        def rhs_lyap(t: float, y: np.ndarray) -> np.ndarray:
            e_mHt = np.exp(-H * t)
            p = k * e_mHt
            w2 = p * p + m2
            return np.array([
                2.0 * y[1],
                -w2 * y[0] - three_H * y[1] - y[2] + y[3],
                c * y[1] - nu_eff * y[2] + y[4],
                -2.0 * w2 * y[1] - 2.0 * three_H * y[3] - 2.0 * y[4],
                -w2 * y[2] + c * y[3] - (three_H + nu_eff) * y[4] - y[5],
                2.0 * c * y[4] - 2.0 * nu_eff * y[5] + q_coeff * (e_mHt ** 3),
            ])

        def jac_lyap(t: float, y: np.ndarray) -> np.ndarray:
            p = k * np.exp(-H * t)
            w2 = p * p + m2
            J_lyap[1, 0] = -w2
            J_lyap[3, 1] = -2.0 * w2
            J_lyap[4, 2] = -w2
            return J_lyap

        # Deep sub-horizon thermal equilibrium initialization (a_i = 1)
        y0_th = np.array([T / (k * k + m2), 0.0, 0.0, T, 0.0, c * T], dtype=float)
        sol_th = solve_ivp(
            rhs_lyap, (0.0, t_f), y0_th, method="LSODA", jac=jac_lyap, rtol=rtol, atol=atol
        )
        C_th = sol_th.y[:, -1]
        D_th_pp = float(pref * C_th[0])
        D_th_ppi = float(pref * C_th[1])
        D_th_pipi = float(pref * C_th[3])
    else:
        D_th_pp = D_th_ppi = D_th_pipi = 0.0

    D_eff_pp = D_bd_pp + D_th_pp
    D_eff_ppi = D_bd_ppi + D_th_ppi
    D_eff_pipi = D_bd_pipi + D_th_pipi

    D_GH_pp = (H ** 3 / (4.0 * np.pi ** 2)) * (1.0 + sigma ** 2)
    D_GH_ppi = -(H ** 3 / (4.0 * np.pi ** 2)) * (sigma ** 2) * H
    D_GH_pipi = (H ** 3 / (4.0 * np.pi ** 2)) * (sigma ** 4) * (H ** 2)

    P_GH = H ** 2 / (4.0 * np.pi ** 2)
    P_GM = (T * np.sqrt(eta * H) / (4.0 * np.pi ** 1.5)) if (eta > 0.0 and T > 0.0) else np.nan

    return {
        "p_fo_nm": nonmarkovian_freezeout_momentum(eta, tau_m, H) if eta > 0.0 else 0.0,
        "P_BD_over_P_GH": (D_bd_pp / H) / P_GH,
        "P_th_over_P_GM": ((D_th_pp / H) / P_GM) if (eta > 0.0 and T > 0.0) else 0.0,
        "D_eff_pp_over_D_GH": D_eff_pp / D_GH_pp,
        "D_eff_ppi_over_D_GH": D_eff_ppi / D_GH_ppi,
        "D_eff_pipi_over_D_GH": D_eff_pipi / D_GH_pipi,
        "D_eff_ppi_over_pp": D_eff_ppi / D_eff_pp,
        "D_eff_pp": D_eff_pp,
        "D_eff_ppi": D_eff_ppi,
        "D_eff_pipi": D_eff_pipi,
    }


def compute_warm_antizeno_barrier(
    B_HM: float,
    eta: float,
    tau_m: float,
    T: float,
    H: float = 1.0,
    sigma: float = 0.05,
    p_i: float = 80.0,
) -> Dict[str, float]:
    """Compute the warm-inflation Anti-Zeno effective barrier B_eff = B_HM / (D_eff/D_GH)."""
    res = solve_covariant_lyapunov_diffusion(eta=eta, tau_m=tau_m, T=T, H=H, sigma=sigma, p_i=p_i)
    ratio = res["D_eff_pp_over_D_GH"]
    B_eff = B_HM / ratio
    return {
        "D_eff_over_D_GH": ratio,
        "B_eff": B_eff,
        "exp_barrier_boost": float(np.exp(B_HM - B_eff)),
    }


# ---------------------------------------------------------------------------
# Verification Benchmark Runner (Paper 5 v2.1)
# ---------------------------------------------------------------------------

def run_verification_suite() -> None:
    """Execute the full Paper 5 (v2.1) verification suite (Tables 2, 5, 7 & Sec. 6.2)."""
    t_start = time.perf_counter()
    print("=" * 88)
    print("open_eft_prony_fp.py -- Paper 5 (v2.1) Verification Benchmark Suite")
    print("=" * 88)

    # ------------------------------------------------------------------
    # PART A: Section 2 Covariant 3x3 Lyapunov ODE (Table 2 & Appendix A)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    print("\n[1] Section 2 Free-Field Recovery (eta=0, sigma=0.05, p_i=80H) [Appendix A]:")
    ff_exact = solve_covariant_lyapunov_diffusion(
        eta=0.0, tau_m=1.0, T=0.0, H=1.0, sigma=0.05, p_i=80.0, bd_init="exact_free"
    )
    ff_adiab = solve_covariant_lyapunov_diffusion(
        eta=0.0, tau_m=1.0, T=0.0, H=1.0, sigma=0.05, p_i=80.0, bd_init="adiabatic"
    )
    print(
        f"    exact_free BD : D_pp/D_GH={ff_exact['D_eff_pp_over_D_GH']:.6f}, "
        f"D_ppi/D_GH={ff_exact['D_eff_ppi_over_D_GH']:.6f}, "
        f"D_pipi/D_GH={ff_exact['D_eff_pipi_over_D_GH']:.6f}"
    )
    print(
        f"    adiabatic WKB : D_pp/D_GH={ff_adiab['D_eff_pp_over_D_GH']:.6f}, "
        f"D_ppi/D_GH={ff_adiab['D_eff_ppi_over_D_GH']:.6f}, "
        f"D_pipi/D_GH={ff_adiab['D_eff_pipi_over_D_GH']:.6f}"
    )
    assert abs(ff_exact["D_eff_pp_over_D_GH"] - 1.0) < 1e-4

    print("\n[2] Table 2 (tab:lyapunov_crossover) + Table 5 Warm Anti-Zeno B_eff (B_HM=8):")
    print(
        f"    {'tau_m H':>7} | {'p_fo,NM':>7} | {'P_BD/P_GH':>9} (paper)  | "
        f"{'P_th/P_GM':>9} (paper)  | {'D_eff/D_GH':>10} (paper) | {'B_eff(8)':>8}"
    )
    paper_t2 = {
        0.005: (5.475, 0.00000, 0.98029, 77.510),
        0.020: (5.445, 0.00000, 0.97486, 77.081),
        0.050: (5.295, 0.00000, 0.96415, 76.235),
        0.100: (4.915, 0.00000, 0.94676, 74.860),
        0.250: (3.915, 0.00000, 0.89823, 71.022),
        0.500: (3.023, 0.00003, 0.82870, 65.524),
        1.000: (2.236, 0.00087, 0.72172, 57.067),
        2.000: (1.618, 0.01116, 0.58160, 45.998),
        5.000: (1.037, 0.10238, 0.37909, 30.077),
    }
    for tm, (p_pfo, p_bd, p_th, p_deff) in paper_t2.items():
        r = solve_covariant_lyapunov_diffusion(eta=20.0, tau_m=tm, T=10.0, H=1.0, sigma=0.05, p_i=80.0)
        b_eff = 8.0 / r["D_eff_pp_over_D_GH"]
        print(
            f"    {tm:7.3f} | {r['p_fo_nm']:7.3f} | {r['P_BD_over_P_GH']:9.5f} ({p_bd:.5f}) | "
            f"{r['P_th_over_P_GM']:9.5f} ({p_th:.5f}) | "
            f"{r['D_eff_pp_over_D_GH']:10.3f} ({p_deff:6.3f}) | {b_eff:8.4f}"
        )
        assert abs(r["p_fo_nm"] - p_pfo) < 1e-3
        assert abs(r["P_th_over_P_GM"] - p_th) < 3e-4
        assert abs(r["D_eff_pp_over_D_GH"] - p_deff) / p_deff < 1e-3
    print(f"    (Table 5 targets: B_eff=0.1032 at tau_m H=0.005, 0.2660 at tau_m H=5.0) [{time.perf_counter()-t0:.2f}s]")

    # ------------------------------------------------------------------
    # PART B: 1D Staggered-Grid Multiplicative Friction (Table 5 rows 1-2)
    # ------------------------------------------------------------------
    t1 = time.perf_counter()
    print("\n[3] 1D Overdamped Multiplicative Friction [Table 5 rows 1-2]:")
    print("    Explicit default: quartic double well V(x) = (x^2 - 1)^2, x in [-2.2, 2.2],")
    print("                      Gamma(x) = 1 + 4x^2, B = 6.0, Nx = 200.")
    eta_1d = lambda x: 1.0 + 4.0 * (x ** 2)
    r_kin = solve_1d_overdamped_fp(quartic_double_well_V, eta_1d, beta=6.0, Nx=200, convention="kinetic")
    r_ito = solve_1d_overdamped_fp(quartic_double_well_V, eta_1d, beta=6.0, Nx=200, convention="ito")
    ratio_kin_ito = r_kin["gamma_fp"] / r_ito["gamma_fp"]
    print(
        f"    1D Kinetic : Gamma_FP={r_kin['gamma_fp']:.4e} (paper 1.7325e-03), "
        f"MFPT/FP={r_kin['mfpt_over_fp']:.4f}, Lambda_0={r_kin['lambda0']:+.2e}"
    )
    print(
        f"    1D NaiveIto: Gamma_FP={r_ito['gamma_fp']:.4e} (paper 4.3078e-04), "
        f"MFPT/FP={r_ito['mfpt_over_fp']:.4f}, Lambda_0={r_ito['lambda0']:+.2e}"
    )
    print(f"    Spurious naive-Ito suppression ratio = {ratio_kin_ito:.2f}x (paper ~4.0x) [{time.perf_counter()-t1:.2f}s]")
    assert abs(r_kin["lambda0"]) < 1e-12 and abs(r_ito["lambda0"]) < 1e-12
    assert 3.8 < ratio_kin_ito < 4.2

    # ------------------------------------------------------------------
    # PART C: Sec. 6.2 3D Convergence & Table 5 3D KMS / Cold Switch
    # ------------------------------------------------------------------
    t2 = time.perf_counter()
    print("\n[4] Section 6.2 3D Grid Convergence (B=6.0, gamma_mem=5.0, tau_m=0.50):")
    print("    Explicit default: V(x) = 4(1/2 - cos x)^2, gamma_bg = 1.0 (paper gamma_bg implicit;")
    print("                      gamma_bg = 0.5 checked -> 3.62158e-4 != 4.05079e-4).")
    conv_rates = []
    for grid in [(25, 8, 7), (31, 9, 8), (37, 10, 9)]:
        check_l0 = (grid == (37, 10, 9))
        res = solve_3d_prony_escape_rate(
            *grid, B=6.0, gamma_bg=1.0, gamma_mem=5.0, tau_m=0.50, r_T=1.0, compute_lambda0=check_l0
        )
        conv_rates.append(res["gamma_esc"])
        l0_str = f"{abs(res['lambda0']):.2e}" if check_l0 else "(checked on finest)"
        print(
            f"    grid={str(grid):12s} (DoFs={res['dofs']:4d}): "
            f"Gamma_esc={res['gamma_esc']:.5e}, |Lambda_0|={l0_str}"
        )
        if check_l0:
            assert abs(res["lambda0"]) < 1e-12
    final_shift_pct = abs(conv_rates[-1] - conv_rates[-2]) / conv_rates[-1] * 100.0
    print(f"    Final grid-refinement shift = {final_shift_pct:.4f}% (< 0.01% target) [{time.perf_counter()-t2:.2f}s]")
    assert final_shift_pct < 0.01

    t3 = time.perf_counter()
    print("\n[5] Table 5 3D KMS Invariance (gamma_bg=1.0 default) & Cold Switch (gamma_bg=gamma_mem=3.0):")
    g_mult = lambda x: 1.0 + 0.5 * np.cos(x)
    r6_kc = solve_3d_prony_escape_rate(31, 9, 8, B=6.0, gamma_bg=1.0, gamma_mem=5.0, tau_m=0.25, r_T=1.0)
    r4_kc = solve_3d_prony_escape_rate(
        31, 9, 8, B=4.0, gamma_bg=1.0, gamma_mem=5.0, tau_m=0.25, r_T=1.0, compute_lambda0=False
    )
    slope_kc = -0.5 * np.log(r6_kc["gamma_esc"] / r4_kc["gamma_esc"])
    gh_kc = grote_hynes_rate(6.0, np.sqrt(6.0), 2.0, gamma_bg=1.0, gamma_mem=5.0, tau_m=0.25)
    print(
        f"    3D KMS const (g=1)           : Gamma_esc={r6_kc['gamma_esc']:.4e}, "
        f"dB_eff/dB={slope_kc:.4f}, FP/GH={r6_kc['gamma_esc']/gh_kc:.3f}, L0={r6_kc['lambda0']:+.1e}"
    )

    r6_km = solve_3d_prony_escape_rate(
        31, 9, 8, B=6.0, gamma_bg=1.0, gamma_mem=5.0, tau_m=0.25, r_T=1.0, g_func=g_mult
    )
    r4_km = solve_3d_prony_escape_rate(
        31, 9, 8, B=4.0, gamma_bg=1.0, gamma_mem=5.0, tau_m=0.25, r_T=1.0, g_func=g_mult, compute_lambda0=False
    )
    slope_km = -0.5 * np.log(r6_km["gamma_esc"] / r4_km["gamma_esc"])
    gh_km = grote_hynes_rate(6.0, np.sqrt(6.0), 2.0, gamma_bg=1.0, gamma_mem=5.0 * (1.5 ** 2), tau_m=0.25)
    print(
        f"    3D KMS mult (g=1+0.5 cos x)  : Gamma_esc={r6_km['gamma_esc']:.4e}, "
        f"dB_eff/dB={slope_km:.4f}, FP/GH={r6_km['gamma_esc']/gh_km:.3f}, L0={r6_km['lambda0']:+.1e}"
    )
    assert abs(r6_kc["lambda0"]) < 1e-12 and abs(r6_km["lambda0"]) < 1e-12
    assert 0.95 < slope_kc < 1.05 and 0.95 < slope_km < 1.05

    paper_cold_t5 = {1.0: (3.5474e-6, 1.7477), 4.0: (5.6295e-5, 1.3385)}
    for tm, (p_rate, p_slope) in paper_cold_t5.items():
        r6_c = solve_3d_prony_escape_rate(
            33, 10, 10, B=6.0, gamma_bg=3.0, gamma_mem=3.0, tau_m=tm, r_T=0.0, compute_lambda0=False
        )
        r4_c = solve_3d_prony_escape_rate(
            33, 10, 10, B=4.0, gamma_bg=3.0, gamma_mem=3.0, tau_m=tm, r_T=0.0, compute_lambda0=False
        )
        sl_c = -0.5 * np.log(r6_c["gamma_esc"] / r4_c["gamma_esc"])
        print(
            f"    Cold Switch (i) (tau_m={tm:3.1f})  : Gamma_esc={r6_c['gamma_esc']:.4e} "
            f"(paper {p_rate:.4e}), dB_eff/dB={sl_c:.4f} (paper {p_slope:.4f})"
        )
        assert abs(r6_c["gamma_esc"] - p_rate) / p_rate < 1e-3
        assert abs(sl_c - p_slope) < 5e-4
    print(f"    [{time.perf_counter()-t3:.2f}s]")

    # ------------------------------------------------------------------
    # PART D: Table 7 Tabletop Crossovers (tab:lab_crossovers)
    # ------------------------------------------------------------------
    t4 = time.perf_counter()
    print("\n[6] Table 7 (tab:lab_crossovers): (Nx=27, Nv=9, Nz=12), gamma_bg=gamma_mem=3.0, B=4->6:")
    cache: Dict[Tuple[float, float, float], float] = {}

    def rate_t7(tw: float, r_T: float, B: float) -> float:
        key = (tw, r_T, B)
        if key not in cache:
            res = solve_3d_prony_escape_rate(
                27, 9, 12, B=B, gamma_bg=3.0, gamma_mem=3.0, tau_m=tw / 2.0, r_T=r_T, compute_lambda0=False
            )
            cache[key] = res["gamma_esc"]
        return cache[key]

    print(f"    {'tw':>4} | {'KMS dB/dB':>9} (paper)  | {'Cold dB/dB':>10} (paper)  | {'ratio(6)':>9} (paper)")
    paper_t7_left = {
        2.0: (0.9820, 1.8601, 8.72e-3),
        4.0: (0.9761, 1.6931, 3.02e-2),
        8.0: (0.9703, 1.3559, 1.39e-1),
        16.0: (0.9664, 1.1684, 3.54e-1),
    }
    for tw, (pk, pc, pr) in paper_t7_left.items():
        rk4, rk6 = rate_t7(tw, 1.0, 4.0), rate_t7(tw, 1.0, 6.0)
        rc4, rc6 = rate_t7(tw, 0.0, 4.0), rate_t7(tw, 0.0, 6.0)
        sk = -0.5 * np.log(rk6 / rk4)
        sc = -0.5 * np.log(rc6 / rc4)
        rat = rc6 / rk6
        print(f"    {tw:4.1f} | {sk:9.4f} ({pk:.4f}) | {sc:10.4f} ({pc:.4f}) | {rat:9.2e} ({pr:.2e})")
        assert abs(sk - pk) < 5e-4 and abs(sc - pc) < 5e-4 and abs(rat - pr) / pr < 5e-3

    print("\n    Noise-temperature / squeezing sign flip (tau_mem * omega_top = 2.0):")
    paper_t7_right = {0.0: 1.8601, 0.5: 1.2931, 1.0: 0.9820, 2.0: 0.6781, 4.0: 0.4371}
    for r_T, p_sl in paper_t7_right.items():
        r4, r6 = rate_t7(2.0, r_T, 4.0), rate_t7(2.0, r_T, 6.0)
        sl = -0.5 * np.log(r6 / r4)
        regime = "Zeno Lockdown" if r_T < 1.0 else ("KMS Threshold" if r_T == 1.0 else "Anti-Zeno Heating")
        print(f"    r_T={r_T:4.2f} | dB_eff/dB={sl:.4f} (paper {p_sl:.4f}) | {regime}")
        assert abs(sl - p_sl) < 5e-4

    elapsed = time.perf_counter() - t_start
    print(f"    [{time.perf_counter()-t4:.2f}s]")
    print("=" * 88)
    print(f"ALL VERIFICATION ASSERTIONS PASSED in {elapsed:.2f}s.")
    print("=" * 88)


def run_fast_smoke_suite() -> None:
    """Run a < 10 s representative smoke suite exercising all three numerical kernels."""
    t_start = time.perf_counter()
    print("=" * 88)
    print("open_eft_prony_fp.py -- Fast Smoke Verification Mode (--fast)")
    print("=" * 88)

    # [1] Section 2 Covariant 3x3 Lyapunov ODE: free-field + Table 2 endpoints & midpoint
    t0 = time.perf_counter()
    ff = solve_covariant_lyapunov_diffusion(
        eta=0.0, tau_m=1.0, T=0.0, H=1.0, sigma=0.05, p_i=80.0, bd_init="exact_free"
    )
    assert abs(ff["D_eff_pp_over_D_GH"] - 1.0) < 1e-4
    print(f"\n[1] Sec. 2 Free-Field (eta=0): D_pp/D_GH={ff['D_eff_pp_over_D_GH']:.6f} [PASS]")

    print("[2] Sec. 2 Lyapunov ODE (Table 2 endpoints/midpoint + Table 5 warm B_eff):")
    for tm, (p_pfo, p_th, p_deff) in {
        0.005: (5.475, 0.98029, 77.510),
        0.500: (3.023, 0.82870, 65.524),
        5.000: (1.037, 0.37909, 30.077),
    }.items():
        r = solve_covariant_lyapunov_diffusion(eta=20.0, tau_m=tm, T=10.0, H=1.0, sigma=0.05, p_i=80.0)
        b_eff = 8.0 / r["D_eff_pp_over_D_GH"]
        print(
            f"    tau_m H={tm:5.3f} | p_fo,NM={r['p_fo_nm']:.3f} | "
            f"D_eff/D_GH={r['D_eff_pp_over_D_GH']:6.3f} (paper {p_deff:6.3f}) | B_eff(8)={b_eff:.4f}"
        )
        assert abs(r["p_fo_nm"] - p_pfo) < 1e-3
        assert abs(r["P_th_over_P_GM"] - p_th) < 3e-4
        assert abs(r["D_eff_pp_over_D_GH"] - p_deff) / p_deff < 1e-3
    print(f"    [{time.perf_counter()-t0:.2f}s]")

    # [2] 1D Overdamped Staggered-Grid FP + Log-Space Pontryagin MFPT
    t1 = time.perf_counter()
    eta_1d = lambda x: 1.0 + 4.0 * (x ** 2)
    r_kin = solve_1d_overdamped_fp(quartic_double_well_V, eta_1d, beta=6.0, Nx=200, convention="kinetic")
    r_ito = solve_1d_overdamped_fp(quartic_double_well_V, eta_1d, beta=6.0, Nx=200, convention="ito")
    ratio = r_kin["gamma_fp"] / r_ito["gamma_fp"]
    print(
        f"\n[3] 1D Multiplicative FP (B=6, Nx=200): Kinetic={r_kin['gamma_fp']:.4e}, "
        f"NaiveIto={r_ito['gamma_fp']:.4e} ({ratio:.2f}x shift, |L0|={abs(r_kin['lambda0']):.1e}) "
        f"[{time.perf_counter()-t1:.2f}s]"
    )
    assert abs(r_kin["lambda0"]) < 1e-12 and abs(r_ito["lambda0"]) < 1e-12
    assert 3.8 < ratio < 4.2

    # [3] 3D Single-Prony Multiplicative Brinkman-Hermite Operator (KMS + Table 7 sign flip)
    t2 = time.perf_counter()
    g_mult = lambda x: 1.0 + 0.5 * np.cos(x)
    r6_km = solve_3d_prony_escape_rate(
        31, 9, 8, B=6.0, gamma_bg=1.0, gamma_mem=5.0, tau_m=0.25, r_T=1.0, g_func=g_mult
    )
    r4_km = solve_3d_prony_escape_rate(
        31, 9, 8, B=4.0, gamma_bg=1.0, gamma_mem=5.0, tau_m=0.25, r_T=1.0, g_func=g_mult, compute_lambda0=False
    )
    sl_km = -0.5 * np.log(r6_km["gamma_esc"] / r4_km["gamma_esc"])
    print(
        f"\n[4] 3D KMS Multiplicative (31,9,8): Gamma_esc={r6_km['gamma_esc']:.4e}, "
        f"dB_eff/dB={sl_km:.4f}, |L0|={abs(r6_km['lambda0']):.1e} [{time.perf_counter()-t2:.2f}s]"
    )
    assert abs(r6_km["lambda0"]) < 1e-12 and 0.95 < sl_km < 1.05

    t3 = time.perf_counter()
    print("\n[5] Table 7 Squeezing / Noise-Temperature Sign Flip (tau_mem*w_top=2.0, 27x9x12):")
    for r_T, p_sl in [(0.0, 1.8601), (1.0, 0.9820), (4.0, 0.4371)]:
        r4 = solve_3d_prony_escape_rate(
            27, 9, 12, B=4.0, gamma_bg=3.0, gamma_mem=3.0, tau_m=1.0, r_T=r_T, compute_lambda0=False
        )["gamma_esc"]
        r6 = solve_3d_prony_escape_rate(
            27, 9, 12, B=6.0, gamma_bg=3.0, gamma_mem=3.0, tau_m=1.0, r_T=r_T, compute_lambda0=False
        )["gamma_esc"]
        sl = -0.5 * np.log(r6 / r4)
        regime = "Zeno Lockdown" if r_T < 1.0 else ("KMS Threshold" if r_T == 1.0 else "Anti-Zeno Heating")
        print(f"    r_T={r_T:4.2f} | dB_eff/dB={sl:.4f} (paper {p_sl:.4f}) | {regime}")
        assert abs(sl - p_sl) < 5e-4
    print(f"    [{time.perf_counter()-t3:.2f}s]")

    elapsed = time.perf_counter() - t_start
    print("=" * 88)
    print(f"FAST SMOKE VERIFICATION PASSED in {elapsed:.2f}s.")
    print("=" * 88)


def run_rescaled_z_stress_suite() -> None:
    """Run the opt-in rescaled-z basis isospectrality and clipping stress suite."""
    t_start = time.perf_counter()
    print("=" * 88)
    print("open_eft_prony_fp.py -- Rescaled-z Basis Stress Suite (--test-rescaled-z)")
    print("=" * 88)

    # [1] Isospectral invariance across Table 7 r_T points (tw = 2.0, B = 4.0, 27x9x18)
    t0 = time.perf_counter()
    print("\n[1] Isospectral Invariance & Z_2 Parity Check (Table 7 r_T sweep, B=4, 27x9x18):")
    for r_T in (0.0, 0.5, 1.0, 2.0, 4.0):
        res1 = solve_3d_prony_escape_rate(
            27, 9, 18, B=4.0, gamma_bg=3.0, gamma_mem=3.0, tau_m=1.0, r_T=r_T, z_scale=1.0
        )
        resa = solve_3d_prony_escape_rate(
            27, 9, 18, B=4.0, gamma_bg=3.0, gamma_mem=3.0, tau_m=1.0, r_T=r_T, z_scale="auto"
        )
        rel = abs(resa["gamma_esc"] - res1["gamma_esc"]) / abs(res1["gamma_esc"])
        print(
            f"    r_T={r_T:3.1f} | z_auto={resa['z_scale']:.4f} | "
            f"G(1)={res1['gamma_esc']:.6e} | G(auto)={resa['gamma_esc']:.6e} | "
            f"rel={rel:.2e} | off={resa['parity_off_norm']:.1e} | |L0(auto)|={abs(resa['lambda0']):.1e}"
        )
        assert resa["parity_off_norm"] == 0.0 and resa["parity_decoupled"]
        assert rel < 1e-5, f"Isospectral deviation {rel:.2e} >= 1e-5 at r_T={r_T}"
        assert abs(resa["lambda0"]) < 1e-12 * resa["gamma_esc"]

    # Manual alpha check at r_T = 0.5
    res_m = solve_3d_prony_escape_rate(
        27, 9, 18, B=4.0, gamma_bg=3.0, gamma_mem=3.0, tau_m=1.0, r_T=0.5, z_scale=0.85
    )
    res_ref = solve_3d_prony_escape_rate(
        27, 9, 18, B=4.0, gamma_bg=3.0, gamma_mem=3.0, tau_m=1.0, r_T=0.5, z_scale=1.0, compute_lambda0=False
    )
    rel_m = abs(res_m["gamma_esc"] - res_ref["gamma_esc"]) / abs(res_ref["gamma_esc"])
    print(f"    manual alpha=0.85 (r_T=0.5): rel={rel_m:.2e}, off={res_m['parity_off_norm']:.1e} [{time.perf_counter()-t0:.2f}s]")
    assert rel_m < 1e-5 and res_m["parity_off_norm"] == 0.0

    # [2] Extreme cold-bath detuning (gamma_bg=0.5, gamma_mem=5.0, tau_m=1.0, r_T=0.0, B=4.0)
    t1 = time.perf_counter()
    alpha_ext = recommend_z_scale(0.5, 5.0, 1.0, 0.0)
    print(f"\n[2] Extreme Cold-Bath Stress (gamma_bg=0.5, gamma_mem=5.0, r_T=0, B=4, z_auto={alpha_ext:.4f}):")
    ext_auto_rates = []
    for Nz_val in (10, 12, 16, 20):
        r1 = solve_3d_prony_escape_rate(
            27, 9, Nz_val, B=4.0, gamma_bg=0.5, gamma_mem=5.0, tau_m=1.0, r_T=0.0, z_scale=1.0
        )
        ra = solve_3d_prony_escape_rate(
            27, 9, Nz_val, B=4.0, gamma_bg=0.5, gamma_mem=5.0, tau_m=1.0, r_T=0.0, z_scale="auto"
        )
        ext_auto_rates.append(ra["gamma_esc"])
        print(
            f"    Nz={Nz_val:2d} | z=1: G={r1['gamma_esc']:+.5e} (|L0|={abs(r1['lambda0']):.1e}) | "
            f"z=auto: G={ra['gamma_esc']:+.5e} (|L0|={abs(ra['lambda0']):.1e})"
        )
        assert ra["gamma_esc"] > 0.0 and abs(ra["lambda0"]) < 1e-10 * ra["gamma_esc"]
    ext_shift_pct = abs(ext_auto_rates[-1] - ext_auto_rates[-2]) / ext_auto_rates[-1] * 100.0
    print(f"    z=auto Nz=16->20 shift = {ext_shift_pct:.4f}% (< 0.1% target) [{time.perf_counter()-t1:.2f}s]")
    assert ext_shift_pct < 0.1

    # [3] Fast non-equilibrium memory (tau_mem * omega_top in {0.5, 1.0}, gamma_bg=gamma_mem=3.0, r_T=0, B=4.0)
    t2 = time.perf_counter()
    print("\n[3] Fast Non-Equilibrium Memory Stress (tau_mem*w_top in {0.5, 1.0}, gbg=gmem=3, r_T=0, B=4):")
    for tw, Nx_val in ((0.5, 35), (1.0, 31)):
        tm = tw / 2.0
        r_10 = solve_3d_prony_escape_rate(
            Nx_val, 10, 10, B=4.0, gamma_bg=3.0, gamma_mem=3.0, tau_m=tm, r_T=0.0, z_scale="auto"
        )
        r_14 = solve_3d_prony_escape_rate(
            Nx_val, 10, 14, B=4.0, gamma_bg=3.0, gamma_mem=3.0, tau_m=tm, r_T=0.0, z_scale="auto"
        )
        r_10_u = solve_3d_prony_escape_rate(
            Nx_val, 10, 10, B=4.0, gamma_bg=3.0, gamma_mem=3.0, tau_m=tm, r_T=0.0, z_scale=1.0, compute_lambda0=False
        )
        shift_auto = abs(r_14["gamma_esc"] - r_10["gamma_esc"]) / r_14["gamma_esc"]
        shift_unit = abs(r_14["gamma_esc"] - r_10_u["gamma_esc"]) / r_14["gamma_esc"]
        print(
            f"    tw={tw:3.1f} (tau_m={tm:.2f}, Nx={Nx_val}, z_auto={r_10['z_scale']:.4f}): "
            f"G(Nz=10)={r_10['gamma_esc']:.6e}, G(Nz=14)={r_14['gamma_esc']:.6e}, "
            f"auto_err={shift_auto:.2e} vs z1_err={shift_unit:.2e}, |L0|={abs(r_14['lambda0']):.1e}"
        )
        assert r_14["gamma_esc"] > 0.0 and abs(r_14["lambda0"]) < 1e-10 * r_14["gamma_esc"]
        assert shift_auto < 1e-4

    elapsed = time.perf_counter() - t_start
    print(f"    [{time.perf_counter()-t2:.2f}s]")
    print("=" * 88)
    print(f"RESCALED-z STRESS SUITE PASSED in {elapsed:.2f}s.")
    print("=" * 88)


def main(argv: Optional[Sequence[str]] = None) -> None:
    """CLI entry point for Paper 5 verification and rescaled-z stress benchmarks."""
    parser = argparse.ArgumentParser(
        description=(
            "Open-EFT Cosmology Series Paper 5 numerical solver and "
            "verification suite (aiXiv:261204.000006)."
        )
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--fast",
        action="store_true",
        help="Run a quick (< 10 s) representative smoke suite across all three kernels.",
    )
    group.add_argument(
        "--test-rescaled-z",
        action="store_true",
        help="Run the opt-in rescaled-z basis isospectrality and clipping stress suite.",
    )
    args = parser.parse_args(argv)
    if args.fast:
        run_fast_smoke_suite()
    elif args.test_rescaled_z:
        run_rescaled_z_stress_suite()
    else:
        run_verification_suite()


if __name__ == "__main__":
    main()
