# open-eft-prony-fp

Open-source companion numerical solver for **Paper 5 (v2.1)** of the **Open-EFT Cosmology Series**:

> *Covariant Non-Markovian Open Effective Field Theory in Quasi-de Sitter Spacetime: Standard Model Higgs Stability, Conformal Dark-Sector Portals, Exact First-Passage Solvers, and Analogue Quantum Simulators*  
> [aiXiv:261204.000006](https://aixiv.science/abs/aixiv.261204.000006)

## Overview

`open_eft_prony_fp.py` is a self-contained, zero-overhead Python module (`numpy` + `scipy` only) implementing the three numerical engines introduced in Sections 2 and 6 of Paper 5 (v2.1):

1. **1D Overdamped Staggered-Grid Fokker-Planck Solver & Log-Space Pontryagin MFPT (`solve_1d_overdamped_fp`)**  
   Discretizes the similarity-transformed symmetric operator $H_{\mathrm{FP}} = Q^T \mathrm{diag}(D_{i+1/2}) Q$ with exact machine-precision stationary zero mode $\psi_0 = e^{-U/2}$ under both **kinetic (isothermal, Gibbs-preserving)** and **naive Ito** multiplicative friction $\Gamma(x)$, paired with an overflow-safe log-sum-exp Pontryagin MFPT integral.
2. **3D Single-Prony Multiplicative Brinkman-Hermite Sparse Operator (`build_brinkman_hermite_prony_operator`, `solve_3d_prony_escape_rate`)**  
   Implements Eq. (6.1) in an exact real-trigonometric Fourier-collocation $\times$ Hermite-ladder $(v, z)$ basis supporting arbitrary smooth periodic potentials $V(x)$, multiplicative couplings $g(x) = f'(x)$, spatially varying background friction $\gamma_{\mathrm{bg}}(x)$, bath memory time $\tau_m = \nu^{-1}$, and non-equilibrium noise-temperature ratios $r_T = T_{\mathrm{mem}}/T_{\mathrm{bg}}$. Automatically exploits exact $\mathbb{Z}_2$ phase-space parity $(x, v, z) \to (-x, -v, -z)$ when present.
3. **Covariant $3 \times 3$ Lyapunov ODE Solver (`solve_covariant_lyapunov_diffusion`, `compute_warm_antizeno_barrier`)**  
   Integrates Eq. (2.7) from deep sub-horizon $p_i \gg H$ to horizon crossing $p = \sigma H$ using adaptive `LSODA` integration with analytic Jacobians, computing the bath-dressed diffusion tensor $\mathbf{D}_{\mathrm{eff}}(\sigma; \eta, \tau_m, T)$, exact non-Markovian freeze-out momentum $p_{\mathrm{fo,NM}}$ (Eq. 2.8), and warm-inflation Anti-Zeno effective barriers $B_{\mathrm{eff}}$.

## Installation

Requires Python 3.9+ with `numpy` and `scipy`:

```bash
pip install -r requirements.txt
```

## Quick Start & CLI Usage

Run the fast smoke suite (`< 10 s`, exercises all three kernels):

```bash
python3 open_eft_prony_fp.py --fast
```

Run the complete 6-suite Paper 5 (v2.1) verification benchmark:

```bash
python3 open_eft_prony_fp.py
```

Run the opt-in rescaled-`z` isospectrality and extreme-detuning stress suite:

```bash
python3 open_eft_prony_fp.py --test-rescaled-z

### Python API Example

```python
import numpy as np
from open_eft_prony_fp import (
    solve_covariant_lyapunov_diffusion,
    solve_1d_overdamped_fp,
    solve_3d_prony_escape_rate,
    quartic_double_well_V,
)

# 1. Section 2 bath-dressed horizon-crossing diffusion (Table 2)
lyap = solve_covariant_lyapunov_diffusion(eta=20.0, tau_m=0.5, T=10.0, H=1.0, sigma=0.05)
print("D_eff/D_GH =", round(lyap["D_eff_pp_over_D_GH"], 3))  # 65.524

# 2. 1D multiplicative friction kinetic vs. naive Ito (Table 5)
eta_fn = lambda x: 1.0 + 4.0 * x**2
res_kin = solve_1d_overdamped_fp(quartic_double_well_V, eta_fn, beta=6.0, convention="kinetic")
res_ito = solve_1d_overdamped_fp(quartic_double_well_V, eta_fn, beta=6.0, convention="ito")
print("Kinetic / Naive-Ito ratio =", round(res_kin["gamma_fp"] / res_ito["gamma_fp"], 2))  # 4.02

# 3. 3D single-Prony non-equilibrium escape rate (Table 7, r_T = 0 vs r_T = 1)
r4 = solve_3d_prony_escape_rate(27, 9, 12, B=4.0, gamma_bg=3.0, gamma_mem=3.0, tau_m=1.0, r_T=0.0)
r6 = solve_3d_prony_escape_rate(27, 9, 12, B=6.0, gamma_bg=3.0, gamma_mem=3.0, tau_m=1.0, r_T=0.0)
print("Cold-bath dB_eff/dB =", round(-0.5 * np.log(r6["gamma_esc"] / r4["gamma_esc"]), 4))  # 1.8601
```

## Verification Summary (Paper 5 v2.1)

| Benchmark Suite | Paper Reference | Key Verified Quantities |
| :--- | :--- | :--- |
| Free-field recovery ($\eta = 0$) | Sec. 2.3 & App. A | Exact BD recovers $\mathbf{D}_{\mathrm{GH}}$ to `1.00000`; adiabatic WKB to `0.99985` |
| Finite-memory Lyapunov crossover | Table 2 & Table 5 | All 9 rows $\tau_m H \in [0.005, 5.0]$ match $p_{\mathrm{fo,NM}}$, $P_{\mathrm{th}}/P_{\mathrm{GM}}$, and $D_{\mathrm{eff}}^{\phi\phi}/D_{\mathrm{GH}}^{\phi\phi}$ (`77.510 -> 30.077`); $B_{\mathrm{eff}}(8) = 0.1032, 0.2660$ |
| 1D multiplicative friction | Table 5 (rows 1--2) | Kinetic `1.7328e-3` vs. Naive Ito `4.3090e-4` (`4.02x` spurious shift, $|\Lambda_0| < 10^{-12}$) |
| 3D spectral grid convergence | Sec. 6.2 | `(25,8,7) -> (31,9,8) -> (37,10,9)` (`1,400 -> 3,330` DoFs): `0.0062%` final shift, $|\Lambda_0| < 10^{-23}$ |
| 3D KMS invariance & Cold Switch (i) | Table 5 (rows 3--4, 7--8) | KMS $dB_{\mathrm{eff}}/dB \approx 1$ for $g=1$ and $g(x)=1+0.5\cos x$; Cold Switch (i) exact match (`3.5474e-6`, `1.7477` at $\tau_m=1.0$; `5.6295e-5`, `1.3385` at $\tau_m=4.0$) |
| Tabletop crossover predictions | Table 7 | Exact 4-decimal match across all $\tau_{\mathrm{mem}}\omega_{\mathrm{top}} \in \{2,4,8,16\}$ and $r_T \in \{0, 0.5, 1, 2, 4\}$ sign-flip rows |

### Documented Default Parameters for Implicit Section 6 Inputs

Where Paper 5 (v2.1) leaves auxiliary benchmark parameters implicit, the built-in test suite adopts and documents the following clean defaults:

- **Table 5 (rows 1--2, 1D multiplicative friction):** Symmetric quartic double well $V(x) = (x^2 - 1)^2$ on $x \in [-2.2, 2.2]$ with $\Gamma(x) = 1 + 4x^2$, $B = 6.0$, $N_x = 200$.
- **Section 6.2 convergence & Table 5 (rows 3--4, 3D KMS const./mult.):** Periodic double well $V(x) = 4(\tfrac{1}{2} - \cos x)^2$ with background friction $\gamma_{\mathrm{bg}} = 1.0$. (A check at $\gamma_{\mathrm{bg}} = 0.5$ yields $3.62158 \times 10^{-4}$ rather than $4.05079 \times 10^{-4}$, so $\gamma_{\mathrm{bg}} = 1.0$ is retained as the explicit baseline.)
- **Table 5 (rows 7--8, Cold Switch (i)) & Table 7:** Periodic double well $V(x) = 4(\tfrac{1}{2} - \cos x)^2$ with $\gamma_{\mathrm{bg}} = \gamma_{\mathrm{mem}} = 3.0$.

### Scaling Beyond Single-Prony ($M \ge 2$)

For multi-exponential Prony kernels $K(\Delta t) = \sum_{j=1}^M c_j e^{-\nu_j |\Delta t|}$, Eq. (6.1) generalizes via Kronecker sums over $M$ Hermite ladders. When total degrees of freedom exceed $\sim 10^4$, implement $\tilde{\mathcal{L}}$ as a matrix-free `scipy.sparse.linalg.LinearOperator` using $\mathcal{O}(N_{\mathrm{dof}})$ tensor contractions paired with iterative shift-invert Krylov/Arnoldi solvers to avoid sparse-LU fill-in.

## Open-EFT Cosmology Series

- **Paper 1:** Perturbative FLRW Baths -- [aiXiv:261201.000001](https://aixiv.science/abs/aixiv.261201.000001)
- **Paper 2:** Strongly Coupled Holographic Plasmas -- [aiXiv:261201.000004](https://aixiv.science/abs/aixiv.261201.000004)
- **Paper 3:** Pure Quasi-de Sitter Static-Patch Bounds -- [aiXiv:261202.000001](https://aixiv.science/abs/aixiv.261202.000001)
- **Paper 4:** KMS Equilibrium Obstructions & Necessary Conditions -- [aiXiv:261202.000002](https://aixiv.science/abs/aixiv.261202.000002)
- **Paper 5 (v2.1):** Covariant Non-Markovian Open EFT, SM Higgs Stability, Conformal Dark Portals, Exact First-Passage Solvers & Tabletop Simulators -- [aiXiv:261204.000006](https://aixiv.science/abs/aixiv.261204.000006)

## Citation & License

If you use this solver in your research, please cite Paper 5 (v2.1) via the `CITATION.cff` metadata in this repository. Released under the [MIT License](LICENSE).

## Numerical Convergence & Hermite Truncation

- **Exact KMS equilibrium ($r_T = 1$):** The non-equilibrium squeezing term $(r_T - 1)(a_z^\dagger)^2$ in Eq. (6.1) vanishes identically, eliminating stationary-state Hermite truncation error ($|\Psi_0\rangle \propto e^{-\beta V/2}|0_v\rangle|0_z\rangle$, $|\Lambda_0| \lesssim 3 \times 10^{-17}$ down to $10^{-24}$) while the excited escape mode converges smoothly with modest `(N_v, N_z)`.
- **Paper 5 (v2.1) non-equilibrium benchmarks:** All published non-equilibrium runs in Table 5 (Cold Switch (i)) and Table 7 operate in the converged finite-memory regime ($\tau_{\mathrm{mem}}\omega_{\mathrm{top}} \ge 2.0$), maintaining $|\Lambda_0| \lesssim 5 \times 10^{-16}$ across all cold-bath (`r_T = 0`) runs and $|\Lambda_0|/\Gamma_{\mathrm{esc}} \le 1.3 \times 10^{-10}$ across the full `r_T` sweep (up to `r_T = 4.0`), with the exact analytical Markovian limit anchoring $\tau_{\mathrm{mem}}\omega_{\mathrm{top}} \to 0$.
- **Extreme non-equilibrium extensions:** When extending the solver into strongly detuned regimes (`r_T << 1` with `gamma_mem >> gamma_bg`, or `r_T >> 1`) or fast non-equilibrium memory ($\tau_{\mathrm{mem}}\omega_{\mathrm{top}} \le 1$), increase the auxiliary ladder truncation `N_z` and confirm convergence of both $\Gamma_{\mathrm{esc}}$ and $|\Lambda_0| \ll \Gamma_{\mathrm{esc}}$.

### Opt-In Rescaled-`z` Basis (`z_scale`)

For strongly detuned non-equilibrium regimes (`r_T << 1` with `gamma_mem >> gamma_bg`, `r_T >> 1`, or fast memory $\tau_{\mathrm{mem}}\omega_{\mathrm{top}} \le 1$), `build_brinkman_hermite_prony_operator` and `solve_3d_prony_escape_rate` accept an opt-in `z_scale` parameter implementing the exact isospectral, $\mathbb{Z}_2$-parity-preserving similarity transform of Paper 5 (v2.2, Remark 6.1, Eqs. 6.3--6.4):

- **Default (`z_scale=1.0`):** Executes the unchanged Eq. (6.1) code path, remaining bit-for-bit backward compatible with release `v2.1.0`.
- **Automatic width selection (`z_scale="auto"`):** Dispatches to `recommend_z_scale(gamma_bg, gamma_mem, tau_m, r_T, g_ref=1.0)` (exact local linear stationary variance ratio $\alpha_{\mathrm{opt}} = \sqrt{\langle z^2\rangle_{\mathrm{lin}}/(c_0 T_{\mathrm{bg}})}$, returning `1.0` at KMS $r_T = 1$ with safe `[0.25, 4.0]` clamping).
- **Verified stress-test convergence (`python3 open_eft_prony_fp.py --test-rescaled-z`):** Confirms exact $\mathbb{Z}_2$ parity preservation (`parity_off_norm = 0.0`), isospectral invariance (`< 1e-5`, max `4.15e-6` across the Table 7 `r_T` sweep), and clipping resolution in extreme cold-bath (`gamma_bg=0.5, gamma_mem=5.0, r_T=0`: `0.0187%` shift for `N_z=16 -> 20`, $\vert{}\Lambda_0\vert{} = 9.4 \times 10^{-16}$) and fast-memory ($\tau_{\mathrm{mem}}\omega_{\mathrm{top}} \in \{0.5, 1.0\}$: `2.42e-7` and `2.81e-5` shift for `N_z=10 -> 14`) regimes.

```python
from open_eft_prony_fp import recommend_z_scale, solve_3d_prony_escape_rate

alpha_opt = recommend_z_scale(gamma_bg=0.5, gamma_mem=5.0, tau_m=1.0, r_T=0.0, g_ref=1.0)
res = solve_3d_prony_escape_rate(
    27, 9, 16, B=4.0, gamma_bg=0.5, gamma_mem=5.0, tau_m=1.0, r_T=0.0, z_scale="auto"
)
print("alpha_opt =", round(alpha_opt, 4), "| Gamma_esc =", f"{res['gamma_esc']:.5e}")