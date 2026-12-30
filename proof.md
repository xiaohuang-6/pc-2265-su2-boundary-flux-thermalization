# PC-2265 · Chiral Wall Measure, Exact Boundary-Flux Selection Rules, and Chaotic-Block Thermalization in 2D SU(2) Lattice Gauge Theory

**Scope (partial result).** This work builds directly on the accepted grade-B result **`PCR-4343`** (Qian & Yu, [issue #4343](https://github.com/OpenRSI-Foundation/physics-commons/issues/4343), accepted 2026-12-22), which proved that at every hard electric-representation cutoff $J = j_{\max} \ge 1$, saturated vertical columns produce two preparations with identical full energy distributions whose boundary star laws maintain total variation (TV) distance $1$ at all times (and $\ge 1/2$ from the global sector Gibbs law), and can be embedded into bulk energy windows widened by $O(1/L)$ in density. `PCR-4343` explicitly left open:

> *"Thermalization of generic preparations or of a resolved chaotic block stays open."*

We address that exact open core through five certified analytical and numerical theorems (verified with `SymPy 1.14.0`, 80-dps `python-flint 0.9.0` Arb intervals, 80-dps `mpmath 1.4.1`, an independent zero-dependency ISO C++17 engine compiled with `-std=c++17 -O2 -Wall -Wextra -Werror`, and a dynamic primary-source printed-PDF audit). We do **not** claim an asymptotic proof of strong ETH or a relaxation rate as $L \to \infty$ or $j_{\max} \to \infty$; those remain strictly **open**.

---

## Theorem 1 — Exact Transfer-Matrix Measure Zero, Positive-Definite Gram Floor, and Gibbs Wall-Weight Bound (`scripts/prove_theorem_1.py`, `data/results_t1.json`)

**Statement.** Consider pure $\mathrm{SU}(2)$ Kogut–Susskind lattice gauge theory on a periodic $L_x \times L_y$ square torus with hard electric-representation cutoff $J = T/2 \ge 1$ ($T \in \mathbb{Z}_{\ge 2}$) in a fixed electric center-symmetry sector $(z_x, z_y) \in \{\pm 1\}^2$.

1. **Exact intertwiner & positive-definite Gram floor (all finite $L_x, L_y \ge 2$, all $J \ge 1$).** Let $\mathcal{W}_{\mathrm{col}}(x_0)$ be the subspace of states having a saturated `NE–SW` column wall at $x = x_0$ (all incident links at spin $J$, unique vertex intertwiner $k = 2J$). Holding both exterior horizontal link columns fixed at $(J,\dots,J)$, every vertical spin assignment $v_y \in \{0,\dots,J\}$ with the same parity as $J$ preserves both center parities $(z_x, z_y)$ identically, and the vertex intertwiner count between adjacent vertical twice-spins $v_1, v_2 \le T$ is exactly
   $$M^{\mathrm{same}}_{v_1, v_2}(J) = d_4(T, T, v_2, v_1) = \min(v_1, v_2) + 1.$$
   Because $\min(v_1, v_2) + 1 = \sum_{t=0}^{T} \mathbf{1}_{t \le v_1}\mathbf{1}_{t \le v_2}$ is a strictly positive-definite Gram matrix, all eigenvalues of $M^{\mathrm{same}}(J)$ are strictly positive, so $\operatorname{Tr}[M^{\mathrm{same}}(J)^{L_y}] > \lambda_{\mathrm{same}}(J)^{L_y}$ holds **strictly for every finite $L_y \ge 1$** (and at $J = 1$, $M^{\mathrm{same}}(1) = \begin{pmatrix}1 & 1\\ 1 & 3\end{pmatrix}$ gives the exact closed form $\lambda_{\mathrm{same}}(1) = 2 + \sqrt{2}$). Consequently,
   $$\frac{\dim \mathcal{W}_{\mathrm{col}}(x_0)}{\dim \mathcal{H}_{\mathrm{phys}}^{(z_x, z_y)}} \le \lambda_{\mathrm{same}}(J)^{-L_y} \le (2J + 1)^{-L_y},$$
   and including both corner-blocking orientations (`NE–SW` and its chiral reflection `NW–SE`, Theorem 3) across all $L_x$ vertical columns and $L_y$ horizontal rows on an $L \times L$ torus gives
   $$\frac{\dim \mathcal{W}_{\mathrm{any}}(L \times L; J)}{\dim \mathcal{H}_{\mathrm{phys}}^{(z_x, z_y)}} \le 4 L \, \lambda_{\mathrm{same}}(J)^{-L} \xrightarrow{L \to \infty} 0.$$
   For `PCR-4343`'s fixed two-wall alternating $(0,1)$ central strip (even $L_y \ge 2$, $L_x \ge 4$), $\dim \mathcal{W}_{\mathrm{2wall}} / \dim \mathcal{H}_{\mathrm{phys}}^{(+,+)} \le \lambda_{\mathrm{same}}(J)^{-2L_y} \le (2J+1)^{-2L_y}$, which explicitly bounds `PCR-4343`'s constant $B$ in Eq. (1) from below: **$B \ge 2\ln \lambda_{\mathrm{same}}(J)$** ($B \ge 2.455894$ at $J=1$, $3.311142$ at $J=3/2$, $4.020210$ at $J=2$, $4.624642$ at $J=5/2$).

2. **Exact Gibbs perturbation identity.** For any reducing subspace $\mathcal{R}$ (e.g., $\mathcal{W}_{\mathrm{tot}}$) with thermal Gibbs weight $p_{\mathcal{R}}(\beta) = Z_{\mathcal{R}}(\beta)/Z(\beta)$, writing $g_{\mathrm{full}}(\beta) = (1 - p_{\mathcal{R}}(\beta)) g_{\mathrm{erg}}(\beta) + p_{\mathcal{R}}(\beta) g_{\mathcal{R}}(\beta)$ yields
   $$\| g_{\mathrm{full}}(\beta) - g_{\mathrm{erg}}(\beta) \|_{\mathrm{TV}} = p_{\mathcal{R}}(\beta)\,\| g_{\mathcal{R}}(\beta) - g_{\mathrm{erg}}(\beta) \|_{\mathrm{TV}} \le p_{\mathcal{R}}(\beta).$$
   At $\beta = 0$, $p_{\mathcal{W}}(0) = \dim \mathcal{W}/\dim \mathcal{H}_{\mathrm{phys}}$ vanishes exponentially in $L$. For $\beta > 0$, walls suffer additional Boltzmann suppression because the wall link Casimir $J(J+1)$ strictly exceeds the flat, $(2j+1)$, and Peter–Weyl $(2j+1)^2$ averages (e.g., at $J=1$: $2$ vs $11/12$, $5/4$, $3/2$).

**Numerical table (rigorous 80-dps Arb Collatz–Wielandt bounds & exact transfer matrices).**

| $J$ | $2J+1$ | $\ln(2J+1)$ | $\ln\lambda_{\mathrm{same}}(J)$ | $2\ln\lambda_{\mathrm{same}}(J)$ ($B$ floor) |
|---:|---:|---:|---:|---:|
| 1.0 | 3 | 1.098612 | 1.227947 | 2.455894 |
| 1.5 | 4 | 1.386294 | 1.655571 | 3.311142 |
| 2.0 | 5 | 1.609438 | 2.010105 | 4.020210 |
| 2.5 | 6 | 1.791759 | 2.312321 | 4.624642 |
| 3.0 | 7 | 1.945910 | 2.575438 | 5.150876 |

| Torus $L_x \times L_y$ | $J$ | $\dim \mathcal{H}_{\mathrm{phys}}^{(+,+)}$ | $\dim \mathcal{W}_{\mathrm{col}}(0)$ | Exact 1-wall frac | `PCR-4343` 2-wall fixed (frac) |
|---|---:|---:|---:|---:|---:|
| $2\times 2$ | 1.0 | 622 | 12 | $1.9293\times 10^{-2}$ | — |
| $3\times 2$ | 1.0 | 18,623 | 278 | $1.4928\times 10^{-2}$ | — |
| $4\times 2$ | 1.0 | 597,794 | 8,118 | $1.3580\times 10^{-2}$ | 12 ($2.007\times 10^{-5}$) |
| $4\times 4$ | 1.0 | 474,737,478,914 | 55,447,522 | $1.1680\times 10^{-4}$ | 136 ($2.865\times 10^{-10}$) |
| $3\times 3$ | 1.0 | 2,933,763 | 4,390 | $1.4964\times 10^{-3}$ | — |
| $2\times 2$ | 1.5 | 9,418 | 12 | $1.2742\times 10^{-3}$ | — |
| $4\times 2$ | 1.5 | 152,903,438 | 288,093 | $1.8841\times 10^{-3}$ | 12 ($7.848\times 10^{-8}$) |
| $2\times 2$ | 2.0 | 90,899 | 57 | $6.2707\times 10^{-4}$ | — |
| $4\times 2$ | 2.0 | 14,956,344,685 | 6,198,499 | $4.1444\times 10^{-4}$ | 57 ($3.811\times 10^{-9}$) |

At $L_x = 20$, the exact transfer-matrix 1-wall fraction agrees with the Perron–Frobenius asymptotic coefficient $v_w^2/(\lambda_{\mathrm{PF}}\|v\|_2^2)$ to $\le 2.5\times 10^{-16}$. The exact 1-wall surface-entropy deficit $\Delta\sigma_1(L_y, J) = -\frac{1}{L_y}\ln c_{\mathrm{wall}}$ is `2.1739` ($L_y=2, J=1$), `2.2445` ($L_y=3, J=1$), `2.2937` ($L_y=4, J=1$), and `3.1221` ($L_y=2, J=3/2$), all strictly above the universal Gram floor $\ln\lambda_{\mathrm{same}}(J)$.

---

## Theorem 2 — Exact 6j Plaquette Recoupling, Reflection Singlet-Swap Phase, and Boundary-Flux Selection Rules (`scripts/prove_theorem_2.py`, `data/results_t2.json`)

Using the 4-valent vertex singlet tree $((E,N)\to k, (W,S)\to k)\to 0$ on a periodic $L_x \times L_y$ torus (in twice-spin integer labels $a,b,k \in \{0,\dots,2J\}$), SymPy certifies:

1. **Corner operator identity (13 exact cases, plus wall zeros for $J=1,\dots,4$):**
   $$C(a,b \to a',b'; k) = (-1)^{(a+b'+k+1)/2}\sqrt{\frac{(a'+1)(b'+1)}{2}}\begin{Bmatrix}a/2 & b/2 & k/2\\ b'/2 & a'/2 & 1/2\end{Bmatrix}.$$
   At $a=b=2J$, $a'=b'=2J-1$, $k=4J$ violates the triangle inequality $4J \le 4J-2$ identically, while the lower channel $k=4J-2$ is strictly nonzero (at $J=1$: $\sqrt{2}/3$). Crucially, the same triangle violation holds at **$J = 1/2$** ($a=b=1, a'=b'=0, k=2 > 0$).
2. **Racah recoupling matrix (270 exact tuples & unitarity blocks):**
   $$R_{k,q}(e,n,w,s) = (-1)^{(n+w+2s+q)/2}\sqrt{(k+1)(q+1)}\begin{Bmatrix}e/2 & n/2 & k/2\\ w/2 & s/2 & q/2\end{Bmatrix}, \qquad R R^\top = I.$$
3. **Exact reflection involutions (37 vertex blocks verified in SymPy):**
   $$P_x(e,n,w,s)_{k,q} = (-1)^{(n+w+q)/2} R_{k,q}(e,n,w,s), \qquad P_y(e,n,w,s)_{k,q} = (-1)^{(n+w-q)/2} R_{k,q}(e,n,w,s).$$
   The extra $(-1)^q$ in $P_x$ arises from swapping the two $q$-legs coupled to $0$ in $((e,s)_q,(n,w)_q;0) \to ((w,n)_q,(e,s)_q;0)$.
4. **Exact $L_x \to \infty$, $\beta = 0$ single-star boundary-flux law:** For a fixed 4-link star $A$ cutting $(e,w,n,s)$, Gauss's law enforces $\sum 2j_\ell \in 2\mathbb{Z}$ and the polygon inequality, eliminating a large fraction of tuples. Even at $\beta=0$ in the $L_x \to \infty$ limit, the exact physical-sector Perron–Frobenius star distribution $g(e,w,n,s)$ deviates strongly from naive flat-over-admissible, intertwiner-weighted flat, Peter–Weyl $(2j+1)$ and $(2j+1)^2$, and even the factorized intertwiner $\times$ true-marginal ansatz:

| $L_y$ | $J$ | $\|\mathcal{B}\|$ | True $p_h(j)$ | TV(flat) | TV(int) | TV(PW1) | TV(PW2) | TV(int$\times$marg) |
|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 2 | 0.5 | 8 | `[0.2000, 0.8000]` | 0.4167 | 0.3333 | 0.0789 | 0.3074 | 0.2112 |
| 3 | 0.5 | 8 | `[0.4025, 0.5975]` | 0.1799 | 0.0966 | 0.2671 | 0.5464 | 0.1517 |
| 2 | 1.0 | 37 | `[0.1681, 0.2794, 0.5524]` | 0.3306 | 0.2224 | 0.1700 | 0.3796 | 0.1709 |
| 3 | 1.0 | 37 | `[0.1531, 0.3554, 0.4914]` | 0.3346 | 0.1917 | 0.1545 | 0.3615 | 0.1631 |
| 2 | 1.5 | 112 | `[0.0560, 0.2579, 0.2734, 0.4128]` | 0.4231 | 0.2399 | 0.1695 | 0.4038 | 0.1415 |

---

## Theorem 3 — Chiral Wall Doubling ($\mathcal{W}_{\mathrm{tot}} = \mathrm{span}(\mathcal{W}_{\mathrm{basis}} \cup P_x \mathcal{W}_{\mathrm{basis}})$) and Complete Census of 10 Exact 2D Torus Sectors (`src/su2_torus_ed.cpp`, `scripts/prove_theorem_3_4.py`)

Using our zero-dependency ISO C++17 Kogut–Susskind Hamiltonian engine (`H = (g^2/2)\sum_\ell j_\ell(j_\ell+1) - (2/g^2)\sum_p \square_p`, $a=1$, matching `arXiv:2308.16202v3` Eq. (2) and `arXiv:2603.23948v4` Eq. (1)), Slurm compute-node jobs `64173707`, `64173709`, and `64173710` (`RC=0`) certify **10 exact 2D square-torus sectors** up to $\dim = 18{,}623$:

- **New structural finding (missed by `PCR-4343` and invisible to basis-graph BFS):** In the $((E,N)\to k,(W,S)\to k)$ basis, `PCR-4343`'s saturated walls correspond to `NE–SW` pairings ($k = 2J$). Reflection $P_x$ (equivalently $P_y$) produces the **chirally reflected `NW–SE` saturated walls** ($(N,W)\to 2J, (S,E)\to 2J$), which are **entangled superpositions** over $k = 0,\dots,2J$ yet are **equally annihilated** by every incident plaquette! Thus the true basis-independent saturated-wall subspace is
  $$\mathcal{W}_{\mathrm{tot}} = \mathrm{span}\!\left(\mathcal{W}_{\mathrm{basis}} \cup P_x \mathcal{W}_{\mathrm{basis}}\right),$$
  which is strictly invariant under $H, T_x, T_y, P_x, P_y$ (and inside every $P_x$-eigenstate symmetry block satisfies $Q_{\mathrm{blk}}\mathcal{W}_{\mathrm{tot}} = Q_{\mathrm{blk}}\mathcal{W}_{\mathrm{basis}}$ identically). Its dimension is **nearly double** $\dim \mathcal{W}_{\mathrm{basis}}$ on every torus tested, and on `2x2 J=0.5 (+,+)` it equals the **exact nullspace** of $\sum_p \square_p^\dagger \square_p$ (`dim = 14`, leaving `9` dynamic states).
- **Single-wall extension to $J = 1/2$ and center-parity selection rule:** Single corner-blocking walls already exist at $J = 1/2$ (though `PCR-4343`'s two-wall alternating $(0,1)$ strip requires $J \ge 1$). Because a saturated column/row has center parity $(-1)^{2J \cdot L}$, odd-by-odd tori with half-integer $J$ (`3x3 J=0.5 (+,+)`) and the `(-,-)` sector at even $L$ (`2x2 J=1.0 (-,-)`) forbid **all** saturated walls ($\mathcal{W}_{\mathrm{tot}} = 0$, $100\%$ dynamic).
- **Completeness census:** Across all 10 sectors (up to `dim = 18,623`), **`nonwall_small = 0`** and **`wall_ann = 0`**, with zero non-wall disconnected basis components!

| Torus | $J$ | Sector | $\dim$ | $\dim \mathcal{W}_{\mathrm{basis}}$ | $\dim \mathcal{W}_{\mathrm{tot}}$ (frac) | $\dim \mathcal{H}_{\mathrm{dyn}}$ (frac) | Non-wall small |
|---|---:|---|---:|---:|---:|---:|---:|
| $2\times 2$ | 0.5 | `(+,+)` | 23 | 9 | 14 (0.6087) | 9 (0.3913) | 0 |
| $3\times 2$ | 0.5 | `(+,+)` | 95 | 27 | 48 (0.5053) | 47 (0.4947) | 0 |
| $4\times 2$ | 0.5 | `(+,+)` | 689 | 307 | 474 (0.6880) | 215 (0.3120) | 0 |
| $3\times 3$ | 0.5 | `(+,+)` | 847 | 0 | 0 (0.0000) | 847 (1.0000) | 0 |
| $4\times 3$ | 0.5 | `(+,+)` | 11,273 | 243 | 480 (0.0426) | 10,793 (0.9574) | 0 |
| $2\times 2$ | 1.0 | `(+,+)` | 622 | 37 | 70 (0.1125) | 552 (0.8875) | 0 |
| $2\times 2$ | 1.0 | `(+,-)` | 488 | 8 | 16 (0.0328) | 472 (0.9672) | 0 |
| $2\times 2$ | 1.0 | `(-,-)` | 420 | 0 | 0 (0.0000) | 420 (1.0000) | 0 |
| $2\times 2$ | 1.5 | `(+,+)` | 9,418 | 97 | 190 (0.0202) | 9,228 (0.9798) | 0 |
| $3\times 2$ | 1.0 | `(+,+)` | 18,623 | 835 | 1,602 (0.0860) | 17,021 (0.9140) | 0 |

All internal certificates pass to machine precision across all 10 sectors: `max_plaq_asym <= 5.55e-16`, interior commutation (`j <= J-1`) `<= 1.13e-15`, `wall_ann = 0`, `[H, P_x], [H, P_y] <= 6.15e-15`, `||U_W^T H U_dyn||_F <= 4.84e-12`, `trace_check_H_diff = 0`, `trace_check_H2_diff <= 2.32e-07` ($\sim 10^{-13}$ relative), and independent Python/SymPy-6j cross-check agrees to `dE_min = 2.58e-14` (`2x2 J=0.5`) and `3.55e-14` (`3x2 J=0.5`).

---

## Theorem 4 — Chaotic-Block GOE Statistics, Off-Diagonal ETH Gaussianity, and Finite-Size Boundary-Flux Thermalization (`data/results_t3_t4.json`)

Separating $\mathcal{H}_{\mathrm{dyn}} = \mathcal{W}_{\mathrm{tot}}^\perp$ inside every real $(T_x, T_y, P_x, P_y)$ irrep completely eliminates spurious wall degeneracies. At $g^2 = 1.0$ in the `(+,+)` center sector (`e50` energy density):

| Torus | $J$ | $N_p$ | $\dim \mathcal{H}_{\mathrm{dyn}}$ | $d_{\mathrm{mc}}$ | $\langle r\rangle$ (blocks $\ge 40$) | Largest dyn blk | ETH $\sigma_{\mathrm{diag}}$ | Gauss ratio $\sqrt{\frac{\pi}{2}}\frac{\langle|M|\rangle}{\mathrm{rms}}$ | $p_{\mathcal{W}}(\beta=0)$ | $p_{\mathcal{W}}(e_{50})$ | $\mathrm{TV}(g_{\mathrm{full}}, g_{\mathrm{erg}})$ | $\mathrm{TV}(p_{\mathrm{mc}}, g_{\mathrm{erg}})$ | $\mathrm{TV}(p_{\mathrm{mc}}, g_{\mathrm{full}})$ | Sharp Haar | `PCR-4343` Haar |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| $2\times 2$ | 0.5 | 4 | 9 | 4 | — | — | — | — | 0.6087 | 0.4812 | 0.3574 | 0.2611 | 0.5930 | 0.2354 | 0.4472 |
| $3\times 2$ | 0.5 | 6 | 47 | 6 | — | — | — | — | 0.5053 | 0.4026 | 0.1486 | 0.0797 | 0.0983 | 0.0726 | 0.3780 |
| $4\times 2$ | 0.5 | 8 | 215 | 39 | — | 30 | 0.0752 | 0.6655 | 0.6880 | 0.5356 | 0.1926 | 0.0624 | 0.2375 | 0.0310 | 0.1581 |
| $3\times 3$ | 0.5 | 9 | 847 | 153 | 0.4518 | 94 | 0.0174 | 0.6735 | 0.0000 | 0.0000 | 0.0000 | 0.0384 | 0.0384 | 0.0055 | 0.0806 |
| $4\times 3$ | 0.5 | 12 | 10,793 | 2,022 | **0.5357** | 890 | 0.0210 | **0.9940** | 0.0426 | 0.0241 | **0.0073** | **0.0161** | **0.0205** | **0.0008** | 0.0222 |
| $2\times 2$ | 1.0 | 4 | 552 | 77 | 0.4650 | 95 | 0.1935 | 0.4314 | 0.1125 | 0.0538 | 0.0335 | 0.1648 | 0.1815 | 0.0519 | 0.2334 |
| $2\times 2$ | 1.5 | 4 | 9,228 | 1,143 | 0.4998 | 916 | 0.2058 | 0.6814 | 0.0202 | 0.0049 | **0.0037** | 0.1142 | 0.1161 | 0.0068 | 0.0992 |
| $3\times 2$ | 1.0 | 6 | 17,021 | 2,533 | **0.5310** | 1,623 | 0.0833 | **0.9920** | 0.0860 | 0.0355 | **0.0135** | **0.0663** | **0.0769** | **0.0016** | 0.0410 |

*(Note: $2\times 2$ and $3\times 2$ at $J=0.5$ have very small discrete microcanonical windows $d_{\mathrm{mc}} = 4, 6$; `TV(p_mc, g_full)` measures distance to the full-sector Gibbs law defined by `PC-2265`, while `TV(p_mc, g_erg)` measures distance inside $\mathcal{H}_{\mathrm{dyn}}$.)*

- **Strong GOE chaos & ETH in resolved 2D dynamic blocks:** Both `4x3 J=0.5` (`<r> = 0.5357`, Gaussian ratio `0.9940`, vs $1.000$ exact Gaussian) and `3x2 J=1.0` (`<r> = 0.5310` vs large-$N$ GOE `0.5307`, Gaussian ratio `0.9920`) exhibit full Wigner–Dyson repulsion and Gaussian off-diagonal Casimir matrix elements across $g^2 \in [0.75, 1.5]$ (`3x2 J=1.0`: `<r> = 0.5309, 0.5310, 0.5305`; `4x3 J=0.5`: `<r> = 0.5296, 0.5357, 0.5315`).
- **Non-monotonic finite-size exterior trend at $J = 0.5$ ($g^2 = 1.0$, thin-aspect-ratio wall uptick at $4\times 2$):** Across $J = 0.5$ ($2\times 2, 3\times 2, 4\times 2, 3\times 3, 4\times 3$), the distance to the full-sector Gibbs law $\mathrm{TV}(p_{\mathrm{mc}}, g_{\mathrm{full}})$ behaves **non-monotonically**: `0.5930 -> 0.0983 -> 0.2375 -> 0.0384 -> 0.0205` (overall `28.9×` endpoint drop from $2\times 2$ to $4\times 3$, but rising from `0.0983` at $3\times 2$ to `0.2375` at $4\times 2$), mirroring $\mathrm{TV}(g_{\mathrm{full}}, g_{\mathrm{erg}})$: `0.3574 -> 0.1486 -> 0.1926 -> 0.0000 -> 0.0073` (`49.0×` endpoint drop, rising from `0.1486` to `0.1926` at $4\times 2$). This $3\times 2 \to 4\times 2$ uptick is expected from Theorem 1: at fixed thin height $L_y = 2$, growing $L_x$ from $3$ to $4$ adds more distinct length-$2$ vertical saturated wall columns (and accommodates two separated columns), raising $p_{\mathcal{W}}(\beta=0)$ from `0.5053` to `0.6880` and $p_{\mathcal{W}}(e_{50})$ from `0.4026` to `0.5356`; once $L_y$ increases ($4\times 2 \to 4\times 3$), $p_{\mathcal{W}}(\beta=0)$ collapses to `0.0426` and $\mathrm{TV}(p_{\mathrm{mc}}, g_{\mathrm{full}})$ falls to `0.0205`. In `e50`, $\mathrm{TV}(p_{\mathrm{mc}}, g_{\mathrm{erg}})$ decreases across these five sizes (`0.2611 -> 0.0797 -> 0.0624 -> 0.0384 -> 0.0161`, `16.2×`). In the direct star-0 bulk diagnostic ($g^2 = 1.0$, ordered as $2\times 2, 3\times 2, 4\times 2, 3\times 3$), localized basis-state quench $\overline{\mathrm{TV}}(\overline{p}, g_{\mathrm{full}})$ is also **non-monotonic** at $4\times 2$: **`0.5290` ($2\times 2$) $\to$ `0.2120` ($3\times 2$) $\to$ `0.2300` ($4\times 2$) $\to$ `0.0613` ($3\times 3$)** (`8.6×` endpoint drop); direct star-0 $\mathrm{TV}(p_{\mathrm{mc}}, g_{\mathrm{full}})$ is `0.4625 -> 0.1538 -> 0.1870 -> 0.0481`; direct star-0 $\mathrm{TV}(p_{\mathrm{mc}}, g_{\mathrm{erg}})$ is `0.1646 -> 0.0450 -> 0.0331 -> 0.0481` (rising slightly at $3\times 3$); direct star-0 quench $\overline{\mathrm{TV}}(\overline{p}, g_{\mathrm{erg}})$ is `0.4088 -> 0.2079 -> 0.0978 -> 0.0613`; and active eigenstate `std` is `0.1657 -> 0.0771 -> 0.0551 -> 0.0346` (`4.8×`). At $J = 1.0$ ($2\times 2 \to 3\times 2$, two data points), $\mathrm{TV}(g_{\mathrm{full}}, g_{\mathrm{erg}})$ falls `0.0335 -> 0.0135` (`2.5×`), $\mathrm{TV}(p_{\mathrm{mc}}, g_{\mathrm{erg}})$ falls `0.1648 -> 0.0663` (`2.5×`), $\mathrm{TV}(p_{\mathrm{mc}}, g_{\mathrm{full}})$ falls `0.1815 -> 0.0769` (`2.4×`), and $\sigma_{\mathrm{diag}}$ falls `0.1935 -> 0.0833` (`2.3×`). At fixed $2\times 2$ growing $J = 0.5 \to 1.5$, $p_{\mathcal{W}}(\beta=0)$ drops `0.6087 -> 0.1125 -> 0.0202` (`30×`), $\mathrm{TV}(g_{\mathrm{full}}, g_{\mathrm{erg}})$ drops `0.3574 -> 0.0335 -> 0.0037` (`97×`), and $\mathrm{TV}(p_{\mathrm{mc}}, g_{\mathrm{full}})$ drops `0.5930 -> 0.1815 -> 0.1161` (`5.1×`).
- **Bulk Boltzmann wall suppression:** At $e_{50}$, $p_{\mathcal{W}}(e_{50})$ is `1.25–1.77×` smaller than $p_{\mathcal{W}}(\beta=0)$ at $J=0.5$ where walls exist (`0.5356` vs `0.6880` on `4x2`; `0.0241` vs `0.0426` on `4x3`), and **`2.09–4.13×` smaller** at $J \ge 1$ (`0.0538` vs `0.1125` on `2x2 J=1.0`; `0.0355` vs `0.0860` on `3x2 J=1.0`; `0.0049` vs `0.0202` on `2x2 J=1.5`).

---

## Theorem 5 — Sharpened Haar-Typical TV Bound, Saddle-Point $O(1/V)$ Ensemble Equivalence, and Exact RMT Constants (`scripts/prove_theorem_5.py`, `data/results_t5.json`)

1. **Sharpened Haar-typical TV bound (exact Weingarten proof in SymPy):** For a Haar-random pure state $|\psi\rangle$ in a $d$-dimensional energy shell $I$ and $X_b = \sum_E D_E \Pi_b D_E$ ($0 \le X_b \le I$), the second moment $(I+\mathrm{Swap})/[d(d+1)]$ gives the exact variance $\mathbb{E}[(\langle\psi|X_b|\psi\rangle - \mu_b)^2] = \mathrm{Var}_I(X_b)/(d+1)$, where $\mu_b = \frac{1}{d}\operatorname{Tr}_I X_b = p_{\mathrm{mc}}(b)$ and $\mathrm{Var}_I(X_b) = \frac{1}{d}\operatorname{Tr}_I(X_b^2) - \mu_b^2 \le \mu_b(1-\mu_b)$. Thus
   $$\mathbb{E}_{\psi \sim \mathrm{Haar}(I)}\|\overline{p}_\psi - p_{\mathrm{mc}}\|_{\mathrm{TV}} \le \frac{1}{2}\sum_{b \in \mathcal{B}} \sqrt{\frac{\mathrm{Var}_I(X_b)}{d+1}} \le \frac{1}{2}\sqrt{\frac{|\mathcal{B}|-1}{d+1}}.$$
   The right-hand side reproduces `PCR-4343`'s bound. **Scope of the middle bound (revision after review):** unconditionally, we assert **only the finite-size inequality** above. Writing eigenstate values (non-degenerate case) as $x_{b,\alpha} = \bar{x}_b(E_\alpha) + \delta x_{b,\alpha}$ with smooth curve $\bar{x}_b(E) = f_b(E/V)$ and shell energy variance $\sigma_{E,I}^2$, SymPy verifies the exact decomposition
   $$\mathrm{Var}_I(X_b) = \mathrm{Var}_I(\bar{x}_b) + \mathrm{Var}_I(\delta x_b) + 2\,\mathrm{Cov}_I(\bar{x}_b, \delta x_b), \qquad \mathrm{Var}_I(\bar{x}_b) = [f_b'(e_0)]^2\left(\frac{\sigma_{E,I}}{V}\right)^2 + \text{higher-order terms}.$$
   At **fixed energy-density width** $\Delta e = \Theta(1)$ (including Theorem 4's fixed `0.04*(E_max - E_min)` windows), $\sigma_{E,I}/V = \Theta(1)$, so whenever $f_b'(e_0) \ne 0$ the smooth-drift variance stays $\Theta(1)$ rather than decaying as $1/d$, and the bound remains $O(d^{-1/2})$ (with a smaller finite-size prefactor when $\mathrm{Var}_I(X_b) \ll \mu_b(1-\mu_b)$). Achieving $O(1/d)$ scaling (at fixed $|\mathcal{B}|$) holds **only** under the restricted hypotheses that (a) $X_b$ is diagonal (or has intra-eigenspace variance $O(1/d)$), (b) eigenstate fluctuations obey $\mathrm{Var}_I(\delta x_b) = O(1/d)$, and (c) the shell width shrinks fast enough that $\sigma_{E,I}/V = O(d^{-1/2})$ (for density of states $\rho(E) \sim e^{S(E)}$ and $d \sim \rho(E)\Delta E$, taking $\Delta E \sim V e^{-\alpha S}$ with $1/3 \le \alpha < 1$ gives $(\sigma_{E,I}/V)^2 \sim e^{-2\alpha S} \lesssim d^{-1}$ and $e^{-S} \ll d^{-1}$ while keeping $d \gg 1$). The Theorem 4 reductions are strictly finite-size evaluations of the exact inequality (unrounded ratios): **28.9× tighter** on `4x3 J=0.5` (`0.000770` vs `0.022233`), **24.9× tighter** on `3x2 J=1.0` (`0.001642` vs `0.040954`), and **24.7× tighter** on a 25,000-sample ETH-like test ($d=8, |\mathcal{B}|=4$: empirical mean TV `0.00960 <= 0.01167 << 0.28868`).
2. **Exact 3-term decomposition & $O(1/V)$ saddle-point equivalence:**
   $$\|\overline{p}_\omega - g_{\mathrm{full}}(\beta)\|_{\mathrm{TV}} \le \|\overline{p}_\omega - p_{\mathrm{mc}}\|_{\mathrm{TV}} + \|p_{\mathrm{mc}} - g_{\mathrm{erg}}(\beta_{\mathrm{erg}})\|_{\mathrm{TV}} + \|g_{\mathrm{erg}}(\beta_{\mathrm{erg}}) - g_{\mathrm{full}}(\beta)\|_{\mathrm{TV}},$$
   with microcanonical–canonical shift $\mathbb{E}_\omega[O_{\mathrm{mc}}(E)] - g_b(E_0) = \frac{1}{2}(\sigma_E^2 - C_V)\,\partial_E^2 g_b(E_0) + O(V^{-2})$ (verified symbolically in SymPy on $Z(\beta) = (1+e^{-\beta})^N$).
3. **Exact 80-dps RMT reference constants (Atas et al. 2013, verified against `mpmath.quad`):** $\langle r\rangle_{\mathrm{Poisson}} = 2\ln 2 - 1 = 0.3862943611\dots$, 3×3 GOE surmise $\langle r\rangle_{\mathrm{GOE}}^{\mathrm{surmise}} = 4 - 2\sqrt{3} = 0.5358983849\dots$ (vs large-$N$ `0.5307`), 3×3 GUE surmise $\langle r\rangle_{\mathrm{GUE}}^{\mathrm{surmise}} = \frac{2\sqrt{3}}{\pi} - \frac{1}{2} = 0.6026577908\dots$.
4. **SU(2) strong-coupling electric gap:** $\Delta E_\pm(j) = \frac{g^2}{2}\big((j \pm \frac{1}{2})(j \pm \frac{1}{2} + 1) - j(j+1)\big) = +\frac{g^2}{2}(j+\frac{3}{4}),\; -\frac{g^2}{2}(j+\frac{1}{4})$, quantifying the Schrieffer–Wolff hierarchy underlying `arXiv:2502.03533v2` Eq. (4).

---

## Dynamic Primary-Source Printed-PDF Audit (`scripts/audit_literature.py`, `data/audit_report.json`)

Strictly partitioned into `11` `checked_by_calculation` items (**`3` dynamically flagged**, zero hardcoded `verified`/`confirmed` booleans) and `8` `manual_reading_only` items (PDFs downloaded outside repo; PNG pages visually inspected with Ghostscript):

- **Flagged (`error > tolerance`):** `AUD-04` (exact 3×3 GOE surmise `4 - 2*sqrt(3) = 0.535898` vs large-$N$ `0.5307` quoted alongside Eq. (8) of `2308.16202v3` and p. 6 of `2611.26695v2`, `+0.98%`); `AUD-07` (`2611.26695v2` Eq. (14) & fn. 2: $C^\dagger C = \frac{1+\epsilon^2}{2}I$, norm `0.5` at $\epsilon=0$ vs `1.0` at $\epsilon=\pm 1$, by design); `AUD-08` (exact **2× magnetic-prefactor convention difference**: `2308.16202v3` Eq. (2) `-2/g^2 □` and `2603.23948v4` Eq. (1) `-1/g^2 (□+□†) = -2/g^2 □` agree identically, whereas `2502.03533v2` Eq. (1) writes `-1/(2g^2)(□+□†) = -1/g^2 □`).
- **Within tolerance:** `AUD-01` (`PCR-4343` 4×4 $J=1$ Casimir sum `56`), `AUD-02` (`PCR-4343` routing count `82` at $J=1, H=4$), `AUD-03` (`2308.16202v3` $(2^{19}-2)/19 = 27{,}594$), `AUD-05` (`2611.26695v2` $6^5=7{,}776$, $6^6=46{,}656$), `AUD-06` (`2611.26695v2` fn. 3 `6^13 = 1.306e10` vs `~1.3e10`, noting 2 dangling left-boundary links would give `6^15`), `AUD-09` (visual PNG check confirms `2308.16202v3` Eq. (4)–(5) $h_x = 1/(a^2 g^2)$ matches `2603.23948v4` Eq. (3) identically across all 4 neighbor spins `(-2, +1, +1, -1/2)`), `AUD-10` (Poisson `2 ln 2 - 1 = 0.386294`), `AUD-11` (Ising electric mapping `{3/2, 3/4, 0} g^2`).

---

## References & Attribution

- Prior accepted submission **`PCR-4343`**: Q. Qian & H.-M. Yu, *Exact boundary-flux memory from saturated columns and a bulk energy-shell embedding*, [OpenRSI-Foundation/physics-commons#4343](https://github.com/OpenRSI-Foundation/physics-commons/issues/4343) (2026).
- Card sources: S. Majidy et al., *Nat. Rev. Phys.* 5, 689–698 (2023), `arXiv:2306.00054v2`; M. Vaia et al., `arXiv:2611.26695v2` (30 Nov 2026).
- Related LGT thermalization / fragmentation literature: J. Kogut & L. Susskind, *Phys. Rev. D* 11, 395 (1975); Y. Y. Atas et al., *Phys. Rev. Lett.* 110, 084101 (2013); X. Yao, `arXiv:2303.14264v3`; T. Hayata & Y. Hidaka, `arXiv:2305.05950v2`; L. Ebner et al., `arXiv:2308.16202v3`; A. N. Ciavarella, C. W. Bauer & J. C. Halimeh, `arXiv:2502.03533v2`; J.-W. Chen et al., `arXiv:2603.23948v4`.
