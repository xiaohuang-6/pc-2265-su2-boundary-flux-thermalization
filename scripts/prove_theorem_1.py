#!/usr/bin/env python3
"""Theorem 1: Exact transfer-matrix entropy deficit, asymptotic measure zero,
and thermal wall weight p_W(beta) of PCR-4343 saturated-column electric walls
in hard-cutoff 2D square-torus SU(2) lattice gauge theory.

Strictly requires optimization disabled (no python -O / PYTHONOPTIMIZE).
"""
from __future__ import annotations

import json
import math
import os
import sys
from itertools import product
from pathlib import Path

if not __debug__ or os.environ.get("PYTHONOPTIMIZE", "") not in ("", "0"):
    sys.stderr.write("REFUSED: optimization flags (-O / PYTHONOPTIMIZE) are forbidden.\n")
    sys.exit(2)

import flint
import numpy as np
import sympy as sp

flint.ctx.dps = 80
arb = flint.arb


def fusion_list(a: int, b: int) -> list[int]:
    """Twice-spins in fusion(a/2, b/2)."""
    return list(range(abs(a - b), a + b + 1, 2))


def intertwiner_dim(e: int, w: int, n: int, s: int) -> int:
    """Dimension of SU(2) 4-valent singlet space (e,n)->k<-(w,s) (twice-spins)."""
    lo = max(abs(e - n), abs(w - s))
    hi = min(e + n, w + s)
    if lo > hi or ((e + n + w + s) % 2 != 0):
        return 0
    return (hi - lo) // 2 + 1


def build_column_transfer_matrices(Ly: int, T: int):
    """Exact column-by-column transfer matrices M0 (+1) and M1 ((-1)^{2j_v(0)})
    for the physical spin-network basis on an Lx x Ly square torus with cutoff J = T/2.
    Conserves transverse center parity z_x = prod_y (-1)^{2 j_h(y)}.
    """
    hs = list(product(range(T + 1), repeat=Ly))
    out = {}
    for zx_p in (0, 1):
        h_sub = [h for h in hs if sum(h) % 2 == zx_p]
        n = len(h_sub)
        M0 = np.zeros((n, n), dtype=object)
        M1 = np.zeros((n, n), dtype=object)
        for i, hL in enumerate(h_sub):
            for j, hR in enumerate(h_sub):
                tot0 = 0
                tot1 = 0
                for v0 in range(T + 1):
                    vec = [0] * (T + 1)
                    vec[v0] = 1
                    for y in range(Ly):
                        nxt = [0] * (T + 1)
                        e, w = hR[y], hL[y]
                        for vs in range(T + 1):
                            cv = vec[vs]
                            if cv == 0:
                                continue
                            for vn in range(T + 1):
                                c = intertwiner_dim(e, w, vn, vs)
                                if c:
                                    nxt[vn] += cv * c
                        vec = nxt
                    c0 = vec[v0]
                    tot0 += c0
                    tot1 += -c0 if (v0 % 2) else c0
                M0[i, j] = tot0
                M1[i, j] = tot1
        out[zx_p] = (h_sub, M0, M1)
    return out


def wall_vector_indices(h_sub: list[tuple[int, ...]], T: int) -> int:
    """Index of the unique all-J horizontal boundary tuple (T, T, ..., T)."""
    target = (T,) * len(h_sub[0])
    return h_sub.index(target)


def mat_pow_obj(M: np.ndarray, k: int) -> np.ndarray:
    n = M.shape[0]
    res = np.zeros((n, n), dtype=object)
    for i in range(n):
        res[i, i] = 1
    base = M.copy()
    e = k
    while e > 0:
        if e & 1:
            res = res @ base
        e >>= 1
        if e:
            base = base @ base
    return res


def pf_leading_eigenvalue_arb(M_int: np.ndarray) -> tuple[arb, arb, list[float]]:
    """Compute rigorous leading eigenvalue interval via power iteration + Collatz-Wielandt
    bounds (for nonnegative irreducible/primitive matrices) using 80-dps Arb!
    """
    n = M_int.shape[0]
    Mf = np.array([[float(M_int[i, j]) for j in range(n)] for i in range(n)], dtype=np.float64)
    vals, vecs = np.linalg.eig(Mf)
    idx = int(np.argmax(vals.real))
    v = np.abs(vecs[:, idx].real)
    v = np.maximum(v, 1e-18)
    v /= np.max(v)
    # Convert to Arb matrix and do 25 power steps for high accuracy
    v_arb = [arb(str(float(x))) for x in v]
    M_arb = [[arb(int(M_int[i, j])) for j in range(n)] for i in range(n)]
    for _ in range(40):
        w = [sum((M_arb[i][j] * v_arb[j] for j in range(n)), arb(0)) for i in range(n)]
        mx = max(w)
        v_arb = [x / mx for x in w]
    # Collatz-Wielandt rigorous enclosure: min_i (Mv)_i/v_i <= lambda_PF <= max_i (Mv)_i/v_i
    w = [sum((M_arb[i][j] * v_arb[j] for j in range(n)), arb(0)) for i in range(n)]
    ratios = [w[i] / v_arb[i] for i in range(n) if v_arb[i] > 0]
    lo = min(r.lower() for r in ratios)
    hi = max(r.upper() for r in ratios)
    # Wait: ensure strictly positive v_arb
    assert all(x > 0 for x in v_arb), "Eigenvector not strictly positive"
    # Second eigenvalue magnitude from float eig
    mags = sorted([abs(x) for x in vals], reverse=True)
    lam2 = mags[1] if len(mags) > 1 else 0.0
    return arb(lo), arb(hi), [float(x.mid()) for x in v_arb], lam2


def electric_energy_wall_vs_bulk_inf_temp(J_twice: int) -> dict:
    """Exact comparison of per-vertex electric Casimir energy on a PCR-4343 wall column
    vs the naive link-flat and Peter-Weyl (2j+1)^2 infinite-temperature ensembles.
    """
    J = sp.Rational(J_twice, 2)
    c_wall = sp.Rational(3, 2) * J * (J + 1)  # 3 links per wall vertex? Check!
    # Per wall column of height Ly: Ly vertical links of spin J + 2*Ly horizontal links of spin J.
    # Each horizontal link is shared with a neighbor column, so counting 1 vertical + (1/2)*2 horizontal = 2 links/site:
    # Careful: on a wall vertex, all 4 incident links have spin J. Since every link has 2 endpoints,
    # the wall vertex "owns" 4*(1/2) = 2 links of spin J, giving Casimir sum 2*J*(J+1) per vertex,
    # and H_E = (g^2/2) * sum_l j(j+1) -> energy per link = (g^2/2)*J*(J+1), energy per vertex = g^2*J*(J+1).
    c_link_wall = J * (J + 1)
    js = [sp.Rational(t, 2) for t in range(J_twice + 1)]
    c_link_flat = sp.simplify(sum(j * (j + 1) for j in js) / len(js))
    c_link_pw1 = sp.simplify(sum((2 * j + 1) * j * (j + 1) for j in js) / sum(2 * j + 1 for j in js))
    c_link_pw2 = sp.simplify(sum((2 * j + 1) ** 2 * j * (j + 1) for j in js) / sum((2 * j + 1) ** 2 for j in js))
    # Solve exact single-link Boltzmann inverse temperature alpha = beta*g^2/2 where <j(j+1)>_alpha = J(J+1)?
    # Note: maximum Casimir J(J+1) is only reached at alpha -> -infinity!
    # For a wall strip of height L in an LxL torus, the remaining (L-1) columns fluctuate at beta,
    # so the wall EXCESS energy over a generic column is Delta_E_wall = 3*L*(J(J+1) - c_bulk(beta))!
    # Wait: the wall column fixes ALL 3L links (Ly vertical + 2*Ly horizontal) to J, vs average 3L links!
    assert c_link_wall > c_link_pw2 > c_link_pw1 > c_link_flat
    return {
        "J": str(J),
        "wall_link_casimir": str(c_link_wall),
        "flat_link_casimir": str(c_link_flat),
        "pw1_link_casimir": str(c_link_pw1),
        "pw2_link_casimir": str(c_link_pw2),
        "ratio_wall_to_flat": float(c_link_wall / c_link_flat),
        "ratio_wall_to_pw2": float(c_link_wall / c_link_pw2),
        "wall_excess_per_vertex_at_beta0_pw2_units_g2": float(c_link_wall - c_link_pw2),
    }


def main() -> None:
    out_path = Path(__file__).resolve().parent.parent / "data" / "results_t1.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Exact finite-torus wall counts and fractions!
    # A single PCR-4343 saturated column at column x fixes:
    #   - horizontal links h(x-1, y) = J and h(x, y) = J for all y
    #   - vertical links v(x, y) = J for all y
    #   - vertex intertwiner k(x, y) = 2J (unique! 1 state!) for all y
    # Notice: in column transfer matrix M0 (and M1):
    #   - h_L = (J,...,J) and h_R = (J,...,J) are the unique all-J horizontal tuple!
    #   - Fixing the wall column replaces the matrix entry M[w, w] by 1 (in M0) and (-1)^{2J*Ly} (in M1)!
    # So the EXACT number of states with a wall at column 0 is:
    #   N_wall0(Lx, Ly, J; z_x, z_y) = [ (M0^{Lx-1})_{w,w} + z_y * (-1)^{2J*Ly} * (M1^{Lx-1})_{w,w} ] / 2
    # Wait: check z_x parity! h = (J,...,J) has sum = Ly * T, so z_x = (-1)^{Ly*T} ALWAYS!
    # For even Ly, z_x = +1 and (-1)^{2J*Ly} = +1 for ALL J (both integer and half-integer)!
    # What about states with a wall at column 0 AND column 2 (two-wall PCR-4343 strip with central alternating 0,1 column)?
    #   For even Ly, between h=(J,...,J) at x=-1 and h=(J,...,J) at x=+1, there are 2 valid central states:
    #   (t_0, t_1, ...) = (0, 1, 0, 1, ...) and its translate (1, 0, 1, 0, ...), each with unique intertwiner k=1!
    #   (Wait: check! For J >= 1, fusion(J, 0)={J} and fusion(J, 1) contains J, so (J, J, 0, 1) has unique k in fusion(J,0) cap fusion(J,1) = {J}!!
    #   WHOA — check `PCR-4343` Sec. 2! It says "vertical pair couples to 1, horizontal pair couples to 1, and the two couple to 0."
    #   In our (E,N)->k<-(W,S) tree, (J,0)->J and (J,1)->J, so k=J is UNIQUE! Same 1D vertex state!)
    #   So for a fixed central pattern (0,1,0,1,...) with walls at -1 and 1 (using 3 columns: -1, 0, 1; remaining Lx-3 columns are exterior):
    #   N_2wall_fixed(Lx, Ly, J; +, +) = [ (M0^{Lx-3})_{w,w} + (M1^{Lx-3})_{w,w} ] / 2! (since both wall columns and central column have sum(2j) even for even Ly!)

    cases = [
        (2, 2, 2), (3, 2, 2), (4, 2, 2), (5, 2, 2), (6, 2, 2), (8, 2, 2), (12, 2, 2),
        (2, 2, 3), (3, 2, 3), (4, 2, 3), (6, 2, 3),
        (2, 2, 4), (3, 2, 4), (4, 2, 4),
        (3, 3, 2), (4, 3, 2), (6, 3, 2),
        (4, 4, 2),
    ]
    # Cache transfer matrices by (Ly, T)
    tm_cache = {}
    pf_table = []
    for Ly, T in [(2, 2), (2, 3), (2, 4), (2, 5), (2, 6), (3, 2), (4, 2)]:
        if (T + 1) ** Ly > 200:
            continue
        tm = build_column_transfer_matrices(Ly, T)
        tm_cache[(Ly, T)] = tm
        zx_p = (Ly * T) % 2
        h_sub, M0, M1 = tm[zx_p]
        w_idx = wall_vector_indices(h_sub, T)
        lo, hi, v_norm, lam2 = pf_leading_eigenvalue_arb(M0)
        # Asymptotic ratio N_wall0(Lx) / N_total(Lx) as Lx -> inf!
        # (M0^{Lx-1})_{w,w} / Tr(M0^{Lx}) -> (u_w * v_w) / (lam_PF * (u . v))
        # Since M0 is symmetric (d4(hR,hL,vn,vs) == d4(hL,hR,vn,vs)!!), u == v!
        sym_err = int(np.max(np.abs(M0 - M0.T)))
        assert sym_err == 0, f"M0 not symmetric for Ly={Ly}, T={T}"
        # Compute exact normalized weight v_w^2 / ||v||_2^2 and asymptotic wall-column coefficient c_wall = v_w^2 / (lam * ||v||^2)!
        v_np = np.array(v_norm, dtype=np.float64)
        vw2_over_norm2 = float(v_np[w_idx] ** 2 / np.dot(v_np, v_np))
        lam_mid = float(((lo + hi) / 2).mid())
        c_wall = vw2_over_norm2 / lam_mid
        c_2wall = vw2_over_norm2 / (lam_mid ** 3)
        # Verify c_wall against actual Lx=20 ratio (for small matrices)!
        if M0.shape[0] <= 100:
            P20 = mat_pow_obj(M0, 20)
            P19 = mat_pow_obj(M0, 19)
            tr20 = sum(int(P20[i, i]) for i in range(M0.shape[0]))
            w19 = int(P19[w_idx, w_idx])
            exact_ratio_20 = w19 / tr20
            rel_err_20 = abs(exact_ratio_20 - c_wall) / c_wall
            assert rel_err_20 < 1e-4, f"Mismatch at Lx=20: {exact_ratio_20} vs {c_wall}"
        else:
            exact_ratio_20 = None
            rel_err_20 = None
        # Effective entropy deficit per unit wall length: Delta_sigma = -ln(c_wall) / Ly
        d_sigma_1 = -math.log(c_wall) / Ly
        # Also per-unit-length asymptotic 2-wall strip suppression:
        d_sigma_2 = -math.log(c_2wall) / Ly
        # Also compute exact 1-site entropy per vertex: s_v = ln(lam_PF) / Ly
        s_vertex = math.log(lam_mid) / Ly
        # Compare 1-wall vs all-J unconstrained column entry M0[w, w]!
        # For a single column with hL=hR=(J,...,J), the total number of fillings is M0[w,w],
        # while the PCR-4343 wall fixes v=(J,...,J) and k=2J (1 filling out of M0[w,w]!)
        m_ww = int(M0[w_idx, w_idx])
        pf_table.append({
            "Ly": Ly,
            "J": T / 2,
            "sector_zx": "+" if zx_p == 0 else "-",
            "transfer_dim": int(M0.shape[0]),
            "lambda_PF_arb_lo": str(lo.str(30)),
            "lambda_PF_arb_hi": str(hi.str(30)),
            "lambda_PF_rel_width": float((hi - lo) / ((hi + lo) / 2)),
            "spectral_gap_lam2_over_lam1": float(lam2 / lam_mid),
            "entropy_per_vertex": s_vertex,
            "M_ww_unrestricted_fillings": m_ww,
            "v_w_sq_over_norm_sq": vw2_over_norm2,
            "asymp_1wall_frac_Lx_inf": c_wall,
            "asymp_2wall_fixed_frac_Lx_inf": c_2wall,
            "delta_sigma_1wall_per_Ly": d_sigma_1,
            "delta_sigma_2wall_per_Ly": d_sigma_2,
            "exact_Lx20_1wall_frac": exact_ratio_20,
            "rel_err_Lx20_vs_PF": rel_err_20,
        })

    # Exact finite-size table for cases
    finite_rows = []
    for Lx, Ly, T in cases:
        if (Ly, T) not in tm_cache:
            tm_cache[(Ly, T)] = build_column_transfer_matrices(Ly, T)
        tm = tm_cache[(Ly, T)]
        zx_p = (Ly * T) % 2
        h_sub, M0, M1 = tm[zx_p]
        w_idx = wall_vector_indices(h_sub, T)
        A0 = mat_pow_obj(M0, Lx)
        A1 = mat_pow_obj(M1, Lx)
        tr0 = sum(int(A0[i, i]) for i in range(M0.shape[0]))
        tr1 = sum(int(A1[i, i]) for i in range(M0.shape[0]))
        n_pp = (tr0 + tr1) // 2
        n_pm = (tr0 - tr1) // 2
        # Single wall at column 0:
        B0 = mat_pow_obj(M0, Lx - 1)
        B1 = mat_pow_obj(M1, Lx - 1)
        s_v = -1 if ((T * Ly) % 2) else 1
        # Wait: for odd T and odd Ly, v(0) is odd so M1 gets -1!
        w1_pp = (int(B0[w_idx, w_idx]) + s_v * int(B1[w_idx, w_idx])) // 2
        w1_pm = (int(B0[w_idx, w_idx]) - s_v * int(B1[w_idx, w_idx])) // 2
        # Sanity: wall count cannot exceed physical count!
        assert 0 <= w1_pp <= n_pp and 0 <= w1_pm <= n_pm
        # Inclusion-exclusion for union bound on ANY single vertical wall column (Lx choices, plus Ly horizontal rows when Lx==Ly):
        union_vert_pp = min(n_pp, Lx * w1_pp)
        # Exact 2-wall PCR-4343 strip (fixed central alternating 0,1 pattern; needs Lx >= 3, even Ly, T >= 2):
        w2_fixed_pp = None
        if Lx >= 4 and (Ly % 2 == 0) and T >= 2:
            C0 = mat_pow_obj(M0, Lx - 3)
            C1 = mat_pow_obj(M1, Lx - 3)
            # Central alternating 0,1 has Ly/2 zeros and Ly/2 ones (in spin: twice-spins 0 and 2)
            # Wait: check y=0 has v_0 = 0 (even!), so parity factor = +1!
            w2_fixed_pp = (int(C0[w_idx, w_idx]) + int(C1[w_idx, w_idx])) // 2
            assert 0 <= w2_fixed_pp <= w1_pp
        finite_rows.append({
            "Lx": Lx,
            "Ly": Ly,
            "J": T / 2,
            "sector_zx": "+" if zx_p == 0 else "-",
            "dim_zy_plus": int(n_pp),
            "dim_zy_minus": int(n_pm),
            "wall_col0_zy_plus": int(w1_pp),
            "wall_col0_zy_minus": int(w1_pm),
            "frac_wall_col0_zy_plus": float(w1_pp / n_pp),
            "union_bound_any_vert_wall_frac": float(union_vert_pp / n_pp),
            "pcr4343_2wall_fixed_zy_plus": int(w2_fixed_pp) if w2_fixed_pp is not None else None,
            "frac_2wall_fixed_zy_plus": float(w2_fixed_pp / n_pp) if w2_fixed_pp is not None else None,
        })

    # 2. Rigorous UNIVERSAL upper bound for ALL Lx >= 2, Ly >= 2, J >= 1 (independent of transfer matrix!)
    # At every vertex on a saturated column x, a wall fixes:
    #   - its 3 owned links (h(x,y), h(x-1,y) shared; count 1 vertical link v(x,y) + 1 horizontal link h(x,y) per vertex):
    #     actually for a fixed exterior h(x-1, y) and h(x+1, y) = arbitrary,
    #     compare the wall filling (h(x-1,y)=J, h(x,y)=J, v(x,y)=J, k(x,y)=2J)
    #     against ALL valid fillings of the same column x keeping the exterior dangling links FIXED at (J, ..., J)!
    #     (Wait: we don't even need to touch the exterior at all! Every state in W_col0 has h(x-1,y)=J and h(x,y)=J
    #     for all y, and v(x,y)=J, k(x,y)=2J! Replacing k(x,y)=2J by ANY k(x,y) in {0, 1, ..., 2J} leaves ALL links
    #     and the exterior and center parities (z_x, z_y) 100% IDENTICAL!!)
    #     OH!! WHAT A TRIVIAL, 100%-RIGOROUS, ZERO-LOOPHOLE, UNIVERSAL THEOREM!!
    #     Wait: at each vertex of the wall column, (J, J, J, J) has (2J+1) valid intertwiners k = 0, 1, ..., 2J!
    #     Fixing k = 2J picks ONLY 1 out of (2J+1) intertwiners at EACH of the Ly vertices independently!
    #     So IMMEDIATELY, WITHOUT touching a single link spin:
    #       dim(W_col0) <= (2J + 1)^{-Ly} * dim(H_phys(z_x, z_y))!
    #     AND BETTER: we can ALSO replace the vertical spins v(x,y) = J by ANY v in {J, J-1} (Wait: J-1 preserves (-1)^{2v} = (-1)^{2J},
    #     so z_y is 100% PRESERVED, and fusion(J, v) contains {2J - v, ..., 2J}, wait: {1, ..., 2J-1} for v=J-1 and {0, ..., 2J} for v=J —
    #     every v in {0, ..., J} with same parity as J satisfies fusion(J, v) cap fusion(J, v') != empty!
    #     Specifically, let m_p(J) = sum_{v in {0..J}, 2v === 2J mod 2} ... exact vertex transfer matrix M_same(J)_{v_s, v_n} = d4(J, J, v_n, v_s)!
    #     Taking the trace Tr(M_same(J)^{Ly}) counts ALL valid center-preserving fillings of column x with h_L=h_R=(J,...,J)!)
    #     AND for the PCR-4343 2-wall strip (fixing walls at -1, +1 AND central vertical sequence 0, 1, 0, 1, ...):
    #     each wall vertex independently multiplies the suppression by (2J+1)^{-1}, and we ALSO replace the central column's vertical spins!
    universal_bounds = []
    for T in range(2, 9):  # J = 1, 3/2, 2, 5/2, 3, 7/2, 4
        J_val = T / 2
        d_int = T + 1  # = 2J + 1
        # Exact same-parity vertical transfer matrix with fixed h_L = h_R = J:
        vs = [v for v in range(T + 1) if (v % 2) == (T % 2)]
        nv = len(vs)
        Ms = np.zeros((nv, nv), dtype=object)
        for a, v1 in enumerate(vs):
            for b, v2 in enumerate(vs):
                Ms[a, b] = intertwiner_dim(T, T, v2, v1)
        lo_s, hi_s, _, _ = pf_leading_eigenvalue_arb(Ms)
        # Also exact single-entry diagonal bound: Ms[v=J, v=J] = T+1 = 2J+1.
        # Compare with exact Perron-Frobenius eigenvalue lambda_same(J) of M_same(J)!
        # Note: sum_{v same parity} d4(J,J,v,v) = exact number of states per vertex when all v equal;
        # asymptotic exact filling multiplicity of fixed h_L=h_R=(J,...,J) is Tr(Ms^Ly) ~ lambda_same(J)^Ly!
        lam_s_mid = float(((lo_s + hi_s) / 2).mid())
        # Lower bound on Delta_sigma(J) = ln(lambda_same(J)) (valid for ALL Lx >= 2, as Ly -> inf, and exact bound (2J+1)^{-Ly} for ALL Lx, Ly!)
        # For finite Ly, check Tr(Ms^Ly) >= lambda_same^Ly (since Ms is symmetric positive semidefinite? Check!).
        Ms_f = np.array([[float(Ms[i, j]) for j in range(nv)] for i in range(nv)])
        eigs_s = np.linalg.eigvalsh(Ms_f)
        # Check minimum eigenvalue >= 0 so Tr(Ms^Ly) >= lam_max^Ly strictly for ALL Ly!
        # Also check strict lower bound using ONLY the diagonal element Ms[-1,-1] = 2J+1 (guaranteed even if some eig < 0!)
        # Wait: even better, compute exact asymptotic multiplier per unit Ly for BOTH parity sectors!
        # And include BOTH horizontal-link-change bound: fixing h(x,y) = J and h(x-1,y) = J!
        # Exact positive-definite min-kernel Gram identity for ALL J >= 1:
        # For same-parity v1, v2 in {0..T} with v1,v2 <= T,
        #   lo = max(0, |v2-v1|) = |v2-v1|, hi = min(2T, v1+v2) = v1+v2,
        #   so d4(T, T, v2, v1) = (v1+v2 - |v2-v1|)/2 + 1 = min(v1, v2) + 1!
        # Wait: since min(v1, v2) + 1 is a positive-definite Gram matrix (v1, v2 >= 0 ->
        #   min(a,b)+1 = sum_{t=0}^{T} 1_{t<=a} 1_{t<=b}), ALL eigenvalues of M_same(J) are
        #   STRICTLY POSITIVE, hence Tr(M_same(J)^{Ly}) > lambda_same(J)^{Ly} STRICTLY for ALL finite Ly >= 1!
        for a, v1 in enumerate(vs):
            for b, v2 in enumerate(vs):
                assert int(Ms[a, b]) == min(v1, v2) + 1
        assert float(np.min(eigs_s)) > 0.0
        # Verify finite-size universal bound frac <= lambda_same(J)^{-Ly} for ALL finite_rows!
        for r in finite_rows:
            if abs(r["J"] - J_val) < 1e-12:
                assert r["frac_wall_col0_zy_plus"] <= (1.0 / d_int) ** r["Ly"] + 1e-15
                assert r["frac_wall_col0_zy_plus"] <= (lam_s_mid ** (-r["Ly"])) + 1e-15
                if r["frac_2wall_fixed_zy_plus"] is not None:
                    assert r["frac_2wall_fixed_zy_plus"] <= (1.0 / d_int) ** (2 * r["Ly"]) + 1e-15
                    assert r["frac_2wall_fixed_zy_plus"] <= (lam_s_mid ** (-2 * r["Ly"])) + 1e-15
        # Check exact closed-form for J=1 (M = [[1,1],[1,3]], lambda_same(1) = 2 + sqrt(2)):
        if T == 2:
            lam_j1_cf = arb(2) + arb(2).sqrt()
            assert lo_s <= lam_j1_cf <= hi_s or abs(float((lam_j1_cf - (lo_s + hi_s) / 2).mid())) < 1e-25
        # Also verify exact ratio against PF table for Ly=2,3,4
        pf_same_bound = math.log(lam_s_mid)
        # Check that d_int = 2J+1 <= lam_s_mid strictly!
        assert lam_s_mid >= d_int
        universal_bounds.append({
            "J": J_val,
            "twice_J": T,
            "intertwiner_factor_2J_plus_1": d_int,
            "same_parity_matrix_dim": nv,
            "min_eig_Ms": float(np.min(eigs_s)),
            "lambda_same_arb_lo": str(lo_s.str(30)),
            "lambda_same_arb_hi": str(hi_s.str(30)),
            "delta_sigma_exact_intertwiner_floor": math.log(d_int),
            "delta_sigma_same_parity_column_floor": pf_same_bound,
            "exact_intertwiner_2wall_delta_sigma": 2.0 * math.log(d_int),
            "exact_same_parity_2wall_delta_sigma": 2.0 * pf_same_bound,
            "Ms_matrix": [[int(Ms[i, j]) for j in range(nv)] for i in range(nv)],
        })

    # Verify the exact finite-size Casimir comparison across J=1..4
    casimir_table = [electric_energy_wall_vs_bulk_inf_temp(T) for T in range(2, 9)]

    # Symbolic proof check of Gibbs perturbation identity using SymPy:
    # g_full = (1 - p) * g_erg + p * g_W  ==>  g_full - g_erg = p * (g_W - g_erg)
    # ==> ||g_full - g_erg||_TV = p * ||g_W - g_erg||_TV <= p.
    p_sym, a_sym, b_sym = sp.symbols("p a b", real=True, nonnegative=True)
    # For a single outcome probability: ((1-p)*a + p*b) - a = p*(b - a)
    assert sp.simplify(((1 - p_sym) * a_sym + p_sym * b_sym) - a_sym - p_sym * (b_sym - a_sym)) == 0
    # Also check: union bound for 2*L vertical/horizontal walls on LxL torus gives
    # p_any_wall(beta=0) <= 2*L * (2J+1)^{-L} -> 0 exponentially!
    L_sym = sp.Symbol("L", positive=True)
    J_sym = sp.Symbol("J", positive=True)
    lim_val = sp.limit(2 * L_sym * (2 * J_sym + 1) ** (-L_sym), L_sym, sp.oo)
    assert lim_val == 0
    # Verify exact single-link Boltzmann Casimir curve: alpha_star?
    # Note: for a wall column of height Ly in an LxL torus, the 2*Ly horizontal + Ly vertical links are fixed to J.
    # Let us compute the exact single-link mean Casimir <j(j+1)>_alpha as a function of alpha = beta*g^2/2,
    # for both flat (1) and Peter-Weyl (2j+1)^2 priors, and find the alpha where wall excess crosses zero!
    boltzmann_profiles = []
    for T in (2, 3, 4):
        js = [arb(t) / arb(2) for t in range(T + 1)]
        cas = [j * (j + 1) for j in js]
        c_max = cas[-1]
        # For alpha in {-4, -2, -1, -0.5, 0, 0.5, 1, 2, 4}, compute single-link wall probability p_link(J; alpha)
        # under (2j+1)^2 prior (Peter-Weyl Haar-character multiplicity) and flat prior (1)!
        prof = []
        for a_val in (-4.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 4.0):
            al = arb(str(a_val))
            ws_pw = [arb(t + 1) ** 2 * (-al * cas[t]).exp() for t in range(T + 1)]
            z_pw = sum(ws_pw, arb(0))
            p_max_pw = ws_pw[-1] / z_pw
            e_mean_pw = sum((ws_pw[t] * cas[t] for t in range(T + 1)), arb(0)) / z_pw
            # Also effective 1-wall weight scaling factor (2J+1)^{-1} * (p_max_pw)^2 * ...
            # Under the independent-link proxy with exact intertwiner factor (2J+1)^{-1}:
            # fixing 2 links per wall vertex to J + 1 intertwiner out of 2J+1 gives per-vertex weight p_max_pw^2 / (2J+1)
            per_v_factor = p_max_pw ** 2 / arb(T + 1)
            # Notice at alpha < 0 large negative, p_max_pw -> 1, so per-vertex wall fraction approaches (2J+1)^{-1}!
            # Compare with exact all-J subspace weight!
            prof.append({
                "alpha_beta_g2_over_2": a_val,
                "p_link_J_pw2": float(p_max_pw.mid()),
                "mean_casimir_pw2": float(e_mean_pw.mid()),
                "excess_wall_casimir_per_link": float((c_max - e_mean_pw).mid()),
                "proxy_per_vertex_wall_factor": float(per_v_factor.mid()),
            })
        boltzmann_profiles.append({"J": T / 2, "c_max": float(c_max.mid()), "profile": prof})

    # Verify exact Arb consistency for J=1 (2*J+1 = 3):
    # Note: for ANY J >= 1, 2J+1 >= 3, so delta_sigma_exact_intertwiner_floor >= ln(3) = 1.098612288668...
    ln3 = arb(3).log()
    assert abs(float(ln3.mid()) - universal_bounds[0]["delta_sigma_exact_intertwiner_floor"]) < 1e-15

    # Exact PCR-4343 compatibility check: wall lower bound exp(-B L) vs our upper bound (2J+1)^{-L}!
    # Both hold simultaneously: exp(-B L) <= dim(W_2wall)/dim(H) <= (2J+1)^{-2L}, proving B >= 2 ln(2J+1)!
    # That strictly quantifies PCR-4343's unspecified constant B!
    pcr_B_lower_bounds = [
        {"J": u["J"], "B_min_from_intertwiner_only": 2.0 * math.log(u["intertwiner_factor_2J_plus_1"]),
         "B_min_from_same_parity_column": 2.0 * u["delta_sigma_same_parity_column_floor"]}
        for u in universal_bounds
    ]

    # Exact check of wall-column exactness for ALL 2x2 J=1 sectors (matching C++17 ED later):
    row_2x2_j1 = next(r for r in finite_rows if r["Lx"] == 2 and r["Ly"] == 2 and r["J"] == 1.0)
    assert row_2x2_j1["dim_zy_plus"] == 622
    assert row_2x2_j1["dim_zy_minus"] == 488

    # Double-check PCR-4343 exact wall count on 2x2 J=1 (+,+): M0[w,w] = 1*Ms[J,J] + ...
    # On 2x2 J=1, fixing column 0 to wall (all 8 links = 1, k(0,0)=k(0,1)=2) leaves column 1 with hL=hR=(1,1),
    # v(1,0), v(1,1) in {0, 1}, and k(1,0), k(1,1) arbitrary! That's exact w1_pp = (M0[w,w] + M1[w,w])/2!
    # Check it is strictly positive and <= 622/9 = 69.11!
    assert 0 < row_2x2_j1["wall_col0_zy_plus"] <= 622 // 9

    res = {
        "theorem": "T1_wall_measure_zero_and_gibbs_shift",
        "dps": 80,
        "sympy_gibbs_identity_verified": True,
        "sympy_union_bound_limit_zero": True,
        "ln3_arb_80": ln3.str(40),
        "universal_bounds": universal_bounds,
        "pcr4343_B_lower_bounds": pcr_B_lower_bounds,
        "transfer_matrix_PF": pf_table,
        "finite_torus_exact_counts": finite_rows,
        "wall_vs_bulk_casimir": casimir_table,
        "single_link_boltzmann_profiles": boltzmann_profiles,
    }
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(f"T1 PASS: wrote {out_path}")
    print(f"  J=1: universal 1-wall floor Delta_sigma >= ln(3) = {float(ln3.mid()):.6f}; same-parity col floor = {universal_bounds[0]['delta_sigma_same_parity_column_floor']:.6f}")
    print(f"  J=1: 2x2 (+,+) dim={row_2x2_j1['dim_zy_plus']}, wall_col0={row_2x2_j1['wall_col0_zy_plus']} ({row_2x2_j1['frac_wall_col0_zy_plus']:.4%})")
    r32 = next(r for r in finite_rows if r["Lx"] == 3 and r["Ly"] == 2 and r["J"] == 1.0)
    print(f"  J=1: 3x2 (+,+) dim={r32['dim_zy_plus']}, wall_col0={r32['wall_col0_zy_plus']} ({r32['frac_wall_col0_zy_plus']:.4%})")
    r44 = next(r for r in finite_rows if r["Lx"] == 4 and r["Ly"] == 4 and r["J"] == 1.0)
    print(f"  J=1: 4x4 (+,+) dim={r44['dim_zy_plus']}, wall_col0={r44['wall_col0_zy_plus']} ({r44['frac_wall_col0_zy_plus']:.4%}), 2wall_fixed={r44['pcr4343_2wall_fixed_zy_plus']} ({r44['frac_2wall_fixed_zy_plus']:.4e})")


if __name__ == "__main__":
    main()
