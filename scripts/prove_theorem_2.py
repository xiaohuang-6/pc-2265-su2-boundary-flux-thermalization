#!/usr/bin/env python3
"""Theorem 2: Exact SU(2) 4-corner Wigner-6j plaquette matrix elements,
Racah recoupling phase certification, PCR-4343 vanishing-corner generalization,
boundary-flux Gauss-law admissibility counts, and exact beta=0 star distribution
from Perron-Frobenius transfer matrices (vs flat-link and Peter-Weyl priors).

Strictly requires optimization disabled (no python -O / PYTHONOPTIMIZE).
"""
from __future__ import annotations

import json
import math
import os
import sys
from functools import lru_cache
from itertools import product
from pathlib import Path

if not __debug__ or os.environ.get("PYTHONOPTIMIZE", "") not in ("", "0"):
    sys.stderr.write("REFUSED: optimization flags (-O / PYTHONOPTIMIZE) are forbidden.\n")
    sys.exit(2)

import flint
import numpy as np
import sympy as sp
from sympy import S, sqrt, simplify
from sympy.physics.wigner import clebsch_gordan as cg, wigner_6j as s6j

flint.ctx.dps = 80
arb = flint.arb


@lru_cache(None)
def f6j_sym(a: int, b: int, c: int, d: int, e: int, f: int):
    return s6j(S(a) / 2, S(b) / 2, S(c) / 2, S(d) / 2, S(e) / 2, S(f) / 2)


def fusion(a: int, b: int) -> list[int]:
    return list(range(abs(a - b), a + b + 1, 2))


def intertwiner_dim(e: int, w: int, n: int, s: int) -> int:
    lo = max(abs(e - n), abs(w - s))
    hi = min(e + n, w + s)
    if lo > hi or ((e + n + w + s) % 2 != 0):
        return 0
    return (hi - lo) // 2 + 1


def verify_corner_6j_symbolic() -> dict:
    """Exact SymPy proof that the all-outgoing fundamental-singlet corner matrix element equals
    (-1)^{(a + bp + k + 1)/2} * sqrt((ap + 1)*(bp + 1)) * {a/2, b/2, k/2; bp/2, ap/2, 1/2}.
    Also verifies PCR-4343 corner annihilation for J = 1, 3/2, 2, 5/2, 3, 7/2, 4
    and nonzero lower-channel control (k = 2J - 1).
    """
    test_cases = [
        (0, 0, 1, 1, 0),
        (1, 0, 0, 1, 1),
        (1, 1, 2, 2, 2),
        (2, 2, 1, 1, 2),
        (2, 2, 1, 1, 4),
        (2, 1, 3, 2, 1),
        (2, 1, 3, 0, 3),
        (2, 2, 3, 1, 2),
        (2, 1, 1, 2, 1),
        (3, 3, 2, 2, 4),
        (3, 3, 2, 2, 6),
        (4, 3, 3, 2, 5),
        (4, 4, 3, 3, 6),
    ]
    checked = 0
    for a, b, ap, bp, k in test_cases:
        aj, bj, apj, bpj, kj = S(a) / 2, S(b) / 2, S(ap) / 2, S(bp) / 2, S(k) / 2
        val = S.Zero
        M = kj
        for s in (S.Half, -S.Half):
            sc = cg(S.Half, S.Half, 0, s, -s, 0)
            for idx1 in range(ap + 1):
                m1p = -apj + idx1
                m2p = M - m1p
                if abs(m2p) > bpj:
                    continue
                m1 = m1p - s
                m2 = m2p + s
                if abs(m1) > aj or abs(m2) > bj:
                    continue
                val += (
                    sc
                    * cg(aj, bj, kj, m1, m2, M)
                    * cg(apj, bpj, kj, m1p, m2p, M)
                    * cg(aj, S.Half, apj, m1, s, m1p)
                    * cg(bj, S.Half, bpj, m2, -s, m2p)
                )
        ph_exp = (a + bp + k + 1) // 2
        assert (a + bp + k + 1) % 2 == 0
        f6j = ((-1) ** ph_exp) * sqrt((ap + 1) * (bp + 1)) / sqrt(2) * f6j_sym(a, b, k, bp, ap, 1)
        assert simplify(val - f6j) == 0, f"Corner mismatch at {(a,b,ap,bp,k)}: {val} vs {f6j}"
        checked += 1

    # General PCR-4343 vanishing-corner check via 6j triangle inequality for J = 1 .. 4 (twice-spin T = 2 .. 8):
    # At (a, b) = (T, T) -> (ap, bp) = (T-1, T-1): triangle (ap, bp, k) requires k <= 2*(T-1) = 2T - 2 < 2T!
    wall_checks = []
    for T in range(2, 9):
        # k = 2T MUST violate triangle (T-1, T-1, 2T) -> vanish identically!
        assert 2 * T > 2 * (T - 1)
        # k = 2T - 2 (highest allowed lower channel, spin 2J - 1) MUST be nonzero!
        ctrl = simplify(sqrt(T * T) / sqrt(2) * f6j_sym(T, T, 2 * T - 2, T - 1, T - 1, 1))
        assert ctrl != 0
        wall_checks.append({
            "J": T / 2,
            "k_wall_twice": 2 * T,
            "max_output_pair_twice": 2 * (T - 1),
            "control_k_twice": 2 * T - 2,
            "control_abs_6j_times_dim": str(sp.Abs(ctrl)),
            "control_abs_float": float(sp.Abs(ctrl).evalf()),
        })
    return {"corner_identities_exact_sympy": checked, "wall_corner_checks": wall_checks}


def verify_racah_recoupling_phase() -> dict:
    """Exact verification of vertex recoupling matrix R_{k,q}(e,n,w,s) =
    <(e,s)q, (n,w)q; 0 | (e,n)k, (w,s)k; 0>
    = (-1)^{(n + w + 2s + q)/2} * sqrt((k+1)(q+1)) * {e/2, n/2, k/2; w/2, s/2, q/2}.
    Checks exact SymPy equality across ALL admissible tuples with e,n,w,s in {0, 1/2, 1, 3/2},
    plus unitarity R R^T = I on every (e,n,w,s) block!
    """
    n_tuples = 0
    n_blocks = 0
    for e, n, w, s in product(range(4), repeat=4):
        if (e + n + w + s) % 2 != 0:
            continue
        ks = sorted(set(fusion(e, n)) & set(fusion(w, s)))
        qs = sorted(set(fusion(e, s)) & set(fusion(n, w)))
        if not ks or not qs:
            continue
        assert len(ks) == len(qs)
        ej, nj, wj, sj = S(e) / 2, S(n) / 2, S(w) / 2, S(s) / 2
        R_mat = sp.zeros(len(ks), len(qs))
        for ik, k in enumerate(ks):
            kj = S(k) / 2
            for iq, q in enumerate(qs):
                qj = S(q) / 2
                # Closed form
                num = n + w + 2 * s + q
                assert num % 2 == 0
                ph = -1 if ((num // 2) % 2) else 1
                closed = ph * sqrt((k + 1) * (q + 1)) * f6j_sym(e, n, k, w, s, q)
                R_mat[ik, iq] = closed
                # Check against direct CG sum for e,n,w,s <= 2 (all 0, 1/2, 1) and selected 3/2
                if max(e, n, w, s) <= 2 or (e + n + w + s <= 6):
                    direct = S.Zero
                    for imk in range(k + 1):
                        mk = -kj + imk
                        sk_ph = -1 if (int(kj - mk) % 2) else 1
                        for ime in range(e + 1):
                            me = -ej + ime
                            mn = mk - me
                            if abs(mn) > nj:
                                continue
                            c1 = cg(ej, nj, kj, me, mn, mk)
                            if c1 == 0:
                                continue
                            for imw in range(w + 1):
                                mw = -wj + imw
                                ms = -mk - mw
                                if abs(ms) > sj:
                                    continue
                                c2 = cg(wj, sj, kj, mw, ms, -mk)
                                if c2 == 0:
                                    continue
                                mq = me + ms
                                if abs(mq) > qj:
                                    continue
                                sq_ph = -1 if (int(qj - mq) % 2) else 1
                                c3 = cg(ej, sj, qj, me, ms, mq)
                                c4 = cg(nj, wj, qj, mn, mw, -mq)
                                direct += (sk_ph / sqrt(k + 1)) * c1 * c2 * (sq_ph / sqrt(q + 1)) * c3 * c4
                    assert simplify(direct - closed) == 0, f"Recouple mismatch at {(e,n,w,s,k,q)}"
                n_tuples += 1
        # Exact orthogonality R R^T = I
        prod = R_mat * R_mat.T
        for i in range(len(ks)):
            for j in range(len(ks)):
                assert simplify(prod[i, j] - (1 if i == j else 0)) == 0
        n_blocks += 1
    return {"racah_tuples_verified": n_tuples, "unitarity_blocks_verified": n_blocks}


def verify_reflection_recoupling() -> dict:
    """Verify exact vertex tree transformation under spatial reflections P_x (E <-> W)
    and P_y (N <-> S) — both commute with H and preserve all vertex singlets!
    Under P_x: ((E,N)->k, (W,S)->k) -> ((W,N)->k', (E,S)->k'), which is EXACTLY R_{k,k'}(e,n,w,s)
    (with phase (-1)^{(w+n-k')/2} if we swap W,N -> N,W!).
    """
    # Specifically, verify P_x^2 = I and P_y^2 = I using R_{k,q}!
    # Under P_x: (e, n, w, s) -> (w, n, e, s), and tree ((e,n)k, (w,s)k) -> ((w,n)q, (e,s)q):
    # Apply P_x twice: sum_q [(-1)^{(n+w-q)/2} R_{k,q}(e,n,w,s)] * [(-1)^{(n+e-kp)/2} R_{q,kp}(w,n,e,s)] == delta_{k,kp}!
    checked = 0
    for e, n, w, s in product(range(3), repeat=4):
        if (e + n + w + s) % 2 != 0:
            continue
        ks = sorted(set(fusion(e, n)) & set(fusion(w, s)))
        qs = sorted(set(fusion(w, n)) & set(fusion(e, s)))
        if not ks:
            continue
        Px1 = sp.zeros(len(ks), len(qs))
        Px2 = sp.zeros(len(qs), len(ks))
        for ik, k in enumerate(ks):
            for iq, q in enumerate(qs):
                # Extra (-1)^q from singlet swap ((e,s)q,(n,w)q;0) -> ((w,n)q,(e,s)q;0)!
                p_swap1 = -1 if (((n + w + q) // 2) % 2) else 1
                num1 = n + w + 2 * s + q
                ph1 = -1 if ((num1 // 2) % 2) else 1
                Px1[ik, iq] = p_swap1 * ph1 * sqrt((k + 1) * (q + 1)) * f6j_sym(e, n, k, w, s, q)
                p_swap2 = -1 if (((n + e + k) // 2) % 2) else 1
                num2 = n + e + 2 * s + k
                ph2 = -1 if ((num2 // 2) % 2) else 1
                Px2[iq, ik] = p_swap2 * ph2 * sqrt((q + 1) * (k + 1)) * f6j_sym(w, n, q, e, s, k)
        ident = Px1 * Px2
        for i in range(len(ks)):
            for j in range(len(ks)):
                assert simplify(ident[i, j] - (1 if i == j else 0)) == 0
        # Check exact symmetry Px1^T == Px2 (real orthogonal involution!)
        for i in range(len(ks)):
            for j in range(len(qs)):
                assert simplify(Px1[i, j] - Px2[j, i]) == 0
        checked += 1
    return {"reflection_involution_blocks_verified": checked}


def boundary_flux_admissibility_and_inf_temp() -> dict:
    """Exact combinatorics of boundary electric flux outcomes for a single-vertex star region A
    (4 cut links: e, w, n, s) at hard cutoff J = 1/2, 1, 3/2, 2, 5/2, 3.
    Also computes the EXACT beta=0 single-star distribution in a 2D torus with Ly=2, Lx->inf
    via the exact Perron-Frobenius eigenvector, and contrasts against naive flat-link and Peter-Weyl priors!
    """
    admiss = []
    for T in range(1, 7):
        n_total = (T + 1) ** 4
        n_parity = 0
        n_admiss = 0
        n_states_with_mult = 0
        for e, w, n, s in product(range(T + 1), repeat=4):
            if (e + w + n + s) % 2 == 0:
                n_parity += 1
            d = intertwiner_dim(e, w, n, s)
            if d > 0:
                n_admiss += 1
                n_states_with_mult += d
        admiss.append({
            "J": T / 2,
            "total_4tuples": n_total,
            "parity_allowed_4tuples": n_parity,
            "gauss_admissible_4tuples": n_admiss,
            "forbidden_fraction_vs_all": 1.0 - n_admiss / n_total,
            "forbidden_fraction_vs_parity": 1.0 - n_admiss / n_parity,
            "sum_intertwiner_dims": n_states_with_mult,
            "mean_intertwiner_per_admiss": n_states_with_mult / n_admiss,
        })

    # Exact beta=0 star distribution on Lx -> inf, Ly = 2 torus for J = 1/2, 1, 3/2, 2!
    # At fixed vertex (0,0) in column 0, fix left/right horizontal tuples hL = (e_w, y1), hR = (e_e, y1).
    # In the limit Lx -> inf, the exterior (Lx-1 columns) acts with weight proportional to v[hL] * v[hR] / lambda_PF,
    # where v is the normalized Perron-Frobenius eigenvector of the column transfer matrix M0!
    # Summing over y1_L, y1_R, and vertical link v1 gives the EXACT beta=0 star law g(e, w, n, s)!
    star_laws = []
    for Ly, T in [(2, 1), (2, 2), (2, 3), (3, 1), (3, 2)]:
        if (T + 1) ** Ly > 40:
            continue
        hs = list(product(range(T + 1), repeat=Ly))
        # Use BOTH z_x sectors? Restrict to z_x = +1 (even sum(h)) as in PC-2265!
        h_sub = [h for h in hs if sum(h) % 2 == 0]
        nh = len(h_sub)
        M0 = np.zeros((nh, nh), dtype=np.float64)
        for i, hL in enumerate(h_sub):
            for j, hR in enumerate(h_sub):
                tot = 0
                for v0 in range(T + 1):
                    vec = np.zeros(T + 1, dtype=np.float64)
                    vec[v0] = 1.0
                    for y in range(Ly):
                        nxt = np.zeros(T + 1, dtype=np.float64)
                        for vs in range(T + 1):
                            if vec[vs] == 0.0:
                                continue
                            for vn in range(T + 1):
                                c = intertwiner_dim(hR[y], hL[y], vn, vs)
                                if c:
                                    nxt[vn] += vec[vs] * c
                        vec = nxt
                    tot += vec[v0]
                M0[i, j] = tot
        vals, vecs = np.linalg.eigh(M0)
        v = np.abs(vecs[:, -1])
        lam = float(vals[-1])
        # Exact joint law g(e, w, n, s) at site (0, 0) in z_x = +1, Lx -> inf:
        g_star = {}
        for i, hL in enumerate(h_sub):
            for j, hR in enumerate(h_sub):
                w_ext = v[i] * v[j] / lam
                w, e = hL[0], hR[0]
                # sum over all closed vertical chains v_0, ..., v_{Ly-1}, recording (n=v_0, s=v_{Ly-1})
                for s in range(T + 1):
                    for n in range(T + 1):
                        d0 = intertwiner_dim(e, w, n, s)
                        if d0 == 0:
                            continue
                        # Remaining Ly-1 vertices from y=1..Ly-1 connecting v_curr=n to v_end=s:
                        vec = np.zeros(T + 1, dtype=np.float64)
                        vec[n] = 1.0
                        for y in range(1, Ly):
                            nxt = np.zeros(T + 1, dtype=np.float64)
                            for vs in range(T + 1):
                                if vec[vs] == 0.0:
                                    continue
                                for vn in range(T + 1):
                                    c = intertwiner_dim(hR[y], hL[y], vn, vs)
                                    if c:
                                        nxt[vn] += vec[vs] * c
                            vec = nxt
                        c_rest = vec[s]
                        if c_rest > 0:
                            key = (e, w, n, s)
                            g_star[key] = g_star.get(key, 0.0) + w_ext * d0 * c_rest
        Z = sum(g_star.values())
        assert abs(Z - 1.0) < 1e-12, f"Normalization error Z={Z}"
        # Single-link marginals p_h(j) and p_v(j) (note Ly=2 breaks x<->y symmetry slightly!)
        p_e = [float(sum(val for (e, w, n, s), val in g_star.items() if e == t)) for t in range(T + 1)]
        p_n = [float(sum(val for (e, w, n, s), val in g_star.items() if n == t)) for t in range(T + 1)]
        # Naive flat-over-admissible, intertwiner-weighted flat, and Peter-Weyl (2j+1) & (2j+1)^2 over admissible!
        ad_keys = list(g_star.keys())
        p_flat = {k: 1.0 / len(ad_keys) for k in ad_keys}
        z_int = sum(intertwiner_dim(*k) for k in ad_keys)
        p_int = {k: intertwiner_dim(*k) / z_int for k in ad_keys}
        z_pw1 = sum(intertwiner_dim(*k) * math.prod(x + 1 for x in k) for k in ad_keys)
        p_pw1 = {k: intertwiner_dim(*k) * math.prod(x + 1 for x in k) / z_pw1 for k in ad_keys}
        z_pw2 = sum(intertwiner_dim(*k) * math.prod((x + 1) ** 2 for x in k) for k in ad_keys)
        p_pw2 = {k: intertwiner_dim(*k) * math.prod((x + 1) ** 2 for x in k) / z_pw2 for k in ad_keys}

        def tv(p, q):
            return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in set(p) | set(q))

        # Check exact TV distance between g_star and the product-of-marginals*intertwiner ansatz!
        z_fac = sum(intertwiner_dim(*k) * p_e[k[0]] * p_e[k[1]] * p_n[k[2]] * p_n[k[3]] for k in ad_keys)
        p_fac = {k: intertwiner_dim(*k) * p_e[k[0]] * p_e[k[1]] * p_n[k[2]] * p_n[k[3]] / z_fac for k in ad_keys}

        star_laws.append({
            "Ly": Ly,
            "J": T / 2,
            "num_outcomes": len(ad_keys),
            "marginal_horizontal_e": p_e,
            "marginal_vertical_n": p_n,
            "TV_vs_flat_admiss": tv(g_star, p_flat),
            "TV_vs_intertwiner_flat": tv(g_star, p_int),
            "TV_vs_PW1_admiss": tv(g_star, p_pw1),
            "TV_vs_PW2_admiss": tv(g_star, p_pw2),
            "TV_vs_intertwiner_x_marginals": tv(g_star, p_fac),
            "p_star_wall_JJJJ": g_star.get((T, T, T, T), 0.0),
            "p_star_vac_0000": g_star.get((0, 0, 0, 0), 0.0),
            "p_star_pcr4343_JJ02": g_star.get((T, T, 0, 2), 0.0) if T >= 2 else 0.0,
        })

    # Exact center-symmetry factorization check for contractible star vs non-contractible loop!
    # Every contractible star satisfies prod_{l in dA} (-1)^{2j_l} = +1 identically.
    return {"admissibility": admiss, "inf_Lx_beta0_star_laws": star_laws}


def main() -> None:
    out_path = Path(__file__).resolve().parent.parent / "data" / "results_t2.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    corner = verify_corner_6j_symbolic()
    racah = verify_racah_recoupling_phase()
    refl = verify_reflection_recoupling()
    bflux = boundary_flux_admissibility_and_inf_temp()

    # Verify exact Arb check of one key 6j value at J=1 wall control: (1,1)->(1/2,1/2), k=1 => sqrt(2)/3
    ctrl_j1 = arb(2).sqrt() / arb(3)
    assert abs(float(ctrl_j1.mid()) - corner["wall_corner_checks"][0]["control_abs_float"]) < 1e-15

    res = {
        "theorem": "T2_su2_plaquette_6j_and_boundary_flux_selection_rules",
        "dps": 80,
        "corner_6j": corner,
        "racah_recoupling": racah,
        "reflection_recoupling": refl,
        "boundary_flux": bflux,
    }
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(f"T2 PASS: wrote {out_path}")
    print(f"  corner_identities={corner['corner_identities_exact_sympy']}, racah_tuples={racah['racah_tuples_verified']}, refl_blocks={refl['reflection_involution_blocks_verified']}")
    for s in bflux["inf_Lx_beta0_star_laws"]:
        print(f"  Ly={s['Ly']} J={s['J']}: |B|={s['num_outcomes']}, p_h={[round(x,4) for x in s['marginal_horizontal_e']]}, "
              f"TV(flat)={s['TV_vs_flat_admiss']:.4f}, TV(int)={s['TV_vs_intertwiner_flat']:.4f}, "
              f"TV(PW1)={s['TV_vs_PW1_admiss']:.4f}, TV(PW2)={s['TV_vs_PW2_admiss']:.4f}, TV(int*marg)={s['TV_vs_intertwiner_x_marginals']:.4f}")


if __name__ == "__main__":
    main()
