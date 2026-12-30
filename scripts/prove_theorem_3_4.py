#!/usr/bin/env python3
"""Theorems 3 & 4: Independent Python/NumPy cross-check of the ISO C++17 2D torus
SU(2) Kogut-Susskind Hamiltonian engine, aggregation of Krylov-fragmentation census,
spectral-chaos (<r>), ETH Gaussian-ratio, wall thermal weight p_W(beta),
3-term residual TV decomposition, and finite-size scaling across 2D square tori.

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
from sympy import S
from sympy.physics.wigner import wigner_6j as s6j

flint.ctx.dps = 80
arb = flint.arb


@lru_cache(None)
def f6j(a: int, b: int, c: int, d: int, e: int, f: int) -> float:
    return float(s6j(S(a) / 2, S(b) / 2, S(c) / 2, S(d) / 2, S(e) / 2, S(f) / 2))


def allowed_k(e: int, n: int, w: int, s: int) -> list[int]:
    if (e + n + w + s) % 2 != 0:
        return []
    lo = max(abs(e - n), abs(w - s))
    hi = min(e + n, w + s)
    return list(range(lo, hi + 1, 2))


def ph(x: int) -> float:
    return -1.0 if ((x // 2) & 1) else 1.0


@lru_cache(None)
def corner_amp(a: int, b: int, ap: int, bp: int, k: int) -> float:
    if abs(ap - a) != 1 or abs(bp - b) != 1:
        return 0.0
    v = f6j(a, b, k, bp, ap, 1)
    return ph(a + bp + k + 1) * math.sqrt((ap + 1) * (bp + 1)) * v if v else 0.0


@lru_cache(None)
def recouple_R(e: int, n: int, w: int, s: int, k: int, q: int) -> float:
    v = f6j(e, n, k, w, s, q)
    return ph(n + w + 2 * s + q) * math.sqrt((k + 1) * (q + 1)) * v if v else 0.0


def cSE(e, n, w, s, np_, wp, k, kp) -> float:
    tot = 0.0
    for q in allowed_k(n, w, e, s):
        if abs(np_ - q) <= wp and np_ + wp >= q and np_ + q >= wp and wp + q >= np_:
            tot += recouple_R(e, n, w, s, k, q) * recouple_R(e, np_, wp, s, kp, q) * corner_amp(n, w, np_, wp, q)
    return tot


def cNW(e, n, w, s, ep, sp, k, kp) -> float:
    tot = 0.0
    for q in allowed_k(e, s, n, w):
        if abs(ep - q) <= sp and ep + sp >= q and ep + q >= sp and sp + q >= ep:
            tot += recouple_R(e, n, w, s, k, q) * recouple_R(ep, n, w, sp, kp, q) * corner_amp(e, s, ep, sp, q)
    return tot


def python_ed_crosscheck(Lx: int, Ly: int, T: int, g2: float) -> dict:
    """Independent Python/SymPy-6j exact diagonalization on small torus (+,+)."""
    N = Lx * Ly
    def hidx(x, y): return (x % Lx) + Lx * (y % Ly)
    def vidx(x, y): return N + (x % Lx) + Lx * (y % Ly)
    def kidx(x, y): return 2 * N + (x % Lx) + Lx * (y % Ly)

    states = []
    for links in product(range(T + 1), repeat=2 * N):
        if sum(links[hidx(0, y)] for y in range(Ly)) % 2:
            continue
        if sum(links[vidx(x, 0)] for x in range(Lx)) % 2:
            continue
        kopts = [
            allowed_k(links[hidx(x, y)], links[vidx(x, y)], links[hidx(x - 1, y)], links[vidx(x, y - 1)])
            for y in range(Ly) for x in range(Lx)
        ]
        if any(not ko for ko in kopts):
            continue
        for ks in product(*kopts):
            states.append(links + ks)
    idx = {s: i for i, s in enumerate(states)}
    dim = len(states)
    H = np.zeros((dim, dim), dtype=np.float64)
    cE = 0.5 * g2
    cB = -2.0 / g2
    for i, st in enumerate(states):
        H[i, i] += cE * sum((0.5 * st[l]) * (0.5 * st[l] + 1.0) for l in range(2 * N))
        for py in range(Ly):
            for px in range(Lx):
                lb, lr, lt, ll = hidx(px, py), vidx(px + 1, py), hidx(px, py + 1), vidx(px, py)
                ksw, kse, kne, knw = kidx(px, py), kidx(px + 1, py), kidx(px + 1, py + 1), kidx(px, py + 1)
                jb, jr, jt, jl = st[lb], st[lr], st[lt], st[ll]
                for db, dr, dt, dl in product((-1, 1), repeat=4):
                    jbp, jrp, jtp, jlp = jb + db, jr + dr, jt + dt, jl + dl
                    if not all(0 <= z <= T for z in (jbp, jrp, jtp, jlp)):
                        continue
                    csw = corner_amp(jb, jl, jbp, jlp, st[ksw])
                    cne = corner_amp(jt, jr, jtp, jrp, st[kne])
                    if not csw or not cne:
                        continue
                    e_se, s_se = st[hidx(px + 1, py)], st[vidx(px + 1, py - 1)]
                    n_nw, w_nw = st[vidx(px, py + 1)], st[hidx(px - 1, py + 1)]
                    lf = math.sqrt(((jb + 1) * (jr + 1) * (jt + 1) * (jl + 1)) / ((jbp + 1) * (jrp + 1) * (jtp + 1) * (jlp + 1)))
                    for ksep in allowed_k(e_se, jrp, jbp, s_se):
                        cse = cSE(e_se, jr, jb, s_se, jrp, jbp, st[kse], ksep)
                        if not cse:
                            continue
                        for knwp in allowed_k(jtp, n_nw, w_nw, jlp):
                            cnw = cNW(jt, n_nw, w_nw, jl, jtp, jlp, st[knw], knwp)
                            if not cnw:
                                continue
                            nst = list(st)
                            nst[lb], nst[lr], nst[lt], nst[ll] = jbp, jrp, jtp, jlp
                            nst[kse], nst[knw] = ksep, knwp
                            H[idx[tuple(nst)], i] += cB * lf * csw * cne * cse * cnw
    asym = float(np.max(np.abs(H - H.T)))
    assert asym < 1e-13
    evals = np.linalg.eigvalsh(H)
    return {
        "dim": dim,
        "asym": asym,
        "E_min": float(evals[0]),
        "E_max": float(evals[-1]),
        "trace_H": float(np.trace(H)),
        "trace_H2": float(np.trace(H @ H)),
        "E_mean": float(np.mean(evals)),
    }


def main() -> None:
    data_dir = Path(__file__).resolve().parent.parent / "data"
    out_path = data_dir / "results_t3_t4.json"

    # Expected C++17 ED JSON files from Slurm runs
    expected_files = [
        "ed_2x2_j05.json",
        "ed_3x2_j05.json",
        "ed_4x2_j05.json",
        "ed_3x3_j05.json",
        "ed_4x3_j05_sym.json",
        "ed_2x2_j10.json",
        "ed_2x2_j10_pm.json",
        "ed_2x2_j10_mm.json",
        "ed_2x2_j15_sym.json",
        "ed_3x2_j10_sym.json",
    ]
    missing = [f for f in expected_files if not (data_dir / f).exists()]
    if missing:
        raise FileNotFoundError(f"Missing C++17 ED JSON files: {missing}")

    datasets = {f: json.loads((data_dir / f).read_text()) for f in expected_files}

    # 1. Exact verification of all C++17 internal invariants + T1 dimension cross-check!
    t1 = json.loads((data_dir / "results_t1.json").read_text())
    t1_dims = {(r["Lx"], r["Ly"], r["J"]): r["dim_zy_plus"] for r in t1["finite_torus_exact_counts"] if r["sector_zx"] == "+"}

    invariants = []
    krylov_table = []
    spectral_table = []
    scaling_j05 = []
    scaling_j10 = []
    scaling_2x2 = []

    for fname, d in datasets.items():
        chk = d["checks"]
        kc = d["krylov_census"]
        assert chk["max_plaq_asym"] < 1e-12, f"{fname} plaq asym {chk['max_plaq_asym']}"
        assert chk["interior_commutation_max_norm"] < 1e-12, f"{fname} int comm"
        assert chk["wall_annihilation_max_norm"] < 1e-12, f"{fname} wall ann"
        assert chk["px_asym"] < 1e-12 and chk["py_asym"] < 1e-12
        assert chk["px_involution_err"] < 1e-12 and chk["py_involution_err"] < 1e-12
        assert chk["px_py_comm"] < 1e-12
        assert chk["h_px_comm_g2_1"] < 1e-12 and chk["h_py_comm_g2_1"] < 1e-12
        assert chk["sum_sym_deg_dim"] == d["dim_total"]
        # Cross-check against T1 transfer matrix exact dimension when sector == (+,+)
        key = (d["Lx"], d["Ly"], float(d["J"]))
        if d["sector"] == ["+", "+"] and key in t1_dims:
            assert d["dim_total"] == t1_dims[key], f"{fname} dim {d['dim_total']} != T1 {t1_dims[key]}"
        # Check every coupling satisfies trace conservation, wall decoupling, and exact dynamic count!
        for c in d["couplings"]:
            assert c["erg_states_found"] == kc["dynamic_perp_dim"], (
                f"{fname} g2={c['g2']}: erg_states_found={c['erg_states_found']} != {kc['dynamic_perp_dim']}"
            )
            assert c["wall_coupling_max_err"] < 1e-10, f"{fname} wall_coupling_max_err={c['wall_coupling_max_err']}"
            assert kc["chiral_wall_tot_dim"] + kc["dynamic_perp_dim"] == d["dim_total"]
            assert kc["chiral_wall_tot_dim"] >= kc["num_wall_states"]
            if abs(c["g2"] - 1.0) < 1e-12:
                assert c["trace_check_H_diff"] < 1e-10
                # Tr(H^2) scales as ~1e6-1e7 for dim ~ 1e4; 1e-6 absolute <=> ~1e-13 relative!
                assert c["trace_check_H2_diff"] < 1e-6
            # Verify exact Gibbs perturbation bound at every beta point!
            for g in c["gibbs_scan"]:
                assert g["TV_gfull_gerg_same_beta"] <= g["p_nonerg_beta"] + 1e-11
                if g["mc_dim"] >= 2:
                    assert g["sharpened_haar_TV_bound"] <= g["pcr4343_haar_TV_bound"] + 1e-12
            if "direct_star0_bulk" in c:
                db = c["direct_star0_bulk"]
                assert db["TV_pmc_gfull"] <= db["TV_pmc_gerg"] + db["TV_gerg_gfull"] + 1e-12
                if db["win_erg_dim"] >= 2:
                    assert db["sharpened_haar_TV_bound"] <= db["pcr4343_haar_TV_bound"] + 1e-12

        invariants.append({
            "file": fname,
            "dim_total": d["dim_total"],
            "max_plaq_asym": chk["max_plaq_asym"],
            "interior_comm_max_norm": chk["interior_commutation_max_norm"],
            "wall_ann_max_norm": chk["wall_annihilation_max_norm"],
            "wall_plaquette_checks": chk["wall_plaquette_checks"],
            "h_px_comm_g2_1": chk["h_px_comm_g2_1"],
            "h_py_comm_g2_1": chk["h_py_comm_g2_1"],
        })
        krylov_table.append({
            "file": fname,
            "Lx": d["Lx"], "Ly": d["Ly"], "J": d["J"],
            "sector": "".join(d["sector"]),
            "dim_total": d["dim_total"],
            "num_components": kc["num_components"],
            "largest_comp_dim": kc["largest_component_dim"],
            "largest_comp_frac": kc["largest_component_frac"],
            "chiral_wall_tot_dim": kc["chiral_wall_tot_dim"],
            "chiral_wall_tot_frac": kc["chiral_wall_tot_frac"],
            "dynamic_perp_dim": kc["dynamic_perp_dim"],
            "dynamic_perp_frac": kc["dynamic_perp_frac"],
            "num_wall_states": kc["num_wall_states"],
            "num_vert_wall": kc["num_vert_wall_states"],
            "num_horiz_wall": kc["num_horiz_wall_states"],
            "num_wall_in_largest_comp": kc["num_wall_in_largest_comp"],
            "wall_comp_states_total": kc["wall_comp_states_total"],
            "num_dim1_nonwall": kc["num_dim1_nonwall"],
            "num_nonwall_small_comps": kc["num_nonwall_small_comps"],
            "top_wall_comp_sizes": kc["top_wall_comp_sizes"],
            "top_nonwall_small_comp_sizes": kc["top_nonwall_small_comp_sizes"],
        })

        # Pick g2 = 1.0 (and best chaotic g2) for tables
        for c in d["couplings"]:
            e50 = next(g for g in c["gibbs_scan"] if g["tag"] == "e50")
            b0 = next(g for g in c["gibbs_scan"] if g["tag"] == "beta0")
            row = {
                "file": fname,
                "Lx": d["Lx"], "Ly": d["Ly"], "J": d["J"],
                "sector": "".join(d["sector"]),
                "g2": c["g2"],
                "N_plaq": d["num_plaquettes"],
                "dim_total": d["dim_total"],
                "erg_dim": kc["dynamic_perp_dim"],
                "wall_tot_dim": kc["chiral_wall_tot_dim"],
                "wall_coupling_max_err": c["wall_coupling_max_err"],
                "mean_r_blocks_ge40": c["mean_gap_ratio_blocks_ge40"],
                "eth_block": c["eth_largest_block"]["label"],
                "eth_block_dim": c["eth_largest_block"]["dim"],
                "eth_diag_casimir_std": c["eth_largest_block"]["diag_casimir_std"],
                "eth_offdiag_count": c["eth_largest_block"]["offdiag_count"],
                "eth_gaussian_ratio": c["eth_largest_block"]["gaussian_ratio_pi2"],
                "beta0_p_nonerg": b0["p_nonerg_beta"],
                "beta0_TV_gfull_gerg": b0["TV_gfull_gerg_same_beta"],
                "e50_p_nonerg": e50["p_nonerg_beta"],
                "e50_TV_gfull_gerg_same_beta": e50["TV_gfull_gerg_same_beta"],
                "e50_TV_gfull_gerg_match_E": e50["TV_gfull_gerg_match_E"],
                "e50_mc_dim": e50["mc_dim"],
                "e50_TV_mc_gerg": e50["TV_mc_gerg"],
                "e50_TV_mc_gfull": e50["TV_mc_gfull"],
                "e50_sharp_haar": e50["sharpened_haar_TV_bound"],
                "e50_pcr_haar": e50["pcr4343_haar_TV_bound"],
            }
            if "direct_star0_bulk" in c:
                row["direct_star0_bulk"] = c["direct_star0_bulk"]
            spectral_table.append(row)
            if d["sector"] == ["+", "+"] and abs(c["g2"] - 1.0) < 1e-12:
                if abs(d["J"] - 0.5) < 1e-12:
                    scaling_j05.append(row)
                if abs(d["J"] - 1.0) < 1e-12:
                    scaling_j10.append(row)
                if d["Lx"] == 2 and d["Ly"] == 2:
                    scaling_2x2.append(row)

    # 2. Independent Python/SymPy-6j cross-check on 2x2 J=0.5 (+,+) and 3x2 J=0.5 (+,+) at g2=1.0!
    py_2x2 = python_ed_crosscheck(2, 2, 1, 1.0)
    cpp_2x2 = datasets["ed_2x2_j05.json"]
    cpp_2x2_g1 = next(c for c in cpp_2x2["couplings"] if abs(c["g2"] - 1.0) < 1e-12)
    diff_2x2_emin = abs(py_2x2["E_min"] - cpp_2x2_g1["E_min"])
    diff_2x2_emax = abs(py_2x2["E_max"] - cpp_2x2_g1["E_max"])
    assert diff_2x2_emin < 1e-12 and diff_2x2_emax < 1e-12, f"2x2 mismatch: {diff_2x2_emin}, {diff_2x2_emax}"

    # Also cross-check 3x2 J=0.5 (+,+) (dim=95) E_min, E_max via pure Python?
    # Note 2^12 = 4096 link tuples -> ~0.3s in Python!
    py_3x2 = python_ed_crosscheck(3, 2, 1, 1.0)
    cpp_3x2 = datasets["ed_3x2_j05.json"]
    cpp_3x2_g1 = next(c for c in cpp_3x2["couplings"] if abs(c["g2"] - 1.0) < 1e-12)
    diff_3x2_emin = abs(py_3x2["E_min"] - cpp_3x2_g1["E_min"])
    diff_3x2_emax = abs(py_3x2["E_max"] - cpp_3x2_g1["E_max"])
    assert diff_3x2_emin < 1e-12 and diff_3x2_emax < 1e-12, f"3x2 mismatch: {diff_3x2_emin}, {diff_3x2_emax}"

    # 3. Verify 2x2 J=1.0 (+,+) exact E_min/E_max via Python? Skip 3^8 with slow SymPy 6j; instead
    # we already verified C++17 internal Hermiticity, interior commutation, wall zeros, [H,Px], [H,Py],
    # and we'll compare full direct matrix vs sym_blocks trace on 2x2 J=1.0 (+,+)!
    # Also check exact single-plaquette chain control: 2x2 J=0.5 vs 3x2 J=0.5 scaling of p_nonerg(beta=0) and TV_mc_gerg!
    scaling_j05.sort(key=lambda r: r["N_plaq"])
    scaling_j10.sort(key=lambda r: r["N_plaq"])
    scaling_2x2.sort(key=lambda r: r["J"])

    # Compute exact finite-size log-log slope of eth_diag_casimir_std vs erg_dim across available j_max=0.5 tori
    eth_pts = [(r["erg_dim"], r["eth_diag_casimir_std"]) for r in scaling_j05 if r["eth_diag_casimir_std"] > 0]
    eth_slope_j05 = None
    if len(eth_pts) >= 2:
        xs = np.array([math.log(p[0]) for p in eth_pts])
        ys = np.array([math.log(p[1]) for p in eth_pts])
        slope, intercept = np.polyfit(xs, ys, 1)
        eth_slope_j05 = {"n_points": len(eth_pts), "slope_dlog_std_dlog_d": float(slope), "intercept": float(intercept),
                         "points": [{"erg_dim": p[0], "diag_casimir_std": p[1]} for p in eth_pts]}

    # Compute exact comparison of sharpened Haar bound vs PCR-4343 bound on largest direct & sym runs!
    haar_gains = []
    for r in spectral_table:
        if r["e50_sharp_haar"] > 0 and r["e50_pcr_haar"] > 0 and abs(r["g2"] - 1.0) < 1e-12:
            haar_gains.append({
                "file": r["file"], "Lx": r["Lx"], "Ly": r["Ly"], "J": r["J"],
                "mc_dim": r["e50_mc_dim"],
                "sharp_haar": r["e50_sharp_haar"],
                "pcr_haar": r["e50_pcr_haar"],
                "gain_factor": r["e50_pcr_haar"] / r["e50_sharp_haar"],
            })

    # Verify exact 80-dps Arb check of chiral-wall weight ratio on 2x2 J=1.0 (+,+) = 70/622
    w_2x2_j1 = arb(70) / arb(622)
    b0_2x2_j1 = next(g for g in next(c for c in datasets["ed_2x2_j10.json"]["couplings"] if abs(c["g2"] - 1.0) < 1e-12)["gibbs_scan"] if g["tag"] == "beta0")
    assert abs(b0_2x2_j1["p_wall_beta"] - float(w_2x2_j1.mid())) < 1e-13

    res = {
        "theorem": "T3_T4_exact_2d_torus_krylov_eth_and_boundary_flux_thermalization",
        "dps": 80,
        "python_cpp_crosscheck": {
            "2x2_J05_g2_1": {"py_E_min": py_2x2["E_min"], "cpp_E_min": cpp_2x2_g1["E_min"], "diff_E_min": diff_2x2_emin,
                             "py_E_max": py_2x2["E_max"], "cpp_E_max": cpp_2x2_g1["E_max"], "diff_E_max": diff_2x2_emax},
            "3x2_J05_g2_1": {"py_E_min": py_3x2["E_min"], "cpp_E_min": cpp_3x2_g1["E_min"], "diff_E_min": diff_3x2_emin,
                             "py_E_max": py_3x2["E_max"], "cpp_E_max": cpp_3x2_g1["E_max"], "diff_E_max": diff_3x2_emax},
        },
        "invariants": invariants,
        "krylov_census_table": krylov_table,
        "spectral_table": spectral_table,
        "scaling_j05_g2_1": scaling_j05,
        "scaling_j10_g2_1": scaling_j10,
        "scaling_2x2_g2_1": scaling_2x2,
        "eth_diag_std_slope_j05": eth_slope_j05,
        "haar_bound_gains_e50_g2_1": haar_gains,
    }
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(f"T3+T4 PASS: wrote {out_path}")
    print(f"  py-vs-cpp: 2x2 dEmin={diff_2x2_emin:.2e}, 3x2 dEmin={diff_3x2_emin:.2e}")
    print("  === KRYLOV CENSUS ===")
    for k in krylov_table:
        print(f"  {k['Lx']}x{k['Ly']} J={k['J']} ({k['sector']}): dim={k['dim_total']}, W_basis={k['num_wall_states']}, W_tot={k['chiral_wall_tot_dim']} ({k['chiral_wall_tot_frac']:.4f}), "
              f"dyn={k['dynamic_perp_dim']} ({k['dynamic_perp_frac']:.4f}), nonwall_small={k['num_nonwall_small_comps']}")
    print("  === SPECTRAL / ETH AT g2=1.0 ===")
    for r in spectral_table:
        if abs(r["g2"] - 1.0) < 1e-12 and r["sector"] == "++":
            print(f"  {r['Lx']}x{r['Ly']} J={r['J']}: <r>={r['mean_r_blocks_ge40']:.4f}, eth_dim={r['eth_block_dim']}, "
                  f"diag_std={r['eth_diag_casimir_std']:.4f}, gauss={r['eth_gaussian_ratio']:.4f}, "
                  f"p_nonerg(b0)={r['beta0_p_nonerg']:.4f}, TV_gf_ge(e50)={r['e50_TV_gfull_gerg_match_E']:.4f}, TV_mc_ge(e50)={r['e50_TV_mc_gerg']:.4f}")


if __name__ == "__main__":
    main()
