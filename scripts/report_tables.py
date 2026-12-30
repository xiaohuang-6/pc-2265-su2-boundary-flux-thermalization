#!/usr/bin/env python3
"""Print exact Markdown summary tables from verified JSON outputs (no invented numbers)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

if not __debug__ or os.environ.get("PYTHONOPTIMIZE", "") not in ("", "0"):
    sys.stderr.write("REFUSED: optimization flags (-O / PYTHONOPTIMIZE) are forbidden.\n")
    sys.exit(2)

DATA = Path(__file__).resolve().parent.parent / "data"


def main() -> None:
    t1 = json.loads((DATA / "results_t1.json").read_text())
    t2 = json.loads((DATA / "results_t2.json").read_text())
    t34 = json.loads((DATA / "results_t3_t4.json").read_text())
    t5 = json.loads((DATA / "results_t5.json").read_text())
    aud = json.loads((DATA / "audit_report.json").read_text())

    print("=== T1 UNIVERSAL BOUNDS ===")
    for u in t1["universal_bounds"][:5]:
        print(f"| {u['J']:.1f} | {u['intertwiner_factor_2J_plus_1']} | {u['delta_sigma_exact_intertwiner_floor']:.6f} | {u['delta_sigma_same_parity_column_floor']:.6f} | {u['exact_intertwiner_2wall_delta_sigma']:.6f} |")

    print("\n=== T1 FINITE TORUS EXACT WALL COUNTS ===")
    for r in t1["finite_torus_exact_counts"]:
        if r["sector_zx"] == "+" and (r["Lx"], r["Ly"], r["J"]) in [(2,2,1.0),(3,2,1.0),(4,2,1.0),(4,4,1.0),(3,3,1.0),(2,2,1.5),(4,2,1.5),(2,2,2.0),(4,2,2.0)]:
            w2 = f"{r['pcr4343_2wall_fixed_zy_plus']} ({r['frac_2wall_fixed_zy_plus']:.3e})" if r["pcr4343_2wall_fixed_zy_plus"] is not None else "—"
            print(f"| {r['Lx']}×{r['Ly']} | {r['J']:.1f} | {r['dim_zy_plus']} | {r['wall_col0_zy_plus']} | {r['frac_wall_col0_zy_plus']:.4e} | {w2} |")

    print("\n=== T2 INF-LX BETA=0 STAR LAW ===")
    for s in t2["boundary_flux"]["inf_Lx_beta0_star_laws"]:
        print(f"| {s['Ly']} | {s['J']:.1f} | {s['num_outcomes']} | {[round(x,4) for x in s['marginal_horizontal_e']]} | {s['TV_vs_flat_admiss']:.4f} | {s['TV_vs_intertwiner_flat']:.4f} | {s['TV_vs_PW1_admiss']:.4f} | {s['TV_vs_PW2_admiss']:.4f} | {s['TV_vs_intertwiner_x_marginals']:.4f} |")

    print("\n=== T3 KRYLOV & CHIRAL-WALL CENSUS ===")
    for k in t34["krylov_census_table"]:
        print(f"| {k['Lx']}×{k['Ly']} | {k['J']} | ({k['sector']}) | {k['dim_total']} | {k['num_wall_states']} | {k['chiral_wall_tot_dim']} ({k['chiral_wall_tot_frac']:.4f}) | {k['dynamic_perp_dim']} ({k['dynamic_perp_frac']:.4f}) | {k['num_nonwall_small_comps']} |")

    print("\n=== T4 SPECTRAL / ETH / BOUNDARY TV (++, g^2=1.0) ===")
    for r in t34["spectral_table"]:
        if r["sector"] == "++" and abs(r["g2"] - 1.0) < 1e-12:
            ratio_ps = r["e50_pcr_haar"] / r["e50_sharp_haar"]
            print(f"| {r['Lx']}×{r['Ly']} | {r['J']} | {r['N_plaq']} | {r['dim_total']} | {r['erg_dim']} | mc={r['e50_mc_dim']} | {r['mean_r_blocks_ge40']:.4f} | {r['eth_block_dim']} | {r['eth_diag_casimir_std']:.4f} | {r['eth_gaussian_ratio']:.4f} | {r['beta0_p_nonerg']:.4f} | {r['e50_p_nonerg']:.4f} | {r['e50_TV_gfull_gerg_match_E']:.4f} | {r['e50_TV_mc_gerg']:.4f} | {r['e50_TV_mc_gfull']:.4f} | {r['e50_sharp_haar']:.4f} | {r['e50_pcr_haar']:.4f} ({ratio_ps:.2f}x) |")

    print("\n=== T4 DIRECT STAR-0 BULK (g^2=1.0) ===")
    for r in t34["spectral_table"]:
        if r["sector"] == "++" and abs(r["g2"] - 1.0) < 1e-12 and "direct_star0_bulk" in r:
            db = r["direct_star0_bulk"]
            print(f"| {r['Lx']}×{r['Ly']} | {r['J']} | win={db['win_all_dim']}/{db['win_erg_dim']} | diam={db['max_single_outcome_diam_all']:.3f}/{db['max_single_outcome_diam_erg']:.3f} | eig_std={db['mean_active_diag_std_erg']:.4f} | TV(mc,gf)={db['TV_pmc_gfull']:.4f} | TV(mc,ge)={db['TV_pmc_gerg']:.4f} | TV(ge,gf)={db['TV_gerg_gfull']:.4f} | Haar={db['haar_emp_TV_pmc']:.4f}<={db['sharpened_haar_TV_bound']:.4f}<<{db['pcr4343_haar_TV_bound']:.4f} | q_TV_gf={db['mean_quench_TV_gfull']:.4f} | q_TV_ge={db['mean_quench_TV_gerg']:.4f} | q_TV_mc={db['mean_quench_TV_pmc']:.4f} |")

    print("\n=== T4 COUPLING SCAN (3x2 J=1.0, 2x2 J=1.5, 4x3 J=0.5, 3x3 J=0.5) ===")
    for r in t34["spectral_table"]:
        if r["file"] in ("ed_3x2_j10_sym.json", "ed_2x2_j15_sym.json", "ed_4x3_j05_sym.json", "ed_3x3_j05.json"):
            print(f"  {r['file']} g2={r['g2']}: <r>={r['mean_r_blocks_ge40']:.4f} diag_std={r['eth_diag_casimir_std']:.4f} gauss={r['eth_gaussian_ratio']:.4f} TV_mc_ge={r['e50_TV_mc_gerg']:.4f} TV_gf_ge={r['e50_TV_gfull_gerg_match_E']:.4f}")

    print("\n=== T5 / AUDIT ===")
    print("Haar ETH:", t5["haar_bound"]["eth_like_case"])
    print("RMT:", t5["rmt_constants"]["poisson_float"], t5["rmt_constants"]["goe_3x3_surmise_float"], t5["rmt_constants"]["gue_3x3_surmise_float"])
    print("Audit:", aud["num_checked_by_calculation"], "checked,", aud["num_flagged"], "flagged,", aud["num_manual_reading_only"], "manual")


if __name__ == "__main__":
    main()
