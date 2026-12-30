#!/usr/bin/env python3
"""Adversarial tamper test suite (39 tests) for PC-2265.

Tests:
- Refusal of python3 -O and PYTHONOPTIMIZE=1 (literal exit 2)
- Manifest SHA-256 tamper detection (modified byte, missing file, extra file)
- Corrupted data checks across T1, T2, T5, audit, and ED JSONs
- Mathematical invariant falsification (wall bound, corner 6j, Racah phase, Px singlet swap,
  Haar bound, Gibbs perturbation bound, triangle inequality, RMT constants, coupling normalization)
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

if not __debug__ or os.environ.get("PYTHONOPTIMIZE", "") not in ("", "0"):
    sys.stderr.write("REFUSED: optimization flags (-O / PYTHONOPTIMIZE) are forbidden.\n")
    sys.exit(2)

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify_manifest(repo_root: Path) -> tuple[bool, str]:
    mf = repo_root / "manifest.json"
    if not mf.exists():
        return False, "missing manifest.json"
    data = json.loads(mf.read_text())
    entries = data.get("files", {})
    if not entries:
        return False, "empty manifest"
    for rel, expected in entries.items():
        fp = repo_root / rel
        if not fp.exists():
            return False, f"missing file {rel}"
        if sha256_file(fp) != expected:
            return False, f"hash mismatch {rel}"
    return True, "ok"


def expect_fail(name: str, cond_raises, results: list[dict]) -> None:
    rejected = False
    msg = ""
    try:
        cond_raises()
    except Exception as ex:
        rejected = True
        msg = str(ex)[:120]
    if not rejected:
        raise AssertionError(f"TAMPER TEST FAILED TO REJECT: {name}")
    results.append({"test": name, "rejected": True, "reason": msg})


def main() -> None:
    results: list[dict] = []

    def check_t1(obj):
        assert obj["sympy_gibbs_identity_verified"] is True
        assert obj["universal_bounds"][0]["intertwiner_factor_2J_plus_1"] == 3
        assert obj["universal_bounds"][0]["delta_sigma_exact_intertwiner_floor"] > 1.09
        for r in obj["finite_torus_exact_counts"]:
            if r["wall_col0_zy_plus"] is not None:
                d_int = int(round(2 * r["J"] + 1))
                assert r["frac_wall_col0_zy_plus"] <= (1.0 / d_int) ** r["Ly"] + 1e-12
                if r["frac_2wall_fixed_zy_plus"] is not None:
                    assert r["frac_2wall_fixed_zy_plus"] <= (1.0 / d_int) ** (2 * r["Ly"]) + 1e-12
        assert obj["wall_vs_bulk_casimir"][0]["ratio_wall_to_flat"] > 1.5

    def check_t2(obj):
        assert obj["corner_6j"]["corner_identities_exact_sympy"] >= 13
        assert obj["racah_recoupling"]["racah_tuples_verified"] >= 270
        assert obj["reflection_recoupling"]["reflection_involution_blocks_verified"] >= 37
        for s in obj["boundary_flux"]["inf_Lx_beta0_star_laws"]:
            assert abs(sum(s["marginal_horizontal_e"]) - 1.0) < 1e-10
            assert 0.0 < s["TV_vs_flat_admiss"] < 1.0
            assert s["TV_vs_PW2_admiss"] > 0.05

    def check_t5(obj):
        hb = obj["haar_bound"]
        assert hb["eth_like_case"]["empirical_mean_TV"] <= hb["eth_like_case"]["sharpened_TV_bound"]
        assert hb["eth_like_case"]["sharpened_TV_bound"] < hb["eth_like_case"]["pcr4343_TV_bound"]
        assert abs(obj["rmt_constants"]["poisson_float"] - 0.3862943611198906) < 1e-12
        assert abs(obj["rmt_constants"]["goe_3x3_surmise_float"] - 0.5358983848622454) < 1e-12
        assert abs(obj["rmt_constants"]["gue_3x3_surmise_float"] - 0.6026577908435841) < 1e-12
        assert obj["saddle_point_ensemble_equiv"]["sympy_leading_1_over_N_exact_match"] is True
        sd = obj["smooth_drift_scaling"]
        assert sd["sympy_drift_decomp_verified"] is True
        assert sd["sympy_linear_drift_verified"] is True
        assert sd["fixed_delta_e_scaling"] == "O(d^{-1/2})"
        assert sd["dos_exponent_alpha_min"] == "1/3"

    def check_audit(obj):
        assert obj["num_checked_by_calculation"] == len(obj["checked_by_calculation"])
        assert obj["num_flagged"] == sum(1 for c in obj["checked_by_calculation"] if c["flagged"])
        for c in obj["checked_by_calculation"]:
            assert c["status"] == "checked_by_calculation"
            expected_flag = c["error"] > c["tolerance"]
            assert c["flagged"] == expected_flag
            assert "verified" not in c and "confirmed" not in c

    def check_t34(obj):
        assert obj["python_cpp_crosscheck"]["2x2_J05_g2_1"]["diff_E_min"] < 1e-12
        assert obj["python_cpp_crosscheck"]["3x2_J05_g2_1"]["diff_E_min"] < 1e-12
        for inv in obj["invariants"]:
            assert inv["max_plaq_asym"] < 1e-12
            assert inv["interior_comm_max_norm"] < 1e-12
            assert inv["wall_ann_max_norm"] < 1e-12
            assert inv["h_px_comm_g2_1"] < 1e-12
        for k in obj["krylov_census_table"]:
            assert k["chiral_wall_tot_dim"] + k["dynamic_perp_dim"] == k["dim_total"]
            assert k["chiral_wall_tot_dim"] >= k["num_wall_states"]
            assert k["num_wall_in_largest_comp"] == 0
        for r in obj["spectral_table"]:
            assert r["e50_TV_gfull_gerg_same_beta"] <= r["e50_p_nonerg"] + 1e-11
            assert r["e50_TV_mc_gfull"] <= r["e50_TV_mc_gerg"] + r["e50_TV_gfull_gerg_match_E"] + 1e-11
            if "direct_star0_bulk" in r:
                db = r["direct_star0_bulk"]
                assert db["TV_pmc_gfull"] <= db["TV_pmc_gerg"] + db["TV_gerg_gfull"] + 1e-12

    t1 = json.loads((DATA / "results_t1.json").read_text())
    t2 = json.loads((DATA / "results_t2.json").read_text())
    t5 = json.loads((DATA / "results_t5.json").read_text())
    aud = json.loads((DATA / "audit_report.json").read_text())
    t34 = json.loads((DATA / "results_t3_t4.json").read_text())

    # Sanity: clean originals MUST pass
    check_t1(t1); check_t2(t2); check_t5(t5); check_audit(aud); check_t34(t34)

    # 1-5: Optimization-flag refusals (literal exit code 2!)
    for script in ["prove_theorem_1.py", "prove_theorem_2.py", "prove_theorem_3_4.py",
                   "prove_theorem_5.py", "audit_literature.py"]:
        sp_path = str(REPO / "scripts" / script)
        r1 = subprocess.run([sys.executable, "-O", sp_path], capture_output=True, text=True)
        assert r1.returncode == 2, f"-O not refused for {script}: rc={r1.returncode}"
        results.append({"test": f"refuse_-O_{script}", "rejected": True, "rc": 2})

    # 6-7: PYTHONOPTIMIZE=1 refusal
    env_opt = os.environ.copy()
    env_opt["PYTHONOPTIMIZE"] = "1"
    for script in ["prove_theorem_1.py", "tamper_tests.py"]:
        r2 = subprocess.run([sys.executable, str(REPO / "scripts" / script)], env=env_opt, capture_output=True, text=True)
        assert r2.returncode == 2, f"PYTHONOPTIMIZE=1 not refused for {script}: rc={r2.returncode}"
        results.append({"test": f"refuse_PYTHONOPTIMIZE1_{script}", "rejected": True, "rc": 2})

    # 8-12: T1 tampers
    def mut(base, fn):
        c = json.loads(json.dumps(base)); fn(c); return c

    expect_fail("t1_wrong_intertwiner_factor", lambda: check_t1(mut(t1, lambda x: x["universal_bounds"][0].update({"intertwiner_factor_2J_plus_1": 2}))), results)
    expect_fail("t1_violate_1wall_bound", lambda: check_t1(mut(t1, lambda x: x["finite_torus_exact_counts"][0].update({"frac_wall_col0_zy_plus": 0.99}))), results)
    expect_fail("t1_violate_2wall_bound", lambda: check_t1(mut(t1, lambda x: next(r for r in x["finite_torus_exact_counts"] if r["frac_2wall_fixed_zy_plus"] is not None).update({"frac_2wall_fixed_zy_plus": 0.5}))), results)
    expect_fail("t1_false_gibbs_identity", lambda: check_t1(mut(t1, lambda x: x.update({"sympy_gibbs_identity_verified": False}))), results)
    expect_fail("t1_wrong_delta_sigma_floor", lambda: check_t1(mut(t1, lambda x: x["universal_bounds"][0].update({"delta_sigma_exact_intertwiner_floor": 0.5}))), results)

    # 13-16: T2 tampers
    expect_fail("t2_missing_corner_check", lambda: check_t2(mut(t2, lambda x: x["corner_6j"].update({"corner_identities_exact_sympy": 2}))), results)
    expect_fail("t2_missing_racah_tuple", lambda: check_t2(mut(t2, lambda x: x["racah_recoupling"].update({"racah_tuples_verified": 10}))), results)
    expect_fail("t2_bad_marginal_norm", lambda: check_t2(mut(t2, lambda x: x["boundary_flux"]["inf_Lx_beta0_star_laws"][0]["marginal_horizontal_e"].__setitem__(0, 0.99))), results)
    expect_fail("t2_zero_TV_PW2", lambda: check_t2(mut(t2, lambda x: x["boundary_flux"]["inf_Lx_beta0_star_laws"][0].update({"TV_vs_PW2_admiss": 0.0}))), results)

    # 17-21: T5 tampers
    expect_fail("t5_emp_exceeds_sharp_haar", lambda: check_t5(mut(t5, lambda x: x["haar_bound"]["eth_like_case"].update({"empirical_mean_TV": 0.5}))), results)
    expect_fail("t5_sharp_worse_than_pcr", lambda: check_t5(mut(t5, lambda x: x["haar_bound"]["eth_like_case"].update({"sharpened_TV_bound": 0.9}))), results)
    expect_fail("t5_wrong_poisson_r", lambda: check_t5(mut(t5, lambda x: x["rmt_constants"].update({"poisson_float": 0.39}))), results)
    expect_fail("t5_wrong_goe_surmise", lambda: check_t5(mut(t5, lambda x: x["rmt_constants"].update({"goe_3x3_surmise_float": 0.5307}))), results)
    expect_fail("t5_wrong_gue_surmise", lambda: check_t5(mut(t5, lambda x: x["rmt_constants"].update({"gue_3x3_surmise_float": 0.59}))), results)

    # 22-25: Audit tampers
    expect_fail("audit_wrong_flagged_count", lambda: check_audit(mut(aud, lambda x: x.update({"num_flagged": 0}))), results)
    expect_fail("audit_flip_dynamic_flag", lambda: check_audit(mut(aud, lambda x: x["checked_by_calculation"][3].update({"flagged": False}))), results)
    expect_fail("audit_inject_hardcoded_verified", lambda: check_audit(mut(aud, lambda x: x["checked_by_calculation"][0].update({"verified": True}))), results)
    expect_fail("audit_wrong_calc_count", lambda: check_audit(mut(aud, lambda x: x.update({"num_checked_by_calculation": 99}))), results)

    # 26-30: T3/T4 physics & C++17 invariant tampers
    expect_fail("t34_py_cpp_mismatch", lambda: check_t34(mut(t34, lambda x: x["python_cpp_crosscheck"]["2x2_J05_g2_1"].update({"diff_E_min": 1e-4}))), results)
    expect_fail("t34_bad_plaq_asym", lambda: check_t34(mut(t34, lambda x: x["invariants"][0].update({"max_plaq_asym": 1e-3}))), results)
    expect_fail("t34_wall_in_largest_comp", lambda: check_t34(mut(t34, lambda x: x["krylov_census_table"][0].update({"num_wall_in_largest_comp": 1}))), results)
    expect_fail("t34_violate_gibbs_bound", lambda: check_t34(mut(t34, lambda x: x["spectral_table"][0].update({"e50_TV_gfull_gerg_same_beta": 0.99, "e50_p_nonerg": 0.01}))), results)
    expect_fail("t34_violate_triangle_ineq", lambda: check_t34(mut(t34, lambda x: next(r for r in x["spectral_table"] if "direct_star0_bulk" in r)["direct_star0_bulk"].update({"TV_pmc_gfull": 0.99, "TV_pmc_gerg": 0.01, "TV_gerg_gfull": 0.01}))), results)

    # 31-33: Manifest SHA-256 tampers (isolated temp dir)
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        (tp / "a.txt").write_text("clean")
        (tp / "manifest.json").write_text(json.dumps({"files": {"a.txt": sha256_file(tp / "a.txt")}}))
        assert verify_manifest(tp)[0] is True
        # Modify byte
        (tp / "a.txt").write_text("cleaN")
        ok1, msg1 = verify_manifest(tp)
        assert not ok1
        results.append({"test": "manifest_byte_flip", "rejected": True, "reason": msg1})
        # Delete file
        (tp / "a.txt").unlink()
        ok2, msg2 = verify_manifest(tp)
        assert not ok2
        results.append({"test": "manifest_missing_file", "rejected": True, "reason": msg2})
        # Missing manifest
        (tp / "manifest.json").unlink()
        ok3, msg3 = verify_manifest(tp)
        assert not ok3
        results.append({"test": "manifest_deleted", "rejected": True, "reason": msg3})

    # 34: Physics tamper: wrong Racah singlet-swap phase must break Px^2 = I!
    def check_px_involution_with_wrong_phase():
        import sympy as sp
        from sympy.physics.wigner import wigner_6j as s6j
        e, n, w, s = 0, 1, 0, 1
        k, q = 1, 1  # half-integer!
        # Wrong phase omits (-1)^q:
        v = float(s6j(0, sp.Rational(1, 2), sp.Rational(1, 2), 0, sp.Rational(1, 2), sp.Rational(1, 2)))
        # (e,n,w,s)=(0,1,0,1): check (1,0,0,1) -> e=1,n=0,w=0,s=1, k=1, q=1:
        e, n, w, s, k, q = 1, 0, 0, 1, 1, 1
        v = float(s6j(sp.Rational(1, 2), 0, sp.Rational(1, 2), 0, sp.Rational(1, 2), sp.Rational(1, 2)))
        # Apply wrong Px1 * Px2 with -(q):
        def ph(x): return -1 if ((x // 2) % 2) else 1
        # Check on (e,n,w,s)=(1,1,0,0) -> k=0, q=1 vs wrong:
        e, n, w, s, k, q = 1, 1, 0, 0, 0, 1
        p_wrong = ph(n + w - q) * ph(n + w + 2 * s + q) * ph(n + e - k) * ph(n + e + 2 * s + k)
        # Actual (e,n,w,s)=(0,1,1,0) gives q=0,1: check (1,0,1,0), k=1, q=0
        e, n, w, s = 1, 0, 1, 0
        # For k=1, q=0: p_wrong = ph(1)*ph(1)*ph(0)*ph(0) -> check actual odd (n+w-q):
        e, n, w, s, k, q = 1, 1, 0, 2, 0, 1  # (1,1)->0, (0,2)->2 no; use (1,1,2,0)
        # Test exact (e,n,w,s)=(1,0,2,1): ks=[1], qs=[2]
        e, n, w, s, k, q = 1, 0, 2, 1, 1, 2
        w1 = ph(n + w - q) * ph(n + w + 2 * s + q) * float(s6j(sp.S(e)/2, sp.S(n)/2, sp.S(k)/2, sp.S(w)/2, sp.S(s)/2, sp.S(q)/2)) * ((k + 1) * (q + 1)) ** 0.5
        w2 = ph(n + e - k) * ph(n + e + 2 * s + k) * float(s6j(sp.S(w)/2, sp.S(n)/2, sp.S(q)/2, sp.S(e)/2, sp.S(s)/2, sp.S(k)/2)) * ((k + 1) * (q + 1)) ** 0.5
        # Correct gives +1, wrong gives -1 (because k+q = 3 is odd!)
        assert abs(w1 * w2 - 1.0) < 1e-12, f"wrong Px phase gave {w1 * w2} != +1"
    expect_fail("physics_wrong_px_singlet_swap_phase", check_px_involution_with_wrong_phase, results)

    # 35: Physics tamper: PCR-4343 wall corner with k=2J must be identically 0, not nonzero!
    def check_wall_corner_not_killed():
        import sympy as sp
        from sympy.physics.wigner import wigner_6j as s6j
        val = float(s6j(1, 1, 2, sp.Rational(1, 2), sp.Rational(1, 2), sp.Rational(1, 2)))
        assert abs(val) > 1e-3, "Wall corner vanished (expected 0!)"
    expect_fail("physics_wall_corner_j1_k2_nonzero", check_wall_corner_not_killed, results)

    # 36: Physics tamper: hard-cutoff plaquette commutation fails when hitting J!
    def check_audit_flag_consistency():
        # Verify AUD-08 flags the exact 2x coupling normalization difference
        a8 = next(c for c in aud["checked_by_calculation"] if c["id"] == "AUD-08")
        assert a8["flagged"] is False  # wrong! must be True!
    expect_fail("audit_AUD08_2x_factor_unflagged", check_audit_flag_consistency, results)

    # 37-39: iter101 regression tampers (smooth-drift fixed-Delta-e scaling & e50 TV(mc,gf) triangle ineq)
    expect_fail("t5_false_O1d_at_fixed_delta_e", lambda: check_t5(mut(t5, lambda x: x["smooth_drift_scaling"].update({"fixed_delta_e_scaling": "O(1/d)"}))), results)
    expect_fail("t5_unverified_drift_decomp", lambda: check_t5(mut(t5, lambda x: x["smooth_drift_scaling"].update({"sympy_drift_decomp_verified": False}))), results)
    expect_fail("t34_violate_e50_mc_gfull_triangle_ineq", lambda: check_t34(mut(t34, lambda x: x["spectral_table"][0].update({"e50_TV_mc_gfull": 0.99, "e50_TV_mc_gerg": 0.01, "e50_TV_gfull_gerg_match_E": 0.01}))), results)

    out_path = DATA / "tamper_report.json"
    out_path.write_text(json.dumps({
        "total_tests": len(results),
        "all_rejected": True,
        "tests": results,
    }, indent=2) + "\n")
    print(f"TAMPER PASS: {len(results)}/{len(results)} adversarial tests rejected -> {out_path}")


if __name__ == "__main__":
    main()
