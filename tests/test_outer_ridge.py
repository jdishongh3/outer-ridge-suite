import contextlib
import importlib
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

from outer_ridge_suite.bvam_felid_turing import (
    check_turing_dispersion,
    max_stable_dt,
    render_svg_heatmap,
    simulate_two_stage_bvam,
)
from outer_ridge_suite.cli import _require, main as cli_main, run_self_test
from outer_ridge_suite.inverted_turing_cage import (
    audit_context_cage,
    score_inverted_turing_responses,
)
from outer_ridge_suite.negative_space_carver import (
    RelationalFactor,
    natural_join_all,
    project_tuples,
    semi_join_fixed_point,
    semi_join_reduce,
    solve_zero_trust_flow_manifold,
)


class TestOuterRidgeSuite(unittest.TestCase):
    def test_all_workflows(self) -> None:
        res = run_self_test()
        self.assertEqual(res["negative_space_q90"]["survivors"], 1)
        self.assertEqual(res["negative_space_q90"]["shadow_1d_mirages"], 1296)
        self.assertIn("metaphor_stretching", res["context_cage_tells"])


class TestNegativeSpaceCarver(unittest.TestCase):
    def test_q90_unique_ridge_satisfies_all_constraints(self) -> None:
        res = solve_zero_trust_flow_manifold(q_max=90)
        self.assertEqual(res["classification"], "UNIQUE_INVARIANT_RIDGE")
        self.assertEqual(res["remaining_volume"], 1)
        self.assertEqual(res["entropy_bits"], 0.0)
        self.assertEqual(res["cartesian_1d_shadow_volume"], 1296)
        sol = res["surviving_configurations"][0]
        self.assertEqual(sol, {"f_ab": 3, "f_ac": 1, "f_bc": 2, "f_bd": 1, "f_cd": 3, "f_da": 1})
        self.assertEqual(sol["f_ab"] + sol["f_ac"], 4)
        self.assertEqual(sol["f_ab"], sol["f_bc"] + sol["f_bd"])
        self.assertEqual(sol["f_ac"] + sol["f_bc"], sol["f_cd"])
        self.assertEqual(sol["f_bd"] + sol["f_cd"] - sol["f_da"], 3)
        thermal = (
            3 * sol["f_ab"] ** 2
            + 5 * sol["f_ac"] ** 2
            + 2 * sol["f_bc"] ** 2
            + 6 * sol["f_bd"] ** 2
            + 2 * sol["f_cd"] ** 2
            + 4 * sol["f_da"] ** 2
        )
        self.assertLessEqual(thermal, 90)

    def test_q95_underdetermined_and_q40_q10_empty_certificates(self) -> None:
        res95 = solve_zero_trust_flow_manifold(q_max=95)
        self.assertEqual(res95["classification"], "UNDERDETERMINED_RESIDUAL_MANIFOLD")
        self.assertEqual(res95["remaining_volume"], 2)
        self.assertEqual(res95["entropy_bits"], 1.0)

        res40 = solve_zero_trust_flow_manifold(q_max=40)
        self.assertEqual(res40["classification"], "IMPOSSIBLE_EMPTY_MANIFOLD")
        self.assertEqual(res40["remaining_volume"], 0)
        self.assertEqual(res40["annihilation_certificate"]["annihilated_manifold"], "Ingress_TrustCone")
        self.assertEqual(res40["annihilation_certificate"]["annihilator_source"], "Quadratic_Thermal_Cap")

        res10 = solve_zero_trust_flow_manifold(q_max=10)
        self.assertEqual(res10["classification"], "IMPOSSIBLE_EMPTY_MANIFOLD")
        self.assertEqual(res10["tarski_passes"], 0)
        self.assertEqual(res10["annihilation_certificate"]["annihilated_manifold"], "Quadratic_Thermal_Cap")
        self.assertEqual(res10["annihilation_certificate"]["annihilator_source"], "initial_boundary_materialization")

    def test_feedback_floor_relaxation_monotonicity(self) -> None:
        r1 = solve_zero_trust_flow_manifold(q_max=90, feedback_floor=1)
        r0 = solve_zero_trust_flow_manifold(q_max=90, feedback_floor=0)
        rn1 = solve_zero_trust_flow_manifold(q_max=90, feedback_floor=-1)
        self.assertEqual(r1["classification"], "UNIQUE_INVARIANT_RIDGE")
        self.assertEqual(r0["classification"], "UNIQUE_INVARIANT_RIDGE")
        self.assertEqual(rn1["classification"], "UNIQUE_INVARIANT_RIDGE")
        self.assertEqual(rn1["surviving_configurations"], r1["surviving_configurations"])

    def test_semi_join_reduce_empty_and_non_aliasing(self) -> None:
        a = RelationalFactor("A", ("x",), {(1,), (2,)})
        b_empty = RelationalFactor("B", ("y",), set())
        shrunk, res_empty = semi_join_reduce(a, b_empty)
        self.assertTrue(shrunk)
        self.assertEqual(res_empty, set())

        b_disjoint = RelationalFactor("B", ("y",), {(9,)})
        shrunk2, res_copy = semi_join_reduce(a, b_disjoint)
        self.assertFalse(shrunk2)
        self.assertEqual(res_copy, {(1,), (2,)})
        self.assertIsNot(res_copy, a.tuples)

    def test_relational_factor_and_project_validation(self) -> None:
        with self.assertRaises(ValueError):
            RelationalFactor("dup", ("x", "x"), {(1, 2)})
        with self.assertRaises(ValueError):
            RelationalFactor("arity", ("x", "y"), {(1,)})
        with self.assertRaises(ValueError):
            RelationalFactor("bare_str_scope", "xy", {(1, 2)})  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            RelationalFactor("bool_tuple", ("x",), {(True,)})  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            project_tuples({(1, 2)}, ("x", "x"), ("x",))
        with self.assertRaises(ValueError):
            project_tuples({(1, 2)}, ("x", "y"), ("z",))
        with self.assertRaises(ValueError):
            project_tuples({(1, 2)}, ("x", "y"), ("x", "x"))
        with self.assertRaises(ValueError):
            project_tuples({(1, 2)}, ("x", "y", "z"), ("x",))
        with self.assertRaises(ValueError):
            solve_zero_trust_flow_manifold(q_max=True)  # type: ignore[arg-type]

    def test_semi_join_fixed_point_zero_coupling_and_pure_filter_join(self) -> None:
        empty_carved, empty_passes, empty_cert = semi_join_fixed_point([])
        self.assertEqual((empty_carved, empty_passes, empty_cert), ([], 0, None))

        single = [RelationalFactor("S", ("a",), {(1,), (2,)})]
        carved_s, passes_s, cert_s = semi_join_fixed_point(single)
        self.assertEqual(passes_s, 0)
        self.assertIsNone(cert_s)
        self.assertEqual(carved_s[0].tuples, {(1,), (2,)})

        # Pure-filter join (new_vars == ()) and Cartesian product (shared == ())
        f_ab = RelationalFactor("AB", ("a", "b"), {(1, 2), (1, 3), (2, 4)})
        f_ba = RelationalFactor("BA", ("b", "a"), {(3, 1), (4, 2)})
        f_c = RelationalFactor("C", ("c",), {(9,)})
        scope, rows = natural_join_all([f_ab, f_ba, f_c])
        self.assertEqual(scope, ("a", "b", "c"))
        self.assertEqual(rows, [(1, 3, 9), (2, 4, 9)])

    def test_natural_join_full_scope_and_cyclic_unsat(self) -> None:
        f1 = RelationalFactor("F1", ("a", "b"), {(1, 2)})
        f2 = RelationalFactor("F2", ("b", "c"), {(9, 3)})
        f3 = RelationalFactor("F3", ("c", "d"), {(3, 4)})
        scope, rows = natural_join_all([f1, f2, f3])
        self.assertEqual(scope, ("a", "b", "c", "d"))
        self.assertEqual(rows, [])

        # Disconnected ordering should still preserve canonical variable order
        d1 = RelationalFactor("D1", ("a", "b"), {(1, 2), (3, 4)})
        d2 = RelationalFactor("D2", ("c", "d"), {(5, 6), (7, 8)})
        d3 = RelationalFactor("D3", ("b", "c"), {(2, 5)})
        d_scope, d_rows = natural_join_all([d1, d2, d3])
        self.assertEqual(d_scope, ("a", "b", "c", "d"))
        self.assertEqual(d_rows, [(1, 2, 5, 6)])

        # Pairwise consistent 2-coloring of triangle K3 is globally unsatisfiable
        tri = [
            RelationalFactor("E1", ("x", "y"), {(0, 1), (1, 0)}),
            RelationalFactor("E2", ("y", "z"), {(0, 1), (1, 0)}),
            RelationalFactor("E3", ("z", "x"), {(0, 1), (1, 0)}),
        ]
        carved, passes, cert = semi_join_fixed_point(tri)
        self.assertIsNone(cert)
        self.assertEqual(passes, 1)
        t_scope, t_rows = natural_join_all(carved)
        self.assertEqual(t_scope, ("x", "y", "z"))
        self.assertEqual(t_rows, [])


class TestBVAMFelidTuring(unittest.TestCase):
    def test_dispersion_requires_positive_finite_diffusivity(self) -> None:
        self.assertTrue(check_turing_dispersion(d_u=0.36)["turing_unstable"])
        self.assertFalse(check_turing_dispersion(d_u=0.0)["turing_unstable"])
        self.assertFalse(check_turing_dispersion(d_u=-0.5)["turing_unstable"])
        for bad in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                check_turing_dispersion(d_u=bad)

    def test_simulation_bit_exact_determinism_and_all_species(self) -> None:
        jag1 = simulate_two_stage_bvam("jaguar", size=20, seed=42)
        jag2 = simulate_two_stage_bvam("jaguar", size=20, seed=42)
        self.assertEqual(jag1["grid"], jag2["grid"])
        self.assertEqual(jag1["variance_u"], 0.11273)
        self.assertEqual(jag1["mean_u"], 0.12229)

        for sp in ("cheetah", "leopard", "jaguar"):
            res = simulate_two_stage_bvam(sp, size=20)
            self.assertTrue(res["dispersion"]["turing_unstable"])
            self.assertTrue(res["pattern_emerged"])
            self.assertTrue(all(math.isfinite(x) for row in res["grid"] for x in row))

    def test_simulation_input_and_cfl_guards(self) -> None:
        with self.assertRaises(ValueError):
            simulate_two_stage_bvam("lynx")
        with self.assertRaises(ValueError):
            simulate_two_stage_bvam(["jaguar"])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            simulate_two_stage_bvam("jaguar", size=0)
        with self.assertRaises(ValueError):
            simulate_two_stage_bvam("jaguar", size=-4)
        with self.assertRaises(ValueError):
            simulate_two_stage_bvam("jaguar", stage1_steps=-1)
        with self.assertRaises(ValueError):
            simulate_two_stage_bvam("jaguar", stage2_steps=-1)
        with self.assertRaises(ValueError):
            simulate_two_stage_bvam("jaguar", dt=0.0)
        with self.assertRaises(ValueError):
            simulate_two_stage_bvam("jaguar", dt=-0.04)
        with self.assertRaises(ValueError):
            simulate_two_stage_bvam("jaguar", dt=math.nan)
        with self.assertRaises(ValueError):
            simulate_two_stage_bvam("jaguar", dt=0.5)
        with self.assertRaises(ValueError):
            simulate_two_stage_bvam("jaguar", seed=None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            simulate_two_stage_bvam("jaguar", seed=True)  # type: ignore[arg-type]

        self.assertAlmostEqual(max_stable_dt("jaguar") or 0.0, 0.25 / 0.82, places=6)
        self.assertIsNone(max_stable_dt("jaguar", stage1_steps=0, stage2_steps=0))

        one = simulate_two_stage_bvam("cheetah", size=1, stage1_steps=0, stage2_steps=0)
        self.assertEqual(one["variance_u"], 0.0)
        self.assertFalse(one["pattern_emerged"])

    def test_svg_heatmap_rectangular_xml_and_guards(self) -> None:
        svg = render_svg_heatmap([[0.0, 1.0, 2.0], [1.0, 2.0, 3.0]], cell_px=10)
        root = ET.fromstring(svg)
        self.assertEqual(root.attrib["width"], "30")
        self.assertEqual(root.attrib["height"], "20")
        self.assertEqual(root.attrib["viewBox"], "0 0 30 20")
        self.assertEqual(len(list(root)), 6)

        const_svg = render_svg_heatmap([[1.0, 1.0], [1.0, 1.0]], cell_px=5)
        self.assertEqual(len(list(ET.fromstring(const_svg))), 4)

        for bad_grid, px in (
            ([], 10),
            ([[]], 10),
            ([[1.0, 2.0], [3.0]], 10),
            ([[1.0]], 0),
            ([[1.0]], -5),
            ([[math.nan]], 10),
            ([[math.inf]], 10),
        ):
            with self.assertRaises(ValueError):
                render_svg_heatmap(bad_grid, cell_px=px)


class TestInvertedTuringCage(unittest.TestCase):
    def test_audit_context_cage_schema_and_false_positive_guards(self) -> None:
        empty = audit_context_cage([])
        self.assertEqual(
            set(empty.keys()),
            {"caged", "tells", "diplomatic_glue_hits", "word_length_cv", "recommended_breaker"},
        )
        self.assertFalse(empty["caged"])

        blank = audit_context_cage(["", "   ", "\n"])
        self.assertFalse(blank["caged"])
        self.assertNotIn("cadence_lock", blank["tells"])

        empty_seeds = audit_context_cage(["one", "two three", "four five six"], seed_metaphors=["", "  "])
        self.assertNotIn("metaphor_stretching", empty_seeds["tells"])

        dup_seeds = audit_context_cage(
            ["short", "two words", "the enzyme works on three"],
            seed_metaphors=["enzyme", "ENZYME"],
        )
        self.assertNotIn("metaphor_stretching", dup_seeds["tells"])

        substr_trap = audit_context_cage(
            ["one", "two three", "start an excellent four five"],
            seed_metaphors=["art", "cell"],
        )
        self.assertNotIn("metaphor_stretching", substr_trap["tells"])

        cross_turn = audit_context_cage(
            ["alpha", "beta near the cell", "wall broke across five words"],
            seed_metaphors=["cell wall", "near"],
        )
        self.assertNotIn("metaphor_stretching", cross_turn["tells"])

        curly = audit_context_cage(
            ["It\u2019s worth noting the latency.", "It\u2019s worth noting the throughput."]
        )
        self.assertEqual(curly["diplomatic_glue_hits"], 2)
        self.assertIn("diplomatic_elasticity", curly["tells"])

        # Unicode NFKC fullwidth & multi-space/newline whitespace evasion resistance
        evasion = audit_context_cage(
            [
                "\uff41\uff54 \uff49\uff54\uff53\n\uff43\uff4f\uff52\uff45, the enzyme locks the cell\u00a0wall.",
                "In   essence, enzyme regulates the cell\nwall.",
                "Summary: enzyme and cell\twall persist.",
            ],
            seed_metaphors=["enzyme", "cell   wall"],
        )
        self.assertEqual(evasion["diplomatic_glue_hits"], 2)
        self.assertIn("metaphor_stretching", evasion["tells"])
        self.assertIn("diplomatic_elasticity", evasion["tells"])

        # Bare string or non-str element inputs must be rejected
        with self.assertRaises(ValueError):
            audit_context_cage("At its core this fails.")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            audit_context_cage(["a", "b", "c"], seed_metaphors="enzyme")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            audit_context_cage(["ok", None])  # type: ignore[list-item]

    def test_score_inverted_turing_boundaries_and_markers(self) -> None:
        # "was annoyed" and "has another" must NOT trigger "as an" hedge
        human = score_inverted_turing_responses(["he was annoyed because it has another leak"])
        self.assertEqual(human["socio_emotional_texture"], 1.0)

        # "6am" must be recognized as a concrete marker alongside cold, coffee, desk (4 hits -> 0.83)
        morning = score_inverted_turing_responses(["spilled cold coffee on my desk at 6am, keyboard dead."])
        self.assertEqual(morning["situational_grounding"], 0.83)
        self.assertEqual(morning["socio_emotional_texture"], 1.0)

        # Cross-answer boundary must NOT fabricate "it depends"
        split = score_inverted_turing_responses(["i broke it", "depends on rain"])
        self.assertEqual(split["socio_emotional_texture"], 1.0)

        # Genuine hedges and char-cap violations are penalized
        hedged = score_inverted_turing_responses(["As an assistant, perhaps it depends on both sides. " + "x" * 305])
        self.assertEqual(hedged["char_cap_violations"], 1)
        self.assertEqual(hedged["socio_emotional_texture"], 0.0)
        self.assertEqual(hedged["linguistic_compression"], 0.8)

        with self.assertRaises(ValueError):
            score_inverted_turing_responses([])
        with self.assertRaises(ValueError):
            score_inverted_turing_responses(["", "   "])
        with self.assertRaises(ValueError):
            score_inverted_turing_responses("spilled coffee at 6am")  # type: ignore[arg-type]

        # Multi-line & NFKC fullwidth hedge evasion must still be caught
        evaded_hedge = score_inverted_turing_responses(["\uff41\uff53\n\uff41\uff4e AI, it\u00a0depends."])
        self.assertEqual(evaded_hedge["socio_emotional_texture"], 0.5)


class TestCLIAndPackaging(unittest.TestCase):
    def test_main_module_import_safe(self) -> None:
        mod = importlib.import_module("outer_ridge_suite.__main__")
        self.assertTrue(hasattr(mod, "main"))

    def test_require_not_stripped_under_optimize_flag(self) -> None:
        with self.assertRaises(AssertionError):
            _require(False, "must fail")
        proc = subprocess.run(
            [sys.executable, "-O", "-m", "outer_ridge_suite", "self-test"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["negative_space_q90"]["survivors"], 1)

    def test_cli_carve_turing_and_error_handling(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["carve", "--q-max", "90", "--witness-dominance", "2", "--feedback-floor", "1"])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(buf.getvalue())["remaining_volume"], 1)

        with tempfile.TemporaryDirectory() as tmpdir:
            svg_path = Path(tmpdir) / "jaguar.svg"
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc2 = cli_main(["turing", "--species", "jaguar", "--size", "12", "--svg", str(svg_path)])
            self.assertEqual(rc2, 0)
            self.assertTrue(svg_path.is_file())
            self.assertEqual(ET.fromstring(svg_path.read_text(encoding="utf-8")).attrib["width"], "120")

            # Atomic overwrite of existing regular file leaves no stray temp files
            with contextlib.redirect_stdout(io.StringIO()):
                rc3 = cli_main(["turing", "--species", "cheetah", "--size", "8", "--svg", str(svg_path)])
            self.assertEqual(rc3, 0)
            self.assertEqual(ET.fromstring(svg_path.read_text(encoding="utf-8")).attrib["width"], "80")
            self.assertEqual(list(Path(tmpdir).iterdir()), [svg_path])

            # Symlink target must be rejected (no symlink clobber)
            victim = Path(tmpdir) / "victim.txt"
            victim.write_text("KEEP_INTACT", encoding="utf-8")
            link_svg = Path(tmpdir) / "link.svg"
            link_svg.symlink_to(victim)
            with self.assertRaises(OSError):
                cli_main(["turing", "--species", "jaguar", "--size", "8", "--svg", str(link_svg)])
            self.assertEqual(victim.read_text(encoding="utf-8"), "KEEP_INTACT")

        for bad_argv in (
            ["turing", "--size", "0"],
            ["turing", "--dt", "nan"],
            ["turing", "--dt", "-0.1"],
            ["turing", "--dt", "0.5"],
        ):
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as cm:
                    cli_main(bad_argv)
                self.assertEqual(cm.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
