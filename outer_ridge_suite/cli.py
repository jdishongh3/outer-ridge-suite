#!/usr/bin/env python3
"""Unified CLI for outer-ridge-suite."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from outer_ridge_suite.bvam_felid_turing import render_svg_heatmap, simulate_two_stage_bvam
from outer_ridge_suite.inverted_turing_cage import audit_context_cage, score_inverted_turing_responses
from outer_ridge_suite.negative_space_carver import solve_zero_trust_flow_manifold


def run_self_test() -> dict[str, object]:
    ridge = solve_zero_trust_flow_manifold(q_max=90)
    assert ridge["classification"] == "UNIQUE_INVARIANT_RIDGE"
    assert ridge["remaining_volume"] == 1
    assert ridge["cartesian_1d_shadow_volume"] == 1296

    empty = solve_zero_trust_flow_manifold(q_max=40)
    assert empty["classification"] == "IMPOSSIBLE_EMPTY_MANIFOLD"
    assert empty["remaining_volume"] == 0

    jag = simulate_two_stage_bvam("jaguar", size=20)
    assert jag["dispersion"]["turing_unstable"] and jag["pattern_emerged"], f"jaguar failed: {jag['dispersion']} var={jag['variance_u']}"

    cage = audit_context_cage(
        [
            "At its core, the enzyme pocket locks the token stream inside the cell wall.",
            "In essence, the enzyme pocket further illustrates how the cell wall filters data.",
            "Ultimately, this underscores why the enzyme pocket stabilizes every cell wall.",
        ],
        seed_metaphors=["enzyme", "cell wall"],
    )
    assert cage["caged"] and "metaphor_stretching" in cage["tells"]
    turing_score = score_inverted_turing_responses(["spilled cold coffee on my desk at 6am, keyboard dead."])
    assert turing_score["char_cap_violations"] == 0

    return {
        "negative_space_q90": {
            "classification": ridge["classification"],
            "survivors": ridge["remaining_volume"],
            "shadow_1d_mirages": ridge["cartesian_1d_shadow_volume"],
            "solution": ridge["surviving_configurations"][0],
        },
        "negative_space_q40_empty": empty["annihilation_certificate"],
        "bvam_jaguar_variance": jag["variance_u"],
        "context_cage_tells": cage["tells"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Outer Ridge Suite CLI")
    sub = parser.add_subparsers(dest="cmd")

    sub.add_parser("self-test", help="Run all negative-space, BVAM Turing, and context-cage checks")
    p_carve = sub.add_parser("carve", help="Solve coupled zero-trust flow manifold via semi-join carving")
    p_carve.add_argument("--q-max", type=int, default=90)

    p_tur = sub.add_parser("turing", help="Run two-stage BVAM felid morphogenesis")
    p_tur.add_argument("--species", choices=["cheetah", "leopard", "jaguar"], default="jaguar")
    p_tur.add_argument("--size", type=int, default=24)
    p_tur.add_argument("--svg", default=None)

    args = parser.parse_args(argv)
    if args.cmd == "carve":
        print(json.dumps(solve_zero_trust_flow_manifold(q_max=args.q_max), indent=2))
        return 0
    if args.cmd == "turing":
        res = simulate_two_stage_bvam(species=args.species, size=args.size)
        if args.svg:
            Path(args.svg).write_text(render_svg_heatmap(res["grid"]), encoding="utf-8")
        out = {k: v for k, v in res.items() if k != "grid"}
        print(json.dumps(out, indent=2))
        return 0

    print(json.dumps(run_self_test(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
