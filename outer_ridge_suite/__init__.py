"""Outer Ridge Suite: Negative-Space Carver, Felid BVAM Engine, and Context-Cage Diagnostics."""
from outer_ridge_suite.bvam_felid_turing import (
    SPECIES_PRESETS,
    check_turing_dispersion,
    max_stable_dt,
    render_svg_heatmap,
    simulate_two_stage_bvam,
)
from outer_ridge_suite.inverted_turing_cage import (
    CAGE_BREAKERS,
    DIPLOMATIC_GLUE,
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

__version__ = "2.2.0"

__all__ = [
    "__version__",
    "CAGE_BREAKERS",
    "DIPLOMATIC_GLUE",
    "RelationalFactor",
    "SPECIES_PRESETS",
    "audit_context_cage",
    "check_turing_dispersion",
    "max_stable_dt",
    "natural_join_all",
    "project_tuples",
    "render_svg_heatmap",
    "score_inverted_turing_responses",
    "semi_join_fixed_point",
    "semi_join_reduce",
    "simulate_two_stage_bvam",
    "solve_zero_trust_flow_manifold",
]
