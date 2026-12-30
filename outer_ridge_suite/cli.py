#!/usr/bin/env python3
"""Unified CLI for outer-ridge-suite."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import tempfile

from outer_ridge_suite.bvam_felid_turing import (
    max_stable_dt,
    render_svg_heatmap,
    simulate_two_stage_bvam,
)
from outer_ridge_suite.inverted_turing_cage import audit_context_cage, score_inverted_turing_responses
from outer_ridge_suite.negative_space_carver import solve_zero_trust_flow_manifold


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def run_self_test() -> dict[str, object]:
    ridge = solve_zero_trust_flow_manifold(q_max=90)
    _require(ridge["classification"] == "UNIQUE_INVARIANT_RIDGE", f"unexpected q90 classification: {ridge}")
    _require(ridge["remaining_volume"] == 1, f"expected 1 survivor, got {ridge['remaining_volume']}")
    _require(ridge["cartesian_1d_shadow_volume"] == 1296, f"expected 1296 shadow volume, got {ridge['cartesian_1d_shadow_volume']}")

    empty = solve_zero_trust_flow_manifold(q_max=40)
    _require(empty["classification"] == "IMPOSSIBLE_EMPTY_MANIFOLD", f"unexpected q40 classification: {empty}")
    _require(empty["remaining_volume"] == 0, f"expected 0 survivors for q40, got {empty['remaining_volume']}")

    jag = simulate_two_stage_bvam("jaguar", size=20)
    _require(
        bool(jag["dispersion"]["turing_unstable"] and jag["pattern_emerged"]),
        f"jaguar failed: {jag['dispersion']} var={jag['variance_u']}",
    )

    cage = audit_context_cage(
        [
            "At its core, the enzyme pocket locks the token stream inside the cell wall.",
            "In essence, the enzyme pocket further illustrates how the cell wall filters data.",
            "Ultimately, this underscores why the enzyme pocket stabilizes every cell wall.",
        ],
        seed_metaphors=["enzyme", "cell wall"],
    )
    _require(bool(cage["caged"] and "metaphor_stretching" in cage["tells"]), f"context cage check failed: {cage}")
    turing_score = score_inverted_turing_responses(["spilled cold coffee on my desk at 6am, keyboard dead."])
    _require(turing_score["char_cap_violations"] == 0, f"unexpected char cap violation: {turing_score}")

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


def _positive_int(raw: str) -> int:
    try:
        val = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer value: {raw!r}") from exc
    if val < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {val}")
    return val


def _non_negative_int(raw: str) -> int:
    try:
        val = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer value: {raw!r}") from exc
    if val < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {val}")
    return val


def _positive_finite_float(raw: str) -> float:
    try:
        val = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid float value: {raw!r}") from exc
    if not math.isfinite(val) or val <= 0.0:
        raise argparse.ArgumentTypeError(f"must be a finite number > 0, got {raw!r}")
    return val


def _write_text_atomic_no_symlink(target: Path, content: str) -> None:
    if target.is_symlink():
        raise OSError(f"Refusing to write through symlink output path: {target}")
    if target.exists() and target.is_dir():
        raise IsADirectoryError(f"Output path is a directory: {target}")
    parent = target.parent if target.parent != Path("") else Path(".")
    if not parent.is_dir():
        raise FileNotFoundError(f"Output parent directory does not exist: {parent}")

    fd, tmp_name = tempfile.mkstemp(prefix=".outer_ridge_", suffix=".svg.tmp", dir=str(parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        if target.is_symlink():
            raise OSError(f"Refusing to replace symlink output path: {target}")
        os.replace(tmp_path, target)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Outer Ridge Suite CLI")
    sub = parser.add_subparsers(dest="cmd")

    sub.add_parser("self-test", help="Run all negative-space, BVAM Turing, and context-cage checks")
    p_carve = sub.add_parser("carve", help="Solve coupled zero-trust flow manifold via semi-join carving")
    p_carve.add_argument("--q-max", type=int, default=90)
    p_carve.add_argument("--witness-dominance", type=int, default=2)
    p_carve.add_argument("--feedback-floor", type=int, default=1)

    p_tur = sub.add_parser("turing", help="Run two-stage BVAM felid morphogenesis")
    p_tur.add_argument("--species", choices=["cheetah", "leopard", "jaguar"], default="jaguar")
    p_tur.add_argument("--size", type=_positive_int, default=24)
    p_tur.add_argument("--stage1-steps", type=_non_negative_int, default=90)
    p_tur.add_argument("--stage2-steps", type=_non_negative_int, default=110)
    p_tur.add_argument("--dt", type=_positive_finite_float, default=0.04)
    p_tur.add_argument("--seed", type=int, default=42)
    p_tur.add_argument("--svg", default=None)

    args = parser.parse_args(argv)
    if args.cmd == "carve":
        print(
            json.dumps(
                solve_zero_trust_flow_manifold(
                    q_max=args.q_max,
                    witness_dominance=args.witness_dominance,
                    feedback_floor=args.feedback_floor,
                ),
                indent=2,
                allow_nan=False,
            )
        )
        return 0
    if args.cmd == "turing":
        cfl_limit = max_stable_dt(
            args.species,
            stage1_steps=args.stage1_steps,
            stage2_steps=args.stage2_steps,
        )
        if cfl_limit is not None and args.dt > cfl_limit:
            parser.error(
                f"--dt {args.dt} violates 2D explicit diffusion CFL stability limit (dt <= {cfl_limit:.6f})"
            )
        res = simulate_two_stage_bvam(
            species=args.species,
            size=args.size,
            stage1_steps=args.stage1_steps,
            stage2_steps=args.stage2_steps,
            dt=args.dt,
            seed=args.seed,
        )
        if args.svg:
            _write_text_atomic_no_symlink(Path(args.svg), render_svg_heatmap(res["grid"]))
        out = {k: v for k, v in res.items() if k != "grid"}
        print(json.dumps(out, indent=2, allow_nan=False))
        return 0

    print(json.dumps(run_self_test(), indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
