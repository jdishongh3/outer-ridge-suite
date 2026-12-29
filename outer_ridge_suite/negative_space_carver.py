"""Zero-Search Negative-Space Impossibility-Manifold Carver."""
from __future__ import annotations

from dataclasses import dataclass
import itertools
import math
from typing import Any, Iterable


@dataclass
class RelationalFactor:
    name: str
    scope: tuple[str, ...]
    tuples: set[tuple[int, ...]]


def project_tuples(rows: Iterable[tuple[int, ...]], src_scope: tuple[str, ...], dst_scope: tuple[str, ...]) -> set[tuple[int, ...]]:
    idxs = [src_scope.index(v) for v in dst_scope]
    return {tuple(r[i] for i in idxs) for r in rows}


def semi_join_reduce(a: RelationalFactor, b: RelationalFactor) -> tuple[bool, set[tuple[int, ...]]]:
    shared = tuple(v for v in a.scope if v in b.scope)
    if not shared:
        return False, a.tuples
    allowed_on_shared = project_tuples(b.tuples, b.scope, shared)
    a_idxs = [a.scope.index(v) for v in shared]
    survivors = {r for r in a.tuples if tuple(r[i] for i in a_idxs) in allowed_on_shared}
    return len(survivors) < len(a.tuples), survivors


def natural_join_all(factors: list[RelationalFactor]) -> tuple[tuple[str, ...], list[tuple[int, ...]]]:
    if not factors:
        return (), []
    cur_scope = factors[0].scope
    cur_rows = [tuple(r) for r in sorted(factors[0].tuples)]
    for nxt in factors[1:]:
        shared = tuple(v for v in cur_scope if v in nxt.scope)
        new_vars = tuple(v for v in nxt.scope if v not in cur_scope)
        merged_scope = cur_scope + new_vars
        c_sh = [cur_scope.index(v) for v in shared]
        n_sh = [nxt.scope.index(v) for v in shared]
        n_nw = [nxt.scope.index(v) for v in new_vars]
        index: dict[tuple[int, ...], list[tuple[int, ...]]] = {}
        for nr in nxt.tuples:
            key = tuple(nr[i] for i in n_sh)
            index.setdefault(key, []).append(tuple(nr[i] for i in n_nw))
        next_rows: list[tuple[int, ...]] = []
        for cr in cur_rows:
            key = tuple(cr[i] for i in c_sh)
            for ext in index.get(key, ()):
                next_rows.append(cr + ext)
        cur_scope = merged_scope
        cur_rows = sorted(next_rows)
        if not cur_rows:
            break
    return cur_scope, cur_rows


def solve_zero_trust_flow_manifold(
    q_max: int = 90,
    witness_dominance: int = 2,
    feedback_floor: int = 1,
) -> dict[str, Any]:
    dom = range(0, 7)
    d_ab = [x for x in dom if 1 <= x <= 6]
    d_ac = [x for x in dom if 0 <= x <= 1]
    d_bc = [x for x in dom if 1 <= x <= 6]
    d_bd = [x for x in dom if 1 <= x <= 3]
    d_cd = [x for x in dom if 3 <= x <= 5]
    d_da = [x for x in dom if feedback_floor <= x <= feedback_floor + 1]
    shadow_1d_volume = len(d_ab) * len(d_ac) * len(d_bc) * len(d_bd) * len(d_cd) * len(d_da)

    f_ingress = RelationalFactor(
        "Ingress_TrustCone", ("f_ab", "f_ac"),
        {(ab, ac) for ab, ac in itertools.product(dom, dom) if ab + ac == 4 and ac <= 1 and ab >= 1},
    )
    f_node_b = RelationalFactor(
        "Kirchhoff_NodeB_Witness", ("f_ab", "f_bc", "f_bd"),
        {
            (ab, bc, bd) for ab, bc, bd in itertools.product(dom, dom, dom)
            if ab == bc + bd and bc >= ab - witness_dominance and bc >= 1 and bd >= 1
        },
    )
    f_node_c = RelationalFactor(
        "Kirchhoff_NodeC_Feedback", ("f_ac", "f_bc", "f_cd", "f_da"),
        {
            (ac, bc, cd, da) for ac, bc, cd, da in itertools.product(dom, dom, dom, dom)
            if ac + bc == cd and da >= feedback_floor and da <= 2
        },
    )
    f_egress = RelationalFactor(
        "Egress_Dominance_NodeD", ("f_bd", "f_cd", "f_da"),
        {
            (bd, cd, da) for bd, cd, da in itertools.product(dom, dom, dom)
            if bd + cd - da == 3 and cd >= bd + witness_dominance
        },
    )
    f_thermal = RelationalFactor(
        "Quadratic_Thermal_Cap", ("f_ab", "f_ac", "f_bc", "f_bd", "f_cd", "f_da"),
        {
            (ab, ac, bc, bd, cd, da)
            for ab in d_ab for ac in d_ac for bc in d_bc for bd in d_bd for cd in d_cd for da in d_da
            if (3 * ab * ab + 5 * ac * ac + 2 * bc * bc + 6 * bd * bd + 2 * cd * cd + 4 * da * da) <= q_max
        },
    )

    factors = [f_ingress, f_node_b, f_node_c, f_egress, f_thermal]
    annihilation_cert: dict[str, Any] | None = None

    changed = True
    passes = 0
    while changed:
        changed = False
        passes += 1
        for i in range(len(factors)):
            for j in range(len(factors)):
                if i == j:
                    continue
                shrunk, new_set = semi_join_reduce(factors[i], factors[j])
                if shrunk:
                    factors[i].tuples = new_set
                    changed = True
                    if not new_set and annihilation_cert is None:
                        shared = [v for v in factors[i].scope if v in factors[j].scope]
                        annihilation_cert = {
                            "annihilated_manifold": factors[i].name,
                            "annihilator_source": factors[j].name,
                            "shared_interface": shared,
                        }
            if annihilation_cert:
                break
        if annihilation_cert:
            break

    if annihilation_cert:
        return {
            "classification": "IMPOSSIBLE_EMPTY_MANIFOLD",
            "remaining_volume": 0,
            "entropy_bits": 0.0,
            "cartesian_1d_shadow_volume": shadow_1d_volume,
            "tarski_passes": passes,
            "annihilation_certificate": annihilation_cert,
        }

    scope, survivors = natural_join_all(factors)
    vol = len(survivors)
    if vol == 0:
        cls = "IMPOSSIBLE_EMPTY_MANIFOLD"
    elif vol == 1:
        cls = "UNIQUE_INVARIANT_RIDGE"
    else:
        cls = "UNDERDETERMINED_RESIDUAL_MANIFOLD"

    return {
        "classification": cls,
        "remaining_volume": vol,
        "entropy_bits": 0.0 if vol <= 1 else round(math.log2(vol), 4),
        "cartesian_1d_shadow_volume": shadow_1d_volume,
        "tarski_passes": passes,
        "surviving_configurations": [dict(zip(scope, row)) for row in survivors],
    }
