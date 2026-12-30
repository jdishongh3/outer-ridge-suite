"""Zero-Search Negative-Space Impossibility-Manifold Carver."""
from __future__ import annotations

from dataclasses import dataclass
import itertools
import math
from typing import Any, Iterable


def _require_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {type(value)}")
    return value


def _validate_scope(label: str, scope: Iterable[str]) -> tuple[str, ...]:
    if isinstance(scope, (str, bytes)):
        raise ValueError(f"{label} must be a sequence of variable names, not {type(scope)}")
    out = tuple(scope)
    for var in out:
        if not isinstance(var, str) or not var:
            raise ValueError(f"{label} entries must be non-empty strings, got {var!r}")
    if len(set(out)) != len(out):
        raise ValueError(f"Duplicate variable in {label}: {out!r}")
    return out


@dataclass
class RelationalFactor:
    name: str
    scope: tuple[str, ...]
    tuples: set[tuple[int, ...]]

    def __post_init__(self) -> None:
        self.scope = _validate_scope(f"scope for factor {self.name!r}", self.scope)
        arity = len(self.scope)
        normalized: set[tuple[int, ...]] = set()
        for row in self.tuples:
            if isinstance(row, (str, bytes)):
                raise ValueError(f"Tuple rows must be integer sequences, got {type(row)}")
            tup = tuple(row)
            if len(tup) != arity:
                raise ValueError(
                    f"Tuple length {len(tup)} does not match scope arity {arity} for factor {self.name!r}"
                )
            for item in tup:
                if isinstance(item, bool) or not isinstance(item, int):
                    raise ValueError(
                        f"Tuple entries must be integers (not bool) for factor {self.name!r}, got {item!r}"
                    )
            normalized.add(tup)
        self.tuples = normalized


def project_tuples(
    rows: Iterable[tuple[int, ...]],
    src_scope: tuple[str, ...],
    dst_scope: tuple[str, ...],
) -> set[tuple[int, ...]]:
    src = _validate_scope("source scope", src_scope)
    dst = _validate_scope("destination scope", dst_scope)
    src_pos = {v: i for i, v in enumerate(src)}
    try:
        idxs = tuple(src_pos[v] for v in dst)
    except KeyError as exc:
        raise ValueError(f"Variable {exc.args[0]!r} not in source scope {src!r}") from None
    src_arity = len(src)
    projected: set[tuple[int, ...]] = set()
    for r in rows:
        if len(r) != src_arity:
            raise ValueError(f"Row length {len(r)} does not match source scope arity {src_arity}")
        projected.add(tuple(r[i] for i in idxs))
    return projected


def semi_join_reduce(a: RelationalFactor, b: RelationalFactor) -> tuple[bool, set[tuple[int, ...]]]:
    if not b.tuples:
        return bool(a.tuples), set()
    b_pos = {v: i for i, v in enumerate(b.scope)}
    shared = tuple(v for v in a.scope if v in b_pos)
    if not shared:
        return False, set(a.tuples)
    if len(shared) == 1:
        a0 = a.scope.index(shared[0])
        b0 = b_pos[shared[0]]
        allowed_scalar = {r[b0] for r in b.tuples}
        survivors = {r for r in a.tuples if r[a0] in allowed_scalar}
    else:
        b_idxs = tuple(b_pos[v] for v in shared)
        allowed_on_shared = {tuple(r[i] for i in b_idxs) for r in b.tuples}
        a_idxs = tuple(a.scope.index(v) for v in shared)
        survivors = {r for r in a.tuples if tuple(r[i] for i in a_idxs) in allowed_on_shared}
    return len(survivors) < len(a.tuples), survivors


def semi_join_fixed_point(
    factors: list[RelationalFactor],
) -> tuple[list[RelationalFactor], int, dict[str, Any] | None]:
    """Run Tarski semi-join fixed-point carving over a list of relational factors."""
    working = [RelationalFactor(f.name, f.scope, set(f.tuples)) for f in factors]
    for factor in working:
        if not factor.tuples:
            return working, 0, {
                "annihilated_manifold": factor.name,
                "annihilator_source": "initial_boundary_materialization",
                "shared_interface": list(factor.scope),
            }

    couplings: list[tuple[int, int, tuple[str, ...], tuple[int, ...], tuple[int, ...]]] = []
    for i, f_i in enumerate(working):
        for j, f_j in enumerate(working):
            if i == j:
                continue
            j_pos = {v: idx for idx, v in enumerate(f_j.scope)}
            shared = tuple(v for v in f_i.scope if v in j_pos)
            if shared:
                i_idxs = tuple(f_i.scope.index(v) for v in shared)
                j_idxs = tuple(j_pos[v] for v in shared)
                couplings.append((i, j, shared, i_idxs, j_idxs))

    if not couplings:
        return working, 0, None

    versions = [0] * len(working)
    last_checked: dict[tuple[int, int], int] = {}
    passes = 0
    changed = True

    while changed:
        changed = False
        passes += 1
        for i, j, shared, i_idxs, j_idxs in couplings:
            if last_checked.get((i, j)) == versions[j]:
                continue
            last_checked[(i, j)] = versions[j]
            f_i, f_j = working[i], working[j]
            if len(i_idxs) == 1:
                i0, j0 = i_idxs[0], j_idxs[0]
                allowed_scalar = {r[j0] for r in f_j.tuples}
                survivors = {r for r in f_i.tuples if r[i0] in allowed_scalar}
            else:
                allowed = {tuple(r[k] for k in j_idxs) for r in f_j.tuples}
                survivors = {r for r in f_i.tuples if tuple(r[k] for k in i_idxs) in allowed}
            if len(survivors) < len(f_i.tuples):
                f_i.tuples = survivors
                versions[i] += 1
                changed = True
                if not survivors:
                    return working, passes, {
                        "annihilated_manifold": f_i.name,
                        "annihilator_source": f_j.name,
                        "shared_interface": list(shared),
                    }

    return working, passes, None


def natural_join_all(factors: list[RelationalFactor]) -> tuple[tuple[str, ...], list[tuple[int, ...]]]:
    if not factors:
        return (), []

    full_scope_list: list[str] = []
    seen_vars: set[str] = set()
    for factor in factors:
        for var in factor.scope:
            if var not in seen_vars:
                seen_vars.add(var)
                full_scope_list.append(var)
    full_scope = tuple(full_scope_list)

    if any(not factor.tuples for factor in factors):
        return full_scope, []

    if len(factors) == 1:
        return full_scope, sorted(factors[0].tuples)

    remaining = list(factors)
    first_idx = min(range(len(remaining)), key=lambda idx: len(remaining[idx].tuples))
    first = remaining.pop(first_idx)
    cur_scope = first.scope
    cur_rows = list(first.tuples)

    while remaining:
        cur_var_set = set(cur_scope)
        next_idx = min(
            range(len(remaining)),
            key=lambda idx: (
                0 if any(v in cur_var_set for v in remaining[idx].scope) else 1,
                len(remaining[idx].tuples),
            ),
        )
        nxt = remaining.pop(next_idx)
        cur_pos = {v: idx for idx, v in enumerate(cur_scope)}
        nxt_pos = {v: idx for idx, v in enumerate(nxt.scope)}
        shared = tuple(v for v in cur_scope if v in nxt_pos)
        new_vars = tuple(v for v in nxt.scope if v not in cur_pos)
        merged_scope = cur_scope + new_vars

        if not shared:
            next_rows = [cr + nr for cr in cur_rows for nr in nxt.tuples]
        elif not new_vars:
            if len(shared) == 1:
                c0, n0 = cur_pos[shared[0]], nxt_pos[shared[0]]
                allowed_scalar = {nr[n0] for nr in nxt.tuples}
                next_rows = [cr for cr in cur_rows if cr[c0] in allowed_scalar]
            else:
                c_sh = tuple(cur_pos[v] for v in shared)
                n_sh = tuple(nxt_pos[v] for v in shared)
                allowed_keys = {tuple(nr[i] for i in n_sh) for nr in nxt.tuples}
                next_rows = [cr for cr in cur_rows if tuple(cr[i] for i in c_sh) in allowed_keys]
        elif len(shared) == 1:
            c0, n0 = cur_pos[shared[0]], nxt_pos[shared[0]]
            n_nw = tuple(nxt_pos[v] for v in new_vars)
            scalar_index: dict[int, list[tuple[int, ...]]] = {}
            for nr in nxt.tuples:
                scalar_index.setdefault(nr[n0], []).append(tuple(nr[i] for i in n_nw))
            next_rows = [cr + ext for cr in cur_rows for ext in scalar_index.get(cr[c0], ())]
        else:
            c_sh = tuple(cur_pos[v] for v in shared)
            n_sh = tuple(nxt_pos[v] for v in shared)
            n_nw = tuple(nxt_pos[v] for v in new_vars)
            index: dict[tuple[int, ...], list[tuple[int, ...]]] = {}
            for nr in nxt.tuples:
                key = tuple(nr[i] for i in n_sh)
                index.setdefault(key, []).append(tuple(nr[i] for i in n_nw))
            next_rows = [cr + ext for cr in cur_rows for ext in index.get(tuple(cr[i] for i in c_sh), ())]

        cur_scope = merged_scope
        cur_rows = next_rows
        if not cur_rows:
            return full_scope, []

    if cur_scope != full_scope:
        pos = {v: idx for idx, v in enumerate(cur_scope)}
        perm = tuple(pos[v] for v in full_scope)
        cur_rows = [tuple(row[i] for i in perm) for row in cur_rows]

    return full_scope, sorted(cur_rows)


def solve_zero_trust_flow_manifold(
    q_max: int = 90,
    witness_dominance: int = 2,
    feedback_floor: int = 1,
) -> dict[str, Any]:
    q_max = _require_int("q_max", q_max)
    witness_dominance = _require_int("witness_dominance", witness_dominance)
    feedback_floor = _require_int("feedback_floor", feedback_floor)

    dom = range(0, 7)
    d_ab = [x for x in dom if 1 <= x <= 6]
    d_ac = [x for x in dom if 0 <= x <= 1]
    d_bc = [x for x in dom if 1 <= x <= 6]
    d_bd = [x for x in dom if 1 <= x <= 3]
    d_cd = [x for x in dom if 3 <= x <= 5]
    d_da = [x for x in dom if feedback_floor <= x <= 2]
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

    thermal_tuples: set[tuple[int, ...]] = set()
    for ab in d_ab:
        r1 = q_max - 3 * ab * ab
        if r1 < 0:
            continue
        for ac in d_ac:
            r2 = r1 - 5 * ac * ac
            if r2 < 0:
                continue
            for bc in d_bc:
                r3 = r2 - 2 * bc * bc
                if r3 < 0:
                    continue
                for bd in d_bd:
                    r4 = r3 - 6 * bd * bd
                    if r4 < 0:
                        continue
                    for cd in d_cd:
                        r5 = r4 - 2 * cd * cd
                        if r5 < 0:
                            continue
                        for da in d_da:
                            if 4 * da * da <= r5:
                                thermal_tuples.add((ab, ac, bc, bd, cd, da))

    f_thermal = RelationalFactor(
        "Quadratic_Thermal_Cap", ("f_ab", "f_ac", "f_bc", "f_bd", "f_cd", "f_da"),
        thermal_tuples,
    )

    factors = [f_ingress, f_node_b, f_node_c, f_egress, f_thermal]
    carved_factors, passes, annihilation_cert = semi_join_fixed_point(factors)

    if annihilation_cert:
        return {
            "classification": "IMPOSSIBLE_EMPTY_MANIFOLD",
            "remaining_volume": 0,
            "entropy_bits": 0.0,
            "cartesian_1d_shadow_volume": shadow_1d_volume,
            "tarski_passes": passes,
            "annihilation_certificate": annihilation_cert,
        }

    scope, survivors = natural_join_all(carved_factors)
    vol = len(survivors)
    if vol == 0:
        return {
            "classification": "IMPOSSIBLE_EMPTY_MANIFOLD",
            "remaining_volume": 0,
            "entropy_bits": 0.0,
            "cartesian_1d_shadow_volume": shadow_1d_volume,
            "tarski_passes": passes,
            "annihilation_certificate": {
                "annihilated_manifold": "global_cyclic_join",
                "annihilator_source": "cyclic_join_closure",
                "shared_interface": list(scope),
            },
            "surviving_configurations": [],
        }

    scope_pos = {v: i for i, v in enumerate(scope)}
    for row in survivors:
        for factor in factors:
            proj = tuple(row[scope_pos[v]] for v in factor.scope)
            if proj not in factor.tuples:
                raise RuntimeError(f"Post-join verification failed for factor {factor.name!r}: {proj!r}")

    cls = "UNIQUE_INVARIANT_RIDGE" if vol == 1 else "UNDERDETERMINED_RESIDUAL_MANIFOLD"
    return {
        "classification": cls,
        "remaining_volume": vol,
        "entropy_bits": 0.0 if vol <= 1 else round(math.log2(vol), 4),
        "cartesian_1d_shadow_volume": shadow_1d_volume,
        "tarski_passes": passes,
        "surviving_configurations": [dict(zip(scope, row)) for row in survivors],
    }
