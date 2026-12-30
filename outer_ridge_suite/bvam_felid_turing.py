"""Two-Stage Felid BVAM Reaction-Diffusion Morphogenesis & Phase Bifurcation Engine."""
from __future__ import annotations

import math
import random
from typing import Any


SPECIES_PRESETS: dict[str, dict[str, float]] = {
    "cheetah": {"r2": 0.0, "r3": 3.5, "D_u": 0.50, "delta": 0.35},
    "leopard": {"r2": 1.35, "r3": 3.5, "D_u": 0.42, "delta": 0.55},
    "jaguar": {"r2": 2.10, "r3": 2.2, "D_u": 0.36, "delta": 0.82},
}

_STAGE1_D_U = 0.38
_STAGE1_DELTA = 0.45
_STAGE1_R2 = 0.20
_STAGE1_R3 = 3.5
_EXPLICIT_2D_CFL_LIMIT = 0.25
_SVG_FILL_PALETTE: tuple[str, ...] = tuple(
    f"rgb({shade},{int(shade * 0.82)},{int(shade * 0.45)})" for shade in range(256)
)


def _require_finite_float(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite real number, got {type(value)}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return val


def _require_int(name: str, value: int, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {type(value)}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _lookup_species(species: str) -> dict[str, float]:
    if not isinstance(species, str) or species not in SPECIES_PRESETS:
        raise ValueError(f"Unsupported species preset: {species!r}")
    return SPECIES_PRESETS[species]


def max_stable_dt(species: str, stage1_steps: int = 90, stage2_steps: int = 110) -> float | None:
    """Return the maximum 2D 5-point explicit diffusion CFL-stable time step, or None if 0 steps."""
    preset = _lookup_species(species)
    stage1_steps = _require_int("stage1_steps", stage1_steps, 0)
    stage2_steps = _require_int("stage2_steps", stage2_steps, 0)
    active_diffs: list[float] = []
    if stage1_steps > 0:
        active_diffs.extend((_STAGE1_D_U * _STAGE1_DELTA, _STAGE1_DELTA))
    if stage2_steps > 0:
        active_diffs.extend((preset["D_u"] * preset["delta"], preset["delta"]))
    if not active_diffs:
        return None
    max_diff = max(active_diffs)
    return (_EXPLICIT_2D_CFL_LIMIT / max_diff) if max_diff > 0.0 else None


def check_turing_dispersion(alpha: float = 0.899, beta: float = -0.91, gamma: float = 0.899, d_u: float = 0.36) -> dict[str, Any]:
    alpha = _require_finite_float("alpha", alpha)
    beta = _require_finite_float("beta", beta)
    gamma = _require_finite_float("gamma", gamma)
    d_u = _require_finite_float("d_u", d_u)

    tr_j = alpha + beta
    det_j = alpha * beta + gamma
    spatial_drive = alpha + d_u * beta
    discriminant = spatial_drive * spatial_drive - 4.0 * d_u * det_j
    turing_unstable = (
        (d_u > 0.0)
        and (tr_j < 0.0)
        and (det_j > 0.0)
        and (spatial_drive > 0.0)
        and (discriminant > 0.0)
    )
    return {
        "trace_J": round(tr_j, 5),
        "det_J": round(det_j, 5),
        "spatial_drive": round(spatial_drive, 5),
        "discriminant": round(discriminant, 5),
        "turing_unstable": turing_unstable,
    }


def _run_bvam_stage(
    u: list[list[float]],
    v: list[list[float]],
    nu: list[list[float]],
    nv: list[list[float]],
    row_nbrs: tuple[tuple[int, int, int], ...],
    col_nbrs: tuple[tuple[int, int, int], ...],
    steps: int,
    du_diff: float,
    delta: float,
    alpha: float,
    beta: float,
    gamma: float,
    r2: float,
    ar3: float,
    dt: float,
) -> tuple[list[list[float]], list[list[float]], list[list[float]], list[list[float]]]:
    for _ in range(steps):
        for i, im, ip in row_nbrs:
            u_row = u[i]
            u_up = u[im]
            u_dn = u[ip]
            v_row = v[i]
            v_up = v[im]
            v_dn = v[ip]
            nu_row = nu[i]
            nv_row = nv[i]
            for j, jm, jp in col_nbrs:
                uij = u_row[j]
                vij = v_row[j]
                lap_u = u_up[j] + u_dn[j] + u_row[jm] + u_row[jp] - 4.0 * uij
                lap_v = v_up[j] + v_dn[j] + v_row[jm] + v_row[jp] - 4.0 * vij
                nl = r2 * uij * vij + ar3 * uij * (vij * vij)
                du = du_diff * lap_u + alpha * uij + vij - nl
                dv = delta * lap_v + beta * vij - gamma * uij + nl
                u_next = uij + dt * du
                if u_next > 2.5:
                    u_next = 2.5
                elif u_next < -2.5:
                    u_next = -2.5
                v_next = vij + dt * dv
                if v_next > 2.5:
                    v_next = 2.5
                elif v_next < -2.5:
                    v_next = -2.5
                nu_row[j] = u_next
                nv_row[j] = v_next
        u, nu = nu, u
        v, nv = nv, v
    return u, v, nu, nv


def simulate_two_stage_bvam(
    species: str = "jaguar",
    size: int = 24,
    stage1_steps: int = 90,
    stage2_steps: int = 110,
    dt: float = 0.04,
    seed: int = 42,
) -> dict[str, Any]:
    preset = _lookup_species(species)
    size = _require_int("size", size, 1)
    stage1_steps = _require_int("stage1_steps", stage1_steps, 0)
    stage2_steps = _require_int("stage2_steps", stage2_steps, 0)
    seed = _require_int("seed", seed)
    dt = _require_finite_float("dt", dt)
    if dt <= 0.0:
        raise ValueError(f"dt must be > 0, got {dt}")

    cfl_limit = max_stable_dt(species, stage1_steps=stage1_steps, stage2_steps=stage2_steps)
    if cfl_limit is not None and dt > cfl_limit:
        raise ValueError(
            f"dt={dt} violates 2D explicit diffusion CFL stability limit (dt <= {cfl_limit:.6f})"
        )

    alpha, beta, gamma = 0.899, -0.91, 0.899
    rng = random.Random(seed)

    u = [[rng.uniform(-0.15, 0.15) for _ in range(size)] for _ in range(size)]
    v = [[rng.uniform(-0.15, 0.15) for _ in range(size)] for _ in range(size)]
    nu = [[0.0] * size for _ in range(size)]
    nv = [[0.0] * size for _ in range(size)]

    row_nbrs = tuple((i, (i - 1) % size, (i + 1) % size) for i in range(size))
    col_nbrs = tuple((j, (j - 1) % size, (j + 1) % size) for j in range(size))

    if stage1_steps > 0:
        u, v, nu, nv = _run_bvam_stage(
            u, v, nu, nv, row_nbrs, col_nbrs,
            stage1_steps, _STAGE1_D_U * _STAGE1_DELTA, _STAGE1_DELTA,
            alpha, beta, gamma, _STAGE1_R2, alpha * _STAGE1_R3, dt,
        )
    if stage2_steps > 0:
        u, v, nu, nv = _run_bvam_stage(
            u, v, nu, nv, row_nbrs, col_nbrs,
            stage2_steps, preset["D_u"] * preset["delta"], preset["delta"],
            alpha, beta, gamma, preset["r2"], alpha * preset["r3"], dt,
        )

    total_cells = size * size
    mean_u = sum(sum(row) for row in u) / total_cells
    var_u = sum((x - mean_u) ** 2 for row in u for x in row) / total_cells
    if not (math.isfinite(mean_u) and math.isfinite(var_u)):
        raise RuntimeError("Non-finite PDE state detected after BVAM integration")

    dispersion = check_turing_dispersion(alpha, beta, gamma, preset["D_u"])
    return {
        "species": species,
        "grid_size": size,
        "mean_u": round(mean_u, 5),
        "variance_u": round(var_u, 5),
        "pattern_emerged": var_u > 0.002,
        "dispersion": dispersion,
        "grid": u,
    }


def render_svg_heatmap(grid: list[list[float]], cell_px: int = 10) -> str:
    cell_px = _require_int("cell_px", cell_px, 1)
    if isinstance(grid, (str, bytes)) or not grid:
        raise ValueError("grid must be a non-empty 2D sequence of finite numbers")
    rows = len(grid)
    first_row = grid[0]
    if isinstance(first_row, (str, bytes)) or not first_row:
        raise ValueError("grid rows must be non-empty sequences")
    cols = len(first_row)

    mn = math.inf
    mx = -math.inf
    for row_idx, row in enumerate(grid):
        if isinstance(row, (str, bytes)) or len(row) != cols:
            raise ValueError(f"grid must be rectangular: row {row_idx} has length {len(row)}, expected {cols}")
        for val in row:
            fval = _require_finite_float("grid cell", val)
            if fval < mn:
                mn = fval
            if fval > mx:
                mx = fval

    width = cols * cell_px
    height = rows * cell_px
    span = max(1e-9, mx - mn)
    palette = _SVG_FILL_PALETTE
    rects: list[str] = []
    append_rect = rects.append
    for i, row in enumerate(grid):
        y = i * cell_px
        for j, val in enumerate(row):
            norm = (float(val) - mn) / span
            shade = max(0, min(255, int(round(28 + 205 * (1.0 - norm)))))
            append_rect(
                f'<rect x="{j * cell_px}" y="{y}" width="{cell_px}" height="{cell_px}" '
                f'fill="{palette[shade]}"/>'
            )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">{"".join(rects)}</svg>'
    )
