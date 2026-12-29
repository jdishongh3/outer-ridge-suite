"""Two-Stage Felid BVAM Reaction-Diffusion Morphogenesis & Phase Bifurcation Engine."""
from __future__ import annotations

import random
from typing import Any


SPECIES_PRESETS: dict[str, dict[str, float]] = {
    "cheetah": {"r2": 0.0, "r3": 3.5, "D_u": 0.50, "delta": 0.35},
    "leopard": {"r2": 1.35, "r3": 3.5, "D_u": 0.42, "delta": 0.55},
    "jaguar": {"r2": 2.10, "r3": 2.2, "D_u": 0.36, "delta": 0.82},
}


def check_turing_dispersion(alpha: float = 0.899, beta: float = -0.91, gamma: float = 0.899, d_u: float = 0.36) -> dict[str, Any]:
    tr_j = alpha + beta
    det_j = alpha * beta + gamma
    spatial_drive = alpha + d_u * beta
    discriminant = spatial_drive * spatial_drive - 4.0 * d_u * det_j
    turing_unstable = (tr_j < 0.0) and (det_j > 0.0) and (spatial_drive > 0.0) and (discriminant > 0.0)
    return {
        "trace_J": round(tr_j, 5),
        "det_J": round(det_j, 5),
        "spatial_drive": round(spatial_drive, 5),
        "discriminant": round(discriminant, 5),
        "turing_unstable": turing_unstable,
    }


def simulate_two_stage_bvam(
    species: str = "jaguar",
    size: int = 24,
    stage1_steps: int = 90,
    stage2_steps: int = 110,
    dt: float = 0.04,
    seed: int = 42,
) -> dict[str, Any]:
    if species not in SPECIES_PRESETS:
        raise ValueError(f"Unsupported species preset: {species}")
    preset = SPECIES_PRESETS[species]
    alpha, beta, gamma = 0.899, -0.91, 0.899
    rng = random.Random(seed)

    u = [[rng.uniform(-0.15, 0.15) for _ in range(size)] for _ in range(size)]
    v = [[rng.uniform(-0.15, 0.15) for _ in range(size)] for _ in range(size)]

    def step_grid(d_u: float, delta: float, r2: float, r3: float) -> None:
        nonlocal u, v
        nu = [[0.0] * size for _ in range(size)]
        nv = [[0.0] * size for _ in range(size)]
        for i in range(size):
            im = (i - 1) % size
            ip = (i + 1) % size
            for j in range(size):
                jm = (j - 1) % size
                jp = (j + 1) % size
                uij = u[i][j]
                vij = v[i][j]
                lap_u = u[im][j] + u[ip][j] + u[i][jm] + u[i][jp] - 4.0 * uij
                lap_v = v[im][j] + v[ip][j] + v[i][jm] + v[i][jp] - 4.0 * vij
                nl = r2 * uij * vij + alpha * r3 * uij * (vij * vij)
                du = d_u * delta * lap_u + alpha * uij + vij - nl
                dv = delta * lap_v + beta * vij - gamma * uij + nl
                nu[i][j] = max(-2.5, min(2.5, uij + dt * du))
                nv[i][j] = max(-2.5, min(2.5, vij + dt * dv))
        u, v = nu, nv

    for _ in range(stage1_steps):
        step_grid(d_u=0.38, delta=0.45, r2=0.20, r3=3.5)
    for _ in range(stage2_steps):
        step_grid(d_u=preset["D_u"], delta=preset["delta"], r2=preset["r2"], r3=preset["r3"])

    flat = [u[i][j] for i in range(size) for j in range(size)]
    mean_u = sum(flat) / len(flat)
    var_u = sum((x - mean_u) ** 2 for x in flat) / len(flat)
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
    n = len(grid)
    w = n * cell_px
    mn = min(min(r) for r in grid)
    mx = max(max(r) for r in grid)
    span = max(1e-9, mx - mn)
    rects: list[str] = []
    for i, row in enumerate(grid):
        for j, val in enumerate(row):
            norm = (val - mn) / span
            shade = int(round(28 + 205 * (1.0 - norm)))
            rects.append(
                f'<rect x="{j*cell_px}" y="{i*cell_px}" width="{cell_px}" height="{cell_px}" '
                f'fill="rgb({shade},{int(shade*0.82)},{int(shade*0.45)})"/>'
            )
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{w}" viewBox="0 0 {w} {w}">{"".join(rects)}</svg>'
