"""The exact dielectric's split-sum correction (M27): for n·v and roughness
on a 32 × 32 grid (as `dfg_table.py`), GGX's directional albedo with a
dielectric's exact Fresnel at index 1.5 over the same with Schlick's at
F0 = 0.04 (F0 × A + B from `DFG`). Schlick's curve is 10–27% low between
45° and 65°, and Cycles' Principled BSDF is exact: Sponza's surfaces
reflected 10–20% less than Cycles' glossy colour. Prints WGSL for
the third term of `brdf_table.py`'s `BRDF` table.

    python3 scripts/dielectric_table.py > table.wgsl
"""

import math

from dfg_table import N, SAMPLES, dfg, radical_inverse
from lobe_table import fresnel_dielectric


def exact_albedo(nv, roughness, n=SAMPLES):
    a = roughness * roughness
    a2 = a * a
    vx, vz = math.sqrt(max(0.0, 1.0 - nv * nv)), nv
    s = 0.0
    for i in range(n):
        u1, u2 = (i + 0.5) / n, radical_inverse(i)
        phi = 2.0 * math.pi * u2
        cos_t = math.sqrt((1.0 - u1) / (1.0 + (a2 - 1.0) * u1))
        sin_t = math.sqrt(1.0 - cos_t * cos_t)
        hx, hz = sin_t * math.cos(phi), cos_t
        vh = vx * hx + vz * hz
        lz = 2.0 * vh * hz - vz
        if lz <= 0.0 or vh <= 0.0:
            continue
        vis = 0.5 / (lz * math.sqrt(nv * nv * (1.0 - a2) + a2) + nv * math.sqrt(lz * lz * (1.0 - a2) + a2))
        s += fresnel_dielectric(vh) * vis * lz * 4.0 * vh / hz
    return s / n


if __name__ == "__main__":
    rows = []
    for j in range(N):
        r = max(j / (N - 1), 0.02)
        row = []
        for i in range(N):
            nv = max(i / (N - 1), 1e-3)
            a, b = dfg(nv, r)
            schlick = 0.04 * a + b
            row.append("%.5f" % (exact_albedo(nv, r) / schlick if schlick > 1e-6 else 1.0))
        rows.append("    " + ", ".join(row))
    print("const DIELECTRIC_FIX: array<f32, %d> = array<f32, %d>(" % (N * N, N * N))
    print(",\n".join(rows))
    print(");")
