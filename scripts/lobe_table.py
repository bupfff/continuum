"""The GGX specular lobe's mean direction (M27): for n·v and roughness on a
32 × 32 grid (both 0 to 1; α = roughness²; n·v at least 0.001, roughness
at least 0.02), the mean of the reflected direction l weighted by the
lobe's light, f(l, v) cos θl (GGX, Smith height-correlated visibility, a
dielectric's exact Fresnel at index 1.5), as two components: along the
normal (m_n) and along the mirror direction's tangential part (m_t).
Radiance linear in direction, L(l) = A + B·l, then reflects as
A + B·(m_n n + m_t t) exactly. By importance sampling the GGX distribution
with 4,096 Hammersley samples (as `dfg_table.py`). Prints WGSL for
the fourth term of `brdf_table.py`'s `BRDF` table.

    python3 scripts/lobe_table.py > table.wgsl
"""

import math

from dfg_table import N, SAMPLES, radical_inverse


def fresnel_dielectric(c, eta=1.5):
    g2 = eta * eta - 1.0 + c * c
    if g2 <= 0.0:
        return 1.0
    g = math.sqrt(g2)
    a = (g - c) / (g + c)
    b = (c * (g + c) - 1.0) / (c * (g - c) + 1.0)
    return 0.5 * a * a * (1.0 + b * b)


def lobe_mean(nv, roughness, n=SAMPLES):
    a = roughness * roughness
    a2 = a * a
    # v in the xz plane; the mirror direction's tangential part is -x.
    vx, vz = math.sqrt(max(0.0, 1.0 - nv * nv)), nv
    sw = sx = sz = 0.0
    for i in range(n):
        u1, u2 = (i + 0.5) / n, radical_inverse(i)
        phi = 2.0 * math.pi * u2
        cos_t = math.sqrt((1.0 - u1) / (1.0 + (a2 - 1.0) * u1))
        sin_t = math.sqrt(1.0 - cos_t * cos_t)
        hx, hy, hz = sin_t * math.cos(phi), sin_t * math.sin(phi), cos_t
        vh = vx * hx + vz * hz
        if vh <= 0.0:
            continue
        lx, lz = 2.0 * vh * hx - vx, 2.0 * vh * hz - vz
        if lz <= 0.0:
            continue
        vis = 0.5 / (lz * math.sqrt(nv * nv * (1.0 - a2) + a2) + nv * math.sqrt(lz * lz * (1.0 - a2) + a2))
        # f cos / pdf for samples drawn from D(h) cos θh.
        w = vis * lz * 4.0 * vh / hz * fresnel_dielectric(vh)
        sw += w
        sx += w * lx
        sz += w * lz
    if sw <= 0.0:
        return nv, math.sqrt(max(0.0, 1.0 - nv * nv))
    return sz / sw, -sx / sw


if __name__ == "__main__":
    rows = []
    for j in range(N):
        r = max(j / (N - 1), 0.02)
        row = []
        for i in range(N):
            nv = max(i / (N - 1), 1e-3)
            mn, mt = lobe_mean(nv, r)
            row.append("vec2<f32>(%.5f, %.5f)" % (mn, mt))
        rows.append("    " + ", ".join(row))
    print("const LOBE: array<vec2<f32>, %d> = array<vec2<f32>, %d>(" % (N * N, N * N))
    print(",\n".join(rows))
    print(");")
