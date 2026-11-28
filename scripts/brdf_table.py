"""One table for the specular layer (M27 gate 2): for n·v and roughness on
a 32 × 32 grid (as `dfg_table.py`), the split sum's two terms (A, B), the
exact dielectric's correction over Schlick's (`dielectric_table.py`) and
the GGX lobe's lean, its mean direction's tangential part
(`lobe_table.py`), as one vec4 per entry, so a pixel reads them in one
lookup. Also prints the canonical lobe's lean (`LOBE_LEAN`). Prints WGSL
for `mask_cones.wgsl`'s `BRDF` table.

    python3 scripts/brdf_table.py > table.wgsl
"""

from dfg_table import N, dfg
from dielectric_table import exact_albedo
from lobe_table import lobe_mean

LOBE_NV = 0.25
LOBE_ROUGH = 0.9

if __name__ == "__main__":
    rows = []
    for j in range(N):
        r = max(j / (N - 1), 0.02)
        row = []
        for i in range(N):
            nv = max(i / (N - 1), 1e-3)
            a, b = dfg(nv, r)
            schlick = 0.04 * a + b
            fix = exact_albedo(nv, r) / schlick if schlick > 1e-6 else 1.0
            _, lean = lobe_mean(nv, r)
            row.append("vec4<f32>(%.5f, %.5f, %.5f, %.5f)" % (a, b, fix, lean))
        rows.append("    " + ", ".join(row))
    print("const LOBE_LEAN: f32 = %.5f;" % lobe_mean(LOBE_NV, LOBE_ROUGH)[1])
    print("const BRDF: array<vec4<f32>, %d> = array<vec4<f32>, %d>(" % (N * N, N * N))
    print(",\n".join(rows))
    print(");")
