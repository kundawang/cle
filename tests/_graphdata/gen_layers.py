"""Generate 350 distinct high-relocation-density shared libraries for benchmarking."""

from __future__ import annotations

import os
import subprocess
import sys

OUT = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 350
os.makedirs(OUT, exist_ok=True)

TEMPLATE = r"""
extern int ext_fn_{i}(int);
extern int ext_var_{i};
#define N 64
static int data_{i}[N] = {{ {init} }};
int api_{i}(int x) {{
    int s = 0;
    for (int k = 0; k < N; k++) {{
        s += ext_fn_{i}(k + x) + ext_var_{i} + data_{i}[k];
    }}
    void* const tbl[N] = {{ {ptrs} }};
    return s + (int)(long)tbl[x & (N-1)];
}}
"""

for i in range(N):
    src = os.path.join(OUT, f"layer_{i}.c")
    init = ",".join(str((i * 7 + k) & 0xFFFF) for k in range(64))
    ptrs = ",".join(f"(void*)ext_fn_{i}" for _ in range(64))
    with open(src, "w") as f:
        f.write(TEMPLATE.format(i=i, init=init, ptrs=ptrs))
    out = os.path.join(OUT, f"layer_{i}.so")
    subprocess.run(
        ["gcc", "-shared", "-fPIC", "-O0", "-o", out, src],
        check=True,
        capture_output=True,
    )
    os.unlink(src)
print("generated", N, "layers in", OUT)
