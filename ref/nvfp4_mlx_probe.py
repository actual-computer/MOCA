"""Probe MLX nvfp4 conventions vs modelopt: nibble order, scale layout, global_scale meaning.
usage: ref/.venv/bin/python ref/nvfp4_mlx_probe.py"""
import mlx.core as mx
import numpy as np

E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)


def e4m3_to_f32(u8):
    u = u8.astype(np.int32)
    s = np.where(u & 0x80, -1.0, 1.0)
    e = (u >> 3) & 0xF
    m = u & 7
    v = np.where(e == 0, m / 8.0 * 2.0 ** -6, (1 + m / 8.0) * 2.0 ** (e - 7))
    return (s * v).astype(np.float32)


def modelopt_dequant(wq_u8, sc_u8, g2):
    lo = E2M1[wq_u8 & 15]; hi = E2M1[wq_u8 >> 4]
    q = np.stack([lo, hi], -1).reshape(wq_u8.shape[0], -1)
    s = np.repeat(e4m3_to_f32(sc_u8), 16, axis=1)
    return q * s * g2


rng = np.random.default_rng(0)
N, K = 64, 128
wq = rng.integers(0, 256, (N, K // 2), dtype=np.uint8)
sc = rng.integers(0x20, 0x60, (N, K // 16), dtype=np.uint8)  # positive normal e4m3
g2 = np.float32(0.0123)
ref = modelopt_dequant(wq, sc, g2)
w32 = mx.array(wq.view(np.uint32))
for gs in [None, g2, 1 / g2, g2 * 448 * 6, 448 * 6 / g2]:
    kw = {} if gs is None else {"global_scale": mx.array(np.float32(gs))}
    d = np.array(mx.dequantize(w32, mx.array(sc), group_size=16, bits=4, mode="nvfp4", **kw).astype(mx.float32))
    ratio = np.median(d[ref != 0] / ref[ref != 0])
    print(f"gs={gs}: max|d-ref|={np.abs(d-ref).max():.3g} median ratio d/ref={ratio:.6g}")
