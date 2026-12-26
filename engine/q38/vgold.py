"""FP32 numpy golden for the Qwen3.8 vision tower and merger (HF Qwen3_5VisionModel semantics).

usage: vgold.py mmproj.gguf rgb.bin golden.bin [candidate.bin ...]
rgb.bin is the preprocessed padded image written by `Q38_DUMP_RGB=... qrun ... vision`.
Prints rel-L2 of each candidate against the golden. Patch tensors follow the GGUF layout.
"""
import sys, math
import numpy as np
import gguf

mmproj, rgbpath, out = sys.argv[1:4]
r = gguf.GGUFReader(mmproj)
T = {}
for t in r.tensors:
    a = np.array(t.data)
    if t.tensor_type.name == 'BF16':
        a = (a.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    T[t.name] = a.astype(np.float32).reshape([int(x) for x in reversed(t.shape.tolist())])

hdr = np.fromfile(rgbpath, np.uint32, 2)
W, H = int(hdr[0]), int(hdr[1])
rgb = np.fromfile(rgbpath, np.uint8, offset=8).reshape(H, W, 3).astype(np.float64)
gw, gh = W // 16, H // 16
m = gw * gh
# Merge order: groups of 2x2 patches, row-major over merged cells.
t = np.arange(m)
px = (t // 4) % (gw // 2) * 2 + t % 2
py = (t // 4) // (gw // 2) * 2 + (t // 2) % 2
pix = rgb / 127.5 - 1
patches = np.stack([pix[py[i]*16:(py[i]+1)*16, px[i]*16:(px[i]+1)*16, :].transpose(2, 0, 1).reshape(768) for i in range(m)])
w = (T['v.patch_embd.weight'] + T['v.patch_embd.weight.1']).reshape(1152, 768).astype(np.float64)
x = patches @ w.T + T['v.patch_embd.bias']
# Bilinear, align_corners position grid (48x48).
pe = T['v.position_embd.weight'].reshape(48, 48, 1152).astype(np.float64)
u = px * 47.0 / (gw - 1); v = py * 47.0 / (gh - 1)
lx, ly = np.floor(u).astype(int), np.floor(v).astype(int)
hx, hy = np.minimum(lx + 1, 47), np.minimum(ly + 1, 47)
dx, dy = (u - lx)[:, None], (v - ly)[:, None]
top = pe[ly, lx] * (1 - dx) + pe[ly, hx] * dx
bot = pe[hy, lx] * (1 - dx) + pe[hy, hx] * dx
x = x + top * (1 - dy) + bot * dy
x = x.astype(np.float32)

def ln(z, wt, b):
    z64 = z.astype(np.float64)
    mu = z64.mean(-1, keepdims=True); var = ((z64 - mu) ** 2).mean(-1, keepdims=True)
    return ((z64 - mu) / np.sqrt(var + 1e-6) * wt + b).astype(np.float32)

inv = 10000.0 ** (-np.arange(18) / 18)
ang = np.concatenate([py[:, None] * inv, px[:, None] * inv], 1)  # (m, 36)
cos, sin = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)

def rope(z):  # z (m, 16, 72): pairs (l, l+36)
    a, b = z[..., :36], z[..., 36:]
    c, s = cos[:, None, :], sin[:, None, :]
    return np.concatenate([a * c - b * s, b * c + a * s], -1)

def gelu_tanh(z):
    return 0.5 * z * (1 + np.tanh(0.7978845608028654 * (z + 0.044715 * z ** 3)))

def gelu_erf(z):
    from math import erf
    return 0.5 * z * (1 + np.vectorize(erf)(z / math.sqrt(2)))

for L in range(27):
    p = f'v.blk.{L}.'
    n = ln(x, T[p+'ln1.weight'], T[p+'ln1.bias'])
    qkv = n @ T[p+'attn_qkv.weight'].T + T[p+'attn_qkv.bias']
    q = rope(qkv[:, :1152].reshape(m, 16, 72)); k = rope(qkv[:, 1152:2304].reshape(m, 16, 72)); vv = qkv[:, 2304:].reshape(m, 16, 72)
    att = np.empty((m, 16, 72), np.float32)
    for h in range(16):
        s = (q[:, h] @ k[:, h].T).astype(np.float64) / math.sqrt(72)
        s -= s.max(1, keepdims=True); e = np.exp(s); e /= e.sum(1, keepdims=True)
        att[:, h] = (e.astype(np.float32) @ vv[:, h])
    x = x + att.reshape(m, 1152) @ T[p+'attn_out.weight'].T + T[p+'attn_out.bias']
    n = ln(x, T[p+'ln2.weight'], T[p+'ln2.bias'])
    f = gelu_tanh((n @ T[p+'ffn_up.weight'].T + T[p+'ffn_up.bias']).astype(np.float64)).astype(np.float32)
    x = x + f @ T[p+'ffn_down.weight'].T + T[p+'ffn_down.bias']
    print('layer', L, 'absmax', float(np.abs(x).max()), flush=True)
n = ln(x, T['v.post_ln.weight'], T['v.post_ln.bias']).reshape(m // 4, 4608)
h1 = (n @ T['mm.0.weight'].T + T['mm.0.bias']).astype(np.float64)
h1 = (0.5 * h1 * (1 + np.vectorize(math.erf)(h1 / math.sqrt(2)))).astype(np.float32)
g = (h1 @ T['mm.2.weight'].T + T['mm.2.bias']).astype(np.float32)
g.tofile(out)
for c in sys.argv[4:]:
    y = np.fromfile(c, np.float32)
    print(c, 'relL2 vs golden', float(np.linalg.norm(y - g.ravel()) / np.linalg.norm(g)))
