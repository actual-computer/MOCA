"""Convert HF NVFP4 safetensors -> single page-aligned .bin + manifest.json (layout: weights/LAYOUT.md).

Usage: uv run --python 3.13 --with numpy weights/convert.py <hf_dir> <out.bin>
       uv run --python 3.13 --with numpy weights/convert.py --selftest
"""
import json, struct, sys, os, glob, re
import numpy as np

PAGE = 16384          # macOS arm64 page
TR, TK = 16, 64       # tile: 16 rows x 64 K-elements
GROUP = 16            # NVFP4 scale group along K
FP4_LUT = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)


def e4m3_to_f32(b):
    b = b.astype(np.int32); s = np.where(b & 0x80, -1.0, 1.0)
    e = (b >> 3) & 0xF; m = b & 7
    v = np.where(e == 0, m / 8.0 * 2.0 ** -6, (1 + m / 8.0) * 2.0 ** (e - 7.0))
    return (s * v).astype(np.float32)


def read_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]; hdr = json.loads(f.read(n))
    base = 8 + n; mm = np.memmap(path, np.uint8, "r")
    dt = {"U8": np.uint8, "F8_E4M3": np.uint8, "F32": np.float32, "BF16": np.uint16, "F16": np.float16, "I8": np.int8}
    out = {}
    for k, v in hdr.items():
        if k == "__metadata__": continue
        a, b = v["data_offsets"]
        out[k] = (mm[base + a:base + b].view(dt[v["dtype"]]).reshape(v["shape"]), v["dtype"])
    return out


def pack_nvfp4(w_u8, scale_u8):
    """w_u8: [N, K/2] (low nibble = even k), scale_u8: [N, K/16] e4m3 -> tiled bytes.
    Tile (TR x TK) = 512 B nibbles (row-major within tile, rows of 32 B) followed by 64 B scales
    (row-major [16 rows][4 groups]). Tiles ordered K-fastest within a row-tile (one row-tile = contiguous stream)."""
    N, Kh = w_u8.shape; K = Kh * 2
    assert N % TR == 0 and K % TK == 0, (N, K)
    nt, kt = N // TR, K // TK
    w = w_u8.reshape(nt, TR, kt, TK // 2).transpose(0, 2, 1, 3).reshape(nt, kt, TR * TK // 2)
    s = scale_u8.reshape(nt, TR, kt, TK // GROUP).transpose(0, 2, 1, 3).reshape(nt, kt, TR * TK // GROUP)
    return np.ascontiguousarray(np.concatenate([w, s], axis=2)).tobytes()


def unpack_dequant(buf, N, K, gscale):
    nt, kt = N // TR, K // TK
    t = np.frombuffer(buf, np.uint8).reshape(nt, kt, 576)
    w = t[:, :, :512].reshape(nt, kt, TR, TK // 2).transpose(0, 2, 1, 3).reshape(N, K // 2)
    s = t[:, :, 512:].reshape(nt, kt, TR, TK // GROUP).transpose(0, 2, 1, 3).reshape(N, K // GROUP)
    vals = np.stack([FP4_LUT[w & 0xF], FP4_LUT[w >> 4]], -1).reshape(N, K)
    return vals * np.repeat(e4m3_to_f32(s), GROUP, 1) * gscale


EXPERT_RE = re.compile(r"(.*\.experts)\.(\d+)\.(.*)")


def convert(tensors, out_path):
    """tensors: name -> (array, dtype). Groups NVFP4 triples (weight, weight_scale, weight_scale_2)."""
    entries, blobs = [], []
    names = sorted(tensors, key=lambda n: (EXPERT_RE.sub(lambda m: f"{m[1]}.{int(m[2]):05d}.{m[3]}", n)))
    done = set()
    for n in names:
        if n in done or n.endswith((".weight_scale", ".weight_scale_2", ".input_scale")): continue
        a, dt = tensors[n]; base = n[:-len(".weight")] if n.endswith(".weight") else None
        if base and dt == "U8" and base + ".weight_scale" in tensors:
            sc = tensors[base + ".weight_scale"][0]; g2 = float(np.asarray(tensors[base + ".weight_scale_2"][0]).reshape(-1)[0]) if base + ".weight_scale_2" in tensors else 1.0
            N, K = a.shape[0], a.shape[1] * 2
            e = dict(name=n, fmt="nvfp4_t16x64", shape=[N, K], global_scale=g2)
            blobs.append(pack_nvfp4(np.asarray(a), np.asarray(sc).view(np.uint8)))
            done |= {base + s for s in (".weight_scale", ".weight_scale_2", ".input_scale")}
        else:
            e = dict(name=n, fmt=dt.lower(), shape=list(a.shape)); blobs.append(np.ascontiguousarray(a).tobytes())
        m = EXPERT_RE.match(n)
        if m: e["expert"] = [m[1], int(m[2])]
        entries.append(e)
    off = 0
    with open(out_path, "wb") as f:
        prev_expert = None
        for e, b in zip(entries, blobs):
            key = tuple(e.get("expert", [None, None]))
            # page-align every tensor that starts a new expert or is non-expert; tensors inside one expert are 64B-aligned & contiguous
            align = 64 if (key[0] and key == prev_expert) else PAGE
            pad = (-off) % align; f.write(b"\0" * pad); off += pad
            e["offset"], e["nbytes"] = off, len(b); f.write(b); off += len(b); prev_expert = key
        f.write(b"\0" * ((-off) % PAGE)); off += (-off) % PAGE
    experts = {}
    for e in entries:
        if "expert" in e:
            k = f"{e['expert'][0]}.{e['expert'][1]}"; r = experts.setdefault(k, [e["offset"], 0]); r[1] = e["offset"] + e["nbytes"] - r[0]
    json.dump(dict(version=1, page=PAGE, tile=[TR, TK], tensors=entries, expert_spans=experts, total_bytes=off),
              open(out_path + ".manifest.json", "w"), indent=1)
    return entries


def selftest():
    rng = np.random.default_rng(0); T = {}
    for ex in range(3):
        for p, (N, K) in {"up_proj": (128, 256), "down_proj": (256, 128)}.items():
            b = f"model.layers.0.mixer.experts.{ex}.{p}"
            T[b + ".weight"] = (rng.integers(0, 256, (N, K // 2), dtype=np.uint8), "U8")
            T[b + ".weight_scale"] = (rng.integers(0x20, 0x50, (N, K // 16), dtype=np.uint8), "F8_E4M3")
            T[b + ".weight_scale_2"] = (np.array([0.01], np.float32), "F32")
    T["model.norm.weight"] = (rng.standard_normal(64).astype(np.float32), "F32")
    out = os.environ.get("TMPDIR", "/tmp") + "/selftest.bin"; ents = convert(T, out)
    mm = np.memmap(out, np.uint8, "r")
    for e in ents:
        if e["fmt"] != "nvfp4_t16x64": continue
        b = e["name"][:-7]; N, K = e["shape"]
        ref = np.stack([FP4_LUT[T[b + ".weight"][0] & 0xF], FP4_LUT[T[b + ".weight"][0] >> 4]], -1).reshape(N, K)
        ref = ref * np.repeat(e4m3_to_f32(T[b + ".weight_scale"][0]), 16, 1) * 0.01
        got = unpack_dequant(mm[e["offset"]:e["offset"] + e["nbytes"]].tobytes(), N, K, e["global_scale"])
        assert np.array_equal(ref, got), e["name"]
    man = json.load(open(out + ".manifest.json"))
    spans = sorted(man["expert_spans"].values()); assert all(s[0] % PAGE == 0 for s in spans)
    print("selftest OK:", len(ents), "tensors,", man["total_bytes"], "bytes, expert spans", spans)


if __name__ == "__main__":
    if sys.argv[1] == "--selftest": selftest(); sys.exit()
    T = {}
    for p in sorted(glob.glob(os.path.join(sys.argv[1], "*.safetensors"))): T.update(read_safetensors(p))
    ents = convert(T, sys.argv[2]); print(len(ents), "tensors written to", sys.argv[2])
