"""Streaming HF safetensors -> single page-aligned model.bin + manifest (layout: weights/LAYOUT.md v2).

The output layout is planned from shard *headers only* (weights/headers/ or the local shards), so
the file is preallocated (sparse) and each tensor is written at a fixed offset with pwrite. Shards
are converted as they land; a sidecar `<out>.done` records finished tensors, so runs resume.
Memory is bounded by the largest single tensor (~1 GB bf16 embeddings), not the checkpoint.

Usage:
  uv run --python 3.13 --with numpy weights/convert.py plan    <hf_dir> <out.bin>   # manifest only
  uv run --python 3.13 --with numpy weights/convert.py convert <hf_dir> <out.bin>   # available shards
  uv run --python 3.13 --with numpy weights/convert.py verify  <hf_dir> <out.bin> [n]
  uv run --python 3.13 --with numpy weights/convert.py --selftest
"""
import json, struct, sys, os, glob, re
import numpy as np

PAGE = 16384
TR, TK = 16, 64
GROUP = 16
FP4_LUT = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)
DT = {"U8": np.uint8, "F8_E4M3": np.uint8, "F32": np.float32, "BF16": np.uint16, "F16": np.float16,
      "I8": np.int8, "I64": np.int64}
SIDE = (".weight_scale", ".weight_scale_2", ".input_scale", ".k_scale", ".v_scale")
EXPERT_RE = re.compile(r"(.*\.experts)\.(\d+)\.(.*)")
HDR_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "headers")


def e4m3_to_f32(b):
    b = b.astype(np.int32); s = np.where(b & 0x80, -1.0, 1.0)
    e = (b >> 3) & 0xF; m = b & 7
    v = np.where(e == 0, m / 8.0 * 2.0 ** -6, (1 + m / 8.0) * 2.0 ** (e - 7.0))
    return (s * v).astype(np.float32)


def natkey(n):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", n)]


# ---------------- headers ----------------
def shard_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]; return json.loads(f.read(n)), 8 + n


def load_headers(hf_dir):
    """name -> dict(shard, dtype, shape, a, b). Prefers local complete shards, falls back to fetched headers."""
    out = {}
    files = sorted(glob.glob(os.path.join(HDR_DIR, "model-*.json")))
    if files:
        for p in files:
            shard = os.path.basename(p)[:-5]
            for k, v in json.load(open(p)).items():
                if k != "__metadata__": out[k] = dict(shard=shard, dtype=v["dtype"], shape=v["shape"], a=v["data_offsets"][0], b=v["data_offsets"][1])
    else:
        for p in sorted(glob.glob(os.path.join(hf_dir, "*.safetensors"))):
            h, _ = shard_header(p)
            for k, v in h.items():
                if k != "__metadata__": out[k] = dict(shard=os.path.basename(p), dtype=v["dtype"], shape=v["shape"], a=v["data_offsets"][0], b=v["data_offsets"][1])
    return out


# ---------------- packing ----------------
def pack_nvfp4(w_u8, scale_u8):
    """w_u8 [N,K/2] (low nibble = even k), scale_u8 [N,K/16] e4m3 -> 576 B tiles, K-fastest per 16-row block."""
    N, Kh = w_u8.shape; K = Kh * 2
    assert N % TR == 0 and K % TK == 0 and scale_u8.shape == (N, K // GROUP), (N, K, scale_u8.shape)
    nt, kt = N // TR, K // TK
    w = w_u8.reshape(nt, TR, kt, TK // 2).transpose(0, 2, 1, 3).reshape(nt, kt, TR * TK // 2)
    s = scale_u8.reshape(nt, TR, kt, TK // GROUP).transpose(0, 2, 1, 3).reshape(nt, kt, TR * TK // GROUP)
    return np.concatenate([w, s], axis=2)


def unpack_dequant(buf, N, K, gscale):
    nt, kt = N // TR, K // TK
    t = np.frombuffer(buf, np.uint8).reshape(nt, kt, 576)
    w = t[:, :, :512].reshape(nt, kt, TR, TK // 2).transpose(0, 2, 1, 3).reshape(N, K // 2)
    s = t[:, :, 512:].reshape(nt, kt, TR, TK // GROUP).transpose(0, 2, 1, 3).reshape(N, K // GROUP)
    vals = np.stack([FP4_LUT[w & 0xF], FP4_LUT[w >> 4]], -1).reshape(N, K)
    return vals * np.repeat(e4m3_to_f32(s), GROUP, 1) * np.float32(gscale)


# ---------------- requantisation (bytes/token experiments) ----------------
# NM5_REQUANT="regex=fmt;regex=fmt": FP8/BF16 2-D weights matching regex are re-encoded as
# nvfp4_t16x64 (16-group e4m3 scales + fp32 global, NVIDIA's recipe) or f8_e4m3 (per-tensor).
def _rules(spec):
    """NM5_REQUANT='regex=fmt;...' or '@file' (one regex=fmt per line, # comments) e.g. weights/variants/*.rules"""
    if spec.startswith("@"):
        spec = ";".join(l.strip() for l in open(spec[1:]) if l.strip() and not l.startswith("#"))
    return [tuple(r.rsplit("=", 1)) for r in spec.split(";") if r]


RULES = _rules(os.environ.get("NM5_REQUANT", ""))
E4M3_VALS = e4m3_to_f32(np.arange(128, dtype=np.uint8))  # non-negative codes, monotone; 127 = NaN
E4M3_MID = (E4M3_VALS[:126] + E4M3_VALS[1:127]) / 2
FP4_MAG = FP4_LUT[:8]; FP4_MID = (FP4_MAG[:-1] + FP4_MAG[1:]) / 2


def bf16_to_f32(u16): return (np.asarray(u16).astype(np.uint32) << 16).view(np.float32)


def enc_e4m3(x):
    """f32 -> e4m3 byte, round to nearest (ties up), saturating at 448."""
    a = np.minimum(np.abs(x), 448.0); c = np.searchsorted(E4M3_MID, a, side="left").astype(np.uint8)
    return np.where(x < 0, c | 0x80, c).astype(np.uint8)


def enc_fp4(x):
    a = np.abs(x); c = np.searchsorted(FP4_MID, a, side="left").astype(np.uint8)
    return np.where((x < 0) & (c > 0), c | 8, c).astype(np.uint8)


def quant_nvfp4(wfn, N, rows=1024):
    """wfn(r0,r1) -> f32 rows. Returns (tiles, global_scale). Two passes over row blocks (bounded memory)."""
    amax = max(float(np.abs(wfn(r, min(N, r + rows))).max()) for r in range(0, N, rows))
    g = amax / (6.0 * 448.0) if amax > 0 else 1.0; out = []
    for r in range(0, N, rows):
        w = wfn(r, min(N, r + rows)); n, K = w.shape; wg = w.reshape(n, K // GROUP, GROUP)
        sc = enc_e4m3(np.abs(wg).max(-1) / 6.0 / g); sf = e4m3_to_f32(sc)[..., None] * np.float32(g)
        q = enc_fp4(np.where(sf > 0, wg / np.where(sf > 0, sf, 1), 0)).reshape(n, K)
        out.append(pack_nvfp4((q[:, 0::2] | (q[:, 1::2] << 4)).astype(np.uint8), sc))
    return np.concatenate(out, 0), g


def quant_fp8(wfn, N, rows=1024):
    amax = max(float(np.abs(wfn(r, min(N, r + rows))).max()) for r in range(0, N, rows))
    g = amax / 448.0 if amax > 0 else 1.0
    return np.concatenate([enc_e4m3(wfn(r, min(N, r + rows)) / g) for r in range(0, N, rows)], 0), g


def dequant(raw, e):
    if e["fmt"] == "nvfp4_t16x64": return unpack_dequant(raw, *e["shape"], e["global_scale"])
    if e["fmt"] == "f8_e4m3": return e4m3_to_f32(np.frombuffer(raw, np.uint8)).reshape(e["shape"]) * np.float32(e.get("global_scale", 1.0))
    if e["fmt"] == "bf16": return bf16_to_f32(np.frombuffer(raw, np.uint16)).reshape(e["shape"])
    raise ValueError(e["fmt"])


# ---------------- plan ----------------
def plan(H):
    """Build manifest entries (with offsets) from headers alone."""
    ents = []
    for n in sorted(H, key=natkey):
        h = H[n]
        if n.endswith(SIDE): continue  # folded into the owning weight's entry
        base = n[:-7] if n.endswith(".weight") else None
        e = dict(name=n, shape=list(h["shape"]), src=[n])
        if base and h["dtype"] == "U8" and base + ".weight_scale" in H:
            N, K = h["shape"][0], h["shape"][1] * 2
            e.update(fmt="nvfp4_t16x64", shape=[N, K], nbytes=N * K // 2 + N * K // GROUP,
                     src=[n, base + ".weight_scale", base + ".weight_scale_2"])
            if base + ".input_scale" in H: e["src"].append(base + ".input_scale")
        elif base and h["dtype"] == "F8_E4M3":
            e.update(fmt="f8_e4m3", nbytes=h["b"] - h["a"])
            if base + ".weight_scale" in H: e["src"].append(base + ".weight_scale")
            if base + ".input_scale" in H: e["src"].append(base + ".input_scale")
        else:
            e.update(fmt=h["dtype"].lower(), nbytes=h["b"] - h["a"])
        for rx, tgt in RULES:
            if re.search(rx, n) and e["fmt"] in ("f8_e4m3", "bf16") and len(e["shape"]) == 2 and e["fmt"] != tgt:
                N, K = e["shape"]
                if tgt == "nvfp4_t16x64" and (N % TR or K % TK): continue
                e["requant"] = e["fmt"]; e["fmt"] = tgt
                e["nbytes"] = N * K // 2 + N * K // GROUP if tgt == "nvfp4_t16x64" else N * K
                break
        m = EXPERT_RE.match(n)
        if m: e["expert"] = [m[1], int(m[2])]
        ents.append(e)
    # order: keep natural name order but make each expert contiguous: [.experts.E.down, .experts.E.up] already adjacent
    ents.sort(key=lambda e: natkey(EXPERT_RE.sub(lambda m: f"{m[1]}.{int(m[2]):05d}.{m[3]}", e["name"])))
    off, prev = 0, None
    for e in ents:
        key = tuple(e.get("expert", [None, None]))
        align = 64 if (key[0] and key == prev) else PAGE
        off += (-off) % align; e["offset"] = off; off += e["nbytes"]; prev = key
    off += (-off) % PAGE
    spans = {}
    for e in ents:
        if "expert" in e:
            k = f"{e['expert'][0]}.{e['expert'][1]}"; r = spans.setdefault(k, [e["offset"], 0]); r[1] = e["offset"] + e["nbytes"] - r[0]
    return ents, spans, off


def write_manifest(out, ents, spans, total):
    man = dict(version=2, page=PAGE, tile=[TR, TK], total_bytes=total, expert_spans=spans,
               tensors=[{k: v for k, v in e.items() if k != "src"} for e in ents])
    tmp = out + ".manifest.json.tmp"; json.dump(man, open(tmp, "w"), indent=0); os.replace(tmp, out + ".manifest.json")


# ---------------- convert ----------------
class Shards:
    def __init__(self, hf_dir): self.dir, self.mm, self.base = hf_dir, {}, {}
    def ready(self, shard):
        p = os.path.join(self.dir, shard); return os.path.exists(p)  # hf moves complete files into place atomically
    def get(self, H, n):
        h = H[n]; s = h["shard"]
        if s not in self.mm:
            p = os.path.join(self.dir, s); _, base = shard_header(p)
            self.mm[s] = np.memmap(p, np.uint8, "r"); self.base[s] = base
        b = self.base[s]
        return self.mm[s][b + h["a"]:b + h["b"]].view(DT[h["dtype"]]).reshape(h["shape"])
    def drop(self): self.mm.clear()


def scalar(a): return float(np.asarray(a, np.float32).reshape(-1)[0])


def encode(e, H, S):
    if "requant" in e:
        src = np.asarray(S.get(H, e["src"][0]))
        if e["requant"] == "f8_e4m3":
            s = scalar(S.get(H, e["src"][1])) if len(e["src"]) > 1 else 1.0
            w = lambda r0, r1: e4m3_to_f32(src[r0:r1]) * np.float32(s)
        else:
            w = lambda r0, r1: bf16_to_f32(src[r0:r1])
        if len(e["src"]) > 2: e["input_scale"] = scalar(S.get(H, e["src"][2]))
        q, g = (quant_nvfp4 if e["fmt"] == "nvfp4_t16x64" else quant_fp8)(w, e["shape"][0])
        e["global_scale"] = g; return q
    if e["fmt"] == "nvfp4_t16x64":
        w, sc = S.get(H, e["src"][0]), S.get(H, e["src"][1])
        e["global_scale"] = scalar(S.get(H, e["src"][2]))
        if len(e["src"]) > 3: e["input_scale"] = scalar(S.get(H, e["src"][3]))
        return pack_nvfp4(np.asarray(w), np.asarray(sc))
    if e["fmt"] == "f8_e4m3":
        if len(e["src"]) > 1: e["global_scale"] = scalar(S.get(H, e["src"][1]))
        if len(e["src"]) > 2: e["input_scale"] = scalar(S.get(H, e["src"][2]))
        return S.get(H, e["src"][0])
    return S.get(H, e["src"][0])


def convert(hf_dir, out, H=None):
    H = H or load_headers(hf_dir); ents, spans, total = plan(H); S = Shards(hf_dir)
    donef = out + ".done"; done = json.load(open(donef)) if os.path.exists(donef) else {}
    fd = os.open(out, os.O_RDWR | os.O_CREAT, 0o644)
    if os.fstat(fd).st_size != total: os.ftruncate(fd, total)
    nnew = 0; pending = 0
    for e in ents:
        if e["name"] in done: e.update(done[e["name"]]); continue
        if not all(S.ready(H[s]["shard"]) for s in e["src"]): pending += 1; continue
        b = encode(e, H, S); mv = memoryview(np.ascontiguousarray(b)).cast("B")
        assert len(mv) == e["nbytes"], (e["name"], len(mv), e["nbytes"])
        os.pwrite(fd, mv, e["offset"]); del b, mv
        done[e["name"]] = {k: e[k] for k in ("global_scale", "input_scale") if k in e}; nnew += 1
        if nnew % 2000 == 0:
            json.dump(done, open(donef, "w")); S.drop()
    os.fsync(fd); os.close(fd); json.dump(done, open(donef, "w"))
    write_manifest(out, ents, spans, total)
    print(f"converted {nnew} new, {len(done)}/{len(ents)} done, {pending} pending (shards not yet downloaded); total {total/1e9:.3f} GB")
    return ents, pending


def verify(hf_dir, out, n=200, seed=0):
    """Round trip on real tensors: dequant from model.bin vs dequant straight from the HF shard."""
    H = load_headers(hf_dir); man = json.load(open(out + ".manifest.json")); S = Shards(hf_dir)
    done = json.load(open(out + ".done"))
    cand = [e for e in man["tensors"] if e["name"] in done]
    rng = np.random.default_rng(seed); pick = [cand[i] for i in rng.choice(len(cand), min(n, len(cand)), replace=False)]
    seen = {e["name"] for e in pick}; pick += [e for e in cand if e["fmt"] != "nvfp4_t16x64" and e["name"] not in seen][:20]
    mm = np.memmap(out, np.uint8, "r"); ok = 0
    for e in pick:
        raw = mm[e["offset"]:e["offset"] + e["nbytes"]]
        if "requant" in e:
            src = np.asarray(S.get(H, e["name"])); ref = e4m3_to_f32(src) * np.float32(scalar(S.get(H, e["name"][:-7] + ".weight_scale"))) if e["requant"] == "f8_e4m3" else bf16_to_f32(src)
            got = dequant(raw.tobytes(), e); rel = float(np.sqrt(((got - ref) ** 2).mean() / (ref ** 2).mean()))
            print(f"  requant {e['name']} {e['requant']}->{e['fmt']} rel_rms_err={rel:.4f}"); assert rel < 0.2
        elif e["fmt"] == "nvfp4_t16x64":
            N, K = e["shape"]; base = e["name"][:-7]
            w = np.asarray(S.get(H, e["name"])); sc = np.asarray(S.get(H, base + ".weight_scale"))
            g = scalar(S.get(H, base + ".weight_scale_2"))
            ref = np.stack([FP4_LUT[w & 0xF], FP4_LUT[w >> 4]], -1).reshape(N, K) * np.repeat(e4m3_to_f32(sc), GROUP, 1) * np.float32(g)
            got = unpack_dequant(raw.tobytes(), N, K, e["global_scale"])
            assert np.array_equal(ref, got), e["name"]
        else:
            assert raw.tobytes() == np.asarray(S.get(H, e["name"])).tobytes(), e["name"]
            if e["fmt"] == "f8_e4m3": assert e["global_scale"] == scalar(S.get(H, e["name"][:-7] + ".weight_scale"))
        ok += 1
    print(f"verify OK: {ok} tensors bit-exact ({sum(e['fmt']=='nvfp4_t16x64' for e in pick)} nvfp4 dequant-equal)")


def selftest():
    import tempfile
    rng = np.random.default_rng(0); T = {}
    for ex in range(3):
        for p, (N, K) in {"up_proj": (2688, 1024), "down_proj": (1024, 2688)}.items():
            b = f"language_model.backbone.layers.1.mixer.experts.{ex}.{p}"
            T[b + ".weight"] = ("U8", rng.integers(0, 256, (N, K // 2), dtype=np.uint8))
            T[b + ".weight_scale"] = ("F8_E4M3", rng.integers(0x20, 0x50, (N, K // 16), dtype=np.uint8))
            T[b + ".weight_scale_2"] = ("F32", np.array(0.01, np.float32))
            T[b + ".input_scale"] = ("F32", np.array(1.5, np.float32))
    T["language_model.backbone.layers.0.mixer.in_proj.weight"] = ("F8_E4M3", rng.integers(0, 0x7e, (64, 128), dtype=np.uint8))
    T["language_model.backbone.layers.0.mixer.in_proj.weight_scale"] = ("F32", np.array(0.25, np.float32))
    T["language_model.backbone.layers.0.mixer.out_proj.weight"] = ("F8_E4M3", rng.integers(0, 0x7e, (64, 128), dtype=np.uint8) | (rng.integers(0, 2, (64, 128), dtype=np.uint8) << 7))
    T["language_model.backbone.layers.0.mixer.out_proj.weight_scale"] = ("F32", np.array(0.5, np.float32))
    T["language_model.backbone.norm_f.weight"] = ("BF16", rng.integers(0, 65535, (4096,), dtype=np.uint16))
    d = tempfile.mkdtemp(dir=os.environ.get("TMPDIR")); names = sorted(T)
    # write two shards to exercise cross-shard grouping
    for si, part in enumerate([names[::2], names[1::2]]):
        hdr, off, blobs = {}, 0, []
        for k in part:
            dt, a = T[k]; bb = a.tobytes(); hdr[k] = dict(dtype=dt, shape=list(a.shape), data_offsets=[off, off + len(bb)]); off += len(bb); blobs.append(bb)
        hj = json.dumps(hdr).encode()
        with open(f"{d}/model-0000{si+1}-of-00002.safetensors", "wb") as f: f.write(struct.pack("<Q", len(hj)) + hj + b"".join(blobs))
    global HDR_DIR; HDR_DIR = d + "/noheaders"
    global RULES; RULES = [(r"out_proj", "nvfp4_t16x64")]
    # encoders: exact on representable values
    assert np.array_equal(enc_e4m3(E4M3_VALS[:127]), np.arange(127, dtype=np.uint8)); assert np.array_equal(FP4_LUT[enc_fp4(FP4_LUT)], FP4_LUT)
    out = d + "/model.bin"; convert(d, out); verify(d, out, 100)
    man = json.load(open(out + ".manifest.json"))
    assert all(s[0] % PAGE == 0 for s in man["expert_spans"].values())
    fp8 = [e for e in man["tensors"] if e["fmt"] == "f8_e4m3"][0]; assert fp8["global_scale"] == 0.25
    print("selftest OK:", len(man["tensors"]), "tensors,", man["total_bytes"], "bytes")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "--selftest": selftest()
    elif a[0] == "plan":
        H = load_headers(a[1]); ents, spans, total = plan(H); write_manifest(a[2], ents, spans, total)
        print(len(ents), "tensors planned,", len(spans), "experts,", f"{total/1e9:.3f} GB")
    elif a[0] == "convert": convert(a[1], a[2])
    elif a[0] == "verify": verify(a[1], a[2], int(a[3]) if len(a) > 3 else 200)
