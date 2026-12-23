"""Shared helpers: model-card preprocessing, prompt building, tokenizer, engine/reference invocation, GPU lock."""
import fcntl, importlib.util, json, math, os, re, subprocess, sys, time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
CUA = ROOT / "cua-eval"
MODEL_SRC = ROOT / "models/nemotron-nvfp4"
PACKED = ROOT / "models/packed"
M5 = CUA / "build/snap/engine/m5"
VIS = CUA / "build/vis_dump"
LOCK = "/tmp/nm5-gpu.lock"
IMG_TOKEN_ID = 18

PP = json.load(open(MODEL_SRC / "preprocessor_config.json"))


def target_patches(w, h, tokens_available=PP["max_num_patches"]):
    """Exact copy of NemotronH_Omni_Reasoning_V3ImageProcessor._compute_target_patches (single image)."""
    ps, mn, div = PP["patch_size"], PP["min_num_patches"], PP["_downsample_factor"]
    tokens_available = max(min(tokens_available, PP["max_num_patches"]), mn)
    ch, cw = round(h / ps + 0.5), round(w / ps + 0.5)
    factor = min(math.sqrt(tokens_available / (ch * cw)), 1.0)
    th, tw = math.floor(factor * ch), math.floor(factor * cw)
    if tokens_available > mn and th * tw < mn:
        up = math.sqrt(mn / (th * tw)); th, tw = math.ceil(up * th), math.ceil(up * tw)
    r = th % div
    if r:
        if (th + div - r) * tw <= tokens_available: th += div - r
        else: th = max(div, th - r)
    r = tw % div
    if r:
        if th * (tw + div - r) <= tokens_available: tw += div - r
        else: tw = max(div, tw - r)
    return tw, th


def preprocess(img: Image.Image, max_patches=None):
    """Card processor resize (torch bicubic, antialias, align_corners=False). Returns pixels in [0,1]
    (engine normalizes internally), shape [3,H,W] f32, and the image token count."""
    import torch
    img = img.convert("RGB")
    wp, hp = target_patches(img.width, img.height, max_patches or PP["max_num_patches"])
    H, W = hp * PP["patch_size"], wp * PP["patch_size"]
    t = torch.from_numpy(np.asarray(img, dtype=np.uint8)).permute(2, 0, 1)[None].float()
    if t.shape[-2:] != (H, W):
        t = torch.nn.functional.interpolate(t, size=(H, W), mode="bicubic", align_corners=False, antialias=True)
    pix = (t[0] / 255.0).numpy().astype(np.float32)
    return pix, (wp * hp) // 4


_tok = None
def tokenizer():
    global _tok
    if _tok is None:
        from tokenizers import Tokenizer
        _tok = Tokenizer.from_file(str(MODEL_SRC / "tokenizer.json"))
    return _tok


_tmpl = None
def chat_prompt(messages, enable_thinking=False, tools=None):
    """Render the checkpoint's own chat_template.jinja (add_generation_prompt=True)."""
    global _tmpl
    if _tmpl is None:
        import jinja2
        env = jinja2.Environment(trim_blocks=False, lstrip_blocks=False, extensions=["jinja2.ext.loopcontrols"])
        env.filters["tojson"] = lambda x, **k: json.dumps(x, ensure_ascii=False, **k)
        _tmpl = env.from_string((MODEL_SRC / "chat_template.jinja").read_text())
    kw = dict(messages=messages, add_generation_prompt=True, enable_thinking=enable_thinking)
    if tools: kw["tools"] = tools
    return _tmpl.render(**kw)


def encode_with_image(text: str, n_img_tokens: int):
    """Processor expansion: '<image>' -> '<img>' + '<image>'*n + '</img>', then tokenize."""
    text = text.replace("<image>", "<img>" + "<|placeholder|>" * n_img_tokens + "</img>", 1)
    text = text.replace("<|placeholder|>", "<image>")
    ids = tokenizer().encode(text, add_special_tokens=False).ids
    assert sum(1 for i in ids if i == IMG_TOKEN_ID) == n_img_tokens, "image token count mismatch"
    return ids


def decode(ids):
    return tokenizer().decode(ids, skip_special_tokens=False)


@contextmanager
def gpu_lock(tag="cua-eval"):
    """Shared GPU lock, same protocol as bench/gpulock.sh (phase-4): the lock is held while /tmp/nm5-gpu.lock
    EXISTS (atomic O_EXCL create, '<pid> <date> <who>'), released by deleting it. Stale locks (dead pid) are removed.
    After release we pause briefly so a polling waiter (5 s loop) can get in."""
    t0 = time.time()
    while True:
        try:
            fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644); break
        except FileExistsError:
            try:
                pid = int(open(LOCK).read().split()[0]); os.kill(pid, 0)
            except ProcessLookupError:
                try: os.unlink(LOCK)
                except FileNotFoundError: pass
            except (ValueError, IndexError, FileNotFoundError, PermissionError):
                pass
            time.sleep(1.0)
    os.write(fd, f"{os.getpid()} {time.strftime('%c')} {tag}\n".encode()); os.close(fd)
    try:
        yield time.time() - t0
    finally:
        try: os.unlink(LOCK)
        except FileNotFoundError: pass
        time.sleep(6.0)


def run_engine(ids, pix, n_new=64, eos=11, workdir=None, extra_env=None):
    """One engine call: prompt ids + image -> generated ids. Metal LM, CPU vision. Returns (out_ids, bench json)."""
    wd = Path(workdir or CUA / "out/tmp"); wd.mkdir(parents=True, exist_ok=True)
    idf, pf = wd / f"p{os.getpid()}.ids", wd / f"p{os.getpid()}.f32"
    idf.write_text(" ".join(map(str, ids)))
    cmd = [str(M5), "--model", str(PACKED), "--prompt-ids", str(idf), "--n", str(n_new), "--eos", str(eos), "--bench"]
    if pix is not None:
        pix.tofile(pf); cmd += ["--image", str(pf), "--image-hw", f"{pix.shape[1]}x{pix.shape[2]}"]
    env = dict(os.environ, NM5_BACKEND="metal", NM5_METALLIB=str(CUA / "build/snap/metal/build/nm5.metallib"), **(extra_env or {}))
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    wall = time.time() - t0
    if r.returncode != 0:
        raise RuntimeError(f"engine failed: {r.stderr[-2000:]}")
    lines = [l for l in r.stdout.strip().splitlines() if l.strip()]
    out = [int(x) for x in lines[0].split()]
    bench = json.loads(lines[1]) if len(lines) > 1 else {}
    bench["wall_s"] = wall
    if "warn" in r.stderr: bench["stderr"] = r.stderr[-500:]
    return out, bench


M5VL = CUA / "build/m5vl"


def run_m5vl(ids, emb_path, n_new=64, eos=11, extra_args=(), extra_env=None):
    """Engine LM (Metal) with precomputed vision rows replacing <image> tokens. Returns (out_ids, bench)."""
    wd = CUA / "out/tmp"; wd.mkdir(parents=True, exist_ok=True)
    idf = wd / f"p{os.getpid()}.ids"; idf.write_text(" ".join(map(str, ids)))
    cmd = [str(M5VL), "--model", str(PACKED), "--prompt-ids", str(idf), "--n", str(n_new), "--eos", str(eos), "--bench", *extra_args]
    if emb_path is not None: cmd += ["--emb", str(emb_path)]
    env = dict(os.environ, NM5_BACKEND="metal", NM5_METALLIB=str(CUA / "build/snap/metal/build/nm5.metallib"), **(extra_env or {}))
    t0 = time.time(); r = subprocess.run(cmd, capture_output=True, text=True, env=env); wall = time.time() - t0
    if r.returncode != 0: raise RuntimeError(f"m5vl failed: {r.stderr[-2000:]}")
    lines = [l for l in r.stdout.strip().splitlines() if l.strip()]
    out = [int(x) for x in lines[0].split()]
    bench = json.loads(lines[1]) if len(lines) > 1 else {}
    bench["wall_s"] = wall
    return out, bench


def run_native(image, prompt, system=None, n_new=1024, eos=11, spec=True, extra_env=None, m5=None):
    """No Python in the loop: m5 takes the PNG and the prompt text, renders the chat template, tokenizes, preprocesses
    the image (libtoks_img) and decodes the answer itself (toks). Returns (answer_text, out_ids, bench)."""
    wd = CUA / "out/tmp"; wd.mkdir(parents=True, exist_ok=True); idf = wd / f"n{os.getpid()}.ids"
    cmd = [str(m5 or ROOT / "engine/m5"), "--model", str(PACKED), "--hf-dir", str(MODEL_SRC), "--prompt", prompt,
           "--n", str(n_new), "--eos", str(eos), "--bench", "--ids-out", str(idf)]
    if image is not None: cmd += ["--image", str(image)]
    if system: cmd += ["--system", system]
    if spec: cmd += ["--spec"]
    env = dict(os.environ, NM5_BACKEND="metal", NM5_METALLIB=str(ROOT / "metal/build/nm5.metallib"), **(extra_env or {}))
    t0 = time.time(); r = subprocess.run(cmd, capture_output=True, text=True, env=env); wall = time.time() - t0
    if r.returncode != 0: raise RuntimeError(f"m5 failed: {r.stderr[-2000:]}")
    bench = json.loads([l for l in r.stderr.splitlines() if l.startswith("{")][-1]); bench["wall_s"] = wall
    return r.stdout[:-1] if r.stdout.endswith("\n") else r.stdout, [int(x) for x in idf.read_text().split()], bench
