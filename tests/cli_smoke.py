#!/usr/bin/env python3
"""No-GPU checks for the nemotron-metal CLI: help, hardware refusal paths, OpenAI message flattening, image_url
decoding, stop-marker cleanup."""
import base64, importlib.machinery, importlib.util, io, os, sys, tempfile
from contextlib import redirect_stderr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
loader = importlib.machinery.SourceFileLoader("nm", os.path.join(ROOT, "nemotron-metal"))
nm = importlib.util.module_from_spec(importlib.util.spec_from_loader("nm", loader)); loader.exec_module(nm)
fails = 0


def check(name, cond):
    global fails; print(("ok   " if cond else "FAIL ") + name); fails += not cond


def refuses(brand, mem):
    nm.sysctl = lambda k: brand if "brand" in k else str(mem)
    os.environ.pop("NEMOTRON_METAL_SKIP_HWCHECK", None); err = io.StringIO()
    try:
        with redirect_stderr(err): nm.hw_check(quiet=True)
        return None
    except SystemExit as e: return e.code, err.getvalue()


real = nm.sysctl
check("hw: M5 Max 128 GB accepted", refuses("Apple M5 Max", 128 * 2**30) is None)
r = refuses("Apple M4 Max", 128 * 2**30); check("hw: M4 refused (exit 3)", r and r[0] == 3 and "M5-class" in r[1])
r = refuses("Apple M5 Pro", 64 * 2**30); check("hw: 64 GB refused", r and r[0] == 3 and "128 GB" in r[1])
r = refuses("Intel(R) Core(TM) i9", 128 * 2**30); check("hw: Intel refused", r and "Apple silicon" in r[1])
nm.sysctl = real

s, u, img = nm.flatten([{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}])
check("flatten: system + user", s == "be brief" and u == "hi" and img is None)
s, u, img = nm.flatten([{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
                        {"role": "user", "content": [{"type": "text", "text": "c"},
                                                     {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}])
check("flatten: earlier turns before the image go in the system text",
      s == "<|im_end|>\n<|im_start|>user\na<|im_end|>\n<|im_start|>assistant\n<think></think>b" and u == "c" and img.startswith("data:image/png"))
U, A = (lambda t: {"role": "user", "content": t}), (lambda t: {"role": "assistant", "content": t})
SHOT = lambda t, x: {"role": "user", "content": [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{x}"}}, {"type": "text", "text": t}]}
def text(msgs, img=True):   # the whole prompt up to the end of the last user text; img=False: only up to where the image goes
    s, u, im = nm.flatten(msgs); return f"<|im_start|>system\n{s or ''}<|im_end|>\n<|im_start|>user\n" + ((f"<{im[-4:]}>" if im else "") + u if img else "")
for name, sysm in (("no system", []), ("system", [{"role": "system", "content": "be brief"}])):
    c, prev, ok = sysm + [U("one.")], None, True
    for a in ("two.", "\n three ", "<think>\nhm</think>four"):
        prev = text(c); c = c + [A(a), U("more")]; ok &= text(c).startswith(prev + "<|im_end|>\n<|im_start|>assistant\n<think></think>")
    check(f"flatten: every request starts with the one before ({name})", ok)
    c, ok = sysm + [SHOT("step 1", "AAAA")], True
    for i, x in enumerate(("BBBB", "CCCC")):
        prev = text(c, img=False); c = c + [A("click"), SHOT(f"step {i + 2}", x)]; ok &= text(c).startswith(prev) and x in text(c)
    check(f"flatten: a new image changes nothing before its own turn ({name})", ok)
s, u, img = nm.flatten([SHOT("look", "AAAA"), A("ok"), U("and now?")])
check("flatten: turns after the image follow it", s is None and u.startswith("look<|im_end|>") and u.endswith("user\nand now?") and img.endswith("AAAA"))
try: nm.flatten([{"role": "assistant", "content": "x"}]); check("flatten: last must be user", False)
except ValueError: check("flatten: last must be user", True)
try: nm.flatten([U("a"), A("b"), {"role": "system", "content": "s"}]); check("flatten: last must be user (system at the end)", False)
except ValueError: check("flatten: last must be user (system at the end)", True)

s, u, img = nm.flatten([{**SHOT("s", "AAAA"), "role": "system"}, U("a"), A("b"), U("c")])
check("flatten: an image in the system message goes with the first user turn", s == "s" and u.startswith("a<|im_end|>") and img.endswith("AAAA"))
png = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/5+hHgAHggJ/PzWvWQAAAABJRU5ErkJggg==")
with tempfile.TemporaryDirectory() as d:
    p = nm.decode_image("data:image/png;base64," + base64.b64encode(png).decode(), d)
    check("image_url: base64 PNG decoded", open(p, "rb").read() == png and p.endswith(".png"))
    try: nm.decode_image("https://example.com/x.png", d); check("image_url: remote URL refused", False)
    except ValueError: check("image_url: remote URL refused", True)

check("clean: stop marker cut", nm.clean("391<|im_end|>\n", final=True) == "391")
check("clean: plain text kept", nm.clean("a\nb\n", final=True) == "a\nb")
a = nm.engine_args("p", "s", "i.png", 64, 0.0, 1.0, True, True, True)
check("engine args: greedy uses --spec, think, image", "--spec" in a and "--think" in a and a[a.index("--image") + 1] == "i.png")
check("engine args: sampling drops --spec", "--spec" not in nm.engine_args("p", n=8, temp=0.7))
print("cli smoke:", "PASS" if not fails else f"{fails} FAILED"); sys.exit(1 if fails else 0)
