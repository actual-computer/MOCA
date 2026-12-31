#!/usr/bin/env python3
"""Server and CLI: text that arrives in tiny pieces gives the same answer, markers and all. Uses a stand-in engine; no model."""
import contextlib, importlib.machinery, importlib.util, io, json, os, socket, sys, tempfile, threading, time, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
loader = importlib.machinery.SourceFileLoader("nm", os.path.join(ROOT, "nemotron-metal"))
nm = importlib.util.module_from_spec(importlib.util.spec_from_loader("nm", loader)); loader.exec_module(nm)
os.environ["NEMOTRON_METAL_SKIP_HWCHECK"] = "1"; nm.need_engine = nm.need_model = lambda: None
fails = 0
def check(what, ok):
    global fails; fails += not ok; print(f"  {what}: {'PASS' if ok else 'FAIL'}", flush=True)

tmp = tempfile.TemporaryDirectory(); nm.ENGINE = os.path.join(tmp.name, "engine")
def engine(body):
    with open(nm.ENGINE, "w") as f: f.write("#!" + sys.executable + "\nimport os, sys, time\n" + body)
    os.chmod(nm.ENGINE, 0o755)
with socket.socket() as k: k.bind(("127.0.0.1", 0)); port = k.getsockname()[1]
threading.Thread(target=nm.cmd_serve, args=(["--port", str(port)],), daemon=True).start()
for _ in range(100):
    try: socket.create_connection(("127.0.0.1", port), 1).close(); break
    except OSError: time.sleep(0.05)
def request(**kw):
    body = json.dumps({"messages": [{"role": "user", "content": "hi"}], **kw}).encode()
    return urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body, {"Content-Type": "application/json"})
def ask(**kw):
    with urllib.request.urlopen(request(**kw), timeout=30) as r: return json.load(r)["choices"][0]["message"]["content"]

engine("""
import json
if "--serve" in sys.argv:
    for line in sys.stdin:
        b = json.loads(line)["prompt"].encode()
        for i in range(len(b)):
            sys.stdout.buffer.write(b"T 1\\n" + b[i:i + 1]); sys.stdout.buffer.flush(); time.sleep(0.002)
        d = json.dumps({"prompt_tokens": len(b), "cached_tokens": 0, "gen_tokens": 1}).encode()
        sys.stdout.buffer.write(f"D {len(d)}\\n".encode() + d); sys.stdout.buffer.flush()
else:
    b = sys.argv[sys.argv.index("--prompt") + 1].encode()
    for i in range(len(b)): sys.stdout.buffer.write(b[i:i + 1]); sys.stdout.flush(); time.sleep(0.002)   # splits markers and UTF-8
    print()
""")
def stream(text):
    out, pieces = "", 0
    with urllib.request.urlopen(request(messages=[{"role": "user", "content": text}], stream=True), timeout=30) as r:
        for line in r:
            if line.startswith(b"data: {"):
                c = json.loads(line[6:])["choices"][0]["delta"].get("content"); out += c or ""; pieces += bool(c)
    return out, pieces
def run(text):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        try: nm.cmd_run([text])
        except SystemExit: pass
    return out.getvalue()

LONG = "The answer is forty two, and here is why."
cases = {"plain": (LONG, LONG), "short": ("OK", "OK"), "accents and emoji": ("  caf\u00e9 \U0001f600 " * 5 + "x", "  caf\u00e9 \U0001f600 " * 5 + "x"),
         "lines inside": ("a\n\nb\n" * 5 + "c", "a\n\nb\n" * 5 + "c"), "looks like a marker": (LONG + " <|im_ but not", LONG + " <|im_ but not")}
for s in nm.STOPS: cases[f"stops at {s}"] = (LONG + s + "hidden text after the marker", LONG)
for name, (text, want) in cases.items():
    got, pieces = stream(text)
    check(f"{name}: streamed", got == want and (len(want) < 40 or pieces > 3))
    check(f"{name}: not streamed", ask(messages=[{"role": "user", "content": text}]) == want)
    check(f"{name}: run", run(text) == want + "\n")

print("serve_stream:", "FAIL" if fails else "PASS"); sys.exit(bool(fails))
