#!/usr/bin/env python3
"""Tests for nemotron-metal serve with a resident framed stand-in engine: startup, ordering, streaming,
cached_tokens passthrough, frame-like text + NUL bytes, E-frame survival, crash/restart, client disconnect."""
import importlib.machinery, importlib.util, json, os, socket, sys, tempfile, threading, time, urllib.error, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
loader = importlib.machinery.SourceFileLoader("nm", os.path.join(ROOT, "nemotron-metal"))
nm = importlib.util.module_from_spec(importlib.util.spec_from_loader("nm", loader)); loader.exec_module(nm)
os.environ["NEMOTRON_METAL_SKIP_HWCHECK"] = "1"; nm.need_engine = nm.need_model = lambda: None

fails = 0
def check(what, ok, detail=""):
    global fails; fails += not ok
    print(f"  {what}: {'PASS' if ok else 'FAIL'}" + (f" ({detail})" if detail else ""), flush=True)

tmp = tempfile.TemporaryDirectory()
nm.ENGINE = os.path.join(tmp.name, "standin_engine")
START_LOG = os.path.join(tmp.name, "starts.log")

STANDIN = f"""#!{sys.executable}
import json, os, sys, time

pid = os.getpid()
ctx_val = int(sys.argv[sys.argv.index("--ctx") + 1]) if "--ctx" in sys.argv else 0
with open({START_LOG!r}, "a") as f:
    f.write(json.dumps({{"pid": pid, "argv": sys.argv, "ctx": ctx_val}}) + "\\n")

def send(kind, b):
    sys.stdout.buffer.write(f"{{kind}} {{len(b)}}\\n".encode() + b)
    sys.stdout.buffer.flush()

seq = 0
last_prompt = ""
for line in sys.stdin:
    line = line.strip()
    if not line: continue
    req = json.loads(line)
    p = req["prompt"]
    seq += 1
    if p == "CRASH_NOW":
        sys.stderr.write("fatal boom\\n"); sys.stderr.flush()
        sys.exit(7)
    if p == "CRASH_MID":
        send("T", b"partial output before crash " + b"x" * 30)
        sys.stderr.write("mid-stream boom\\n"); sys.stderr.flush()
        sys.exit(9)
    if p == "ERR_FRAME":
        send("E", b"context overflow: request needs 5000 tokens, ctx is 4096")
        continue
    if p.startswith("ALWAYS_OVERFLOW:"):
        need = int(p.split(":", 1)[1])
        o = json.dumps({{"need": need, "ctx": ctx_val, "message": f"context overflow: request needs {{need}} tokens, ctx is {{ctx_val}}"}}).encode()
        send("O", o); continue
    if p.startswith("OVERFLOW:"):
        need = int(p.split(":", 1)[1])
        if need > ctx_val:
            o = json.dumps({{"need": need, "ctx": ctx_val, "message": f"context overflow: request needs {{need}} tokens, ctx is {{ctx_val}}"}}).encode()
            send("O", o); continue
        send("T", f"pid={{pid}} seq={{seq}} ctx={{ctx_val}} p={{p}}".encode())
        d = json.dumps({{"prompt_tokens": need, "cached_tokens": 0, "gen_tokens": 2}}).encode()
        send("D", d); continue
    if p == "TRICKY_BYTES":
        parts = [b"before\\nT 5\\nhello\\n", b"E 9\\nfake err\\nD 2\\n{{}}", b"\\x00", b"after\\x00end"]
        for pt in parts:
            send("T", pt); time.sleep(0.005)
        d = json.dumps({{"prompt_tokens": 10, "cached_tokens": 0, "gen_tokens": 4}}).encode()
        send("D", d); continue
    if p == "SLOW_STREAM":
        for i in range(120):
            send("T", f"chunk-{{i:03d}}-" .encode() + b"A" * 32)
            time.sleep(0.02)
        d = json.dumps({{"prompt_tokens": 10, "cached_tokens": 0, "gen_tokens": 120}}).encode()
        send("D", d); continue
    if p.startswith("ORDER:"):
        time.sleep(0.05)
    # Compute simulated prefix cache hit against previous prompt
    cp = 0
    while cp < len(last_prompt) and cp < len(p) and last_prompt[cp] == p[cp]:
        cp += 1
    last_prompt = p
    out = f"pid={{pid}} seq={{seq}} p={{p}}".encode()
    if p.startswith("STREAM_LONG:"):
        for i in range(0, len(out), 8):
            send("T", out[i:i + 8]); time.sleep(0.01)
    else:
        send("T", out)
    d = json.dumps({{"prompt_tokens": len(p), "cached_tokens": cp, "gen_tokens": 3, "prefill_s": 0.01, "decode_tok_s": 50.0, "e2e_s": 0.05}}).encode()
    send("D", d)
"""

with open(nm.ENGINE, "w") as f: f.write(STANDIN)
os.chmod(nm.ENGINE, 0o755)

with socket.socket() as k: k.bind(("127.0.0.1", 0)); port = k.getsockname()[1]
threading.Thread(target=nm.cmd_serve, args=(["--port", str(port), "--ctx", "4096"],), daemon=True).start()
for _ in range(100):
    try: socket.create_connection(("127.0.0.1", port), 1).close(); break
    except OSError: time.sleep(0.05)
def wait_starts(n):   # until n engine starts are in START_LOG
    for _ in range(500):
        if os.path.exists(START_LOG) and open(START_LOG).read().count("\n") >= n: return
        time.sleep(0.02)
wait_starts(1)

def post(messages, stream=False, **extra):
    body = json.dumps({"messages": messages, "stream": stream, **extra}).encode()
    return urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body, {"Content-Type": "application/json"})

def ask(text, messages=None):
    msgs = messages if messages is not None else [{"role": "user", "content": text}]
    with urllib.request.urlopen(post(msgs), timeout=15) as r:
        return json.load(r)

def ask_stream(text):
    chunks, usage, err = [], None, None
    with urllib.request.urlopen(post([{"role": "user", "content": text}], stream=True), timeout=15) as r:
        for line in r:
            if line.startswith(b"data: {"):
                obj = json.loads(line[6:])
                if "error" in obj: err = obj["error"]
                else:
                    c = obj["choices"][0]["delta"].get("content")
                    if c: chunks.append(c)
                    if "usage" in obj: usage = obj["usage"]
    return "".join(chunks), len(chunks), usage, err

# 1. Started once at start-up with --serve and --ctx 4096
starts = [json.loads(l) for l in open(START_LOG)] if os.path.exists(START_LOG) else []
check("engine started at server start-up", len(starts) == 1 and "--serve" in starts[0]["argv"] and "--ctx" in starts[0]["argv"] and "4096" in starts[0]["argv"],
      f"starts={len(starts)}")
pid0 = starts[0]["pid"] if starts else -1

# 2. Resident reuse + cached_tokens passthrough
r1 = ask("hello world alpha")
r2 = ask("hello world alpha beta")
c1 = r1["choices"][0]["message"]["content"]
c2 = r2["choices"][0]["message"]["content"]
ct1 = r1["usage"]["prompt_tokens_details"]["cached_tokens"]
ct2 = r2["usage"]["prompt_tokens_details"]["cached_tokens"]
check("resident engine stays alive + cached_tokens",
      f"pid={pid0} seq=1" in c1 and f"pid={pid0} seq=2" in c2 and ct1 == 0 and ct2 == len("hello world alpha"),
      f"ct1={ct1} ct2={ct2}")

# 3. Streaming with usage.prompt_tokens_details.cached_tokens
stxt, npieces, susage, serr = ask_stream("STREAM_LONG: " + "hello world " * 6)
check("streaming chunks + usage cached_tokens",
      serr is None and npieces > 3 and f"pid={pid0} seq=3" in stxt and susage and "cached_tokens" in susage.get("prompt_tokens_details", {}),
      f"pieces={npieces} usage={susage}")

# 4. Concurrent request ordering (serialized cleanly, no interleaving)
results = [None] * 3
def worker(i): results[i] = ask(f"ORDER:{i}")["choices"][0]["message"]["content"]
ts = [threading.Thread(target=worker, args=(i,)) for i in range(3)]
for t in ts: t.start()
for t in ts: t.join()
seqs = sorted(int(r.split("seq=")[1].split()[0]) for r in results)
pids_ok = all(f"pid={pid0}" in r and f"p=ORDER:{i}" in r for i, r in enumerate(results))
check("concurrent requests serialized in order", pids_ok and seqs == [4, 5, 6], f"seqs={seqs}")

# 5. Frame-like lines and NUL bytes in answer text (non-stream and stream)
want_tricky = "before\nT 5\nhello\nE 9\nfake err\nD 2\n{}\x00after\x00end"
got_ns = ask("TRICKY_BYTES")["choices"][0]["message"]["content"]
got_st, _, _, err_st = ask_stream("TRICKY_BYTES")
check("frame-like text + NUL bytes (non-stream)", got_ns == want_tricky)
check("frame-like text + NUL bytes (stream)", err_st is None and got_st == want_tricky)

# 6. E frame error: returns error AND engine stays alive (same PID)
err_code, err_body = 0, ""
try: ask("ERR_FRAME")
except urllib.error.HTTPError as e: err_code, err_body = e.code, e.read().decode()
_, _, _, s_eframe = ask_stream("ERR_FRAME")
after_err = ask("after eframe")["choices"][0]["message"]["content"]
check("E-frame returns error and keeps engine alive",
      err_code == 500 and "5000" in err_body and s_eframe and "5000" in s_eframe["message"] and f"pid={pid0}" in after_err,
      f"code={err_code}")

# 7. Engine crash: current request gets error, next request restarts new engine
c_code, c_body = 0, ""
try: ask("CRASH_NOW")
except urllib.error.HTTPError as e: c_code, c_body = e.code, e.read().decode()
after_crash = ask("after crash")["choices"][0]["message"]["content"]
pid1 = int(after_crash.split("pid=")[1].split()[0])
check("crash before output: error then restart", c_code == 500 and "boom" in c_body and pid1 != pid0, f"pid {pid0}->{pid1}")

# Mid-stream crash: stream receives error, next request restarts new engine
_, _, _, mid_err = ask_stream("CRASH_MID")
after_mid = ask("after mid crash")["choices"][0]["message"]["content"]
pid2 = int(after_mid.split("pid=")[1].split()[0])
check("crash mid-stream: SSE error then restart", mid_err is not None and "boom" in mid_err["message"] and pid2 != pid1, f"pid {pid1}->{pid2}")

# 8. Client leaving mid-answer: server kills engine and starts a new one
s = socket.create_connection(("127.0.0.1", port), timeout=10)
body = json.dumps({"messages": [{"role": "user", "content": "SLOW_STREAM"}], "stream": True}).encode()
s.sendall(f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode() + body)
buf = b""
while b"chunk-002" not in buf:
    d = s.recv(4096)
    if not d: break
    buf += d
s.close()   # leave abruptly in mid-answer!
# Next request must get a clean response from a freshly restarted engine (different PID)
after_disc = ask("after disconnect")["choices"][0]["message"]["content"]
pid3 = int(after_disc.split("pid=")[1].split()[0])
check("client leaving mid-answer restarts engine", pid3 != pid2 and "p=after disconnect" in after_disc, f"pid {pid2}->{pid3}")

# 9. Explicit --ctx overflow: HTTP 400 (not 500), engine stays alive (no restart)
starts_before = len(open(START_LOG).readlines())
ovf_code, ovf_body = 0, ""
try: ask("OVERFLOW:5000")
except urllib.error.HTTPError as e: ovf_code, ovf_body = e.code, e.read().decode()
after_ovf = ask("after explicit ovf")["choices"][0]["message"]["content"]
starts_after = len(open(START_LOG).readlines())
check("explicit --ctx overflow gives 400 and engine lives",
      ovf_code == 400 and "5000" in ovf_body and "invalid_request_error" in ovf_body
      and f"pid={pid3}" in after_ovf and starts_after == starts_before,
      f"code={ovf_code} starts={starts_before}->{starts_after}")

# Requests the engine must never see: a NUL would cut the prompt short, max_tokens < 1 asks for nothing
bad = []
for messages, extra in ([{"role": "user", "content": "a\0b"}], {}), ([{"role": "user", "content": "a"}], {"max_tokens": -5}):
    try: urllib.request.urlopen(post(messages, **extra), timeout=10); bad.append(200)
    except urllib.error.HTTPError as e: bad.append(e.code)
check("NUL in a message and max_tokens < 1 give 400", bad == [400, 400], f"codes={bad}")

# 10. Auto-grow server (no --ctx flag): grows once, stays large, caps at config.json max, no loop
cfg_dir = os.path.join(tmp.name, "packed_cfg")
os.makedirs(cfg_dir, exist_ok=True)
with open(os.path.join(cfg_dir, "config.json"), "w") as f:
    json.dump({"llm_config": {"max_position_embeddings": 16384}}, f)
orig_default_ctx, orig_packed = nm.DEFAULT_CTX, nm.PACKED
nm.DEFAULT_CTX = 1024
nm.PACKED = cfg_dir
n0 = len(open(START_LOG).readlines())
with socket.socket() as k: k.bind(("127.0.0.1", 0)); port2 = k.getsockname()[1]
threading.Thread(target=nm.cmd_serve, args=(["--port", str(port2)],), daemon=True).start()
for _ in range(100):
    try: socket.create_connection(("127.0.0.1", port2), 1).close(); break
    except OSError: time.sleep(0.05)
wait_starts(n0 + 1)
nm.DEFAULT_CTX, nm.PACKED = orig_default_ctx, orig_packed

def post2(messages, stream=False):
    body = json.dumps({"messages": messages, "stream": stream}).encode()
    return urllib.request.Request(f"http://127.0.0.1:{port2}/v1/chat/completions", body, {"Content-Type": "application/json"})

def ask2(text):
    with urllib.request.urlopen(post2([{"role": "user", "content": text}]), timeout=15) as r:
        return json.load(r)

def ask2_stream(text):
    chunks, err = [], None
    with urllib.request.urlopen(post2([{"role": "user", "content": text}], stream=True), timeout=15) as r:
        for line in r:
            if line.startswith(b"data: {"):
                obj = json.loads(line[6:])
                if "error" in obj: err = obj["error"]
                else:
                    c = obj["choices"][0]["delta"].get("content")
                    if c: chunks.append(c)
    return "".join(chunks), err

def starts2():
    return [json.loads(l) for l in open(START_LOG)][n0:]

s2 = starts2()
check("auto-grow server starts at default ctx", len(s2) == 1 and s2[0]["ctx"] == 1024, f"starts={len(s2)}")

# Grows once from 1024 -> 4096 (next doubling >= 2500) and answers cleanly
g1 = ask2("OVERFLOW:2500")["choices"][0]["message"]["content"]
s2 = starts2()
g1_pid = int(g1.split("pid=")[1].split()[0])
check("grows once on overflow and answers",
      len(s2) == 2 and s2[-1]["ctx"] == 4096 and "ctx=4096" in g1 and "p=OVERFLOW:2500" in g1,
      f"starts={len(s2)} ctx={s2[-1]['ctx']}")

# Stays large afterwards (no restart for 3500 <= 4096)
g2 = ask2("OVERFLOW:3500")["choices"][0]["message"]["content"]
s2 = starts2()
check("stays at larger ctx afterwards",
      len(s2) == 2 and f"pid={g1_pid}" in g2 and "ctx=4096" in g2,
      f"starts={len(s2)}")

# Streaming request grows once from 4096 -> 8192 and delivers full answer seamlessly
gs_txt, gs_err = ask2_stream("OVERFLOW:5000")
s2 = starts2()
check("streaming grows once and answers seamlessly",
      gs_err is None and len(s2) == 3 and s2[-1]["ctx"] == 8192 and "ctx=8192" in gs_txt and "p=OVERFLOW:5000" in gs_txt,
      f"starts={len(s2)} err={gs_err}")

# Exceeding config.json max_position_embeddings (16384): HTTP 400, no restart
cap_code, cap_body = 0, ""
try: ask2("OVERFLOW:20000")
except urllib.error.HTTPError as e: cap_code, cap_body = e.code, e.read().decode()
s2 = starts2()
check("overflow above model max gives 400 without restart",
      cap_code == 400 and "16384" in cap_body and len(s2) == 3,
      f"code={cap_code} starts={len(s2)}")

# Growth that fails again: grows once (8192 -> 16384), retries once, returns error, no loop
loop_code, loop_body = 0, ""
try: ask2("ALWAYS_OVERFLOW:10000")
except urllib.error.HTTPError as e: loop_code, loop_body = e.code, e.read().decode()
s2 = starts2()
after_fail = ask2("after failed grow")["choices"][0]["message"]["content"]
check("growth that fails again gives error and does not loop",
      loop_code == 400 and "10000" in loop_body and len(s2) == 4 and s2[-1]["ctx"] == 16384
      and f"pid={s2[-1]['pid']}" in after_fail,
      f"code={loop_code} starts={len(s2)} ctx={s2[-1]['ctx']}")

print("serve_memory:", "FAIL" if fails else "PASS")
sys.exit(bool(fails))
