#!/usr/bin/env python3
"""Smoke test for `nemotron-metal serve` (needs real weights + GPU; run under bench/gpulock.sh).
  tests/serve_smoke.py [--port 8099] [--image some.png]
Starts the server, checks /v1/models, a text completion, a streamed completion and an image_url request."""
import argparse, base64, json, os, subprocess, sys, time, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8099); ap.add_argument("--image")
a = ap.parse_args(); base = f"http://127.0.0.1:{a.port}"


def post(body, stream=False):
    r = urllib.request.urlopen(urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                                                      {"Content-Type": "application/json"}), timeout=600)
    if not stream: return json.load(r)
    ev = []
    for line in r:
        line = line.decode().strip()
        if line.startswith("data: "): ev.append(line[6:])
    return ev


srv = subprocess.Popen([os.path.join(ROOT, "nemotron-metal"), "serve", "--port", str(a.port)])
ok = True
try:
    for _ in range(100):
        try: models = json.load(urllib.request.urlopen(base + "/v1/models")); break
        except OSError: time.sleep(0.2)
    print("models:", [m["id"] for m in models["data"]])
    t = time.time(); r = post({"messages": [{"role": "user", "content": "What is 17*23? Answer with just the number."}], "max_tokens": 32})
    ans = r["choices"][0]["message"]["content"]; print(f"text ({time.time() - t:.1f}s): {ans!r} usage={r['usage']}")
    ok &= "391" in ans and "<|" not in ans
    ev = post({"messages": [{"role": "user", "content": "Say hello in French, one word."}], "max_tokens": 16, "stream": True}, True)
    text = "".join((json.loads(e)["choices"][0]["delta"].get("content") or "") for e in ev if e != "[DONE]")
    print(f"stream: {len(ev)} events, text={text!r}"); ok &= ev[-1] == "[DONE]" and len(text) > 0
    if a.image:
        b64 = base64.b64encode(open(a.image, "rb").read()).decode()
        r = post({"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}},
            {"type": "text", "text": "Describe this screenshot in one sentence."}]}], "max_tokens": 64})
        print("image:", repr(r["choices"][0]["message"]["content"]), r.get("timings")); ok &= r["usage"]["prompt_tokens"] > 200
finally:
    srv.terminate(); srv.wait()
print("PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
