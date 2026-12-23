"""Live sandboxed computer-use test: local HTML app on localhost, headless Chromium via Playwright.
Loop: screenshot -> vision rows -> engine LM (Metal) -> parse one action -> execute in the page -> DOM success check.
Never touches the real desktop: all input goes to the headless page.

  python agent.py [--vision ref|engine] [--tasks 1,2,...] [--max-steps 8]
"""
import argparse, http.server, json, re, socketserver, threading, time
from functools import partial
from pathlib import Path

from PIL import Image

from common import CUA, chat_prompt, decode, encode_with_image, gpu_lock, preprocess, run_m5vl, run_native

VW, VH = 1280, 800
SYSTEM = (
    "You are a computer-use agent operating a web browser. Each turn you see the current screenshot and the task. "
    "Reply with exactly one action and nothing else, using one of:\n"
    "click(x, y)\nwrite(\"text\")   # types into the focused element\npress(\"key\")   # e.g. enter, tab\n"
    "scroll(dy)   # dy > 0 scrolls down, in screen fractions of 1000\ndone()\n"
    "Coordinates x, y are normalized to [0, 1000] across the screenshot width and height."
)

TASKS = [
    dict(id=1, task="Click the Save button.", check="log", want="clicked:btn-save"),
    dict(id=2, task="Click the purple tile.", check="log", want="clicked:tile-purple"),
    dict(id=3, task="Open the Reports page from the top navigation bar.", check="log", want="clicked:nav-reports"),
    dict(id=4, task="Open Billing from the left sidebar.", check="log", want="clicked:side-billing"),
    dict(id=5, task="In the contact form, enter the full name Ada Lovelace.", check="value", sel="#fullname", want="Ada Lovelace"),
    dict(id=6, task="In the contact form, set the email to ada@example.com.", check="value", sel="#email", want="ada@example.com"),
    dict(id=7, task="In the contact form, choose Japan as the country.", check="value", sel="#country", want="Japan"),
    dict(id=8, task="Tick the 'Subscribe to newsletter' checkbox.", check="checked", sel="#newsletter"),
    dict(id=9, task="Scroll down to the Danger zone and click 'Archive workspace'.", check="log", want="clicked:btn-archive"),
    dict(id=10, task="Sign in with username demo_user and password hunter2.", check="log", want="login:ok"),
]

ACT = re.compile(r"(click|write|press|scroll|done)\s*\((.*?)\)\s*$", re.S)
NUMS = re.compile(r"-?\d+(?:\.\d+)?")


def parse_action(text):
    t = text.split("</think>")[-1].replace("<|im_end|>", "").strip()
    for line in reversed([l.strip().strip("`") for l in t.splitlines() if l.strip()]):
        line = re.sub(r"^pyautogui\.", "", line)
        m = ACT.search(line)
        if not m: continue
        name, arg = m.group(1), m.group(2).strip()
        if name == "click":
            n = NUMS.findall(arg)
            if len(n) >= 2:
                x, y = float(n[0]), float(n[1])
                if x <= 1 and y <= 1 and ("." in n[0] or "." in n[1]):   # model sometimes answers in [0,1] fractions
                    return ("click", x * 1000, y * 1000, "fraction")
                return ("click", x, y)
        elif name in ("write", "press"):
            s = re.match(r"""^\s*['"](.*)['"]\s*$""", arg, re.S)
            return (name, s.group(1) if s else arg)
        elif name == "scroll":
            n = NUMS.findall(arg)
            return ("scroll", float(n[0]) if n else 500.0)
        else:
            return ("done",)
    return None


def succeeded(page, t):
    if t["check"] == "log": return t["want"] in page.evaluate("window.__log")
    if t["check"] == "value": return page.eval_on_selector(t["sel"], "e => e.value") == t["want"]
    if t["check"] == "checked": return page.eval_on_selector(t["sel"], "e => e.checked")
    raise ValueError(t)


def execute(page, a):
    if a[0] == "click": page.mouse.click(a[1] / 1000 * VW, a[2] / 1000 * VH)
    elif a[0] == "write": page.keyboard.type(a[1])
    elif a[0] == "press":
        key = {"enter": "Enter", "tab": "Tab", "return": "Enter", "esc": "Escape", "escape": "Escape",
               "backspace": "Backspace", "down": "ArrowDown", "up": "ArrowUp"}.get(a[1].lower(), a[1])
        page.keyboard.press(key)
    elif a[0] == "scroll": page.mouse.wheel(0, a[1] / 1000 * VH)
    page.wait_for_timeout(150)


def serve(port):
    h = partial(http.server.SimpleHTTPRequestHandler, directory=str(CUA / "app"))
    http.server.SimpleHTTPRequestHandler.log_message = lambda *a: None
    srv = socketserver.TCPServer(("127.0.0.1", port), h); threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vision", default="ref", choices=["ref", "engine", "native"])   # native: PNG + prompt text straight into m5 (toks), no Python in the step
    ap.add_argument("--tasks", default="")
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    from playwright.sync_api import sync_playwright
    tasks = [t for t in TASKS if not a.tasks or str(t["id"]) in a.tasks.split(",")]
    tdir = CUA / f"traces/live_{a.vision}"; tdir.mkdir(parents=True, exist_ok=True)
    rv = None
    if a.vision == "ref":
        from ref_vision import RefVision
    elif a.vision == "engine":
        from ground import engine_vision
    srv = serve(a.port)
    results = []
    with sync_playwright() as p:
        br = p.chromium.launch(headless=True)
        for t in tasks:
            page = br.new_page(viewport={"width": VW, "height": VH})
            page.goto(f"http://127.0.0.1:{a.port}/index.html")
            hist, steps, ok, t0 = [], [], False, time.time()
            for s in range(a.max_steps):
                shot = tdir / f"task{t['id']:02d}_step{s}.png"; page.screenshot(path=str(shot))
                user = f"Task: {t['task']}\n"
                if hist: user += "Previous actions:\n" + "\n".join(f"{i+1}. {h}" for i, h in enumerate(hist)) + "\n"
                user += "Next action:"
                if a.vision == "native":
                    with gpu_lock(f"cua-eval live native task{t['id']} step{s}"):
                        out, gen, bench = run_native(shot, user, system=SYSTEM, n_new=48, spec=False)
                    act = parse_action(out)
                    rec = dict(step=s, screenshot=shot.name, model_output=out, action=act, img_prep_s=bench["img_prep_s"], tok_s=bench["tok_s"],
                               vision_s=bench["vision_s"], e2e_s=bench["e2e_s"], lm_wall_s=round(bench["wall_s"], 2),
                               prompt_tokens=bench["prompt_tokens"], gen_tokens=len(gen))
                else:
                    pix, ntok = preprocess(Image.open(shot))
                    text = chat_prompt([{"role": "system", "content": SYSTEM},
                                        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user}]}])
                    ids = encode_with_image(text, ntok)
                    vs = None
                    if a.vision == "engine": emb, vs = engine_vision(pix)
                    with gpu_lock(f"cua-eval live task{t['id']} step{s}"):
                        if a.vision == "ref":
                            if rv is None: rv = RefVision("mps")
                            tv = time.time(); emb = rv.embed(pix); vs = time.time() - tv
                        gen, bench = run_m5vl(ids, emb, n_new=48)
                    out = decode(gen); act = parse_action(out)
                    rec = dict(step=s, screenshot=shot.name, model_output=out, action=act, vision_s=vs,
                               lm_wall_s=round(bench["wall_s"], 2), prompt_tokens=len(ids), gen_tokens=bench.get("gen_tokens"))
                if act is None: rec["error"] = "unparseable"; steps.append(rec); hist.append("(invalid output)"); continue
                if act[0] == "done":
                    steps.append(rec); break
                execute(page, act)
                hist.append(out.replace("<|im_end|>", "").strip())
                ok = succeeded(page, t); rec["success_after"] = ok; steps.append(rec)
                print(f"task {t['id']} step {s}: {act} ok={ok} lm={bench['wall_s']:.1f}s", flush=True)
                if ok: break
            page.screenshot(path=str(tdir / f"task{t['id']:02d}_final.png"))
            r = dict(task=t, success=ok, n_steps=len(steps), wall_s=round(time.time() - t0, 1), steps=steps)
            json.dump(r, open(tdir / f"task{t['id']:02d}.json", "w"), indent=1)
            results.append(r); page.close()
            print(f"TASK {t['id']} success={ok} steps={len(steps)}", flush=True)
        br.close()
    srv.shutdown()
    json.dump([dict(id=r["task"]["id"], task=r["task"]["task"], success=r["success"], n_steps=r["n_steps"],
                    step_lm_s=[x["lm_wall_s"] for x in r["steps"]], step_vision_s=[x["vision_s"] for x in r["steps"]],
                    actions=[x["action"] for x in r["steps"]]) for r in results],
              open(tdir / "summary.json", "w"), indent=1)
    print(f"{sum(r['success'] for r in results)}/{len(results)} tasks succeeded")


if __name__ == "__main__":
    main()
