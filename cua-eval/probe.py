import sys, json
from common import *
emb = CUA / "out/vp_app_1280.emb.f32"
prompts = [
 "Click the \"Export CSV\" button. Output the click position as (x, y).",
 "Where is the \"Export CSV\" button? Answer with the click coordinates only.",
 "Locate the \"Export CSV\" button in this screenshot and output its point as JSON {\"x\":..., \"y\":...}.",
 "You are a computer-use agent. Task: press the Export CSV button. Reply with one pyautogui command.",
]
with gpu_lock("cua-eval probe") as w:
    for p in prompts:
        t = chat_prompt([{"role":"user","content":[{"type":"image"},{"type":"text","text":p}]}])
        ids = encode_with_image(t, 1000)
        out, b = run_m5vl(ids, emb, n_new=48)
        print(json.dumps({"prompt":p,"out":decode(out),"prefill_tok_s":b.get("prefill_tok_s"),"T":b.get("prompt_tokens"),"wall":round(b["wall_s"],2)}))
