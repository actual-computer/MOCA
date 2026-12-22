"""Write pix.f32 + ids for ScreenSpot items (phase-6 prefill/vision benches). usage (cua-eval/): uv run python ../engine/test/p6_mkprompt.py id..."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cua-eval"))
from PIL import Image
from common import chat_prompt, encode_with_image, preprocess
from ground import PROMPT
items = {it["id"]: it for it in json.load(open(ROOT / "cua-eval/out/subset_v2.json"))}
out = ROOT / "engine/test/results/p6"; out.mkdir(parents=True, exist_ok=True)
for i in sys.argv[1:]:
    it = items[i]; pix, ntok = preprocess(Image.open(it["img"]))
    ids = encode_with_image(chat_prompt([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT.format(instr=it["instr"])}]}]), ntok)
    pix.tofile(out / f"{i}.f32"); (out / f"{i}.ids").write_text(" ".join(map(str, ids)))
    print(i, pix.shape, ntok, len(ids))
