"""Expert-usage profile on computer-use style prompts (text UI descriptions + action requests).

usage: ref/.venv/bin/python weights/expert_profile.py [--gen 48]
Writes weights/results/expert_usage.npz: counts[L,512], mass[L,512] (routing weight sum) over all
prefill+decode tokens, and prints prune candidates (experts never/rarely selected).
Vision (screenshots) is not in the MLX reference (LM only), so screens are given as accessibility-tree text.
"""
import argparse, json, os, sys
import numpy as np
import mlx.core as mx

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "ref")]
import mlx_nemotron as M
from mlx_lm.models import nemotron_h

SCREENS = [
    "Screen (macOS Finder): sidebar [Favorites: AirDrop, Recents, Applications, Desktop, Documents, Downloads]; main list: report.pdf (2 MB, Today 09:14), budget.xlsx, photos/ (folder), notes.txt; toolbar buttons Back, Forward, View, Share, Search field.",
    "Screen (Chrome, gmail.com inbox): left nav [Compose, Inbox (12), Starred, Sent, Drafts]; message list rows: 'Alice Chen - Q3 roadmap review', 'GitHub - [repo] PR #482 merged', 'Bank - Statement ready'; search bar at top 'Search mail'.",
    "Screen (Settings app, Wi-Fi pane): toggle Wi-Fi ON; Known networks: HomeNet (connected), Office-5G, CafeGuest; button 'Other...'; button 'Advanced...'.",
    "Screen (VS Code): explorer shows src/main.py, src/utils.py, tests/test_main.py; editor tab main.py open at line 42 with red squiggle under 'pritn'; bottom panel Terminal shows '$ pytest' with 1 failed.",
    "Screen (Amazon product page): title 'USB-C Charger 65W'; price $29.99; dropdown 'Qty: 1'; buttons 'Add to Cart', 'Buy Now'; link 'See all reviews (4,312)'.",
    "Screen (Slack): channels #general, #eng, #random; DMs: Bob, Carol; message box 'Message #eng' at bottom; top right search 'Search Acme'.",
    "Screen (Excel): sheet 'Sales', columns A Date, B Region, C Revenue; rows 2..101 filled; cell E1 selected; ribbon tabs Home, Insert, Formulas, Data.",
    "Screen (Terminal): prompt 'user@mac ~ %'; previous output: 'git status: On branch main, changes not staged: modified README.md'.",
    "Screen (Calendar, week view Dec 21-27): events Mon 10:00 'Standup', Tue 14:00 'Design review', Thu 09:00-17:00 'Offsite'; button '+' new event top-left.",
    "Screen (web form, flights.example.com): fields From [ ], To [ ], Depart date [mm/dd/yyyy], Return date, Passengers [1 adult]; radio Round trip (selected) / One way; button 'Search flights'.",
]
TASKS = [
    "Open the file report.pdf.", "Find the latest email from Alice and reply 'Thanks, looks good'.",
    "Connect to Office-5G.", "Fix the typo and rerun the tests.", "Buy two of these chargers.",
    "Tell Bob the build is green.", "Compute total revenue in E1.", "Commit the README change with message 'docs'.",
    "Schedule a 30 minute 1:1 with Carol on Wednesday at 3pm.", "Search one-way flights from SFO to JFK on Jan 9 for 2 adults.",
]
SYS = ("You are a computer-use agent. Given the current screen, output the next actions as a JSON list of "
       "{\"action\": click|type|key|scroll, \"target\": ..., \"text\": ...}.")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gen", type=int, default=48); a = ap.parse_args()
    mx.set_wired_limit(int(110e9))
    model = M.build("q8")
    tok = M.tokenizer()
    E = 512
    nL = len(model.backbone.layers)
    counts = np.zeros((nL, E), np.int64); mass = np.zeros((nL, E), np.float64)
    gates = {}
    for L, b in enumerate(model.backbone.layers):
        if b.block_type == "E":
            gates[id(b.mixer.gate)] = L
    orig = nemotron_h.MoEGate.__call__

    def hooked(self, x):
        inds, sc = orig(self, x)
        L = gates[id(self)]
        i = np.array(inds).reshape(-1, inds.shape[-1]); s = np.array(sc.astype(mx.float32)).reshape(i.shape)
        np.add.at(counts[L], i.ravel(), 1); np.add.at(mass[L], i.ravel(), s.ravel())
        return inds, sc
    nemotron_h.MoEGate.__call__ = hooked
    ntok = 0
    outs = []
    for scr, task in [(s, t) for s, t in zip(SCREENS, TASKS)] + [(s, TASKS[(i + 3) % 10]) for i, s in enumerate(SCREENS)]:
        ids = tok.apply_chat_template([{"role": "system", "content": SYS}, {"role": "user", "content": f"{scr}\nTask: {task}"}],
                                      add_generation_prompt=True, tokenize=True, return_dict=False)
        out = M.decode(model, ids, a.gen)
        ntok += len(ids) + a.gen
        outs.append(tok.decode(out))
    np.savez(os.path.join(ROOT, "weights/results/expert_usage.npz"), counts=counts, mass=mass, ntok=ntok)
    moe = [L for L in range(nL) if counts[L].sum()]
    never = [(counts[L] == 0).sum() for L in moe]
    cov = []
    for L in moe:
        m = np.sort(mass[L])[::-1]; c = np.cumsum(m) / m.sum()
        cov.append((int(np.searchsorted(c, 0.9) + 1), int(np.searchsorted(c, 0.99) + 1)))
    print(json.dumps({"tokens": ntok, "moe_layers": len(moe),
                      "never_used_per_layer_mean": float(np.mean(never)), "never_used_min": int(min(never)), "never_used_max": int(max(never)),
                      "experts_for_90pct_mass_mean": float(np.mean([c[0] for c in cov])),
                      "experts_for_99pct_mass_mean": float(np.mean([c[1] for c in cov]))}))
    print("sample output:", outs[0][:300])


if __name__ == "__main__":
    main()
