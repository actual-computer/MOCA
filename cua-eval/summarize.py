"""Collect cua-eval results into out/summary.txt (every number read from result files)."""
import collections, json, math
from pathlib import Path

from common import CUA

O = CUA / "out"


def wilson(h, n, z=1.96):
    if n == 0: return (0, 0)
    p = h / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; w = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * (c - w), 100 * (c + w))


def load_ground(set_, vision="ref"):
    p = O / f"ground_{set_}_engine_{vision}.jsonl"
    if not p.exists(): return []
    rs = [json.loads(l) for l in open(p)]
    redo = p.with_name(p.stem + "_redo.jsonl")
    if redo.exists():
        rd = {json.loads(l)["id"]: json.loads(l) for l in open(redo)}
        rs = [rd.get(r["id"], r) for r in rs]
    # balanced: keep the first K items of every stratum in subset order, K = min completed per stratum
    sub = json.load(open(O / f"subset_{set_}.json")); have = {r["id"]: r for r in rs}
    per = collections.defaultdict(list)
    for it in sub: per[it["stratum"]].append(it["id"])
    k = min(sum(1 for i in ids if i in have) for ids in per.values()) if per else 0
    while k and not all(all(i in have for i in ids[:k]) for ids in per.values()): k -= 1
    return [have[i] for ids in per.values() for i in ids[:k]]


def main():
    lines = []
    P = lines.append
    for s in ("pro", "v2"):
        rs = load_ground(s)
        if not rs: continue
        n = len(rs); h = sum(r["hit_norm1000"] for r in rs); lo, hi = wilson(h, n)
        P(f"ScreenSpot-{'Pro' if s == 'pro' else 'v2'} engine (Metal LM, ref-tower vision rows): n={n} acc={100*h/n:.1f}% "
          f"(95% Wilson {lo:.1f}-{hi:.1f}); unparsed={sum(r['point'] is None for r in rs)}; "
          f"truncated={sum('<|im_end|>' not in r['answer'] for r in rs)}; if-absolute-px acc={100*sum(r['hit_abs'] for r in rs)/n:.1f}%")
        by = collections.defaultdict(list)
        for r in rs: by[r["stratum"]].append(r)
        for k in sorted(by):
            g = by[k]; P(f"    {k:20s} n={len(g):3d} acc={100*sum(r['hit_norm1000'] for r in g)/len(g):5.1f}%")
        it = sorted(r["image_tokens"] for r in rs); lw = sorted(r["lm_wall_s"] for r in rs)
        P(f"    image tokens median {it[len(it)//2]} (max {it[-1]}); engine LM call wall median {lw[len(lw)//2]:.1f}s "
          f"(shared machine, orientation only)")
    ee = O / "ground_v2_engine_engine.jsonl"
    if ee.exists():
        ref = {r["id"]: r for r in load_ground("v2")}
        for l in open(ee):
            r = json.loads(l); q = ref.get(r["id"])
            P(f"engine-native vision {r['id']}: vision {r['vision_s']:.0f}s, answer point {r['point']} hit={r['hit_norm1000']}; "
              f"ref-vision answer point {q['point'] if q else None} hit={q['hit_norm1000'] if q else None}")
    for s in ("pro", "v2"):
        p = O / f"parity_{s}.json"
        if p.exists():
            d = json.load(open(p)); P(f"MLX parity {s}: " + json.dumps({k: v for k, v in d.items() if k != 'rows'}))
    for v in ("ref", "engine"):
        p = CUA / f"traces/live_{v}/summary.json"
        if p.exists():
            d = json.load(open(p)); ok = sum(x["success"] for x in d)
            steps = [x["n_steps"] for x in d]; lm = [s for x in d for s in x["step_lm_s"]]
            vs = [s for x in d for s in x["step_vision_s"] if s is not None]
            P(f"live ({v} vision): {ok}/{len(d)} tasks; steps {steps}; LM s/step median {sorted(lm)[len(lm)//2]:.1f}; "
              f"vision s/step median {sorted(vs)[len(vs)//2]:.1f}")
            for x in d: P(f"    task {x['id']:2d} {'OK  ' if x['success'] else 'FAIL'} {x['task']}  actions={x['actions']}")
    txt = "\n".join(lines); (O / "summary.txt").write_text(txt + "\n"); print(txt)


if __name__ == "__main__":
    main()
