import json, re, collections, sys
t = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "ref/tensors.json"))
agg = collections.OrderedDict()
for k in sorted(t):
    v = t[k]
    kk = re.sub(r"experts\.\d+\.", "experts.{e}.", re.sub(r"(layers|blocks)\.\d+\.", r"\1.{L}.", k))
    key = (kk, v["dtype"], tuple(v["shape"]))
    agg[key] = agg.get(key, 0) + 1
for (k, d, s), n in agg.items():
    print(f"{n:6d} {d:8s} {str(list(s)):22s} {k}")
