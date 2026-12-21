# /// script
# requires-python = ">=3.13"
# dependencies = ["huggingface_hub"]
# ///
import json,re,collections
from huggingface_hub import get_safetensors_metadata
m=get_safetensors_metadata("nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4")
out={}
for f,fm in m.files_metadata.items():
    for k,t in fm.tensors.items(): out[k]=dict(dtype=t.dtype,shape=t.shape,file=f)
json.dump(out,open("ref/tensors.json","w"),indent=0)
# collapse layer/expert indices
agg=collections.OrderedDict()
for k,v in sorted(out.items()):
    kk=re.sub(r"experts\.\d+\.","experts.{e}.",re.sub(r"layers\.\d+\.","layers.{L}.",k))
    a=agg.setdefault(kk,[v["dtype"],tuple(v["shape"]),0]);a[2]+=1
for k,(d,s,n) in agg.items(): print(f"{n:6d} {d:8s} {str(list(s)):22s} {k}")
tot=collections.Counter()
import math
for k,v in out.items():
    b={"F8_E4M3":1,"U8":1,"BF16":2,"F32":4,"F16":2,"I8":1}.get(v["dtype"],None)
    tot[v["dtype"]]+=math.prod(v["shape"])*(b or 0)
print({k:round(x/1e9,3) for k,x in tot.items()}, "total GB",round(sum(tot.values())/1e9,2))
