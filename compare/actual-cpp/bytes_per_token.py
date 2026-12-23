import sys, re, collections
sys.path.insert(0,'gguf-py')
from gguf import GGUFReader
nonexp=0; exp=0; mtp=0; embd=0; ty=collections.Counter()
for i in (2,3):
    for t in GGUFReader(f'gguf/NVFP4/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4-0000{i}-of-00003.gguf').tensors:
        n=t.name;b=int(t.n_bytes)
        if n.startswith('blk.88.'): mtp+=b; continue
        if 'token_embd' in n: embd+=b; continue
        if re.search(r'_exps',n): exp+=b
        else:
            nonexp+=b; m=re.sub(r'blk\.\d+\.','',n); ty[(m,t.tensor_type.name)]+=b
print('nonexp GB',nonexp/1e9,'exp GB',exp/1e9,'mtp GB',mtp/1e9)
act=nonexp+exp*22/512
print('active weight bytes/token GB',act/1e9, 'roofline tok/s @587', 587e9/act)
for k,v in ty.most_common(12): print(k, round(v/1e9,3))
