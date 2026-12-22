#!/bin/bash
# Compare generated-token logits of variant env sets against NM5_PF_OLD=1 on a screenshot prompt (KL per row, top-1).
cd "$(dirname "$0")/../.."; R=engine/test/results/p6; S=${TMPDIR:-/tmp}; it=${P6_ITEM:-desktop_187}; hw=${P6_HW:-1632x2080}
export NM5_BACKEND=metal NM5_METALLIB=metal/build/nm5.metallib
run() { env $1 engine/m5 --model models/packed --prompt-ids $R/$it.ids --image $R/$it.f32 --image-hw $hw --n 12 --eos -1 --bench --dump-logits $2 2>&1 | grep -E '^[0-9]|pprof attn' | cut -c1-120; }
run "${P6_REF:-NM5_PF_OLD=1}" $S/ref.f32
for v in "$@"; do echo "== $v"; run "$v" $S/v.f32
uv run --python 3.13 --with numpy python -c "
import numpy as np
a=np.fromfile('$S/v.f32',dtype=np.float32).reshape(-1,131072).astype(np.float64);b=np.fromfile('$S/ref.f32',dtype=np.float32).reshape(-1,131072).astype(np.float64)
ls=lambda x:(x-x.max(1,keepdims=True))-np.log(np.exp(x-x.max(1,keepdims=True)).sum(1,keepdims=True))
pa,pb=ls(a),ls(b); kl=(np.exp(pb)*(pb-pa)).sum(1)
print('KL mean %.5f max %.5f top1 %.3f'%(kl.mean(),kl.max(),(a.argmax(1)==b.argmax(1)).mean()))"; done
