"""Compare full next-token distributions for fixed token sequences."""
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

# The last prompt runs several 256-row prefill blocks through the matrix-unit GEMM and flash attention.
LONG = ' '.join(str(11 + (i * 7919) % 5000) for i in range(1025))
PROMPTS = ["9707 11", "785 6722 315 9822 374", "16 10 16 28", "248045 872 198 9707 248046 198 248045 77091 198", "198 755 836 7 87 997", "40 1079 264 512 198", "220 16 17 18 19 20 21", "248045 872 198 3837 108386 248046 198 248045 77091 198", LONG]

def distribution(path):
    v = np.fromfile(path, np.float32).astype(float)
    assert v.shape == (248320,) and np.isfinite(v).all()
    return v - np.logaddexp.reduce(v)

root, quant, binary, reference = sys.argv[1:]
shard = Path(root) / f'qwen3.8-27b-{quant}-00001-of-00002.gguf'
with tempfile.TemporaryDirectory() as temp:
    x, y = Path(temp)/'candidate', Path(temp)/'reference'
    scores = []
    for prompt in PROMPTS:
        ids = prompt.split()
        subprocess.run([binary, root, quant, '1', x, *ids], check=True)
        subprocess.run([reference, shard, y, *ids], check=True, stderr=subprocess.PIPE)
        a, b = distribution(x), distribution(y)
        kl = np.exp(b) @ (b-a)
        print(prompt[:60], a.argmax(), b.argmax(), kl, flush=True)
        scores.append([a.argmax()==b.argmax(), kl])
    match, mean = np.mean(scores, axis=0)
    print(quant, 'top1', match, 'KL', mean)
    if not (match >= .98 and mean <= .005):
        raise SystemExit(1)
