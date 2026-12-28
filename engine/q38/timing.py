"""Speed table for MOCA Qwen3.8-27B vs actual-cpp. Run from engine/q38 under bench/gpulock.sh.

usage: timing.py MODEL_DIR IMAGE [ACTUAL_CPP_DIR]
Best of three for every row. Decode: 128 greedy tokens after a 2-token prompt (qrun) and
`moca run` on a fixed text prompt with MTP speculation off and on. Prefill: warm (weights
paged in once, state reset) and cold (first touch). Screenshot: `moca run --image` launch to
exit, 32 output tokens; actual-cpp: llama-mtmd-cli with the same image and prompt.
"""
import json, os, re, subprocess, sys, time
root, image = sys.argv[1:3]
acpp = sys.argv[3] if len(sys.argv) > 3 else os.path.expanduser('~/Repos/actual-cpp-bench')
P = lambda n: [str(11 + (i * 7919) % 5000) for i in range(n + 1)]
TEXT = 'Write a 150-word paragraph explaining how a bicycle gear system works.'
SHOT = 'Return the center [x,y] of the first visible button on a 0 to 1000 scale.'
rows = {}

def gpu_idle(tag):
    """Sample device utilization for 10 s before a row; printed so the log records it."""
    u = []
    for _ in range(10):
        o = subprocess.run(['ioreg', '-r', '-d', '1', '-c', 'IOAccelerator'], capture_output=True, text=True).stdout
        u.append(int(re.search(r'"Device Utilization %"=(\d+)', o).group(1)))
        time.sleep(1)
    print('GPU idle check', tag, 'max', max(u), 'mean', sum(u) / len(u), flush=True)

def add(key, value):
    rows.setdefault(key, []).append(value)
    print(*key, round(value, 3), flush=True)

def run(cmd, env=None):
    return subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)

for quant in ['Q4_K_M', 'Q8_0']:
    env = dict(os.environ, MOCA_QWEN_QUANT=quant, MOCA_QWEN_DIR=root)
    model = f'{root}/qwen3.8-27b-{quant}-00001-of-00002.gguf'
    for trial in range(3):
        gpu_idle(f'{quant} trial {trial}')
        out = run(['./qrun', root, quant, '128', '/dev/null', '9707', '11']).stdout
        add(('MOCA', quant, 'decode greedy tok/s'), float(re.search(r'wall ([0-9.]+)', out).group(1)))
        for spec in ['0', '1']:
            p = run(['../../moca', 'run', '--model', 'qwen3.8-27b', TEXT, '--n', '200', '--bench'], dict(env, MOCA_QWEN_SPEC=spec))
            j = json.loads([l for l in p.stderr.splitlines() if l.startswith('{"engine"')][-1])
            add(('MOCA', quant, f'text decode tok/s spec={spec}'), j['tok_s'])
        for n in [1024, 8192]:
            for warm in [True, False]:
                e = dict(os.environ, Q38_WARM='1') if warm else None
                err = run(['./qrun', root, quant, '1', '/dev/null'] + P(n), e).stderr
                add(('MOCA', quant, f'prefill {n} {"warm" if warm else "cold"} tok/s'), n / float(re.search(r'prefill \d+ ([0-9.]+) s', err).group(1)))
        start = time.monotonic()
        p = run(['../../moca', 'run', '--model', 'qwen3.8-27b', SHOT, '--image', image, '--n', '32', '--bench'], env)
        add(('MOCA', quant, 'screenshot wall s'), time.monotonic() - start)
        print('  ', [l for l in p.stderr.splitlines() if l.startswith('{"engine"')][-1], repr(p.stdout.strip()[:80]), flush=True)
        start = time.monotonic()
        run([f'{acpp}/build/bin/llama-mtmd-cli', '-m', model, '--mmproj', f'{root}/mmproj-qwen3.8-27b-BF16.gguf', '--image', image, '-p', SHOT, '--temp', '0', '-n', '32', '-ngl', '999'])
        add(('actual-cpp', quant, 'screenshot wall s'), time.monotonic() - start)
    gpu_idle(f'{quant} llama-bench')
    for r in json.loads(run([f'{acpp}/build/bin/llama-bench', '-m', model, '-ngl', '999', '-p', '1024,8192', '-n', '128', '-r', '3', '-o', 'json']).stdout):
        key = f'prefill {r["n_prompt"]} tok/s' if r['n_prompt'] else 'decode tok/s'
        add(('actual-cpp', quant, key + ' (llama-bench best sample)'), max(r['samples_ts']))
for key, v in rows.items():
    print('BEST', *key, round(min(v) if key[2].endswith(' s') else max(v), 3))
