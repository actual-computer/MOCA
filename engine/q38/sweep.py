"""Run under bench/gpulock.sh from engine/q38. No concurrent GPU work."""
import os, re, subprocess, sys
root = sys.argv[1]
results = {}
expected = None
for trial in range(3):
    for label in ['uncached','256','128','64','32']:
        env = dict(os.environ)
        if label == 'uncached': env['Q38_UNCACHED']='1'
        else: env['Q38_GROUP']=label
        out = subprocess.check_output(['./qrun',root,'Q4_K_M','128','/dev/null','9707','11'],env=env,text=True)
        ids, rates = out.split('gpu ')
        if not results: expected=ids
        assert ids==expected
        results.setdefault(label,[]).append(tuple(map(float,re.findall(r'[0-9.]+',rates))))
for label, runs in results.items():
    print(label,runs,'best GPU, wall',*[max(col) for col in zip(*runs)])
