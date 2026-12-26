import os, subprocess, re, sys, time
from pathlib import Path
root, image = sys.argv[1:3]
for quant in sys.argv[3:] or ['Q4_K_M','Q8_0']:
    for n in [1,1024,8192]:
        for trial in range(3):
            p=subprocess.run(['./qrun',root,quant,'128' if n==1 else '1','/dev/null']+['11']*(n+1),capture_output=True,text=True,check=True)
            print(quant,n,trial,p.stderr.strip(),p.stdout.split('gpu ')[-1].strip(),flush=True)
    for trial in range(3):
        start=time.monotonic()
        p=subprocess.run(['/usr/bin/time','-l','../../moca','run','--model','qwen3.8-27b','Return the center [x,y] of the first visible button on a 0 to 1000 scale.','--image',image,'--n','32','--bench'],env=dict(os.environ,MOCA_QWEN_QUANT=quant),capture_output=True,text=True,check=True)
        print(quant,'screen',time.monotonic()-start,p.stdout.strip(),[l for l in p.stderr.splitlines() if 'engine' in l or 'resident set' in l],flush=True)
