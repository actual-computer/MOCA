import subprocess,sys,tempfile
from pathlib import Path
import numpy as np
root,quant,n=sys.argv[1:]
ids=(['9707','11','785','6722','315','9822','374','264']*4096)[:int(n)]
with tempfile.TemporaryDirectory() as d:
    a,b=Path(d)/'candidate',Path(d)/'reference'
    subprocess.run(['./qrun',root,quant,'1',a,*ids],check=True)
    subprocess.run(['./qref',Path(root)/f'qwen3.8-27b-{quant}-00001-of-00002.gguf',b,*ids],check=True,stderr=subprocess.PIPE)
    def dist(path):
        v=np.fromfile(path,np.float32).astype(float)
        assert v.shape==(248320,) and np.isfinite(v).all()
        return v-np.logaddexp.reduce(v)
    x,y=dist(a),dist(b)
    kl=np.exp(y)@(y-x)
    print(quant,n,x.argmax(),y.argmax(),kl)
    assert x.argmax()==y.argmax() and kl<=.005
