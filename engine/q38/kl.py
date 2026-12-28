"""KL(a||b) and top-1 between two raw float32 logit files."""
import sys, numpy as np
a,b=(np.fromfile(p,np.float32).astype(float) for p in sys.argv[1:3])
a,b=a-np.logaddexp.reduce(a),b-np.logaddexp.reduce(b)
print('top1',a.argmax(),b.argmax(),'KL',float(np.exp(a)@(a-b)))
