import json,glob,re,collections,sys
c=collections.OrderedDict(); tot=collections.Counter(); ex={}
for p in sorted(glob.glob('headers/model-*.json')):
    for k,v in json.load(open(p)).items():
        if k=='__metadata__': continue
        n=v['data_offsets'][1]-v['data_offsets'][0]
        key=re.sub(r'\.\d+\.','.#.',re.sub(r'\.\d+\.','.#.',k))
        if key not in c: c[key]=[0,v['dtype'],v['shape'],0]; ex[key]=k
        c[key][0]+=1; c[key][3]+=n
for k,(cnt,dt,sh,b) in c.items(): print(f"{cnt:6d} {dt:8s} {str(sh):22s} {b/1e9:8.3f}GB {k}")
print('total GB',sum(v[3] for v in c.values())/1e9)
