"""Skip vector (ndif_steer.py): size, agreement between orders, and how much of it each group of lists carries."""
import sys; sys.path.insert(0,'scripts')
import numpy as np, ndif_steer as S
from transformers import AutoTokenizer
t=AutoTokenizer.from_pretrained(S.MODEL,local_files_only=True); P=S.load_pairs(t)
Ls=[12,16,20,24]; D={};N={}
for p in P:
    with np.load(S.OUT/f'states/{p}.npz') as z: i=z['ignore'][Ls].astype('f4'); d=z['dont'][Ls].astype('f4')
    D[p]=i-d; N[p]=np.linalg.norm(d,axis=-1)
def bases(o,out):
    by={}
    for p,r in P.items():
        if r['order']==o and r['out']==out: by.setdefault(r['base'],[]).append(D[p])
    return {b:np.mean(x,0) for b,x in by.items()}
c=lambda a,b:(a*b).sum(-1)/np.linalg.norm(a,axis=-1)/np.linalg.norm(b,axis=-1)
F={o:bases(o,'skipped') for o in ('gate first','target first')}; V={o:np.mean(list(x.values()),0) for o,x in F.items()}
print('cos between orders, layers',Ls,'x (number, .)',c(V['gate first'],V['target first']).round(2).tolist())
print('norm ratio',{o:(np.linalg.norm(V[o],axis=-1)/np.mean(list(N.values()),0)).round(2).tolist() for o in V})
rng=np.random.default_rng(0)
for o,out in [('target first','skipped'),('target first','answered'),('item 1','answered'),('gate first','skipped'),('gate first','answered')]:
    o2='gate first' if o=='gate first' else 'target first'; x=[]
    for b,d in bases(o,out).items():
        ref=np.mean([v for k,v in F[o2].items() if k!=b],0)[1,0]; x.append(d[1,0]@ref/(ref@ref))
    x=np.array(x); m=x[rng.integers(0,len(x),(5000,len(x)))].mean(1)
    print(o,out,'share of vector present, number L16: %.2f [%.2f, %.2f], %d base lists'%(x.mean(),*np.percentile(m,[2.5,97.5]),len(x)))
