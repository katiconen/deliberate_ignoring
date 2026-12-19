"""Checks on the skip mark vectors (results/ndif_mark/states.npz): agreement across wordings, orders, and with the older saved states."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ndif_mark as N
from ndif_activations import load
V=N.Vecs(); u=lambda x:x/np.linalg.norm(x)
for o in ('gate first','target first'):
    v=[V.w(o,w,-1) for w in '123']
    for tk,nm in ((0,'num'),(1,'.'),(2,'gate end')):
        for L in (4,8,12,16):
            if o=='target first' and tk<2: continue
            print(o,nm,L,'norms',[round(float(np.linalg.norm(x[L,tk])),2) for x in v],'cos w1w2 w1w3 w2w3',[round(float(u(v[a][L,tk])@u(v[b][L,tk])),2) for a,b in ((0,1),(0,2),(1,2))])
g=V.get('gate first','1',-1)
for L in (4,8,12,16): print('replace vs ignore pool, number',L,round(float(u(g['replace'][L,0])@u(g['pool'][L,0])),2),'length ratio',round(float(np.linalg.norm(g['replace'][L,0])/np.linalg.norm(g['pool'][L,0])),2),'base lists',len(V.R))
tf=(V.k.order=='target first').to_numpy(); print('target first, number (read before the gate): max abs difference / typical gate-first', np.abs(V.D[tf][:,:,:2]).max(), np.abs(V.D[~tf][:,:,:2]).max())
i,a,m=load('results/ndif_acts/ignore_mid'); X=np.load(N.OUT/'states.npz')['x']; k=((i.kind=='instr_end')&(i.role=='gate')).to_numpy(); i=i[k];a=a[k]
t=V.t.reset_index().merge(i.assign(r=range(len(i)))[['run','r']],on='run'); L=m['layers'].index(12)
q=a[t.r][:,L].astype('f4'); print('max rel diff to older states, gate end L12', np.max(np.linalg.norm(X[t['index']][:,12,2].astype('f4')-q,axis=1)/np.linalg.norm(q,axis=1)), len(t))
