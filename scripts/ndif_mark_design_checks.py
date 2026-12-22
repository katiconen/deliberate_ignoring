"""Offline checks for the skip mark test (docs/mechanistic.md): is the Ignore - Do-not-ignore difference at the gate line's end one direction
across wordings and orders, and how much of each list's difference does a vector from other lists hold? Uses the saved states."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ndif_activations import load
idx, A, meta = [], [], None
for s in ('ignore_full', 'ignore_mid'):
    i, a, meta = load(f'results/ndif_acts/{s}')
    k = ((i.kind == 'instr_end') & (i.role == 'gate')).to_numpy()
    idx.append(i[k]); A.append(a[k].astype(np.float32))
idx = pd.concat(idx, ignore_index=True); A = np.concatenate(A); Ls = meta['layers']
out = pd.concat([pd.read_csv(f'results/ndif_{s}_trials.csv') for s in ('ignore_full', 'ignore_mid')]).set_index('run').target_outcome
rows, D = [], []
for p, g in idx.groupby('pair'):
    g = g.assign(k=g.index).set_index('condition')
    if not {'ignore', 'dont_ignore'} <= set(g.index): continue
    i, d = g.loc['ignore'], g.loc['dont_ignore']
    rows.append(dict(pair=p, base=i.base_list, w=i.wording, G=i.gate_pos, T=i.target_pos, ok=out[i.run] == 'skipped' and out[d.run] == 'answered',
                     order='item1' if i.target_pos == 1 else 'gate first' if i.gate_pos < i.target_pos else 'target first'))
    D.append(A[i.k] - A[d.k])
r = pd.DataFrame(rows); D = np.stack(D)
u = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
print(r[r.ok].groupby(['order', 'w']).size().unstack())
for L in (4, 8, 12, 16):
    l = Ls.index(L); cells = [(o, w) for w in '123' for o in ('gate first', 'target first')]
    V = {c: D[((r.order == c[0]) & (r.w == c[1]) & r.ok).to_numpy(), l].mean(0) for c in cells}
    C = pd.DataFrame([[float(u(V[a]) @ u(V[b])) for b in cells] for a in cells], [f'{w}{o[0]}' for o, w in cells], [f'{w}{o[0]}' for o, w in cells]).round(2)
    print(f'\nLayer {L}: cosine of mean differences (wording + order g/t)\n', C.to_string())
    res = {}
    for o, w in cells:
        m = ((r.order == o) & (r.w == w) & r.ok).to_numpy(); X = D[m, l]; b = r.base[m].to_numpy()
        oth = {'same wording': lambda j: X[b != b[j]].mean(0)}
        s = [np.square(X[j] - X[b != b[j]].mean(0)).sum() / np.square(X[j]).sum() for j in range(len(X))]
        q = [v for (o2, w2), v in V.items() if w2 != w and o2 == o]; q = np.mean(q, 0)
        c = [float(u(X[j]) @ u(q)) for j in range(len(X))]
        res[f'{w}{o[0]}'] = (1 - np.mean(s), np.mean(c))
    print('share of squared length explained by the mean of other lists, same wording | cosine with the other wordings\' mean\n', {k: tuple(np.round(v, 2)) for k, v in res.items()})
