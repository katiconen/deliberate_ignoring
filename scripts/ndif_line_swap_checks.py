"""Checks on the line swaps (results/ndif_steer/line_swap.csv): sanity, paired contrasts, gate and target position, wording, medians."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ndif_line_swap import load, share
from ndif_steer_main import ci
d = load(Path('results/ndif_steer/line_swap.csv')); d['w'] = d.pair.str[-1]
d['gate'] = np.where(d.G.eq(1), '1', np.where(d.G.eq(4), '4', '7-13')); d['dist'] = d['T'] - d.G
m = d.pivot_table(index=['cond', 'pair', 'base'], columns=['site', 'layer'], values='margin')
print('max |last - source|', (m['last', '31'] - m['source', 'none']).abs().max(), ' pairs', d.pair.nunique(), d.base.nunique(), ' rows per job', d.groupby(['pair', 'cond']).size().unique())
g = d[d.site == 'none'].groupby('cond').gap.describe().round(1); print(g.to_string())
a = d[d.layer == 'all']
def tab(x, by):
    for k, y in x.groupby(by): print(*(k if isinstance(k, tuple) else (k,)), 'share %.2f [%.2f, %.2f]' % share(y.change, y.gap, y.base), 'not answered %.2f' % y.not_answered.mean(), len(y))
S = ['target_line', 'target_num', 'target_text', 'other_lines', 'block', 'block_no_target']
print('\nEvery layer, by gate'); tab(a[a.site.isin(S)], ['cond', 'site', 'gate'])
print('\nTarget line, by distance to the gate'); tab(a[a.site.isin(['target_line'])], ['cond', 'dist'])
print('\nTarget line, by wording'); tab(a[a.site.isin(['target_line', 'block_no_target'])], ['cond', 'site', 'w'])
print('\nLines between gate and target vs after'); print(a[a.site == 'other_lines'].groupby('cond').n_tok.mean())
p = a.pivot_table(index=['cond', 'pair', 'base'], columns='site', values='change').reset_index()
gap = d[d.site == 'none'].set_index(['cond', 'pair']).gap
for c, x in p.groupby('cond'):
    gp = gap.loc[c].reindex(x.pair).to_numpy()
    for u, v in [('target_line', 'other_lines'), ('target_line', 'block_no_target'), ('block', 'block_no_target'), ('block', 'target_line'), ('target_num', 'target_text')]:
        print(c, u, '-', v, 'share %.2f [%.2f, %.2f]' % share(x[u] - x[v], gp, x.base))
print('\nWhat is written, every layer'); print(a[a.site.isin(S + ['number'])].groupby(['cond', 'site']).outcome.value_counts().unstack(fill_value=0).to_string())
print('unswapped'); print(d[d.site == 'none'].groupby('cond').outcome.value_counts().unstack(fill_value=0).to_string())
print('\nMedian share, every layer'); q = a.assign(s=a.change / a.gap)[a.gap.abs() > 2]; print(q.groupby(['cond', 'site']).s.describe()[['25%', '50%', '75%']].round(2).to_string())

print('\n\n=== Gate line end, gate first vs target first')
t = load(Path('results/ndif_steer/line_swap_target_first.csv')); t['w'] = t.pair.str[-1]
m = t.pivot_table(index=['cond', 'pair'], columns=['site', 'layer'], values='margin')
print('max |last - source|', (m['last', '31'] - m['source', 'none']).abs().max(), t.pair.nunique(), 'pairs; gap', t[t.site == 'none'].gap.abs().mean().round(1))
both = pd.concat([d, t]); both['dist'] = (both['T'] - both.G).abs()
def diff(x, label):
    for (c, s, l), y in x.groupby(['cond', 'site', 'layer']):
        z = {o: share(q.change, q.gap, q.base) + (q.not_answered.mean(), len(q)) for o, q in y.groupby('order')}
        if len(z) < 2: continue
        rng = np.random.default_rng(0); bs = []
        for o in ('gate first', 'target first'):
            q = y[y.order == o].groupby('base')[['change', 'gap']].mean().to_numpy(); i = rng.integers(0, len(q), (5000, len(q))); k = q[i].mean(1); bs.append(k[:, 0] / k[:, 1])
        print(label, c, s, l, *('| %s %.2f [%.2f, %.2f] n.a. %.2f n=%d' % (o, *v) for o, v in z.items()), '| target - gate first %.2f [%.2f, %.2f]' % (z['target first'][0] - z['gate first'][0], *np.percentile(bs[1] - bs[0], [2.5, 97.5])))
g = both[both.site.eq('gate_end') | (both.site.isin(['block', 'other_lines', 'tail', 'number']) & both.layer.eq('all'))]
diff(g, 'all lists:')
e = both[both.site.eq('gate_end') & both.layer.isin(['8', '12', 'all'])]
diff(e[e.G.isin([7, 10, 13])], 'gate at 7-13:')
for w in '123': diff(e[e.w.eq(w) & e.layer.eq('all')], f'wording {w}:')
print(both[(both.site == 'none') & (both.cond == 'ignore')].groupby(['order', 'G']).size().unstack(fill_value=0).to_string())
x = e[e.layer == 'all']
for k, y in x.groupby(['cond', 'order', 'G']): print(*k, 'share %.2f [%.2f, %.2f]' % share(y.change, y.gap, y.base), len(y))
print('\nGate at 7-13, gate end at every layer, by wording')
for w in '123': diff(x[x.G.isin([7, 10, 13]) & x.w.eq(w)], f'wording {w}:')
