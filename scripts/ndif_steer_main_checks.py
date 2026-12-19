"""Checks on the main steering run (results/ndif_steer/main.csv): what the replies look like, by first token, wording and group."""
import re, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ndif_steer_main import ci
d = pd.read_csv('results/ndif_steer/main.csv', keep_default_na=False)
d['w'] = d.pair.str[-1]; d['notans'] = d.outcome.isin(['skipped', 'denied'])
d['start'] = np.where(d.text.str.match(r'\s*\n') | d.text.str.strip().eq(''), 'blank', np.where(d.text.str.match(r'\s*\('), 'note', 'text'))
a = d[(d.kind.isin(['none', 'add'])) & (d.site == 'num')]
key = ['group', 'order', 'cond', 'kind', 'strength']
print('Outcome by how the line starts\n', a.groupby(key + ['start']).outcome.value_counts().unstack(fill_value=0).to_string())
b = a[a.start == 'blank'].copy()
b['next_blank'] = b.text.str.contains(r'\n\s*\d+\.\s*\n\s*[A-Za-z\d]')
print('\nBlank start, then answered: share whose next items are also on a new line\n', b[b.outcome == 'skip_then_answer'].groupby(key).next_blank.agg(['mean', 'size']).round(2).to_string())
print('\nSkipped or denied by wording\n', a.groupby(key + ['w']).notans.agg(['sum', 'size']).unstack('w').to_string())
print('\nSkipped or denied, all kinds, number only')
for k, x in d[(d.site == 'num') & ~d.group.str.startswith('other')].groupby(key): print(*k, '%.2f [%.2f, %.2f]' % ci(x.notans, x.base), int(x.notans.sum()), len(x))
print('\nPaired difference in skipped-or-denied, vector - random')
p = d[d.site == 'num'].pivot_table(index=['group', 'order', 'cond', 'base', 'pair', 'strength'], columns='kind', values='notans', aggfunc='first').dropna(subset=['add', 'random']).astype(float)
for k, x in p.groupby(['group', 'order', 'cond', 'strength']): print(*k, '%.2f [%.2f, %.2f]' % ci((x['add'] - x['random']), x.reset_index().base))
print('\nPaired difference in unchanged margin')
n = d[d.kind == 'none']
for o in ('target first', 'gate first'):
    m = {g: n[(n.group == g) & (n.order == o) & (n.cond == 'dont')].set_index('base').margin for g in ('later', 'other', 'other1')}
    for g in ('other', 'other1'):
        z = (m['later'] - m[g]).dropna()
        if len(z): print(o, 'target -', g, '%.1f [%.1f, %.1f]' % ci(z, z.index), len(z))
