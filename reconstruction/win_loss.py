import pandas as pd

df = pd.read_csv('metrics.csv')
df = df[df.precision.notna()]
f = df.pivot(index='object', columns='run', values='f_score')

rows = []
for s in ['clustered', 'random', 'elevation']:
    d = (f['uniform'] - f[s]).dropna()
    rows.append({'comparison': f'uniform vs {s}', 'pairs': len(d), 'wins': (d > 0).sum(),
                 'losses': (d < 0).sum(), 'ties': (d == 0).sum(), 'mean_difference': d.mean()})

result = pd.DataFrame(rows)
result.to_csv('win_loss.csv', index=False)
print(result.round(4).to_string(index=False))