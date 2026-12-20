import argparse

import numpy as np
import pandas as pd

VERTICALS = ['Goods', 'Transport', 'Realty', 'Services']


def counts(true, pred):
    t = true != 'NONE'
    p = pred != 'NONE'
    c = p & t & (true == pred)
    return np.stack([c, p, t], axis=1).astype(np.int64)


def f1_from(cpt):
    c, p, t = cpt
    return 2 * c / (p + t) if p + t else 0.0


def macro_f1(df, pred_col='pred', true_col='target'):
    out = {}
    for v in VERTICALS:
        d = df[df.vertical == v]
        out[v] = f1_from(counts(d[true_col].values, d[pred_col].values).sum(0))
    out['macro'] = float(np.mean([out[v] for v in VERTICALS]))
    return out


def bootstrap(df, pred_col='pred', base_col=None, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    groups = [df.index[df.vertical == v].values for v in VERTICALS]
    cpt = counts(df.target.values, df[pred_col].values)
    cpt_b = counts(df.target.values, df[base_col].values) if base_col else None
    pos = {i: k for k, i in enumerate(df.index)}
    res, delta = [], []
    for _ in range(n):
        s, sb = [], []
        for g in groups:
            idx = np.array([pos[i] for i in rng.choice(g, len(g))])
            s.append(f1_from(cpt[idx].sum(0)))
            if cpt_b is not None:
                sb.append(f1_from(cpt_b[idx].sum(0)))
        res.append(np.mean(s))
        if sb:
            delta.append(np.mean(s) - np.mean(sb))
    q = lambda a: tuple(float(x) for x in np.round(np.quantile(a, [0.05, 0.95]), 4))
    return q(res), (q(delta) if delta else None)


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('pred')
    ap.add_argument('--gold', default='data/val.csv')
    ap.add_argument('--base')
    a = ap.parse_args()
    gold = read(a.gold)[['chat_id', 'vertical', 'target']]
    df = gold.merge(read(a.pred).rename(columns={'target_price': 'pred'}), on='chat_id', how='left')
    df['pred'] = df.pred.fillna('NONE')
    if a.base:
        df = df.merge(read(a.base).rename(columns={'target_price': 'base'}), on='chat_id', how='left')
        df['base'] = df.base.fillna('NONE')
    df = df.reset_index(drop=True)
    sc = macro_f1(df)
    ci, dci = bootstrap(df, base_col='base' if a.base else None)
    print(' '.join(f'{k}={v:.4f}' for k, v in sc.items()), f'ci90={ci}')
    if a.base:
        b = macro_f1(df, 'base')['macro']
        print(f'delta={sc["macro"] - b:+.4f} ci90={dci}')


if __name__ == '__main__':
    main()
