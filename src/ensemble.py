import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from metric import VERTICALS, bootstrap, macro_f1

MISSING = -12.0


def llm_cands(r):
    p = min(max(r['p_none'], 1e-6), 1 - 1e-6)
    gen = r['gen'].strip()
    if gen in ('', 'NONE'):
        return []
    return [[float(np.log((1 - p) / p)) * 2, gen]]


def load(run, split):
    rows = {}
    for r in map(json.loads, open(Path(run) / f'{split}.jsonl', encoding='utf-8')):
        if 'gen' in r:
            r['cands'] = llm_cands(r)
        rows[r['chat_id']] = r
    return rows


def combine(runs, split, weights):
    tables = [load(r, split) for r in runs]
    rows = []
    for cid, base in tables[0].items():
        agg = defaultdict(float)
        texts = set()
        for t in tables:
            texts |= {c[1] for c in t[cid]['cands'] if chr(10) not in c[1]}
        for w, t in zip(weights, tables):
            sc = {c[1]: c[0] for c in t[cid]['cands']}
            floor = min(min(sc.values(), default=MISSING), MISSING)
            for x in texts:
                agg[x] += w * sc.get(x, floor) / sum(weights)
        cands = sorted(agg.items(), key=lambda kv: -kv[1])
        best = cands[0] if cands else ('NONE', -1e9)
        rows.append(dict(chat_id=cid, vertical=base['vertical'], target=base['target'], best=best[0],
                         score=best[1], cands=cands))
    return pd.DataFrame(rows)


def apply(df, thr):
    return np.where(df.score.values > df.vertical.map(thr).values, df.best.values, 'NONE')


def fit_thr(df, grid=np.linspace(-20, 20, 401)):
    thr = {}
    for v in VERTICALS:
        d = df[df.vertical == v]
        t_pos = (d.target != 'NONE').sum()
        best = (-1, 0.0)
        for g in grid:
            p = d.score.values > g
            c = (p & (d.best.values == d.target.values)).sum()
            f = 2 * c / (p.sum() + t_pos) if p.sum() + t_pos else 0
            if f > best[0] + 1e-9:
                best = (f, float(g))
        thr[v] = best[1]
    return thr


def cv_score(df, k=5, seed=0):
    rng = np.random.default_rng(seed)
    fold = rng.integers(0, k, len(df))
    pred = np.empty(len(df), dtype=object)
    for f in range(k):
        thr = fit_thr(df[fold != f])
        pred[fold == f] = apply(df[fold == f], thr)
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--weights', type=float, nargs='*')
    ap.add_argument('--out')
    ap.add_argument('--test_runs', nargs='*')
    a = ap.parse_args()
    w = a.weights or [1.0] * len(a.runs)
    val = combine(a.runs, 'val', w)
    thr = fit_thr(val)
    val['pred'] = apply(val, thr)
    fit = macro_f1(val)
    scores = []
    for s in range(5):
        val['cv'] = cv_score(val, seed=s)
        scores.append(macro_f1(val, 'cv'))
    cv = {v: float(np.mean([s[v] for s in scores])) for v in scores[0]}
    ci, _ = bootstrap(val.reset_index(drop=True), 'cv')
    print('thr', {k: round(v, 2) for k, v in thr.items()})
    print('val fit ', ' '.join(f'{k}={v:.4f}' for k, v in fit.items()))
    print('val cv  ', ' '.join(f'{k}={v:.4f}' for k, v in cv.items()), 'ci90', ci)
    if a.out:
        test = combine(a.test_runs or a.runs, 'test', w)
        test['target_price'] = apply(test, thr)
        test[['chat_id', 'target_price']].to_csv(a.out, index=False)
        val[['chat_id', 'pred']].rename(columns={'pred': 'target_price'}).to_csv(
            Path(a.out).with_name(Path(a.out).stem + '_val.csv'), index=False)


if __name__ == '__main__':
    main()
