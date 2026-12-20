import argparse
import json

import pandas as pd

from data import read, render


def answer(jsonl, data):
    df = read(data).set_index('chat_id')
    out = []
    for r in map(json.loads, open(jsonl, encoding='utf-8')):
        g = r['gen'].strip() or 'NONE'
        if g != 'NONE':
            text, buyer = render(df.loc[r['chat_id'], 'payload'], r['vertical'])
            if not any(g in text[a:b] for a, b in buyer):
                g = 'NONE'
        out.append(dict(chat_id=r['chat_id'], target_price=g))
    return pd.DataFrame(out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('jsonl')
    ap.add_argument('data')
    ap.add_argument('out')
    a = ap.parse_args()
    answer(a.jsonl, a.data).to_csv(a.out, index=False)
