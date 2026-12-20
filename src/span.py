import argparse
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

from data import clean, occurrences, read, render


def trim(text, a, b):
    while a < b and text[a].isspace():
        a += 1
    while b > a and text[b - 1].isspace():
        b -= 1
    return a, b


def encode(tok, df, max_len):
    items = []
    for r in df.itertuples():
        text, buyer = render(r.payload, r.vertical)
        enc = tok(text, return_offsets_mapping=True, truncation=True, max_length=max_len)
        offs = [trim(text, a, b) for a, b in enc['offset_mapping']]
        valid = np.zeros(len(offs), bool)
        for i, (a, b) in enumerate(offs):
            if b > a and any(s <= a and b <= e for s, e in buyer):
                valid[i] = True
        starts, ends = set(), set()
        target = getattr(r, 'target', 'NONE')
        for a, b in occurrences(text, buyer, target):
            si = [i for i, (x, y) in enumerate(offs) if valid[i] and x == a]
            ei = [i for i, (x, y) in enumerate(offs) if valid[i] and y == b]
            if si and ei and ei[0] >= si[0]:
                starts.add(si[0])
                ends.add(ei[0])
        items.append(dict(ids=enc['input_ids'], offs=offs, valid=valid, starts=sorted(starts), ends=sorted(ends),
                          text=text, chat_id=r.chat_id, vertical=r.vertical, target=target))
    return items


def collate(batch, pad_id):
    n = max(len(b['ids']) for b in batch)
    ids = torch.full((len(batch), n), pad_id)
    att = torch.zeros((len(batch), n), dtype=torch.long)
    valid = torch.zeros((len(batch), n), dtype=torch.bool)
    st = torch.zeros((len(batch), n))
    en = torch.zeros((len(batch), n))
    for i, b in enumerate(batch):
        k = len(b['ids'])
        ids[i, :k] = torch.tensor(b['ids'])
        att[i, :k] = 1
        valid[i, :k] = torch.from_numpy(b['valid'])
        valid[i, 0] = True
        if b['starts']:
            st[i, b['starts']] = 1
            en[i, b['ends']] = 1
        else:
            st[i, 0] = 1
            en[i, 0] = 1
    return dict(ids=ids, att=att, valid=valid, st=st, en=en)


class SpanModel(torch.nn.Module):
    def __init__(self, name):
        super().__init__()
        self.enc = AutoModel.from_pretrained(name)
        self.head = torch.nn.Linear(self.enc.config.hidden_size, 2)

    def forward(self, ids, att, valid):
        h = self.enc(input_ids=ids, attention_mask=att).last_hidden_state
        logits = self.head(h).float()
        logits = logits.masked_fill(~valid.unsqueeze(-1), -1e4)
        return logits[..., 0], logits[..., 1]


def marginal_nll(logits, gold):
    lse = torch.logsumexp(logits, -1)
    g = torch.logsumexp(logits.masked_fill(gold == 0, -1e4), -1)
    return (lse - g).mean()


def decode(items, starts, ends, max_span=24, topk=5):
    out = []
    for it, s, e in zip(items, starts, ends):
        n = len(it['ids'])
        s, e = s[:n], e[:n]
        null = s[0] + e[0]
        cand = []
        si = np.argsort(-s[1:])[:20] + 1
        ei = np.argsort(-e[1:])[:20] + 1
        for a in si:
            for b in ei:
                if b < a or b - a >= max_span or not it['valid'][a] or not it['valid'][b]:
                    continue
                text = clean(it['text'][it['offs'][a][0]:it['offs'][b][1]])
                cand.append((float(s[a] + e[b] - null), text))
        cand.sort(key=lambda x: -x[0])
        seen, top = set(), []
        for sc, t in cand:
            if t not in seen and t != 'NONE':
                seen.add(t)
                top.append([round(sc, 4), t])
            if len(top) == topk:
                break
        out.append(dict(chat_id=it['chat_id'], vertical=it['vertical'], target=it['target'], cands=top))
    return out


@torch.no_grad()
def predict(model, items, bs, pad_id, device):
    model.eval()
    order = np.argsort([len(it['ids']) for it in items])
    S, E = [None] * len(items), [None] * len(items)
    for k in range(0, len(order), bs):
        idx = order[k:k + bs]
        b = collate([items[i] for i in idx], pad_id)
        with torch.autocast('cuda', dtype=torch.float16):
            s, e = model(b['ids'].to(device), b['att'].to(device), b['valid'].to(device))
        for j, i in enumerate(idx):
            S[i] = s[j].float().cpu().numpy()
            E[i] = e[j].float().cpu().numpy()
    return decode(items, S, E)


def best_f1(preds):
    from metric import VERTICALS, f1_from
    thr_grid = np.linspace(-8, 8, 161)
    res = {}
    for v in VERTICALS:
        rows = [p for p in preds if p['vertical'] == v]
        best = (-1, 0)
        for t in thr_grid:
            c = pp = tt = 0
            for p in rows:
                pred = p['cands'][0][1] if p['cands'] and p['cands'][0][0] > t else 'NONE'
                pp += pred != 'NONE'
                tt += p['target'] != 'NONE'
                c += pred != 'NONE' and pred == p['target']
            f = 2 * c / (pp + tt) if pp + tt else 0
            if f > best[0]:
                best = (f, float(t))
        res[v] = best
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='deepvk/RuModernBERT-base')
    ap.add_argument('--train', nargs='+', default=['data/train.csv'])
    ap.add_argument('--eval', default='data/val.csv')
    ap.add_argument('--predict', nargs='*', default=['data/val.csv', 'data/test.csv'])
    ap.add_argument('--out', default='runs/span')
    ap.add_argument('--max_len', type=int, default=1024)
    ap.add_argument('--epochs', type=float, default=3)
    ap.add_argument('--lr', type=float, default=3e-5)
    ap.add_argument('--head_lr', type=float, default=1e-3)
    ap.add_argument('--bs', type=int, default=16)
    ap.add_argument('--grad_accum', type=int, default=1)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = 'cuda'
    tok = AutoTokenizer.from_pretrained(a.model)
    pad_id = tok.pad_token_id
    import pandas as pd
    tr = pd.concat([read(p) for p in a.train], ignore_index=True)
    if a.limit:
        tr = tr.sample(a.limit, random_state=0)
    tr_items = encode(tok, tr, a.max_len)
    lost = sum(1 for it in tr_items if it['target'] != 'NONE' and not it['starts'])
    print(f'train {len(tr_items)} positives without aligned span: {lost}', flush=True)
    tr_items = [it for it in tr_items if it['target'] == 'NONE' or it['starts']]
    ev = read(a.eval)
    if a.limit:
        ev = ev.sample(min(a.limit, len(ev)), random_state=0)
    ev_items = encode(tok, ev, a.max_len)

    model = SpanModel(a.model).to(device)
    params = [
        dict(params=model.enc.parameters(), lr=a.lr),
        dict(params=model.head.parameters(), lr=a.head_lr),
    ]
    opt = torch.optim.AdamW(params, weight_decay=0.01)
    steps = math.ceil(len(tr_items) / a.bs / a.grad_accum * a.epochs)
    sch = get_cosine_schedule_with_warmup(opt, int(0.06 * steps), steps)
    scaler = torch.amp.GradScaler()

    def batches():
        idx = np.random.permutation(len(tr_items))
        chunks = [idx[i:i + a.bs * 50] for i in range(0, len(idx), a.bs * 50)]
        for ch in chunks:
            ch = sorted(ch, key=lambda i: len(tr_items[i]['ids']))
            bl = [ch[i:i + a.bs] for i in range(0, len(ch), a.bs)]
            random.shuffle(bl)
            yield from bl

    step = 0
    ep = 0
    log = []
    while step < steps:
        model.train()
        for k, bidx in enumerate(batches()):
            b = collate([tr_items[i] for i in bidx], pad_id)
            b = {x: y.to(device) for x, y in b.items()}
            with torch.autocast('cuda', dtype=torch.float16):
                s, e = model(b['ids'], b['att'], b['valid'])
            loss = (marginal_nll(s, b['st']) + marginal_nll(e, b['en'])) / 2 / a.grad_accum
            scaler.scale(loss).backward()
            if (k + 1) % a.grad_accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
                sch.step()
                step += 1
                if step % 100 == 0:
                    print(f'step {step}/{steps} loss {loss.item() * a.grad_accum:.4f}', flush=True)
                if step >= steps:
                    break
        ep += 1
        preds = predict(model, ev_items, a.bs * 2, pad_id, device)
        f1 = best_f1(preds)
        macro = float(np.mean([v[0] for v in f1.values()]))
        print(f'epoch {ep} eval oracle-thr macro {macro:.4f}', {k: round(v[0], 4) for k, v in f1.items()}, flush=True)
        log.append(dict(epoch=ep, macro=macro, per=f1))
    json.dump(log, open(out / 'log.json', 'w'), indent=1)
    for p in a.predict:
        df = read(p)
        items = encode(tok, df, a.max_len)
        preds = predict(model, items, a.bs * 2, pad_id, device)
        with open(out / f'{Path(p).stem}.jsonl', 'w', encoding='utf-8') as f:
            for r in preds:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
    if os.environ.get('SAVE_MODEL'):
        torch.save(model.state_dict(), out / 'model.pt')


if __name__ == '__main__':
    main()
