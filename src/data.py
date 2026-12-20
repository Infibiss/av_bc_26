import json
import re

import pandas as pd

ROLE = {False: 'Покупатель: ', True: 'Продавец: '}
LEAD = re.compile(r'^(?:за|до|максимум)\s+', re.I)


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def render(payload, vertical):
    parts = [f'{vertical}\n']
    pos = len(parts[0])
    buyer = []
    for m in json.loads(payload):
        role = ROLE[bool(m['side'])]
        text = m['text']
        parts.append(role)
        pos += len(role)
        if not m['side']:
            buyer.append((pos, pos + len(text)))
        parts.append(text + '\n')
        pos += len(text) + 1
    return ''.join(parts), buyer


def occurrences(text, buyer, target):
    if target == 'NONE':
        return []
    out = []
    for m in re.finditer(re.escape(target), text):
        a, b = m.span()
        if not any(s <= a and b <= e for s, e in buyer):
            continue
        if target[0].isdigit() and a > 0 and text[a - 1].isdigit():
            continue
        if target[-1].isdigit() and b < len(text) and text[b].isdigit():
            continue
        out.append((a, b))
    return out


def clean(span):
    s = span.strip()
    s = LEAD.sub('', s)
    s = s.rstrip('?').strip()
    return s or 'NONE'

