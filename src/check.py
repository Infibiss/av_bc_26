import sys

import pandas as pd

sub = pd.read_csv(sys.argv[1], dtype=str, keep_default_na=False)
test = pd.read_csv(sys.argv[2] if len(sys.argv) > 2 else 'data/test.csv', dtype=str, keep_default_na=False)
assert list(sub.columns) == ['chat_id', 'target_price'], sub.columns
assert len(sub) == len(test) and set(sub.chat_id) == set(test.chat_id) and sub.chat_id.is_unique
assert (sub.target_price.str.strip() != '').all()
assert not sub.target_price.str.lower().eq('none').any() or sub.target_price[sub.target_price.str.lower() == 'none'].eq('NONE').all()
print('ok', len(sub), 'prices:', (sub.target_price != 'NONE').sum())
print(sub.merge(test, on='chat_id').assign(p=lambda d: d.target_price != 'NONE').groupby('vertical').p.mean().round(3).to_dict())
