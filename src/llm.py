import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd

from data import read, render

HEAD = 'Найди максимальную цену, которую покупатель сам предложил или назвал приемлемой. Верни её дословно или NONE.\n'


def prompt(payload, vertical, tok, max_chars):
    text, _ = render(payload, vertical)
    if len(text) > max_chars:
        text = text[:max_chars]
    msgs = [dict(role='user', content=HEAD + text)]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='unsloth/Qwen3-14B')
    ap.add_argument('--train', nargs='+', default=['data/train.csv'])
    ap.add_argument('--predict', nargs='*', default=['data/val.csv', 'data/test.csv'])
    ap.add_argument('--out', default='runs/llm')
    ap.add_argument('--max_chars', type=int, default=3000)
    ap.add_argument('--max_len', type=int, default=2048)
    ap.add_argument('--epochs', type=float, default=1)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--rank', type=int, default=16)
    ap.add_argument('--bs', type=int, default=1)
    ap.add_argument('--grad_accum', type=int, default=16)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--infer_bs', type=int, default=8)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--lora')
    ap.add_argument('--token_budget', type=int, default=3000)
    a = ap.parse_args()

    from unsloth import FastLanguageModel
    import torch
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    random.seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.lora:
        model, tok = FastLanguageModel.from_pretrained(a.lora, max_seq_length=a.max_len, load_in_4bit=True)
    else:
        model, tok = train(a, out, FastLanguageModel, torch, Dataset, SFTConfig, SFTTrainer)
    infer(a, out, model, tok, FastLanguageModel, torch)


def train(a, out, FastLanguageModel, torch, Dataset, SFTConfig, SFTTrainer):
    model, tok = FastLanguageModel.from_pretrained(a.model, max_seq_length=a.max_len, load_in_4bit=True)
    model = FastLanguageModel.get_peft_model(
        model, r=a.rank, lora_alpha=a.rank, lora_dropout=0,
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
        use_gradient_checkpointing='unsloth', random_state=a.seed)

    tr = pd.concat([read(p) for p in a.train], ignore_index=True)
    if a.limit:
        tr = tr.sample(a.limit, random_state=0)
    eos = tok.eos_token
    rows = [dict(prompt=prompt(r.payload, r.vertical, tok, a.max_chars), completion=r.target + eos)
            for r in tr.itertuples()]
    ds = Dataset.from_list(rows).shuffle(seed=a.seed)
    cfg = SFTConfig(
        output_dir=str(out / 'ckpt'), per_device_train_batch_size=a.bs, gradient_accumulation_steps=a.grad_accum,
        num_train_epochs=a.epochs, learning_rate=a.lr, lr_scheduler_type='cosine', warmup_ratio=0.03,
        logging_steps=50, save_strategy='no', report_to='none', seed=a.seed, max_length=a.max_len,
        fp16=not torch.cuda.is_bf16_supported(), bf16=torch.cuda.is_bf16_supported(),
        completion_only_loss=True, dataset_num_proc=2, optim='adamw_8bit', weight_decay=0.0)
    trainer = SFTTrainer(model=model, processing_class=tok, train_dataset=ds, args=cfg)
    trainer.train()
    model.save_pretrained(str(out / 'lora'))
    tok.save_pretrained(str(out / 'lora'))
    return model, tok


def generate(model, tok, torch, prompts, none_id):
    enc = tok(prompts, return_tensors='pt', padding=True, add_special_tokens=False).to('cuda')
    try:
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=24, do_sample=False, output_scores=True,
                               return_dict_in_generate=True, pad_token_id=tok.pad_token_id)
    except torch.OutOfMemoryError:
        del enc
        torch.cuda.empty_cache()
        if len(prompts) == 1:
            raise
        h = len(prompts) // 2
        return generate(model, tok, torch, prompts[:h], none_id) + generate(model, tok, torch, prompts[h:], none_id)
    first = torch.log_softmax(g.scores[0].float(), -1)
    seqs = g.sequences[:, enc['input_ids'].shape[1]:]
    out = [(tok.decode(seqs[j], skip_special_tokens=True).strip(), math.exp(float(first[j, none_id])))
           for j in range(len(prompts))]
    del g, enc
    torch.cuda.empty_cache()
    return out


def infer(a, out, model, tok, FastLanguageModel, torch):
    FastLanguageModel.for_inference(model)
    tok.padding_side = 'left'
    none_id = tok('NONE', add_special_tokens=False)['input_ids'][0]
    for p in a.predict:
        df = read(p)
        prompts = [prompt(r.payload, r.vertical, tok, a.max_chars) for r in df.itertuples()]
        lens = [len(tok(x, add_special_tokens=False)['input_ids']) for x in prompts]
        order = list(np.argsort(lens))
        res = [None] * len(prompts)
        k = 0
        while k < len(order):
            bs = 1
            while k + bs < len(order) and bs < a.infer_bs and lens[order[k + bs]] * (bs + 1) <= a.token_budget:
                bs += 1
            idx = order[k:k + bs]
            for i, (text, p_none) in zip(idx, generate(model, tok, torch, [prompts[i] for i in idx], none_id)):
                res[i] = dict(chat_id=df.chat_id.iloc[i], vertical=df.vertical.iloc[i],
                              target=df.target.iloc[i] if 'target' in df else 'NONE', gen=text, p_none=p_none)
            k += bs
            print(f'{p} {k}/{len(order)}', flush=True)
        with open(out / f'{Path(p).stem}.jsonl', 'w', encoding='utf-8') as f:
            for r in res:
                f.write(json.dumps(r, ensure_ascii=False) + chr(10))


if __name__ == '__main__':
    main()
