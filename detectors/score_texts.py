"""Mean token log-likelihood of arbitrary texts under a model (used for neighbourhood texts).
Usage: score_texts.py <model> <in.csv with item_id,k,text> <out.csv> [dataset filter]"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from paths import ROOT, HF_CACHE  # repository root and model cache (see paths.py)
import sys, torch, pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM
torch.set_num_threads(4)
M, INP, OUT = sys.argv[1:4]; d = pd.read_csv(INP)
if len(sys.argv) > 4: d = d[d.dataset == sys.argv[4]]
tok = AutoTokenizer.from_pretrained(M, cache_dir=HF_CACHE); model = AutoModelForCausalLM.from_pretrained(M, cache_dir=HF_CACHE, torch_dtype=torch.bfloat16).eval()
st = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id; pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
seqs = [[st] + tok(t, add_special_tokens=False)["input_ids"][:254] for t in d.text]; out = []
order = sorted(range(len(seqs)), key=lambda i: len(seqs[i])); res = [None] * len(seqs)
for b in range(0, len(order), 16):
    idx = order[b:b + 16]; L = max(len(seqs[i]) for i in idx)
    ids = torch.full((len(idx), L), pad); att = torch.zeros((len(idx), L), dtype=torch.long)
    for j, i in enumerate(idx): ids[j, :len(seqs[i])] = torch.tensor(seqs[i]); att[j, :len(seqs[i])] = 1
    with torch.no_grad(): lg = model(input_ids=ids, attention_mask=att).logits.float()
    for j, i in enumerate(idx):
        n = len(seqs[i]) - 1; lp = torch.log_softmax(lg[j, :n], -1).gather(1, torch.tensor(seqs[i][1:])[:, None]).squeeze(1)
        res[i] = lp.mean().item()
d = d.assign(mean_lp=res, model=M); d.to_csv(OUT, index=False); print("done", M, len(d))
