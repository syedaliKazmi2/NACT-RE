"""Sensitivity of Min-K% and Min-K%++ to k on the positive controls (item-level AUROC). Usage: mink_k.py <model_dir> <split.csv> <out.csv>"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from paths import ROOT, HF_CACHE  # repository root and model cache (see paths.py)
import sys, torch, numpy as np, pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM
from sklearn.metrics import roc_auc_score
torch.set_num_threads(4); M, SP, OUT = sys.argv[1:4]
tok = AutoTokenizer.from_pretrained(M); model = AutoModelForCausalLM.from_pretrained(M, torch_dtype=torch.bfloat16).eval()
st = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
items = pd.read_csv(ROOT + "/data/items_sel.csv").set_index("item_id"); sp = pd.read_csv(SP).set_index("item_id")
ids = [i for i in sp.index if i in items.index and items.loc[i, "n_changes"] > 0]
K = [0.05, 0.1, 0.2, 0.3, 0.5, 1.0]; S = {("mink", k): [] for k in K} | {("minkpp", k): [] for k in K}
for i in ids:
    s = [st] + tok(items.loc[i, "text"], add_special_tokens=False)["input_ids"][:254]; n = len(s) - 1
    with torch.no_grad(): lg = model(input_ids=torch.tensor([s])).logits[0, :n].float()
    la = torch.log_softmax(lg, -1); tgt = torch.tensor(s[1:]); lp = la.gather(1, tgt[:, None]).squeeze(1); p = la.exp()
    mu = (p * la).sum(-1); var = (p * la.pow(2)).sum(-1) - mu.pow(2); z = (lp - mu) / var.clamp_min(1e-6).sqrt()
    for k in K:
        m = max(1, int(k * n)); S[("mink", k)].append(lp.sort().values[:m].mean().item()); S[("minkpp", k)].append(z.sort().values[:m].mean().item())
y = sp.loc[ids, "seen"].astype(int).values
pd.DataFrame([dict(model=M, score=a, k=k, auroc=roc_auc_score(y, v)) for (a, k), v in S.items()]).to_csv(OUT, index=False); print("done", M)
