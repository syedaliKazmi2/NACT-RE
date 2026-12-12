"""Re-score the twin side of changed items for a GGUF model (see patch_twins.py). Usage: patch_gguf.py <gguf> <probe.csv>"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from paths import ROOT, HF_CACHE  # repository root and model cache (see paths.py)
import sys, zlib, numpy as np, pandas as pd
from llama_cpp import Llama
GG, PF = sys.argv[1:3]
llm = Llama(model_path=GG, n_ctx=512, n_threads=4, n_batch=512, logits_all=True, verbose=False, use_mmap=False)
bos = llm.token_bos() if llm.token_bos() >= 0 else llm.token_eos(); tokz = lambda t: llm.tokenize(t.encode("utf-8"), add_bos=False, special=False)
def logsm(x): x = x - x.max(-1, keepdims=True); return x - np.log(np.exp(x).sum(-1, keepdims=True))
def stats(text):
    s = [bos] + tokz(text)[:254]; n = len(s) - 1; llm.reset(); llm.eval(s)
    lp_all = logsm(np.array(llm.scores[:n], dtype=np.float64)); tgt = np.array(s[1:]); lp = lp_all[np.arange(n), tgt]; p = np.exp(lp_all)
    mu = (p * lp_all).sum(-1); var = (p * lp_all ** 2).sum(-1) - mu ** 2; zpp = (lp - mu) / np.sqrt(np.clip(var, 1e-6, None)); k = max(1, int(0.2 * n)); half = n // 2
    top1 = (lp_all.argmax(-1) == tgt).astype(float)
    return dict(n_tok=n, mean_lp=lp.mean(), mink=np.sort(lp)[:k].mean(), minkpp=np.sort(zpp)[:k].mean(), zlib=(-lp.sum()) / len(zlib.compress(text.encode())), suffix_top1=top1[half:].mean(), suffix_lp=lp[half:].mean())
items = pd.read_csv(ROOT + "/data/items_sel.csv").set_index("item_id"); d = pd.read_csv(PF); ch = set(pd.read_csv(ROOT + "/results/retwin_changed_ids.csv").iloc[:, 0])
for i in d.index[d.item_id.isin(ch)]:
    iid = d.at[i, "item_id"]
    for k, v in stats(items.loc[iid, "twin"]).items(): d.at[i, f"t_{k}"] = v
    d.at[i, "n_changes"] = items.loc[iid, "n_changes"]
d.to_csv(PF, index=False); print("patched gguf", PF)
