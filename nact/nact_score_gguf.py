"""NACT step 2 for 4-bit GGUF models (llama.cpp, CPU). Usage: nact_score_gguf.py MODEL.gguf NAME OUT"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from paths import ROOT, HF_CACHE  # repository root and model cache (see paths.py)
import sys, numpy as np, pandas as pd
from llama_cpp import Llama
GG, NAME, OUT = sys.argv[1:4]
FRAC = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0   # random share of kept items per set (seed 0), for the 7B models on CPU
llm = Llama(model_path=GG, n_ctx=512, n_threads=4, n_batch=512, logits_all=True, verbose=False, use_mmap=False)
bos = llm.token_bos() if llm.token_bos() >= 0 else llm.token_eos()
def lp(text):
    s = [bos] + llm.tokenize(text.encode("utf-8"), add_bos=False, special=False)[:254]; n = len(s) - 1
    llm.reset(); llm.eval(s); x = np.array(llm.scores[:n], dtype=np.float64); x = x - x.max(-1, keepdims=True)
    l = x - np.log(np.exp(x).sum(-1, keepdims=True)); return l[np.arange(n), s[1:]].sum(), n
it = pd.read_csv(ROOT + "/data/nact_items.csv"); it = it[it.kept]; rec = []
if FRAC < 1: it = it.loc[sorted(np.concatenate([g.sample(frac=FRAC, random_state=0).index.values for _, g in it.groupby("set")]))]
for i, r in enumerate(it.itertuples()):
    a, na = lp(r.text); b, nb = lp(r.adv_twin); rec.append(dict(uid=r.uid, set=r.set, group=r.group, lp_o=a, n_o=na, lp_t=b, n_t=nb))
    if i % 200 == 0: print(i, flush=True)
pd.DataFrame(rec).assign(model=NAME).to_csv(OUT, index=False); print("done", NAME)
