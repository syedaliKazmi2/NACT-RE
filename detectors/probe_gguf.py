"""Same per-item statistics as probe.py, for 4-bit GGUF 7B models run with llama.cpp on CPU.
Usage: probe_gguf.py <model.gguf> <hf_name> <out.csv> [arff_out.csv]"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from paths import ROOT, HF_CACHE  # repository root and model cache (see paths.py)
import sys, re, zlib, time, numpy as np, pandas as pd
from llama_cpp import Llama
GG, NAME, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
ARFF_OUT = sys.argv[4] if len(sys.argv) > 4 else None
llm = Llama(model_path=GG, n_ctx=2048, n_threads=4, n_batch=512, logits_all=True, verbose=False, use_mmap=False)
bos = llm.token_bos() if llm.token_bos() >= 0 else llm.token_eos()
tokz = lambda t: llm.tokenize(t.encode("utf-8"), add_bos=False, special=False)
def logsm(x): x = x - x.max(-1, keepdims=True); return x - np.log(np.exp(x).sum(-1, keepdims=True))
def stats(text):
    s = [bos] + tokz(text)[:254]; n = len(s) - 1
    llm.reset(); llm.eval(s)
    lp_all = logsm(np.array(llm.scores[:n], dtype=np.float64)); tgt = np.array(s[1:])
    lp = lp_all[np.arange(n), tgt]; p = np.exp(lp_all)
    mu = (p * lp_all).sum(-1); var = (p * lp_all ** 2).sum(-1) - mu ** 2
    zpp = (lp - mu) / np.sqrt(np.clip(var, 1e-6, None)); k = max(1, int(0.2 * n)); half = n // 2
    top1 = (lp_all.argmax(-1) == tgt).astype(float)
    return dict(n_tok=n, mean_lp=lp.mean(), mink=np.sort(lp)[:k].mean(), minkpp=np.sort(zpp)[:k].mean(),
                zlib=(-lp.sum()) / len(zlib.compress(text.encode())), suffix_top1=top1[half:].mean(), suffix_lp=lp[half:].mean())
items = pd.read_csv(ROOT + "/data/items_sel.csv"); t0 = time.time(); recs = []
for i, r in enumerate(items.itertuples()):
    a, c = stats(r.text), stats(r.twin)
    recs.append(dict(model=NAME, item_id=r.item_id, dataset=r.dataset, n_changes=r.n_changes,
                     **{f"o_{k}": v for k, v in a.items()}, **{f"t_{k}": v for k, v in c.items()}))
    if i % 100 == 0: print(i, round(time.time() - t0), "s", flush=True)
pd.DataFrame(recs).to_csv(OUT, index=False); print("done text", NAME, round(time.time() - t0), flush=True)
if ARFF_OUT:   # exact-ARFF label probe, same protocol as label_probe_arff.py, header KV reused by truncating the cache
    LABELS = ['F','A','L','LF','MN','O','PE','SC','SE','US','FT','PO']
    lines = open(ROOT + "/data/arff/nfr.arff", encoding="utf-8", errors="ignore").read().split("\n")
    di = next(i for i, l in enumerate(lines) if l.strip().upper() == "@DATA")
    header = "\n".join(lines[:di + 1]) + "\n"; data = [l for l in lines[di + 1:] if re.match(r"^\d+,'", l)]
    ns = {}; exec(open(ROOT + "/preprocessing/make_twins.py").read().split("items = pd.read_csv")[0], ns); twin = ns["twin"]
    lab_ids = [tokz(l)[0] for l in LABELS]
    hid = [bos] + tokz(header); llm.reset(); llm.eval(hid); H = len(hid); out = []
    for k, l in enumerate(data):
        m = re.match(r"^(\d+),'(.*)',([A-Z]+)\s*$", l)
        if not m: continue
        pid, text, gold = m.groups(); tw, nch = twin(text); r = dict(row=k, pid=pid, gold=gold, n_changes=nch)
        for tag, t in [("o", text), ("t", tw)]:
            llm._ctx.kv_cache_seq_rm(-1, H, -1); llm.n_tokens = H
            ids = tokz(f"{pid},'{t}',"); llm.eval(ids)
            lg = logsm(np.array(llm.scores[H + len(ids) - 1], dtype=np.float64)[None])[0]
            lpl = lg[lab_ids]; pr = np.exp(lpl - lpl.max()); pr /= pr.sum()
            r[f"{tag}_pred"] = LABELS[int(lpl.argmax())]; r[f"{tag}_ptrue"] = pr[LABELS.index(gold)]; r[f"{tag}_lmass"] = np.exp(lpl).sum()
        out.append(r)
    pd.DataFrame(out).assign(model=NAME).to_csv(ARFF_OUT, index=False); print("done arff", NAME, flush=True)
