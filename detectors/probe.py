"""Model-level contamination probes on original vs clean-twin requirements.
Per item & variant: mean token log-prob, Min-K% (k=20), Min-K%++ (k=20), zlib ratio,
teacher-forced top-1 accuracy on second half (suffix) tokens, and (PROMISE only)
ARFF-format label recall: argmax over the 12 class codes after "pid,'text',".
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from paths import ROOT, HF_CACHE  # repository root and model cache (see paths.py)
import sys, zlib, json, time, math, torch, numpy as np, pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM
torch.set_num_threads(4); torch.manual_seed(0)
MODEL, OUT = sys.argv[1], sys.argv[2]
BS = int(sys.argv[3]) if len(sys.argv) > 3 else 16
LABELS = ['F','A','L','LF','MN','O','PE','SC','SE','US','FT','PO']
ARFF_HEAD = ("@relation 'NFR'\n\n@attribute ProjectID {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}\n"
             "@attribute RequirementText string\n@attribute class {F,A,L,LF,MN,O,PE,SC,SE,US,FT,PO}\n\n@data\n")
tok = AutoTokenizer.from_pretrained(MODEL, cache_dir=HF_CACHE)
model = AutoModelForCausalLM.from_pretrained(MODEL, cache_dir=HF_CACHE, torch_dtype=torch.bfloat16).eval()
start_id = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
items = pd.read_csv(ROOT + "/data/items_sel.csv")
if len(sys.argv) > 4: items = items.head(int(sys.argv[4]))

def batch_logits(seqs):
    L = max(map(len, seqs))
    ids = torch.full((len(seqs), L), pad_id); att = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs): ids[i, :len(s)] = torch.tensor(s); att[i, :len(s)] = 1
    with torch.no_grad(): return model(input_ids=ids, attention_mask=att).logits.float()

def text_stats(texts):
    seqs = [[start_id] + tok(t, add_special_tokens=False)["input_ids"][:254] for t in texts]
    res = []
    for b in range(0, len(seqs), BS):
        chunk = seqs[b:b+BS]; lg = batch_logits(chunk)
        for i, s in enumerate(chunk):
            n = len(s) - 1
            lp_all = torch.log_softmax(lg[i, :n], -1)
            tgt = torch.tensor(s[1:])
            lp = lp_all.gather(1, tgt[:, None]).squeeze(1)
            probs = lp_all.exp()
            mu = (probs * lp_all).sum(-1); var = (probs * lp_all.pow(2)).sum(-1) - mu.pow(2)
            zpp = (lp - mu) / var.clamp_min(1e-6).sqrt()
            k = max(1, int(0.2 * n))
            top1 = (lp_all.argmax(-1) == tgt).float()
            half = n // 2
            t = texts[b + i]
            res.append(dict(n_tok=n, mean_lp=lp.mean().item(), mink=lp.sort().values[:k].mean().item(),
                            minkpp=zpp.sort().values[:k].mean().item(),
                            zlib=(-lp.sum().item()) / len(zlib.compress(t.encode())),
                            suffix_top1=top1[half:].mean().item(), suffix_lp=lp[half:].mean().item()))
    return res

lab_ids = [tok(l, add_special_tokens=False)["input_ids"][0] for l in LABELS]
def label_probe(rows, col):
    out = []
    head = tok(ARFF_HEAD, add_special_tokens=False)["input_ids"]
    seqs = [[start_id] + head + tok(f"{r.doc[1:]},'{getattr(r, col)}',", add_special_tokens=False)["input_ids"][:254] for r in rows]
    for b in range(0, len(seqs), BS):
        chunk = seqs[b:b+BS]; lg = batch_logits(chunk)
        for i, s in enumerate(chunk):
            lp = torch.log_softmax(lg[i, len(s) - 1], -1)[lab_ids]
            pr = torch.softmax(lp, -1)
            out.append(dict(pred=LABELS[int(lp.argmax())], p_true=None, probs=pr.tolist()))
    return out

t0 = time.time()
recs = []
o = text_stats(items.text.tolist()); tw = text_stats(items.twin.tolist())
for r, a, c in zip(items.itertuples(), o, tw):
    recs.append(dict(model=MODEL, item_id=r.item_id, dataset=r.dataset, n_changes=r.n_changes,
                     **{f"o_{k}": v for k, v in a.items()}, **{f"t_{k}": v for k, v in c.items()}))
print("text probes", round(time.time() - t0), "s", flush=True)
pro = [r for r in items.itertuples() if r.dataset == "PROMISE_NFR"]
if pro:
    lo, lt = label_probe(pro, "text"), label_probe(pro, "twin")
    m = {r.item_id: (r.label, a, c) for r, a, c in zip(pro, lo, lt)}
    for rec in recs:
        if rec["item_id"] in m:
            lab, a, c = m[rec["item_id"]]; li = LABELS.index(lab)
            rec.update(gold=lab, o_pred=a["pred"], t_pred=c["pred"], o_ptrue=a["probs"][li], t_ptrue=c["probs"][li])
pd.DataFrame(recs).to_csv(OUT, index=False)
print("done", MODEL, round(time.time() - t0), "s", flush=True)
