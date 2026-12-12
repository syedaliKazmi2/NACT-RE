"""Revision: twins were regenerated (numeric edits restricted to quantities; deterministic). Recompute the twin-side
statistics for changed items in an existing probe file, and the twin side of an existing ARFF label-probe file.
Usage: patch_twins.py <model> <probe.csv or -> [<arff.csv>]"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from paths import ROOT, HF_CACHE  # repository root and model cache (see paths.py)
import sys, re, zlib, torch, pandas as pd, numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM, DynamicCache
torch.set_num_threads(4)
M, PF = sys.argv[1], sys.argv[2]; AF = sys.argv[3] if len(sys.argv) > 3 else None
tok = AutoTokenizer.from_pretrained(M, cache_dir=HF_CACHE); model = AutoModelForCausalLM.from_pretrained(M, cache_dir=HF_CACHE, torch_dtype=torch.bfloat16).eval()
st = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
def stats(t):
    s = [st] + tok(t, add_special_tokens=False)["input_ids"][:254]; n = len(s) - 1
    with torch.no_grad(): lg = model(input_ids=torch.tensor([s])).logits[0, :n].float()
    lp_all = torch.log_softmax(lg, -1); tgt = torch.tensor(s[1:]); lp = lp_all.gather(1, tgt[:, None]).squeeze(1); p = lp_all.exp()
    mu = (p * lp_all).sum(-1); var = (p * lp_all.pow(2)).sum(-1) - mu.pow(2); zpp = (lp - mu) / var.clamp_min(1e-6).sqrt()
    k = max(1, int(0.2 * n)); half = n // 2; top1 = (lp_all.argmax(-1) == tgt).float()
    return dict(n_tok=n, mean_lp=lp.mean().item(), mink=lp.sort().values[:k].mean().item(), minkpp=zpp.sort().values[:k].mean().item(),
                zlib=(-lp.sum().item()) / len(zlib.compress(t.encode())), suffix_top1=top1[half:].mean().item(), suffix_lp=lp[half:].mean().item())
items = pd.read_csv(ROOT + "/data/items_sel.csv").set_index("item_id")
if PF != "-":
    d = pd.read_csv(PF); ch = set(pd.read_csv(ROOT + "/results/retwin_changed_ids.csv").iloc[:, 0])
    for i in d.index[d.item_id.isin(ch)]:
        iid = d.at[i, "item_id"]; r = stats(items.loc[iid, "twin"])
        for k, v in r.items(): d.at[i, f"t_{k}"] = v
        d.at[i, "n_changes"] = items.loc[iid, "n_changes"]
    d.to_csv(PF, index=False); print("patched text", M, int(d.item_id.isin(ch).sum()))
if AF:
    LABELS = ['F','A','L','LF','MN','O','PE','SC','SE','US','FT','PO']
    lines = open(ROOT + "/data/arff/nfr.arff", encoding="utf-8", errors="ignore").read().split("\n")
    di = next(i for i, l in enumerate(lines) if l.strip().upper() == "@DATA"); header = "\n".join(lines[:di + 1]) + "\n"
    data = [l for l in lines[di + 1:] if re.match(r"^\d+,'", l)]
    ns = {}; exec(open(ROOT + "/preprocessing/make_twins.py").read().split("items = pd.read_csv")[0], ns); twin = ns["twin"]
    hid = [st] + tok(header, add_special_tokens=False)["input_ids"]
    with torch.no_grad(): base = model(input_ids=torch.tensor([hid]), use_cache=True).past_key_values
    lab_ids = [tok(l, add_special_tokens=False)["input_ids"][0] for l in LABELS]
    a = pd.read_csv(AF).set_index("row")
    for k, l in enumerate(data):
        m = re.match(r"^(\d+),'(.*)',([A-Z]+)\s*$", l)
        if not m or k not in a.index: continue
        pid, text, gold = m.groups(); tw, nch = twin(text)
        ids = tok(f"{pid},'{tw}',", add_special_tokens=False)["input_ids"]
        with torch.no_grad(): lg = model(input_ids=torch.tensor([ids]), past_key_values=base, use_cache=True).logits[0, -1].float()
        base.crop(-len(ids)); lp = torch.log_softmax(lg, -1)[lab_ids]; pr = torch.softmax(lp, -1)
        a.at[k, "t_pred"] = LABELS[int(lp.argmax())]; a.at[k, "t_ptrue"] = pr[LABELS.index(gold)].item(); a.at[k, "t_lmass"] = torch.log_softmax(lg, -1)[lab_ids].exp().sum().item(); a.at[k, "n_changes"] = nch
    a.reset_index().to_csv(AF, index=False); print("patched arff", M)
