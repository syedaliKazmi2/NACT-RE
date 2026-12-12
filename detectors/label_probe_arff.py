"""RQ3 v2: label recall with the EXACT nfr.arff header (lines 1-49, incl. license comment) and the exact raw
data lines (original spacing). Header KV-cache is computed once and reused. Twin = same rule-based perturbation
applied to the raw text. Also a 'shuffled-context' control is not needed: twins carry the same label."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from paths import ROOT, HF_CACHE  # repository root and model cache (see paths.py)
import sys, re, copy, torch, pandas as pd, numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM, DynamicCache
sys.path.insert(0, ROOT + "/analysis")
torch.set_num_threads(4)
MODEL, OUT = sys.argv[1], sys.argv[2]
LABELS = ['F','A','L','LF','MN','O','PE','SC','SE','US','FT','PO']
lines = open(ROOT + "/data/arff/nfr.arff", encoding="utf-8", errors="ignore").read().split("\n")
di = next(i for i, l in enumerate(lines) if l.strip().upper() == "@DATA")
header = "\n".join(lines[:di + 1]) + "\n"
data = [l for l in lines[di + 1:] if re.match(r"^\d+,'", l)]
src = open(ROOT + "/preprocessing/make_twins.py").read()
ns = {}; exec(src.split("items = pd.read_csv")[0], ns)   # reuse twin() from make_twins without running main
twin = ns["twin"]
tok = AutoTokenizer.from_pretrained(MODEL, cache_dir=HF_CACHE)
model = AutoModelForCausalLM.from_pretrained(MODEL, cache_dir=HF_CACHE, torch_dtype=torch.bfloat16).eval()
start = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
hid = [start] + tok(header, add_special_tokens=False)["input_ids"]
with torch.no_grad(): base = model(input_ids=torch.tensor([hid]), use_cache=True).past_key_values
lab_ids = [tok(l, add_special_tokens=False)["input_ids"][0] for l in LABELS]
recs = []
for k, l in enumerate(data):
    m = re.match(r"^(\d+),'(.*)',([A-Z]+)\s*$", l)
    if not m: continue
    pid, text, gold = m.groups()
    tw, nch = twin(text)
    r = dict(row=k, pid=pid, gold=gold, n_changes=nch)
    for tag, t in [("o", text), ("t", tw)]:
        ids = tok(f"{pid},'{t}',", add_special_tokens=False)["input_ids"]
        with torch.no_grad():
            lg = model(input_ids=torch.tensor([ids]), past_key_values=base, use_cache=True).logits[0, -1].float()
        base.crop(-len(ids))  # roll the shared header cache back instead of copying it
        lp = torch.log_softmax(lg, -1)[lab_ids]; pr = torch.softmax(lp, -1)
        r[f"{tag}_pred"] = LABELS[int(lp.argmax())]; r[f"{tag}_ptrue"] = pr[LABELS.index(gold)].item()
        r[f"{tag}_lmass"] = torch.log_softmax(lg, -1)[lab_ids].exp().sum().item()
    recs.append(r)
    if k % 100 == 0: print(k, flush=True)
pd.DataFrame(recs).assign(model=MODEL).to_csv(OUT, index=False)
print("done", MODEL)
