"""RQ3 v3 (review 3): every class code is scored as its FULL token sequence plus the line terminator
(sum of token log-probs), so multi-token codes and shared first tokens are handled. Per-label log-probs are saved.
RQ3 v2: label recall with the EXACT nfr.arff header (lines 1-49, incl. license comment) and the exact raw
data lines (original spacing). Header KV-cache is computed once and reused. Twin = same rule-based perturbation
applied to the raw text. Also a 'shuffled-context' control is not needed: twins carry the same label."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from paths import ROOT, HF_CACHE  # repository root and model cache (see paths.py)
import sys, re, copy, torch, pandas as pd, numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM, DynamicCache
sys.path.insert(0, ROOT + "/analysis")
torch.set_num_threads(4)
MODEL, OUT = sys.argv[1], sys.argv[2]
STEP = int(sys.argv[3]) if len(sys.argv) > 3 else 1   # score every STEP-th data line (subset check)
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
TERM = "\r\n" if "\r\n" in open(ROOT + "/data/arff/nfr.arff", encoding="utf-8", errors="ignore", newline="").read() else "\n"
lab_seq = {c: tok(c + TERM, add_special_tokens=False)["input_ids"] for c in LABELS}
recs = []
for k, l in enumerate(data):
    if k % STEP: continue
    m = re.match(r"^(\d+),'(.*)',([A-Z]+)\s*$", l)
    if not m: continue
    pid, text, gold = m.groups()
    tw, nch = twin(text)
    r = dict(row=k, pid=pid, gold=gold, n_changes=nch)
    for tag, t in [("o", text), ("t", tw)]:
        ids = tok(f"{pid},'{t}',", add_special_tokens=False)["input_ids"]
        L0 = len(hid)
        with torch.no_grad():
            lg = model(input_ids=torch.tensor([ids]), past_key_values=base, use_cache=True).logits[0, -1].float()
            first = torch.log_softmax(lg, -1)
            lps = []
            for c in LABELS:
                cid = lab_seq[c]
                s_ = first[cid[0]].item()
                if len(cid) > 1:
                    lo = model(input_ids=torch.tensor([cid[:-1]]), past_key_values=base, use_cache=True).logits[0].float()
                    lsm = torch.log_softmax(lo, -1)
                    s_ += sum(lsm[j, cid[j + 1]].item() for j in range(len(cid) - 1))
                    base.crop(-(len(cid) - 1))
                lps.append(s_)
        base.crop(-len(ids))
        lp = torch.tensor(lps); pr = torch.softmax(lp, -1)
        r[f"{tag}_pred"] = LABELS[int(lp.argmax())]; r[f"{tag}_ptrue"] = pr[LABELS.index(gold)].item()
        r[f"{tag}_lmass"] = lp.exp().sum().item()
        for c, v in zip(LABELS, lps): r[f"{tag}_lp_{c}"] = v
    recs.append(r)
    if k % 100 == 0: print(k, flush=True)
pd.DataFrame(recs).assign(model=MODEL).to_csv(OUT, index=False)
print("done", MODEL)
