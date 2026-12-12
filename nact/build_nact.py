"""NACT step 1: build naturalness-adverse twins for benchmark items and sibling requirements.
Candidates: every single synonym swap from the twin rule set (make_twins.SYN), every pair of swaps (items with
<= 8 swap sites), and the all-swaps variant; no numeric edits. Each candidate is scored with held-out SELECTOR
models (GPT-2 small and medium; never evaluated) by total string log-probability. The adverse twin is the
candidate whose minimum gain over the selectors is largest, and it is kept only if that gain is > 0, i.e. both
selectors find the twin MORE probable than the original. Output: data/nact_items.csv"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from paths import ROOT, HF_CACHE  # repository root and model cache (see paths.py)
import re, itertools, torch, pandas as pd, numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
torch.set_num_threads(2)
W = ROOT; ns = {}
exec(open(f"{W}/preprocessing/make_twins.py").read().split("items = pd.read_csv")[0], ns)
SYN, PAT, case = ns["SYN"], ns["PAT"], ns["case"]
norm = lambda s: re.sub(r"\W+", " ", str(s)).strip().lower()
# --- item pool
it = pd.read_csv(f"{W}/data/items_sel.csv")
bench = pd.DataFrame({"uid": it.item_id, "set": it.dataset, "group": it.doc, "text": it.text})
bench.loc[bench.set == "PROMISE_NFR", "group"] = bench.loc[bench.set == "PROMISE_NFR", "group"].astype(str)
known = set(map(norm, pd.read_csv(f"{W}/data/items.csv").text))
sib = []
for f in ["dronology", "leeds", "reqview", "wasp"]:
    d = pd.read_csv(f"{W}/data/siblings/{f}.csv")
    for k, t in enumerate(d.RequirementText.dropna()):
        sib.append(dict(uid=f"SIB-{f}-{k}", set="SIB_DALPIAZ", group=f, text=re.sub(r"\s+", " ", str(t)).strip().strip("'\"")))
ex = [l.rstrip("\r") for l in open(f"{W}/data/arff/PROMISE_exp.arff", errors="ignore").read().split("\n") if re.match(r"^\d+,'", l)]
for k, l in enumerate(ex):
    m = re.match(r"^(\d+),'(.*)',([A-Z]+)\s*$", l)
    if m and int(m.group(1)) > 15:
        sib.append(dict(uid=f"SIB-pexp-{k}", set="SIB_PEXP", group="pexp" + m.group(1), text=m.group(2).strip()))
sib = pd.DataFrame(sib); sib = sib[sib.text.str.split().str.len() >= 5]
sib = sib[~sib.text.map(norm).isin(known)].drop_duplicates("text")
pool = pd.concat([bench, sib], ignore_index=True)
# --- candidates
def candidates(t):
    sites = list(PAT.finditer(t)); out = {}
    def apply(idx):
        s, last = [], 0
        for j in sorted(idx):
            m = sites[j]; s.append(t[last:m.start()]); s.append(case(m.group(0), SYN[m.group(0).lower()])); last = m.end()
        s.append(t[last:]); return "".join(s)
    for j in range(len(sites)): out[apply([j])] = 1
    if len(sites) <= 8:
        for a, b in itertools.combinations(range(len(sites)), 2): out[apply([a, b])] = 2
    if len(sites) > 2: out[apply(range(len(sites)))] = len(sites)
    out.pop(t, None); return out
rows = []
for r in pool.itertuples():
    for c, n in candidates(r.text).items(): rows.append((r.uid, c, n))
cand = pd.DataFrame(rows, columns=["uid", "cand", "n_edits"])
print("items", len(pool), "with candidates", cand.uid.nunique(), "candidates", len(cand), flush=True)
# --- selector scoring: total log-prob of the string after a BOS/EOS token
def scorer(name):
    tok = AutoTokenizer.from_pretrained(name, cache_dir=HF_CACHE); m = AutoModelForCausalLM.from_pretrained(name, cache_dir=HF_CACHE).eval()
    bos = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    def f(texts, bs=32):
        res = []
        for i in range(0, len(texts), bs):
            enc = [[bos] + tok(t)["input_ids"][:254] for t in texts[i:i + bs]]; L = max(map(len, enc))
            ids = torch.tensor([e + [bos] * (L - len(e)) for e in enc]); att = torch.tensor([[1] * len(e) + [0] * (L - len(e)) for e in enc])
            with torch.no_grad(): lp = torch.log_softmax(m(input_ids=ids, attention_mask=att).logits[:, :-1].float(), -1)
            g = lp.gather(-1, ids[:, 1:, None])[..., 0] * att[:, 1:]
            res += g.sum(1).tolist()
        return res
    return f
texts = list(pool.text) + list(cand.cand)
for s in ["gpt2", "gpt2-medium"]:
    f = scorer(s); sc = f(texts)
    pool[s] = sc[:len(pool)]; cand[s] = sc[len(pool):]; print("scored", s, flush=True)
o = pool.set_index("uid")
for s in ["gpt2", "gpt2-medium"]: cand["gain_" + s] = cand[s].values - o.loc[cand.uid, s].values
cand["min_gain"] = cand[["gain_gpt2", "gain_gpt2-medium"]].min(1)
best = cand.sort_values("min_gain", ascending=False).drop_duplicates("uid").set_index("uid")
pool["adv_twin"] = pool.uid.map(best.cand); pool["adv_gain"] = pool.uid.map(best.min_gain); pool["adv_edits"] = pool.uid.map(best.n_edits)
pool["kept"] = pool.adv_gain > 0
pool.to_csv(f"{W}/data/nact_items.csv", index=False); cand.to_csv(f"{W}/results/nact_candidates.csv", index=False)
print(pool.groupby("set").agg(n=("uid", "size"), with_cand=("adv_twin", lambda x: x.notna().sum()), kept=("kept", "sum")))
