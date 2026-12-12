"""Deterministic, label-preserving surface perturbation ('clean twin') for each item.
Changes: domain-neutral synonym swaps, numeric value perturbation, modal rephrasing."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from paths import ROOT, HF_CACHE  # repository root and model cache (see paths.py)
import re, random, pandas as pd
random.seed(13)
SYN = {  # only POS-preserving, unambiguous swaps (nouns/modals/adverbs)
 "shall":"must","must":"shall","system":"software","software":"system","product":"application","application":"product",
 "applications":"products","products":"applications","systems":"software systems",
 "customer":"client","customers":"clients","administrator":"admin","administrators":"admins","database":"data store",
 "databases":"data stores","seconds":"secs","minutes":"mins","approximately":"roughly","quickly":"rapidly",
 "data":"information","information":"data","ensure":"guarantee","ensures":"guarantees","provide":"offer","provides":"offers",
 "allow":"enable","allows":"enables","maximum":"max","minimum":"min","easy":"simple",
 "screen":"page","screens":"pages","delete":"remove","deletes":"removes","modify":"change","modifies":"changes",
 "create":"generate","creates":"generates","employee":"staff member","employees":"staff members","each":"every",
}
PAT = re.compile(r"\b(" + "|".join(sorted(map(re.escape, SYN), key=len, reverse=True)) + r")\b", re.I)
def case(src, tgt): return tgt[:1].upper() + tgt[1:] if src[:1].isupper() else tgt
def perturb_num(m):
    s = m.group(0); v = float(s)
    if v in (0, 1): return s
    nv = v * random.choice([0.75, 1.25, 1.5, 0.5])
    return str(int(round(nv))) if "." not in s else f"{nv:.{len(s.split('.')[1])}f}"
def twin(t):
    changes = 0
    def sub(m):
        nonlocal changes; changes += 1; return case(m.group(0), SYN[m.group(0).lower()])
    out = PAT.sub(sub, t)
    out2 = re.sub(r"(?<![\w.])\d+(\.\d+)?(?![\w.])", perturb_num, out)
    if out2 != out: changes += 1
    return out2, changes
items = pd.read_csv(ROOT + "/data/items.csv")
pro = items[items.dataset == "PROMISE_NFR"]
pure = items[items.dataset == "PURE"].groupby("doc", group_keys=False).apply(lambda g: g.sample(min(len(g), max(1, round(600 * len(g) / 1941))), random_state=42))
sel = pd.concat([pro, pure]).reset_index(drop=True)
tw = sel.text.apply(twin); sel["twin"] = [a for a, _ in tw]; sel["n_changes"] = [b for _, b in tw]
sel.to_csv(ROOT + "/data/items_sel.csv", index=False)
print(sel.groupby("dataset").size(), sel.n_changes.describe(), sep="\n")
for r in sel.sample(6, random_state=1).itertuples(): print("O:", r.text, "\nT:", r.twin, "\n")
