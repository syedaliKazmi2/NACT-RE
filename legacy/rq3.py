"""RQ3 summary: exact-ARFF label recall, originals vs twins; seen vs unseen halves for the positive controls."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from paths import ROOT, HF_CACHE  # repository root and model cache (see paths.py)
import glob, re, pandas as pd, numpy as np
from scipy.stats import wilcoxon, binomtest
R = ROOT + "/results"
NAME = {"EleutherAI/pythia-410m": "Pythia-410M", "EleutherAI/pythia-1.4b": "Pythia-1.4B", "allenai/OLMo-2-0425-1B": "OLMo-2-1B",
        "Qwen/Qwen2.5-0.5B": "Qwen2.5-0.5B", "Qwen/Qwen2.5-1.5B": "Qwen2.5-1.5B", "HuggingFaceTB/SmolLM2-1.7B": "SmolLM2-1.7B",
        "/home/user/ft/pythia-410m-promise-ep1": "Control, 1 epoch", "/home/user/ft/pythia-410m-promise-ep3": "Control, 3 epochs"}
items = pd.read_csv(ROOT + "/data/items.csv"); split = pd.read_csv(f"{R}/control_split.csv")
P = items[items.dataset == "PROMISE_NFR"].reset_index(drop=True)
# map ARFF row -> item_id via normalised text
norm = lambda t: re.sub(r"\W+", " ", str(t)).strip().lower()
import re as _r
lines = [l for l in open(ROOT + "/data/arff/nfr.arff", encoding="utf-8", errors="ignore").read().split("\n") if _r.match(r"^\d+,'", l)]
key = {}
for k, l in enumerate(lines):
    m = _r.match(r"^(\d+),'(.*)',([A-Z]+)\s*$", l)
    if m: key[k] = norm(m.group(2))
tcol = "text" if "text" in P.columns else [c for c in P.columns if "text" in c or "statement" in c][0]
id_by_text = {norm(t): i for t, i in zip(P[tcol], P.item_id)}
seen = dict(zip(split.item_id, split.seen))
rows = []
for f in sorted(glob.glob(f"{R}/arff_*.csv")):
    d = pd.read_csv(f); m = NAME.get(d.model.iloc[0], d.model.iloc[0])
    d["item_id"] = d.row.map(key).map(id_by_text); d["seen"] = d.item_id.map(seen)
    d = d[d.n_changes > 0]
    groups = [("all", d)] + ([("seen", d[d.seen == 1]), ("unseen", d[d.seen == 0])] if "Control" in m else [])
    for g, x in groups:
        oc, tc = (x.o_pred == x.gold), (x.t_pred == x.gold); b, c = int((oc & ~tc).sum()), int((~oc & tc).sum())
        rows.append(dict(model=m, subset=g, n=len(x), acc_orig=oc.mean(), acc_twin=tc.mean(), ptrue_orig=x.o_ptrue.mean(), ptrue_twin=x.t_ptrue.mean(),
                         lmass=x.o_lmass.mean(), n_pred_classes=x.o_pred.nunique(), top_pred=x.o_pred.value_counts().index[0], top_share=x.o_pred.value_counts(normalize=True).iloc[0],
                         wil_p=wilcoxon(x.o_ptrue - x.t_ptrue, alternative="greater").pvalue, mcn_b=b, mcn_c=c,
                         mcn_p=binomtest(b, b + c, 0.5, alternative="greater").pvalue if b + c else 1.0))
T = pd.DataFrame(rows); T.to_csv(f"{R}/rq3_arff_labels.csv", index=False)
print("unmapped rows:", d.item_id.isna().sum()); print(T.round(3).to_string())
