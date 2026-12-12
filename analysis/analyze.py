import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from paths import ROOT, HF_CACHE  # repository root and model cache (see paths.py)
import glob, json, os, numpy as np, pandas as pd
from scipy.stats import wilcoxon, binomtest
from sklearn.metrics import roc_auc_score, f1_score
R = ROOT + "/results"
SHORT = {"EleutherAI/pythia-410m":"Pythia-410M","EleutherAI/pythia-1.4b":"Pythia-1.4B","allenai/OLMo-2-0425-1B":"OLMo-2-1B",
         "Qwen/Qwen2.5-0.5B":"Qwen2.5-0.5B","Qwen/Qwen2.5-1.5B":"Qwen2.5-1.5B","Qwen/Qwen2.5-3B":"Qwen2.5-3B","HuggingFaceTB/SmolLM2-1.7B":"SmolLM2-1.7B","/home/user/ft/pythia-410m-promise-ep1":"Pythia-410M+PROMISE (1 ep)","/home/user/ft/pythia-410m-promise-ep3":"Pythia-410M+PROMISE (3 ep)"}
CORPUS_OF = {"Pythia-410M":"v4_piletrain_llama","Pythia-1.4B":"v4_piletrain_llama","OLMo-2-1B":"v4_olmo-mix-1124_llama"}
out = {}
# ---------- RQ1 corpus membership ----------
c = pd.read_json(f"{R}/corpus_counts.jsonl", lines=True)
c["ds"] = np.where(c.item_id.str.startswith("PROMISE"), "PROMISE NFR", "PURE")
c["full_hit"] = c["full"].fillna(0) > 0
c["any_hit"] = (c[["full","head","tail"]].fillna(0) > 0).any(axis=1)
rq1 = c.groupby(["ds","index"]).agg(n=("item_id","size"), full=("full_hit","sum"), any=("any_hit","sum"))
rq1["full_pct"] = 100*rq1.full/rq1.n; rq1["any_pct"] = 100*rq1["any"]/rq1.n
rq1.to_csv(f"{R}/rq1_corpus.csv"); print(rq1.round(2).to_string())
anyc = c.groupby(["item_id","ds"]).any_hit.any().reset_index()
print("items in ANY corpus:", anyc.groupby("ds").any_hit.agg(["sum","mean"]).to_string())
hits = c.pivot_table(index="item_id", columns="index", values="any_hit", aggfunc="max")
# ---------- RQ2 perturbation gap ----------
rows, gt_rows, lab_rows = [], [], []
for f in sorted(glob.glob(f"{R}/probe_*.csv")):
    if os.path.getsize(f) == 0: continue
    d = pd.read_csv(f); m = SHORT.get(d.model[0], d.model[0])
    d = d[d.n_changes >= 1]
    for ds, g in d.groupby("dataset"):
        for met, sign in [("mean_lp",1),("mink",1),("minkpp",1),("suffix_top1",1),("zlib",-1)]:
            diff = sign*(g[f"o_{met}"] - g[f"t_{met}"])
            st = wilcoxon(diff)
            rb = (np.sum(diff > 0) - np.sum(diff < 0)) / max(1, np.sum(diff != 0))
            rows.append(dict(model=m, dataset=ds, metric=met, n=len(g), mean_gap=diff.mean(), median_gap=diff.median(),
                             frac_orig_preferred=(diff > 0).mean(), rank_biserial=rb, p=st.pvalue))
    # ground-truth AUROC for open-data models
    if m in CORPUS_OF:
        g = d.merge(hits[[CORPUS_OF[m]]].rename(columns={CORPUS_OF[m]:"member"}), left_on="item_id", right_index=True)
        y = g.member.astype(int)
        if 0 < y.sum() < len(y):
            for met in ["mean_lp","mink","minkpp","suffix_top1"]:
                gt_rows.append(dict(model=m, metric=met, n_member=int(y.sum()), n=len(y),
                                    auroc_raw=roc_auc_score(y, g[f"o_{met}"]),
                                    auroc_gap=roc_auc_score(y, g[f"o_{met}"] - g[f"t_{met}"])))
    # ---------- RQ3 ARFF label recall ----------
    p = pd.read_csv(f); p = p[p.dataset == "PROMISE_NFR"].dropna(subset=["gold"])
    if len(p):
        oc, tc = p.o_pred == p.gold, p.t_pred == p.gold
        b, cc = int((oc & ~tc).sum()), int((~oc & tc).sum())
        mc = binomtest(b, b+cc, 0.5).pvalue if b+cc else 1.0
        lab_rows.append(dict(model=m, n=len(p), acc_orig=oc.mean(), acc_twin=tc.mean(),
                             macroF1_orig=f1_score(p.gold, p.o_pred, average="macro"), macroF1_twin=f1_score(p.gold, p.t_pred, average="macro"),
                             majority_baseline=(p.gold == p.gold.mode()[0]).mean(), n_distinct_pred=p.o_pred.nunique(),
                             ptrue_orig=p.o_ptrue.mean(), ptrue_twin=p.t_ptrue.mean(), mcnemar_b=b, mcnemar_c=cc, mcnemar_p=mc))
rq2 = pd.DataFrame(rows); rq2.to_csv(f"{R}/rq2_gap.csv", index=False)
print(rq2.pivot_table(index=["model"], columns=["dataset","metric"], values="rank_biserial").round(3).to_string())
if gt_rows: g = pd.DataFrame(gt_rows); g.to_csv(f"{R}/rq2_groundtruth_auroc.csv", index=False); print(g.round(3).to_string())
if lab_rows: l = pd.DataFrame(lab_rows); l.to_csv(f"{R}/rq3_labels.csv", index=False); print(l.round(3).to_string())
