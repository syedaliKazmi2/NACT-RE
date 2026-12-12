"""Review-3 analyses (writes results/r3_*.csv).
(A) item-level detection on all controls: AUROC, AUPRC, TPR@1%/5% FPR, project-clustered bootstrap CIs and
    paired clustered-bootstrap differences to the best detector, Holm-adjusted within each control
(L) full-sequence label probe (arff2_*): accuracy, macro-F1, PaCoST-style test, difference-in-differences for
    controls, random-label recall, label canaries (Dalpiaz et al. 2019 re-annotation disagreements)
(N) NACT: naturalness-adverse twin preference, sibling-anchored contrast, clustered bootstrap, Holm
(Q) quantization: HF bf16 vs GGUF f16 vs GGUF Q4_K_M for Pythia-1B
(M) multiplicity summary over dataset-level tests"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from paths import ROOT, HF_CACHE  # repository root and model cache (see paths.py)
import glob, os, re, sys, numpy as np, pandas as pd
from scipy.stats import wilcoxon, binomtest, spearmanr, pearsonr
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, f1_score
from statsmodels.stats.multitest import multipletests
KEEP_R3 = True  # analyze3 loaders below must also load the review-3 runs
exec(open(ROOT + "/analysis/analyze3.py").read().split("# ---------------- (A) controls")[0])  # shared loaders (P, items, SHORT, ...)
W = ROOT; rng = np.random.default_rng(1); B = int(os.environ.get("NBOOT", 2000))
NEW = {"/home/user/ft/ctl-randlabel": "Ctrl F: random labels", "/home/user/ft/ctl-domain": "Ctrl G: other RE data (domain)",
       "/home/user/ft/ctl-textonly": "Ctrl H: text only", "/home/user/ft/ctl-projsplit": "Ctrl I: project-disjoint split",
       "/home/user/ft/ctl-mix40k": "Ctrl J: mixed corpus, 40k bg tokens", "/home/user/ft/ctl-mix150k": "Ctrl K: mixed corpus, 150k bg tokens"}
SHORT.update(NEW)
for f in glob.glob(f"{R}/probe_ft_ctl-*.csv"):
    d = pd.read_csv(f); P[SHORT.get(d.model[0], d.model[0])] = d.set_index("item_id")
CTRL.update({"Ctrl F: random labels": ("control_split.csv", "Pythia-410M"), "Ctrl H: text only": ("control_split.csv", "Pythia-410M"),
             "Ctrl I: project-disjoint split": ("control_split_ctl-projsplit.csv", "Pythia-410M"),
             "Ctrl J: mixed corpus, 40k bg tokens": ("control_split.csv", "Pythia-410M"), "Ctrl K: mixed corpus, 150k bg tokens": ("control_split.csv", "Pythia-410M"),
             "Ctrl G: other RE data (domain)": ("control_split.csv", "Pythia-410M")})
proj = items.doc.astype(str).where(items.dataset == "PROMISE_NFR", items.index.to_series().str.rsplit("-", n=1).str[0])
def tpr_at(y, s, f):
    fpr, tpr, _ = roc_curve(y, s); return float(np.interp(f, fpr, tpr))
def metrics(y, s): return dict(auroc=roc_auc_score(y, s), auprc=average_precision_score(y, s), tpr1=tpr_at(y, s, .01), tpr5=tpr_at(y, s, .05))
def cluster_boot_idx(groups):
    g = pd.Series(groups); u = g.unique(); pos = {k: np.where(g.values == k)[0] for k in u}
    for _ in range(B): yield np.concatenate([pos[k] for k in rng.choice(u, len(u))])
# ---------------- (A) ----------------
rows = []
for c, (sf, base) in CTRL.items():
    if c not in P or not os.path.exists(f"{R}/{sf}"): continue
    sp = pd.read_csv(f"{R}/{sf}").set_index("item_id"); ids = sp.index.intersection(EV).intersection(P[c].index)
    T, Rf = P[c].loc[ids], P["Pythia-1.4B"].loc[ids]; y = sp.loc[ids, "seen"].astype(int).values; g = proj.loc[ids].values
    S = {"Loss": T.o_mean_lp, "zlib ratio": -T.o_zlib, "Min-K%": T.o_mink, "Min-K%++": T.o_minkpp, "Suffix completion": T.o_suffix_top1,
         "Reference ratio": T.o_mean_lp - Rf.o_mean_lp, "Twin gap": T.o_mean_lp - T.t_mean_lp}
    S = {k: v.values for k, v in S.items()}; M = {k: metrics(y, v) for k, v in S.items()}
    best = max(M, key=lambda k: M[k]["auroc"]); boots = {k: [] for k in S}
    for i in cluster_boot_idx(g):
        if 0 < y[i].sum() < len(i):
            for k in S: boots[k].append(roc_auc_score(y[i], S[k][i]))
    bb = {k: np.array(v) for k, v in boots.items()}
    for k in S:
        d = bb[best] - bb[k]; p = 1.0 if k == best else min(1, 2 * min((d <= 0).mean(), (d >= 0).mean()))
        rows.append(dict(control=c, detector=k, n=len(y), n_seen=int(y.sum()), **M[k], auroc_lo=np.percentile(bb[k], 2.5), auroc_hi=np.percentile(bb[k], 97.5),
                         best=best, diff_vs_best=M[best]["auroc"] - M[k]["auroc"], p_clusterboot_vs_best=p))
A = pd.DataFrame(rows)
if len(A):
    A["p_holm"] = A.groupby("control").p_clusterboot_vs_best.transform(lambda p: multipletests(p, method="holm")[1])
    A.to_csv(f"{R}/r3_controls_item.csv", index=False); print(A.pivot(index="detector", columns="control", values="auroc").round(3).to_string())
    print(A.pivot(index="detector", columns="control", values="tpr5").round(3).to_string())
# ---------------- (L) label probe (first-token protocol, all models; full-sequence check where available) ----------------
LAB = ['F','A','L','LF','MN','O','PE','SC','SE','US','FT','PO']
nrm = lambda s: re.sub(r"\s+", " ", str(s)).strip()
_lines = open(f"{W}/data/arff/nfr.arff", encoding="utf-8", errors="ignore").read().split("\n")
di = next(i for i, l in enumerate(_lines) if l.strip().upper() == "@DATA"); _data = [l for l in _lines[di + 1:] if re.match(r"^\d+,'", l)]
row2text = {}
for k_, l in enumerate(_data):
    m = re.match(r"^(\d+),'(.*)',([A-Z]+)\s*$", l)
    if m: row2text[k_] = nrm(m.group(2))
pro_items = items[items.dataset == "PROMISE_NFR"]; t2id = {nrm(t): i for i, t in pro_items.text.items()}
def load_l(pattern):
    out = {}
    for f in glob.glob(f"{R}/{pattern}"):
        d = pd.read_csv(f); d["text"] = d.row.map(row2text); d["item_id"] = d.text.map(t2id); out[SHORT.get(d.model[0], d.model[0])] = d
    return out
L1, L2 = load_l("arff_*.csv"), load_l("arff2_*.csv")
rmap = pd.read_csv(f"{R}/randlabel_map.csv") if os.path.exists(f"{R}/randlabel_map.csv") else None
reclass = pd.read_csv(f"{W}/data/siblings/promise-reclass.csv", quotechar="'", skipinitialspace=True, on_bad_lines="skip")
reclass["t"] = reclass.RequirementText.map(nrm); o_ = reclass.Class.str.strip() == "F"
reclass["canary"] = (o_ & (reclass.IsFunctional == 0)) | (~o_ & (reclass.IsFunctional == 1) & (reclass.IsQuality == 0))
canary = dict(zip(reclass.t, reclass.canary))
lrows, crows, rrows, arows = [], [], [], []
for mname, d in L1.items():
    r = dict(model=mname, n=len(d), acc_o=(d.o_pred == d.gold).mean(), acc_t=(d.t_pred == d.gold).mean(),
             mf1_o=f1_score(d.gold, d.o_pred, average="macro", labels=LAB, zero_division=0), n_classes_pred=d.o_pred.nunique())
    e = d[d.n_changes > 0]; r["pacost_p"] = wilcoxon(e.o_ptrue, e.t_ptrue, alternative="greater").pvalue if len(e) > 10 else np.nan
    sf = CTRL.get(mname, (None,))[0]
    if sf and os.path.exists(f"{R}/{sf}") and not mname.startswith("Ctrl G"):
        sp = pd.read_csv(f"{R}/{sf}").set_index("item_id"); x = d[d.item_id.isin(sp.index)].copy(); x["seen"] = x.item_id.map(sp.seen).astype(bool)
        base = L1.get(CTRL[mname][1])
        if base is not None:
            bl = base.dropna(subset=["item_id"]).drop_duplicates("item_id").set_index("item_id"); x["ok_after"] = x.o_pred == x.gold; x["ok_before"] = x.item_id.map(bl.o_pred == bl.gold)
            g_ = proj.reindex(x.item_id).values
            def did(z): return (z[z.seen].ok_after.mean() - z[z.seen].ok_before.mean()) - (z[~z.seen].ok_after.mean() - z[~z.seen].ok_before.mean())
            bs = [did(x.iloc[i]) for i in cluster_boot_idx(g_)]
            r.update(acc_seen=x[x.seen].ok_after.mean(), acc_unseen=x[~x.seen].ok_after.mean(), acc_seen_twin=(x[x.seen].t_pred == x[x.seen].gold).mean(),
                     acc_seen_before=x[x.seen].ok_before.mean(), acc_unseen_before=x[~x.seen].ok_before.mean(), did=did(x), did_lo=np.nanpercentile(bs, 2.5), did_hi=np.nanpercentile(bs, 97.5))
        if mname.startswith("Ctrl F") and rmap is not None:
            am = dict(zip(rmap.text.map(nrm), rmap.assigned)); x["assigned"] = x.text.map(am)
            s = x[x.seen & x.assigned.notna()]; ch = s[s.assigned != s.gold]; u = x[~x.seen]
            rrows.append(dict(model=mname, n_changed=len(ch), assigned_recall_o=(ch.o_pred == ch.assigned).mean(), assigned_recall_t=(ch.t_pred == ch.assigned).mean(),
                              gold_recall_o=(ch.o_pred == ch.gold).mean(), unseen_gold_acc=(u.o_pred == u.gold).mean(), chance=1 / 12))
    c = d.copy(); c["canary"] = c.text.map(canary); c["orig_side"] = (c.o_pred == "F") == (c.gold == "F")
    cz, ag = c[c.canary == True], c[c.canary == False]
    crows.append(dict(model=mname, n_canary=len(cz), canary_orig_side=cz.orig_side.mean(), agree_orig_side=ag.orig_side.mean(),
                      p_vs_agree=binomtest(int(cz.orig_side.sum()), len(cz), max(min(ag.orig_side.mean(), .999), .001), alternative="greater").pvalue if len(cz) else np.nan))
    if mname in L2:
        y = L2[mname]; arows.append(dict(model=mname, agreement_pred=(y.o_pred.values == d.o_pred.values).mean() if len(y) == len(d) else np.nan,
                                         acc_firsttoken=(d.o_pred == d.gold).mean(), acc_fullseq=(y.o_pred == y.gold).mean(),
                                         mf1_fullseq=f1_score(y.gold, y.o_pred, average="macro", labels=LAB, zero_division=0)))
    lrows.append(r)
if lrows:
    Lr = pd.DataFrame(lrows); Lr["pacost_p_bh"] = multipletests(Lr.pacost_p.fillna(1), method="fdr_bh")[1]; Lr.to_csv(f"{R}/r3_labels.csv", index=False); print(Lr.round(3).to_string())
    pd.DataFrame(crows).to_csv(f"{R}/r3_label_canaries.csv", index=False); print(pd.DataFrame(crows).round(3).to_string())
    if rrows: pd.DataFrame(rrows).to_csv(f"{R}/r3_randlabel.csv", index=False); print(pd.DataFrame(rrows).round(3).to_string())
    if arows: pd.DataFrame(arows).to_csv(f"{R}/r3_label_fullseq_check.csv", index=False); print(pd.DataFrame(arows).round(3).to_string())
# ---------------- (N) NACT ----------------
NA = {}
for f in glob.glob(f"{R}/nact_*.csv"):
    if "candidates" in f or "gguf_pythia" in f: continue
    d = pd.read_csv(f); NA[SHORT.get(d.model[0], d.model[0])] = d
def grp(d):
    g = d.group.astype(str).copy(); m = d.set == "PURE"; g[m] = d.uid[m].str.rsplit("-", n=1).str[0]; return g.values
def boot_diff(a, ga, b, gb):
    out = []
    ia, ib = list(cluster_boot_idx(ga)), list(cluster_boot_idx(gb))
    for x, y in zip(ia, ib): out.append(a[x].mean() - b[y].mean())
    return np.array(out)
nrows = []
for mname, d in NA.items():
    d = d.copy(); d["pref"] = (d.lp_o > d.lp_t).astype(float); d["g"] = grp(d); d["dlp"] = d.lp_o - d.lp_t
    sib = d[d.set.str.startswith("SIB")]; sibD = d[d.set == "SIB_DALPIAZ"]
    for ds in ["PROMISE_NFR", "PURE"]:
        b = d[d.set == ds]
        for anchor, s in [("all siblings", sib), ("Dalpiaz only", sibD)]:
            bd = boot_diff(b.pref.values, b.g.values, s.pref.values, s.g.values)
            nrows.append(dict(model=mname, dataset=ds, anchor=anchor, n_b=len(b), n_s=len(s), pi_b=b.pref.mean(), pi_s=s.pref.mean(),
                              delta=b.pref.mean() - s.pref.mean(), lo=np.percentile(bd, 2.5), hi=np.percentile(bd, 97.5), p_one=(bd <= 0).mean(),
                              p_single=binomtest(int(b.pref.sum()), len(b), .5, alternative="greater").pvalue, mean_dlp_b=b.dlp.mean(), mean_dlp_s=s.dlp.mean()))
        sf = CTRL.get(mname, (None,))[0]
        if ds == "PROMISE_NFR" and sf and os.path.exists(f"{R}/{sf}") and not mname.startswith("Ctrl G"):
            sp = pd.read_csv(f"{R}/{sf}").set_index("item_id"); bb = b[b.uid.isin(sp.index)].copy(); bb["seen"] = bb.uid.map(sp.seen).astype(bool)
            for part in [True, False]:
                x = bb[bb.seen == part]; bd = boot_diff(x.pref.values, x.g.values, sib.pref.values, sib.g.values)
                nrows.append(dict(model=mname, dataset="PROMISE_NFR " + ("seen" if part else "unseen"), anchor="all siblings", n_b=len(x), n_s=len(sib), pi_b=x.pref.mean(), pi_s=sib.pref.mean(),
                                  delta=x.pref.mean() - sib.pref.mean(), lo=np.percentile(bd, 2.5), hi=np.percentile(bd, 97.5), p_one=(bd <= 0).mean(),
                                  p_single=binomtest(int(x.pref.sum()), len(x), .5, alternative="greater").pvalue, mean_dlp_b=x.dlp.mean(), mean_dlp_s=sib.dlp.mean()))
if nrows:
    N = pd.DataFrame(nrows); N["p_one"] = N.p_one.clip(lower=1 / B)
    isctl = N.model.str.startswith("Ctrl")
    for (ds, an), idx in N[~isctl & N.dataset.isin(["PROMISE_NFR", "PURE"])].groupby(["dataset", "anchor"]).groups.items():
        N.loc[idx, "p_holm"] = multipletests(N.loc[idx, "p_one"], method="holm")[1]
    N["flag"] = (N.lo > 0) & (N.p_holm.fillna(N.p_one) < .05)
    N.to_csv(f"{R}/r3_nact.csv", index=False); print(N[N.anchor == "all siblings"].round(3).to_string())
# NACT single contrast (adverse twins only): flag if pi_M(B) > 1/2, one-sided sign test, Holm over non-control models
if nrows:
    S1 = N[N.anchor == "all siblings"].copy()
    S1["p_single_holm"] = np.nan
    for ds in ["PROMISE_NFR", "PURE"]:
        idx = S1[(~S1.model.str.startswith("Ctrl")) & (S1.dataset == ds)].index
        if len(idx): S1.loc[idx, "p_single_holm"] = multipletests(S1.loc[idx, "p_single"], method="holm")[1]
    S1["flag_single"] = S1.p_single_holm.fillna(S1.p_single) < .05
    S1.to_csv(f"{R}/r3_nact_single.csv", index=False)
# dilution power for the NACT single contrast: base Pythia-410M with control-A preferences on a fraction of the seen PROMISE items
if "Ctrl A: Pythia-410M, seed 7, 1 ep" in NA and "Pythia-410M" in NA:
    a = NA["Ctrl A: Pythia-410M, seed 7, 1 ep"]; b0 = NA["Pythia-410M"]; sp = pd.read_csv(f"{R}/control_split.csv").set_index("item_id").seen
    a = a[a.set == "PROMISE_NFR"].set_index("uid"); b0 = b0[b0.set == "PROMISE_NFR"].set_index("uid"); ids = a.index.intersection(b0.index)
    pa = (a.loc[ids, "lp_o"] > a.loc[ids, "lp_t"]).values; pb = (b0.loc[ids, "lp_o"] > b0.loc[ids, "lp_t"]).values
    seen_idx = np.where(sp.reindex(ids).fillna(False).values)[0]; prow = []
    for frac in [.05, .1, .15, .2, .25, .3, .35, .4, .45, .5]:
        k = int(round(frac * len(ids))); hits = 0
        for _ in range(200):
            p = pb.copy(); ch = rng.choice(seen_idx, min(k, len(seen_idx)), replace=False); p[ch] = pa[ch]
            hits += binomtest(int(p.sum()), len(p), .5, alternative="greater").pvalue < .05
        prow.append(dict(frac=frac, power=hits / 200, n=len(ids)))
    pd.DataFrame(prow).to_csv(f"{R}/r3_nact_power.csv", index=False); print(pd.DataFrame(prow).to_string())
# ---------------- (Q) quantization ----------------
qf = {k: f"{R}/{v}" for k, v in {"hf_bf16": "probe_EleutherAI_pythia-1b.csv", "gguf_f16": "probe_gguf_pythia-1b-f16.csv", "gguf_q4": "probe_gguf_pythia-1b-q4.csv"}.items()}
qf = {k: v for k, v in qf.items() if os.path.exists(v)}
if len(qf) >= 2:
    Q = {k: pd.read_csv(v).set_index("item_id") for k, v in qf.items()}; ids = Q["hf_bf16"].index.intersection(EV); qrows = []
    for a, b in [p for p in [("hf_bf16", "gguf_f16"), ("gguf_f16", "gguf_q4"), ("hf_bf16", "gguf_q4")] if p[0] in Q and p[1] in Q]:
        for col in ["o_mean_lp", "o_mink", "o_minkpp", "o_zlib", "o_suffix_top1"]:
            qrows.append(dict(pair=f"{a} vs {b}", stat=col, pearson=pearsonr(Q[a].loc[ids, col], Q[b].loc[ids, col])[0], spearman=spearmanr(Q[a].loc[ids, col], Q[b].loc[ids, col])[0]))
        for ds in ["PROMISE_NFR", "PURE"]:
            ii = ids[items.loc[ids, "dataset"] == ds]
            pa = (Q[a].loc[ii, "o_mean_lp"] > Q[a].loc[ii, "t_mean_lp"]); pb = (Q[b].loc[ii, "o_mean_lp"] > Q[b].loc[ii, "t_mean_lp"])
            qrows.append(dict(pair=f"{a} vs {b}", stat=f"twin pref {ds}", a=pa.mean(), b=pb.mean(), agree=(pa == pb).mean()))
    QQ = pd.DataFrame(qrows); QQ.to_csv(f"{R}/r3_quant.csv", index=False); print(QQ.round(3).to_string())

# NACT preference agreement across precisions (Pythia-1B)
qn = {k: f"{R}/{v}" for k, v in {"hf_bf16": "nact_EleutherAI_pythia-1b.csv", "gguf_f16": "nact_gguf_pythia-1b-f16.csv", "gguf_q4": "nact_gguf_pythia-1b-q4.csv"}.items()}
qn = {k: pd.read_csv(v).set_index("uid") for k, v in qn.items() if os.path.exists(v)}
if len(qn) >= 2:
    rows = []
    for a, b in [p for p in [("hf_bf16", "gguf_f16"), ("gguf_f16", "gguf_q4"), ("hf_bf16", "gguf_q4")] if p[0] in qn and p[1] in qn]:
        ids = qn[a].index.intersection(qn[b].index); pa = qn[a].loc[ids, "lp_o"] > qn[a].loc[ids, "lp_t"]; pb = qn[b].loc[ids, "lp_o"] > qn[b].loc[ids, "lp_t"]
        for st in ["PROMISE_NFR", "PURE", "SIB"]:
            m = qn[a].loc[ids, "set"].str.startswith(st)
            rows.append(dict(pair=f"{a} vs {b}", set=st, n=int(m.sum()), pi_a=pa[m].mean(), pi_b=pb[m].mean(), agree=(pa[m] == pb[m]).mean(),
                             spearman_dlp=spearmanr((qn[a].loc[ids, "lp_o"] - qn[a].loc[ids, "lp_t"])[m], (qn[b].loc[ids, "lp_o"] - qn[b].loc[ids, "lp_t"])[m])[0]))
    pd.DataFrame(rows).to_csv(f"{R}/r3_quant_nact.csv", index=False); print(pd.DataFrame(rows).round(3).to_string())
