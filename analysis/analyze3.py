"""Revision analyses. Writes results/rev_*.csv and prints summaries.
(A) item-level detection on all positive controls, with DeLong tests against the best detector
(B) dataset-level twin preference: Pythia-suite null distribution, leave-one-out false-alarm check, same-base comparison
(C) Mattern-style neighbourhood (BERT neighbours) item- and dataset-level
(D) label probe: accuracy, macro-F1, PaCoST-style paired confidence test
(E) Oren-style exchangeability tests   (F) GitHub sample   (G) n-gram window sensitivity   (H) real members"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from paths import ROOT, HF_CACHE  # repository root and model cache (see paths.py)
import glob, os, re, json, sys, itertools, numpy as np, pandas as pd
from scipy.stats import wilcoxon, binomtest, ttest_1samp, spearmanr
from sklearn.metrics import roc_auc_score, f1_score
sys.path.insert(0, ROOT + "/analysis"); from stats_util import delong
R = ROOT + "/results"; rng = np.random.default_rng(0)
SHORT = {"EleutherAI/pythia-70m": "Pythia-70M", "EleutherAI/pythia-160m": "Pythia-160M", "EleutherAI/pythia-410m": "Pythia-410M", "EleutherAI/pythia-1b": "Pythia-1B",
         "EleutherAI/pythia-1.4b": "Pythia-1.4B", "EleutherAI/pythia-2.8b": "Pythia-2.8B", "allenai/OLMo-2-0425-1B": "OLMo-2-1B", "allenai/OLMo-2-1124-7B": "OLMo-2-7B",
         "Qwen/Qwen2.5-0.5B": "Qwen2.5-0.5B", "Qwen/Qwen2.5-1.5B": "Qwen2.5-1.5B", "Qwen/Qwen2.5-3B": "Qwen2.5-3B", "Qwen/Qwen2.5-7B": "Qwen2.5-7B",
         "HuggingFaceTB/SmolLM2-1.7B": "SmolLM2-1.7B", "bigcode/starcoder2-3b": "StarCoder2-3B",
         "/home/user/ft/pythia-410m-promise-ep1": "Ctrl A: Pythia-410M, seed 7, 1 ep", "/home/user/ft/pythia-410m-promise-ep3": "Ctrl B: Pythia-410M, seed 7, 3 ep",
         "/home/user/ft/pythia410m-s13-ep1": "Ctrl C: Pythia-410M, seed 13, 1 ep", "/home/user/ft/pythia410m-ordered-ep1": "Ctrl D: Pythia-410M, file order, 1 ep",
         "/home/user/ft/qwen05b-s7-ep1": "Ctrl E: Qwen2.5-0.5B, seed 7, 1 ep"}
CTRL = {"Ctrl A: Pythia-410M, seed 7, 1 ep": ("control_split.csv", "Pythia-410M"), "Ctrl B: Pythia-410M, seed 7, 3 ep": ("control_split.csv", "Pythia-410M"),
        "Ctrl C: Pythia-410M, seed 13, 1 ep": ("control_split_pythia410m-s13-ep1.csv", "Pythia-410M"), "Ctrl D: Pythia-410M, file order, 1 ep": ("control_split_pythia410m-ordered-ep1.csv", "Pythia-410M"),
         "Ctrl E: Qwen2.5-0.5B, seed 7, 1 ep": ("control_split_qwen05b-s7-ep1.csv", "Qwen2.5-0.5B")}
PYTHIA = ["Pythia-70M", "Pythia-160M", "Pythia-410M", "Pythia-1B", "Pythia-1.4B", "Pythia-2.8B"]
SIZE = {"Pythia-70M": .07, "Pythia-160M": .16, "Pythia-410M": .41, "Pythia-1B": 1.0, "Pythia-1.4B": 1.4, "Pythia-2.8B": 2.8, "OLMo-2-1B": 1.5, "OLMo-2-7B": 7.3,
        "Qwen2.5-0.5B": .5, "Qwen2.5-1.5B": 1.5, "Qwen2.5-3B": 3.1, "Qwen2.5-7B": 7.6, "SmolLM2-1.7B": 1.7, "StarCoder2-3B": 3.0}
P = {}
# Review-3 runs (controls F-K under /ft/ctl-*, and the Pythia-1B GGUF quantisation check) are analysed by analyze4.py only;
# they are skipped here so that this script reproduces the results of the first and second revision.
_r3 = lambda m: not globals().get("KEEP_R3") and ("/ft/ctl-" in str(m) or "-gguf-" in str(m))  # analyze4.py sets KEEP_R3
for f in glob.glob(f"{R}/probe_*.csv"):
    if os.path.getsize(f) == 0: continue
    d = pd.read_csv(f)
    if _r3(d.model[0]): continue
    P[SHORT.get(d.model[0], d.model[0])] = d.set_index("item_id")
items = pd.read_csv(ROOT + "/data/items_sel.csv").set_index("item_id")
EV = items.index[items.n_changes > 0]           # every twin-based analysis uses items with at least one edit
def auc_ci(y, s, B=1000):
    y, s = np.asarray(y), np.asarray(s); a = roc_auc_score(y, s); bs = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(y): bs.append(roc_auc_score(y[i], s[i]))
    return a, np.percentile(bs, 2.5), np.percentile(bs, 97.5)
NB = {}
for f in glob.glob(f"{R}/neigh_*.csv"):
    d = pd.read_csv(f); NB[SHORT.get(d.model[0], d.model[0])] = d.groupby("item_id").mean_lp.mean()
pref = lambda m, ids: (P[m].loc[ids, "o_mean_lp"] - P[m].loc[ids, "t_mean_lp"]) > 0
# ---------------- (A) controls ----------------
rowsA, rowsD = [], []
for c, (sf, base) in CTRL.items():
    if c not in P or not os.path.exists(f"{R}/{sf}"): continue
    sp = pd.read_csv(f"{R}/{sf}").set_index("item_id"); ids = sp.index.intersection(EV).intersection(P[c].index)
    T, Rf = P[c].loc[ids], P["Pythia-1.4B"].loc[ids]; y = sp.loc[ids, "seen"].astype(int).values
    S = {"Loss": T.o_mean_lp, "zlib ratio": -T.o_zlib, "Min-K%": T.o_mink, "Min-K%++": T.o_minkpp, "Suffix completion": T.o_suffix_top1,
         "Reference ratio": T.o_mean_lp - Rf.o_mean_lp, "Twin neighbour": T.o_mean_lp - T.t_mean_lp,
         "Twin gap, reference-calibrated": (T.o_mean_lp - T.t_mean_lp) - (Rf.o_mean_lp - Rf.t_mean_lp)}
    if c in NB and "Pythia-410M" in NB or c in NB: S["Neighbourhood (Mattern)"] = T.o_mean_lp - NB[c].reindex(ids)
    res = {k: auc_ci(y, v.values) for k, v in S.items() if v.notna().all()}
    best = max(res, key=lambda k: res[k][0])
    for k, (a, lo, hi) in res.items():
        p = 1.0 if k == best else delong(y, S[best].values, S[k].values)[3]
        rowsA.append(dict(control=c, detector=k, n=len(y), n_seen=int(y.sum()), auroc=a, ci_lo=lo, ci_hi=hi, best=best, delong_p_vs_best=p))
A = pd.DataFrame(rowsA); A.to_csv(f"{R}/rev_controls_item.csv", index=False)
if len(A): print(A.pivot(index="detector", columns="control", values="auroc").round(3).to_string()); print(A[["control","detector","delong_p_vs_best"]].round(4).to_string())
# ---------------- (B) dataset-level ----------------
def excess(T, Rr, ds):
    ids = EV[items.loc[EV, "dataset"] == ds].intersection(P[T].index).intersection(P[Rr].index)
    a, b = pref(T, ids), pref(Rr, ids); bb, cc = int((a & ~b).sum()), int((~a & b).sum())
    return a.mean() - b.mean(), binomtest(bb, bb + cc, .5, alternative="greater").pvalue if bb + cc else 1.0, a.mean(), len(ids)
rowsB = []
for ds in ["PROMISE_NFR", "PURE"]:
    for m in P:
        ids = EV[items.loc[EV, "dataset"] == ds].intersection(P[m].index); fp = pref(m, ids)
        rowsB.append(dict(model=m, dataset=ds, n=len(ids), frac_pref=fp.mean(), neigh_p=binomtest(int(fp.sum()), len(fp), .5, alternative="greater").pvalue))
B = pd.DataFrame(rowsB); B.to_csv(f"{R}/rev_twin_pref.csv", index=False)
pool = [m for m in PYTHIA if m in P]
print("\nTwin preference by model:\n", B.pivot(index="model", columns="dataset", values="frac_pref").round(3).to_string())
if len(pool) >= 3:
    for ds in ["PROMISE_NFR", "PURE"]:
        fr = B[(B.dataset == ds) & B.model.isin(pool)].set_index("model").frac_pref.reindex(pool)
        print(ds, "Pythia suite size vs preference: Spearman", spearmanr([SIZE[m] for m in pool], fr.values))
    # leave-one-out: band from the other clean models' pairwise excesses; is the held-out clean model flagged against them?
    loo = []
    for ds in ["PROMISE_NFR", "PURE"]:
        for h in pool:
            rest = [m for m in pool if m != h]
            band = max(abs(excess(a, b, d)[0]) for a, b in itertools.permutations(rest, 2) for d in [ds])
            ex = [excess(h, r, ds) for r in rest]; mn = min(e[0] for e in ex); mx_p = max(e[1] for e in ex)
            # size-matched variant: compare only with the nearest-size reference
            near = min(rest, key=lambda r: abs(np.log(SIZE[r] / SIZE[h]))); en = excess(h, near, ds)
            loo.append(dict(dataset=ds, held_out=h, band=band, min_excess=mn, max_p=mx_p, flag_all_refs=(mn > band and mx_p < .05),
                            nearest_ref=near, excess_nearest=en[0], p_nearest=en[1]))
    L = pd.DataFrame(loo); L.to_csv(f"{R}/rev_null_loo.csv", index=False); print("\nLeave-one-out null band:\n", L.round(3).to_string())
    # verdicts for every non-pool model vs the pool (band = all pool pairs), and vs the nearest-size Pythia
    rowsV = []
    for ds in ["PROMISE_NFR", "PURE"]:
        band = max(abs(excess(a, b, ds)[0]) for a, b in itertools.permutations(pool, 2))
        for m in [x for x in P if x not in pool]:
            ex = [excess(m, r, ds) for r in pool]; mn = min(e[0] for e in ex); mx_p = max(e[1] for e in ex)
            sz = SIZE.get(m, SIZE.get(CTRL.get(m, (None, "Pythia-410M"))[1], .41))
            near = min(pool, key=lambda r: abs(np.log(SIZE[r] / sz))); en = excess(m, near, ds)
            base = CTRL.get(m, (None, None))[1]; eb = excess(m, base, ds) if base in P else (np.nan, np.nan, 0, 0)
            rowsV.append(dict(model=m, dataset=ds, band=band, min_excess=mn, max_p=mx_p, flag=(mn > band and mx_p < .05), nearest_ref=near,
                              excess_nearest=en[0], p_nearest=en[1], same_base=base, excess_same_base=eb[0], p_same_base=eb[1]))
    V = pd.DataFrame(rowsV); V.to_csv(f"{R}/rev_verdicts.csv", index=False); print("\nVerdicts:\n", V.round(3).to_string())
# ---------------- (C) Mattern dataset level ----------------
rowsC = []
for m, nb in NB.items():
    ids = EV[items.loc[EV, "dataset"] == "PROMISE_NFR"].intersection(nb.dropna().index).intersection(P[m].index)
    sc = P[m].loc[ids, "o_mean_lp"] - nb.loc[ids]; k = int((sc > 0).sum())
    rowsC.append(dict(model=m, n=len(ids), frac_orig_above_neighbours=k / len(ids), p=binomtest(k, len(ids), .5, alternative="greater").pvalue, mean_score=sc.mean()))
if rowsC: C = pd.DataFrame(rowsC); C.to_csv(f"{R}/rev_mattern_dataset.csv", index=False); print("\nMattern dataset level (PROMISE):\n", C.round(4).to_string())
# ---------------- (D) labels ----------------
LAB = ['F','A','L','LF','MN','O','PE','SC','SE','US','FT','PO']
lines = [l for l in open(ROOT + "/data/arff/nfr.arff", encoding="utf-8", errors="ignore").read().split("\n") if re.match(r"^\d+,'", l)]
for f in glob.glob(f"{R}/arff_*.csv"):
    d = pd.read_csv(f)
    if _r3(d.model[0]): continue
    m = SHORT.get(d.model[0], d.model[0]); d = d[d.n_changes > 0]
    grp = [("all", d)]
    if m in CTRL:
        sp = pd.read_csv(f"{R}/{CTRL[m][0]}"); txt = {re.sub(r"\s+", " ", t).strip(): i for t, i in zip(items.text, items.index)}
        def iid(row):
            mm = re.match(r"^(\d+),'(.*)',([A-Z]+)\s*$", lines[row]); return txt.get(re.sub(r"\s+", " ", mm.group(2)).strip()) if mm else None
        d = d.assign(item_id=d.row.map(iid)); sd = dict(zip(sp.item_id, sp.seen)); d["seen"] = d.item_id.map(sd)
        grp += [("seen", d[d.seen == True]), ("unseen", d[d.seen == False]), ("not in split", d[d.seen.isna()])]
    for g, x in grp:
        if not len(x): continue
        oc, tc = x.o_pred == x.gold, x.t_pred == x.gold
        rowsD.append(dict(model=m, subset=g, n=len(x), acc_orig=oc.mean(), acc_twin=tc.mean(), macro_f1_orig=f1_score(x.gold, x.o_pred, labels=LAB, average="macro", zero_division=0),
                          macro_f1_twin=f1_score(x.gold, x.t_pred, labels=LAB, average="macro", zero_division=0), n_classes_pred=x.o_pred.nunique(),
                          ptrue_orig=x.o_ptrue.mean(), ptrue_twin=x.t_ptrue.mean(),
                          pacost_p=wilcoxon(x.o_ptrue - x.t_ptrue, alternative="greater").pvalue if (x.o_ptrue != x.t_ptrue).any() else 1.0))
D = pd.DataFrame(rowsD); D.to_csv(f"{R}/rev_labels.csv", index=False); print("\nLabels:\n", D.round(3).to_string())
# ---------------- (E) Oren ----------------
rowsE = []
for f in glob.glob(f"{R}/oren_*.csv"):
    d = pd.read_csv(f); m = SHORT.get(d.model[0], d.model[0])
    for k, g in d.groupby("kind"): rowsE.append(dict(model=m, kind=k, shards=len(g), mean_diff=g["diff"].mean(), t_p=ttest_1samp(g["diff"], 0, alternative="greater").pvalue, share_perm_p05=(g.perm_p < .05).mean()))
if rowsE: E = pd.DataFrame(rowsE); E.to_csv(f"{R}/rev_oren.csv", index=False); print("\nOren:\n", E.round(4).to_string())
# ---------------- (F) GitHub ----------------
if os.path.exists(f"{R}/github_copies2.csv"):
    g = pd.read_csv(f"{R}/github_copies2.csv").dropna(subset=["total"])
    for ds, x in g.groupby("dataset"):
        ext = {}
        for e in x.ext.dropna(): [ext.__setitem__(k, ext.get(k, 0) + v) for k, v in json.loads(e).items()]
        tot = sum(ext.values())
        print(f"\nGitHub {ds}: n={len(x)} found={(x.total > 0).mean():.2f} median files={x.total.median()} IQR={x.total.quantile(.25)}-{x.total.quantile(.75)} "
              f"median distinct repos (first 100 hits)={x.repos.median()} owners={x.owners.median()} fork share={(x.fork_repos.sum() / max(1, x.repos.sum())):.3f}",
              "top ext:", {k: round(v / tot, 3) for k, v in sorted(ext.items(), key=lambda kv: -kv[1])[:6]})
# ---------------- (G) window sensitivity ----------------
base = pd.read_json(f"{R}/corpus_counts.jsonl", lines=True); it = pd.read_csv(ROOT + "/data/items.csv").set_index("item_id")
def hits(df, cols): return (df[[c for c in cols if c in df]].fillna(0) > 0).any(axis=1)
rowsG = []
for w, f in [(8, "corpus_counts_w8.jsonl"), (12, "corpus_counts.jsonl"), (16, "corpus_counts_w16.jsonl")]:
    if not os.path.exists(f"{R}/{f}"): continue
    d = pd.read_json(f"{R}/{f}", lines=True)
    if w != 12:  # full-statement matches do not depend on the window: take them from the main run
        d = d.merge(base[["item_id", "index", "full"]], on=["item_id", "index"], how="left")
    d["hit"] = hits(d, ["full", "head", "tail"]); d["ds"] = d.item_id.map(it.dataset)
    for (ds, idx), x in d.groupby(["ds", "index"]):
        if idx in ("v4_piletrain_llama", "v4_dolma-v1_7_llama", "v4_olmo-mix-1124_llama"): rowsG.append(dict(window=w, dataset=ds, index=idx, n=len(x), hit_pct=100 * x.hit.mean()))
if rowsG: G = pd.DataFrame(rowsG); G.to_csv(f"{R}/rev_window.csv", index=False); print("\nWindow sensitivity:\n", G.pivot_table(index=["dataset", "index"], columns="window", values="hit_pct").round(2).to_string())
# ---------------- (H) real members (OLMo-mix-1124 -> OLMo-2-1B and OLMo-2-7B) ----------------
mem = base[base["index"] == "v4_olmo-mix-1124_llama"].assign(hit=lambda d: hits(d, ["full", "head", "tail"])).set_index("item_id").hit
rowsH = []
for m in ["OLMo-2-1B", "OLMo-2-7B"]:
    if m not in P: continue
    for ds in ["PROMISE_NFR", "PURE"]:
        ids = EV[items.loc[EV, "dataset"] == ds].intersection(P[m].index); T = P[m].loc[ids]; Rf = P["Pythia-1.4B"].loc[ids]; y = mem.reindex(ids).fillna(False).astype(int).values
        S = {"Loss": T.o_mean_lp, "zlib ratio": -T.o_zlib, "Min-K%": T.o_mink, "Min-K%++": T.o_minkpp, "Suffix completion": T.o_suffix_top1, "Reference ratio": T.o_mean_lp - Rf.o_mean_lp,
             "Twin neighbour": T.o_mean_lp - T.t_mean_lp, "Twin gap, reference-calibrated": (T.o_mean_lp - T.t_mean_lp) - (Rf.o_mean_lp - Rf.t_mean_lp)}
        for k, v in S.items(): a, lo, hi = auc_ci(y, v.values); rowsH.append(dict(model=m, dataset=ds, n=len(y), n_member=int(y.sum()), detector=k, auroc=a, ci_lo=lo, ci_hi=hi))
if rowsH: H = pd.DataFrame(rowsH); H.to_csv(f"{R}/rev_real_members.csv", index=False); print("\nReal members:\n", H.pivot_table(index="detector", columns=["model", "dataset"], values="auroc").round(3).to_string())
# ---------------- (I) sensitivity / power: how much exposure does the calibrated test need? ----------------
# Dilution: a Pythia-410M whose preferences equal Ctrl A's on a fraction f of PROMISE items (drawn from the items Ctrl A saw) and the base model's elsewhere.
rowsI = []
cA = "Ctrl A: Pythia-410M, seed 7, 1 ep"
if cA in P and len(pool) >= 3:
    sp = pd.read_csv(f"{R}/control_split.csv").set_index("item_id")
    ids = EV[items.loc[EV, "dataset"] == "PROMISE_NFR"]
    for r in pool: ids = ids.intersection(P[r].index)
    ids = ids.intersection(P[cA].index); seen = [i for i in ids if sp.seen.get(i, False) == True]
    base_p, ctrl_p = pref("Pythia-410M", ids), pref(cA, ids)
    band = max(abs(excess(a, b, "PROMISE_NFR")[0]) for a, b in itertools.permutations(pool, 2))
    refs = {r: pref(r, ids) for r in pool if r != "Pythia-410M"}
    near_band = L.excess_nearest.abs()[L.dataset == "PROMISE_NFR"].max()   # size-matched null band (largest |excess| between nearest-size clean Pythia pairs)
    near = min([r for r in pool if r != "Pythia-410M"], key=lambda r: abs(np.log(SIZE[r] / SIZE["Pythia-410M"])))
    def test(a, b, bnd):
        bb, cc = int((a & ~b).sum()), int((~a & b).sum()); e = a.mean() - b.mean()
        return e > bnd and (binomtest(bb, bb + cc, .5, alternative="greater").pvalue if bb + cc else 1.0) < .05
    for f in [0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45]:
        k = int(round(f * len(ids)))
        if k > len(seen): continue
        fa, fn = [], []
        for rep in range(200):
            ex = set(rng.choice(seen, k, replace=False)); a = base_p.copy(); idx = np.array([i in ex for i in ids]); a[idx] = ctrl_p[idx]
            fa.append(all(test(a, b, band) for b in refs.values())); fn.append(test(a, refs[near], near_band))
        rowsI.append(dict(fraction_exposed=f, n_exposed=k, n_items=len(ids), band_all=band, flag_rate_all_refs=np.mean(fa), nearest_ref=near, band_nearest=near_band, flag_rate_nearest=np.mean(fn)))
if rowsI: I = pd.DataFrame(rowsI); I.to_csv(f"{R}/rev_power.csv", index=False); print("\nPower (dilution):\n", I.round(3).to_string())
# ---------------- (J) controls: preference and likelihood on seen vs unseen items ----------------
rowsJ = []
for c, (sf, base) in CTRL.items():
    if c not in P or base not in P or not os.path.exists(f"{R}/{sf}"): continue
    sp = pd.read_csv(f"{R}/{sf}").set_index("item_id"); ids = sp.index.intersection(EV).intersection(P[c].index).intersection(P[base].index)
    for g, sub in [("seen", ids[sp.loc[ids, "seen"].astype(bool).values]), ("unseen", ids[~sp.loc[ids, "seen"].astype(bool).values])]:
        rowsJ.append(dict(control=c, subset=g, n=len(sub), pref_ctrl=pref(c, sub).mean(), pref_base=pref(base, sub).mean(),
                          lp_ctrl=P[c].loc[sub, "o_mean_lp"].mean(), lp_base=P[base].loc[sub, "o_mean_lp"].mean()))
if rowsJ: J = pd.DataFrame(rowsJ); J.to_csv(f"{R}/rev_ctrl_seen_unseen.csv", index=False); print("\nControls seen/unseen:\n", J.round(3).to_string())
# ---------------- (K) sensitivity: twin preference without numeric edits ----------------
numre = re.compile(r"\d+(?:\.\d+)?")
NONUM = EV[[numre.findall(items.loc[i, "text"]) == numre.findall(items.loc[i, "twin"]) for i in EV]]
rowsK = []
for ds in ["PROMISE_NFR", "PURE"]:
    for m in P:
        ids = NONUM[items.loc[NONUM, "dataset"] == ds].intersection(P[m].index); fp = pref(m, ids)
        rowsK.append(dict(model=m, dataset=ds, n=len(ids), frac_pref=fp.mean(), neigh_p=binomtest(int(fp.sum()), len(fp), .5, alternative="greater").pvalue))
K = pd.DataFrame(rowsK); K.to_csv(f"{R}/rev_twin_pref_nonum.csv", index=False)
print("\nTwin preference without numeric edits:\n", K.pivot(index="model", columns="dataset", values="frac_pref").round(3).to_string())
