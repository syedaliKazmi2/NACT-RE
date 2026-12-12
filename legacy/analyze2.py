"""SOTA comparison: (a) item-level AUROC on the positive control (fine-tuned Pythia-410M, seen vs unseen half);
(b) dataset-level verdicts (false alarms on clean reference models, detection on contaminated controls and on
models with undisclosed data) for Neighbourhood comparison vs the proposed Reference-Calibrated Twin Test (RCTT)."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from paths import ROOT, HF_CACHE  # repository root and model cache (see paths.py)
import glob, os, numpy as np, pandas as pd
from scipy.stats import wilcoxon, binomtest
from sklearn.metrics import roc_auc_score
R = ROOT + "/results"; rng = np.random.default_rng(0)
NAME = {"EleutherAI/pythia-410m":"Pythia-410M","EleutherAI/pythia-1.4b":"Pythia-1.4B","allenai/OLMo-2-0425-1B":"OLMo-2-1B",
        "Qwen/Qwen2.5-0.5B":"Qwen2.5-0.5B","Qwen/Qwen2.5-1.5B":"Qwen2.5-1.5B","Qwen/Qwen2.5-3B":"Qwen2.5-3B","HuggingFaceTB/SmolLM2-1.7B":"SmolLM2-1.7B",
        "/home/user/ft/pythia-410m-promise-ep1":"Pythia-410M+PROMISE (1 ep)","/home/user/ft/pythia-410m-promise-ep3":"Pythia-410M+PROMISE (3 ep)"}
P = {}
for f in glob.glob(f"{R}/probe_*.csv"):
    if os.path.getsize(f) == 0: continue
    d = pd.read_csv(f); P[NAME.get(d.model[0], d.model[0])] = d.set_index("item_id")
A = {}
for f in glob.glob(f"{R}/arff_*.csv"):
    d = pd.read_csv(f); A[NAME.get(d.model[0], d.model[0])] = d
REFS = [m for m in ["Pythia-1.4B", "OLMo-2-1B", "Pythia-410M"] if m in P]
def auc_ci(y, s, B=1000):
    y, s = np.asarray(y), np.asarray(s); a = roc_auc_score(y, s); bs = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(y): bs.append(roc_auc_score(y[i], s[i]))
    return a, np.percentile(bs, 2.5), np.percentile(bs, 97.5)
# ---------- (a) positive control, item level ----------
rows = []
if os.path.exists(f"{R}/control_split.csv"):
    split = pd.read_csv(f"{R}/control_split.csv").set_index("item_id")
    for ft in [k for k in P if "+PROMISE" in k]:
        T = P[ft].loc[P[ft].index.intersection(split.index)]
        ref = "Pythia-1.4B" if "Pythia-1.4B" in P else REFS[0]
        Rf = P[ref].loc[T.index]
        y = split.loc[T.index, "seen"].astype(int).values
        scores = {
            "Loss [Carlini et al. 2021]": T.o_mean_lp,
            "zlib ratio [Carlini et al. 2021]": -T.o_zlib,
            "Min-K% [Shi et al. 2024]": T.o_mink,
            "Min-K%++ [Zhang et al. 2025]": T.o_minkpp,
            "Suffix completion [cf. Golchin & Surdeanu 2024]": T.o_suffix_top1,
            "Reference-model ratio [Carlini et al. 2021]": T.o_mean_lp - Rf.o_mean_lp,
            "Neighbourhood comparison [Mattern et al. 2023]": T.o_mean_lp - T.t_mean_lp,
            "RCTT (ours)": (T.o_mean_lp - T.t_mean_lp) - (Rf.o_mean_lp - Rf.t_mean_lp),
        }
        for k, s in scores.items():
            a, lo, hi = auc_ci(y, s.values); rows.append(dict(model=ft, reference=ref, method=k, auroc=a, ci_lo=lo, ci_hi=hi, n=len(y), n_seen=int(y.sum())))
        if ft in A:
            ad = A[ft].copy(); ad["item_id"] = None
    pc = pd.DataFrame(rows); pc.to_csv(f"{R}/sota_positive_control.csv", index=False); print(pc.round(3).to_string())
# ---------- (b) dataset-level verdicts ----------
# RCTT: target's share of items preferring the original over its twin, compared with clean reference models.
# Null band: the largest |excess| observed between pairs of clean reference models (leave-one-out when the
# target is itself a reference). Flag = excess above the band against every reference AND exact McNemar p<0.05.
CLEAN = [m for m in ["Pythia-410M", "Pythia-1.4B", "OLMo-2-1B"] if m in P]
def gapsign(m, idx): r = P[m].loc[idx]; return ((r.o_mean_lp - r.t_mean_lp) > 0).values
def _band():
    out = []
    for ds in ["PROMISE_NFR", "PURE"]:
        t = P[CLEAN[0]]; idx = t[(t.dataset == ds) & (t.n_changes >= 1)].index
        out += [abs(gapsign(a, idx).mean() - gapsign(b, idx).mean()) for i, a in enumerate(CLEAN) for b in CLEAN[i+1:]]
    return max(out)
BAND = _band(); print("global null band", round(BAND, 4))
V = []
for m, T in P.items():
    for ds in ["PROMISE_NFR", "PURE"]:
        t = T[(T.dataset == ds) & (T.n_changes >= 1)]
        dT = t.o_mean_lp - t.t_mean_lp
        nb_p = wilcoxon(dT, alternative="greater").pvalue
        row = dict(model=m, dataset=ds, n=len(t), neighbour_frac=(dT > 0).mean(), neighbour_p=nb_p, neighbour_flag=nb_p < 0.05)
        base = "Pythia-410M" if "+PROMISE" in m else m
        refs = [r for r in CLEAN if r != base]
        band = BAND
        iT = (dT > 0).values; ex, ps = [], []
        for ref in refs:
            iR = gapsign(ref, t.index)
            b, c = int((iT & ~iR).sum()), int((~iT & iR).sum())
            ps.append(binomtest(b, b + c, 0.5, alternative="greater").pvalue if b + c else 1.0); ex.append(iT.mean() - iR.mean())
            row[f"excess_vs_{ref}"] = iT.mean() - iR.mean(); row[f"p_vs_{ref}"] = ps[-1]
        row.update(null_band=band, rctt_min_excess=min(ex), rctt_max_p=max(ps), rctt_flag=bool(min(ex) > band and max(ps) < 0.05))
        V.append(row)
V = pd.DataFrame(V); V.to_csv(f"{R}/sota_dataset_verdicts.csv", index=False)
print(V[["model","dataset","n","neighbour_frac","neighbour_p","neighbour_flag","null_band","rctt_min_excess","rctt_max_p","rctt_flag"]].round(4).to_string())
# ---------- (c) ARFF label recall (exact header) ----------
L = []
for m, d in A.items():
    d = d[d.n_changes >= 1]
    oc, tc = d.o_pred == d.gold, d.t_pred == d.gold
    b, c = int((oc & ~tc).sum()), int((~oc & tc).sum())
    L.append(dict(model=m, n=len(d), acc_orig=oc.mean(), acc_twin=tc.mean(), majority=(d.gold == "F").mean(),
                  n_distinct_pred=d.o_pred.nunique(), ptrue_orig=d.o_ptrue.mean(), ptrue_twin=d.t_ptrue.mean(),
                  ptrue_gap_p=wilcoxon(d.o_ptrue - d.t_ptrue).pvalue, mcnemar_b=b, mcnemar_c=c,
                  mcnemar_p=binomtest(b, b + c, 0.5).pvalue if b + c else 1.0))
if L: L = pd.DataFrame(L); L.to_csv(f"{R}/rq3_arff_labels.csv", index=False); print(L.round(4).to_string())
# ---------- (d) real pretraining members (OLMo-2-1B vs OLMo-mix-1124; within PURE to avoid dataset shift) ----------
c = pd.read_json(f"{R}/corpus_counts.jsonl", lines=True)
c["hit"] = (c[["full", "head", "tail"]].fillna(0) > 0).any(axis=1)
mem = c[c["index"] == "v4_olmo-mix-1124_llama"].set_index("item_id").hit
G = []
for m, dsn in [("OLMo-2-1B", "PURE"), ("OLMo-2-1B", "PROMISE_NFR")]:
    T = P[m]; t = T[T.dataset == dsn].copy(); t["member"] = mem.reindex(t.index).fillna(False).astype(int)
    ref = P["Pythia-1.4B"].loc[t.index]
    for k, s in {"Loss": t.o_mean_lp, "zlib ratio": -t.o_zlib, "Min-K%": t.o_mink, "Min-K%++": t.o_minkpp, "Suffix completion": t.o_suffix_top1,
                 "Reference-model ratio": t.o_mean_lp - ref.o_mean_lp, "Neighbourhood comparison": t.o_mean_lp - t.t_mean_lp,
                 "RCTT (ours)": (t.o_mean_lp - t.t_mean_lp) - (ref.o_mean_lp - ref.t_mean_lp)}.items():
        a, lo, hi = auc_ci(t.member.values, s.values); G.append(dict(model=m, dataset=dsn, method=k, n=len(t), n_member=int(t.member.sum()), auroc=a, ci_lo=lo, ci_hi=hi))
G = pd.DataFrame(G); G.to_csv(f"{R}/sota_real_members.csv", index=False); print(G.round(3).to_string())
