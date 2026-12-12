"""Build LaTeX tables and number macros for the revised paper from results/rev_*.csv.
Writes paper/gen/*.tex. Every number quoted in RQ2-RQ4 comes from here, so a rerun of analyze3.py + this script updates the paper."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from paths import ROOT, HF_CACHE  # repository root and model cache (see paths.py)
import os, numpy as np, pandas as pd
R = ROOT + "/results"; O = ROOT + "/paper_tables"; os.makedirs(O, exist_ok=True)
def rd(f): p = f"{R}/{f}"; return pd.read_csv(p) if os.path.exists(p) and os.path.getsize(p) else pd.DataFrame()
def f3(x): return "--" if pd.isna(x) else f"{x:.3f}".replace("-", "$-$") if x < 0 else f"{x:.3f}"
def f2(x): return "--" if pd.isna(x) else f"{x:.2f}"
def pct(x): return "--" if pd.isna(x) else f"{100*x:.1f}\\%"
def pv(p):
    if pd.isna(p): return "--"
    return "$<$0.001" if p < .001 else f"{p:.3f}"
M = {}  # macros
def mac(name, val): M[name] = val
DS = {"PROMISE_NFR": "PROMISE", "PURE": "PURE"}

# ---------- controls, item level ----------
A = rd("rev_controls_item.csv")
if len(A):
    ctrls = list(dict.fromkeys(A.control)); dets = list(dict.fromkeys(A.detector))
    lab = {c: c.split(":")[0].replace("Ctrl ", "") for c in ctrls}
    rows = []
    for d in dets:
        cells = []
        for c in ctrls:
            rr = A[(A.control == c) & (A.detector == d)]
            if not len(rr): cells.append("--"); continue
            r = rr.iloc[0]; s = f3(r.auroc)
            if r.detector == r.best: s = "\\textbf{" + s + "}"
            elif r.delong_p_vs_best >= .05: s = s + "$^{\\dagger}$"
            cells.append(s)
        rows.append(d.replace("%", "\\%") + " & " + " & ".join(cells) + " \\\\")
    desc = "; ".join(f"{lab[c]} = {c.split(': ',1)[1]}" for c in ctrls)
    T = ["\\begin{table}[!tbp]", "\\centering",
         "\\caption{Item-level AUROC on the positive controls (" + desc + "). Bold: best detector per control; $^{\\dagger}$: not significantly different from the best (DeLong, $p\\geq0.05$). "
         f"{int(A.n.iloc[0])} items per control, about half of them seen in training. 95\\% bootstrap intervals are in the replication package.}}\\label{{tab:control}}",
         "\\footnotesize", "\\begin{tabular}{@{}l" + "c" * len(ctrls) + "@{}}", "\\toprule", "Detector & " + " & ".join(lab[c] for c in ctrls) + " \\\\", "\\midrule", *rows, "\\bottomrule", "\\end{tabular}", "\\end{table}"]
    open(f"{O}/tab_control.tex", "w").write("\n".join(T) + "\n")
    for c in ctrls:
        k = lab[c]; s = A[A.control == c].set_index("detector")
        for d, nm in [("Loss", "Loss"), ("zlib ratio", "Zlib"), ("Min-K%", "Mink"), ("Min-K%++", "Minkpp"), ("Suffix completion", "Suffix"), ("Reference ratio", "Ref"), ("Twin neighbour", "Twin"), ("Twin gap, reference-calibrated", "Rctt"), ("Neighbourhood (Mattern)", "Mat")]:
            if d in s.index:
                mac(f"auc{k}{nm}", f3(s.loc[d, "auroc"])); mac(f"ci{k}{nm}", f"[{f3(s.loc[d,'ci_lo'])}, {f3(s.loc[d,'ci_hi'])}]"); mac(f"dl{k}{nm}", pv(s.loc[d, "delong_p_vs_best"]))
        mac(f"nCtrl{k}", str(int(s.n.iloc[0]))); mac(f"nSeen{k}", str(int(s.n_seen.iloc[0])))

# ---------- twin preference + verdicts ----------
B = rd("rev_twin_pref.csv"); V = rd("rev_verdicts.csv"); L = rd("rev_null_loo.csv")
if len(B):
    order = ["Pythia-70M", "Pythia-160M", "Pythia-410M", "Pythia-1B", "Pythia-1.4B", "Pythia-2.8B", "OLMo-2-1B", "OLMo-2-7B", "Qwen2.5-0.5B", "Qwen2.5-1.5B", "Qwen2.5-3B", "Qwen2.5-7B",
             "SmolLM2-1.7B", "StarCoder2-3B"]
    ctrlm = sorted([m for m in B.model.unique() if m.startswith("Ctrl")])
    rows = []
    for m in order + ctrlm:
        if m not in set(B.model): continue
        cells = [m.replace("Pythia-", "").replace("Qwen2.5-", "Qwen ").replace("seed ", "s") if m.startswith("Ctrl") else m]
        for ds in ["PROMISE_NFR", "PURE"]:
            b = B[(B.model == m) & (B.dataset == ds)]
            cells += [pct(b.frac_pref.iloc[0]) if len(b) else "--", pv(b.neigh_p.iloc[0]) if len(b) else "--"]
            v = V[(V.model == m) & (V.dataset == ds)] if len(V) else pd.DataFrame()
            if len(v): cells += [f3(v.excess_nearest.iloc[0]) + f" ({v.nearest_ref.iloc[0].replace('Pythia-','')})", "yes" if v.flag.iloc[0] else "no"]
            elif m.startswith("Pythia") and len(L) and len(L[(L.held_out == m) & (L.dataset == ds)]):
                l = L[(L.held_out == m) & (L.dataset == ds)].iloc[0]
                cells += [f3(l.excess_nearest) + f" ({l.nearest_ref.replace('Pythia-','')})", ("yes" if l.flag_all_refs else "no") + "$^{*}$"]
            else: cells += ["--", "--"]
        rows.append(" & ".join(cells) + " \\\\")
        if m == order[5] or (m == "StarCoder2-3B") or (m == "SmolLM2-1.7B" and "StarCoder2-3B" not in set(B.model)):
            rows.append("\\midrule")
    nP = int(B[B.dataset == "PROMISE_NFR"].n.max()); nU = int(B[B.dataset == "PURE"].n.max())
    T = ["\\begin{table*}[t]", "\\centering",
         "\\caption{Dataset-level twin tests. \\emph{Pref.}: share of items whose original wording the model finds more likely than its twin, with a one-sided sign test against 50\\% (the naive test). "
         "\\emph{Excess}: difference in that share between the model and the nearest-size Pythia reference (named in brackets). \\emph{Flag}: the calibrated test fires only if the excess over \\emph{every} Pythia reference exceeds the largest excess seen between two Pythia models and every McNemar $p<0.05$. "
         f"$^{{*}}$Leave-one-out: the Pythia model is tested against the other Pythia models only. Items with at least one edit: PROMISE {nP}, PURE {nU}.}}\\label{{tab:twin}}",
         "\\footnotesize", "\\setlength{\\tabcolsep}{3.5pt}", "\\begin{tabular}{@{}lcccc@{\\quad}cccc@{}}", "\\toprule",
         " & \\multicolumn{4}{c}{PROMISE NFR} & \\multicolumn{4}{c}{PURE (XML subset)} \\\\", "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
         "Model & Pref. & $p$ & Excess & Flag & Pref. & $p$ & Excess & Flag \\\\", "\\midrule", *rows]
    if T[-1] == "\\midrule": T.pop()
    T += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    open(f"{O}/tab_twin.tex", "w").write("\n".join(T) + "\n")
    for ds in ["PROMISE_NFR", "PURE"]:
        k = DS[ds]; b = B[B.dataset == ds].set_index("model")
        clean = b[~b.index.str.startswith("Ctrl")]
        mac(f"nNaiveFlag{k}", str(int((clean.neigh_p < .05).sum()))); mac(f"nClean{k}", str(len(clean)))
        mac(f"prefMin{k}", pct(clean.frac_pref.min())); mac(f"prefMax{k}", pct(clean.frac_pref.max()))
        for m in b.index: mac("pref" + k + m.split(":")[0].replace("Ctrl ", "Ctrl").replace("-", "").replace(".", "").replace(" ", ""), pct(b.loc[m, "frac_pref"]))
        if len(L):
            l = L[L.dataset == ds]; mac(f"looBand{k}", f3(l.band.max())); mac(f"looFlags{k}", str(int(l.flag_all_refs.sum()))); mac(f"looN{k}", str(len(l)))
        if len(V):
            v = V[V.dataset == ds].set_index("model")
            for m in v.index:
                key = m.split(":")[0].replace("Ctrl ", "Ctrl").replace("-", "").replace(".", "").replace(" ", "")
                mac(f"exNear{k}{key}", f3(v.loc[m, "excess_nearest"])); mac(f"pNear{k}{key}", pv(v.loc[m, "p_nearest"]))
                if not pd.isna(v.loc[m, "excess_same_base"]): mac(f"exBase{k}{key}", f3(v.loc[m, "excess_same_base"])); mac(f"pBase{k}{key}", pv(v.loc[m, "p_same_base"]))
            mac(f"band{k}", f3(v.band.iloc[0]))
            cl = v[~v.index.str.startswith("Ctrl")]; mac(f"nCalFlag{k}", str(int(cl.flag.sum()))); mac(f"nCalTested{k}", str(len(cl)))
            ct = v[v.index.str.startswith("Ctrl")]; mac(f"nCtrlFlag{k}", str(int(ct.flag.sum()))); mac(f"nCtrlTested{k}", str(len(ct)))

# ---------- labels ----------
D = rd("rev_labels.csv")
if len(D):
    rows = []
    D = D[D.subset != "not in split"]
    _ORD = ["Pythia-70M", "Pythia-160M", "Pythia-410M", "Pythia-1B", "Pythia-1.4B", "Pythia-2.8B", "OLMo-2-1B", "OLMo-2-7B", "Qwen2.5-0.5B", "Qwen2.5-1.5B", "Qwen2.5-3B", "Qwen2.5-7B", "SmolLM2-1.7B", "StarCoder2-3B"]
    D = D.assign(_o=D.model.map(lambda m: _ORD.index(m) if m in _ORD else 100 + ord(m[5])), _s=D.subset.map({"all": 0, "seen": 1, "unseen": 2})).sort_values(["_o", "_s"])
    for _, r in D.iterrows():
        nm = r.model.split(",")[0] if r.model.startswith("Ctrl") else r.model
        dn = r.model.replace("Pythia-", "").replace("Qwen2.5-", "Qwen ").replace("seed ", "s") if r.model.startswith("Ctrl") else r.model
        rows.append(f"{dn} & {r.subset} & {int(r.n)} & {f3(r.acc_orig)} & {f3(r.acc_twin)} & {f3(r.macro_f1_orig)} & {f3(r.macro_f1_twin)} & {int(r.n_classes_pred)} & {pv(r.pacost_p)} \\\\")
        key = nm.replace("Ctrl ", "Ctrl").replace("-", "").replace(".", "").replace(" ", "") + r.subset.replace(" ", "")
        mac(f"accO{key}", f3(r.acc_orig)); mac(f"accT{key}", f3(r.acc_twin)); mac(f"mfO{key}", f3(r.macro_f1_orig)); mac(f"mfT{key}", f3(r.macro_f1_twin)); mac(f"pc{key}", pv(r.pacost_p))
    ca = D[D.model.str.startswith("Ctrl A")].set_index("subset")
    if "seen" in ca.index: mac("nArffSplitEV", str(int(ca.loc["seen", "n"] + ca.loc["unseen", "n"]))); mac("nArffSeenEV", str(int(ca.loc["seen", "n"]))); mac("nArffUnseenEV", str(int(ca.loc["unseen", "n"])))
    ic = next((i for i, r in enumerate(rows) if r.startswith("Ctrl")), None)
    if ic: rows.insert(ic, "\\midrule")
    base = D[(D.subset == "all") & ~D.model.str.startswith("Ctrl")]
    mac("mfBaseMax", f3(base.macro_f1_orig.max())); mac("accBaseMax", f3(base.acc_orig.max()))
    mac("nPacostBase", str(int((base.pacost_p < .05).sum()))); mac("nLabelBase", str(len(base)))
    T = ["\\begin{table}[!tbp]", "\\centering",
         "\\caption{Label probe on the exact ARFF lines of PROMISE NFR (12 classes): accuracy and macro-F1 when the line is shown with its original text and with its twin, number of distinct classes predicted, and the PaCoST-style paired test (one-sided Wilcoxon, original vs twin confidence in the gold label). Majority-class accuracy is 0.411.}\\label{tab:labels}",
         "\\footnotesize", "\\setlength{\\tabcolsep}{3.5pt}", "\\begin{tabular}{@{}llrcccccc@{}}", "\\toprule",
         "Model & Items & $n$ & Acc.\\ orig & Acc.\\ twin & F1$_M$ orig & F1$_M$ twin & Cls & PaCoST $p$ \\\\", "\\midrule", *rows, "\\bottomrule", "\\end{tabular}", "\\end{table}"]
    open(f"{O}/tab_labels.tex", "w").write("\n".join(T) + "\n")

# ---------- Oren ----------
E = rd("rev_oren.csv")
if len(E):
    rows = []
    ORD = ["Pythia-70M", "Pythia-160M", "Pythia-410M", "Pythia-1B", "Pythia-1.4B", "Pythia-2.8B", "OLMo-2-1B", "OLMo-2-7B", "Qwen2.5-0.5B", "Qwen2.5-1.5B", "Qwen2.5-3B", "Qwen2.5-7B", "SmolLM2-1.7B", "StarCoder2-3B"]
    mods = [m for m in ORD if m in set(E.model)] + sorted(m for m in E.model.unique() if m not in ORD)
    for m in mods:
        g = E[E.model == m].set_index("kind")
        c = [m.split(",")[0] if m.startswith("Ctrl") else m]
        disp = m.replace("Pythia-", "").replace("Qwen2.5-", "Qwen ").replace("seed ", "s") if m.startswith("Ctrl") else m
        for kd in ["global", "within_project"]:
            c += [f2(g.loc[kd, "mean_diff"]) if kd in g.index else "--", pv(g.loc[kd, "t_p"]) if kd in g.index else "--"]
        rows.append(" & ".join([disp] + c[1:]) + " \\\\")
        if m.startswith("Ctrl") and not rows[-2:-1] == ["\\midrule"] and not any(r.startswith("Ctrl") for r in rows[:-1]): rows.insert(len(rows) - 1, "\\midrule")
        key = c[0].replace("Ctrl ", "Ctrl").replace("-", "").replace(".", "").replace(" ", "")
        for kd, nm in [("global", "G"), ("within_project", "W")]:
            if kd in g.index: mac(f"oren{nm}{key}", pv(g.loc[kd, "t_p"])); mac(f"orenD{nm}{key}", f2(g.loc[kd, "mean_diff"]))
    cl = E[~E.model.str.startswith("Ctrl")]
    for kd, nm in [("global", "G"), ("within_project", "W")]:
        x = cl[cl.kind == kd]; mac(f"orenFlag{nm}", str(int((x.t_p < .05).sum()))); mac(f"orenN{nm}", str(len(x)))
    T = ["\\begin{table}[!tbp]", "\\centering",
         "\\caption{Oren-style exchangeability test on the PROMISE NFR ARFF file: mean log-likelihood advantage (nats) of the canonical line order over random permutations, and one-sided $t$-test $p$ over shards. \\emph{Global}: shards permuted across the whole file; \\emph{within project}: lines permuted only inside each project block.}\\label{tab:oren}",
         "\\footnotesize", "\\begin{tabular}{@{}lcccc@{}}", "\\toprule", " & \\multicolumn{2}{c}{Global} & \\multicolumn{2}{c}{Within project} \\\\", "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
         "Model & Diff. & $p$ & Diff. & $p$ \\\\", "\\midrule", *rows, "\\bottomrule", "\\end{tabular}", "\\end{table}"]
    open(f"{O}/tab_oren.tex", "w").write("\n".join(T) + "\n")

# ---------- Mattern dataset level ----------
C = rd("rev_mattern_dataset.csv")
if len(C):
    for _, r in C.iterrows():
        key = (r.model.split(",")[0] if r.model.startswith("Ctrl") else r.model).replace("Ctrl ", "Ctrl").replace("-", "").replace(".", "").replace(" ", "")
        mac(f"mat{key}", pct(r.frac_orig_above_neighbours)); mac(f"matP{key}", pv(r.p))
    cl = C[~C.model.str.startswith("Ctrl")]; mac("matFlag", str(int((cl.p < .05).sum()))); mac("matN", str(len(cl)))
    mac("matMin", pct(cl.frac_orig_above_neighbours.min())); mac("matMax", pct(cl.frac_orig_above_neighbours.max()))

# ---------- real members ----------
H = rd("rev_real_members.csv")
if len(H):
    rows = []
    for (m, ds), g in H.groupby(["model", "dataset"], sort=False):
        g = g.set_index("detector")
        for d in g.index:
            key = m.replace("-", "").replace(".", "") + DS[ds] + d.replace(" ", "").replace("%", "pct").replace("+", "p").replace(",", "").replace("-", "")
            mac(f"rm{key}", f3(g.loc[d, "auroc"])); mac(f"rmci{key}", f"[{f3(g.loc[d,'ci_lo'])}, {f3(g.loc[d,'ci_hi'])}]")
        mac("rmN" + m.replace("-", "").replace(".", "") + DS[ds], str(int(g.n_member.iloc[0])))
    piv = H.pivot_table(index="detector", columns=["model", "dataset"], values="auroc", sort=False)
    cols = list(piv.columns)
    rows = [d.replace("%", "\\%") + " & " + " & ".join(f3(piv.loc[d, c]) for c in cols) + " \\\\" for d in piv.index]
    nm = {c: f"{c[0]}, {DS[c[1]]} ({int(H[(H.model==c[0])&(H.dataset==c[1])].n_member.iloc[0])})" for c in cols}
    T = ["\\begin{table}[!tbp]", "\\centering",
         "\\caption{AUROC for separating items with an exact 12-gram hit in OLMo-mix-1124 (members, count in brackets) from the rest, scored by OLMo-2 models trained on that mix. With so few members the 95\\% intervals are wide (typically $\\pm$0.15--0.3); see the replication package.}\\label{tab:realmem}",
         "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{@{}l" + "c" * len(cols) + "@{}}", "\\toprule",
         "Detector & " + " & ".join("\\shortstack{" + nm[c].replace(", ", "\\\\") + "}" for c in cols) + " \\\\", "\\midrule", *rows, "\\bottomrule", "\\end{tabular}", "\\end{table}"]
    open(f"{O}/tab_realmem.tex", "w").write("\n".join(T) + "\n")


# ---------- item counts (design section) ----------
import re as _re
it = pd.read_csv(ROOT + "/data/items_sel.csv"); num = lambda t: _re.findall(r"\d+(?:\.\d+)?", t)
it["numedit"] = [num(a) != num(b) for a, b in zip(it.text, it.twin)]; it["nw"] = it.text.str.split().str.len()
for ds, g in it.groupby("dataset"):
    k = DS[ds]; ev = g[g.n_changes > 0]
    mac(f"nItems{k}", f"{len(g):,}"); mac(f"nZero{k}", str(int((g.n_changes == 0).sum()))); mac(f"pctZero{k}", f"{100*(g.n_changes==0).mean():.1f}\\%")
    mac(f"nEV{k}", str(len(ev))); mac(f"pctNum{k}", f"{100*ev.numedit.mean():.1f}\\%"); mac(f"medEdits{k}", f"{ev.n_changes.median():g}")
    mac(f"wZero{k}", f"{g[g.n_changes==0].nw.median():g}"); mac(f"wEV{k}", f"{ev.nw.median():g}")
sp = pd.read_csv(f"{R}/control_split.csv"); evs = set(it[it.n_changes > 0].item_id)
mac("nSplit", str(len(sp))); mac("nSplitEV", str(int(sp.item_id.isin(evs).sum())))
ar = pd.read_csv(f"{R}/arff__home_user_ft_pythia-410m-promise-ep1.csv"); mac("nArff", str(len(ar))); mac("nArffEV", str(int((ar.n_changes > 0).sum())))

# ---------- controls seen/unseen; no-numeric sensitivity ----------
J = rd("rev_ctrl_seen_unseen.csv")
for _, r in J.iterrows():
    k = r.control.split(":")[0].replace("Ctrl ", "") + r.subset.capitalize()
    mac(f"cpref{k}", pct(r.pref_ctrl)); mac(f"bpref{k}", pct(r.pref_base)); mac(f"clp{k}", f3(r.lp_ctrl)); mac(f"blp{k}", f3(r.lp_base))
K = rd("rev_twin_pref_nonum.csv")
if len(K):
    for ds in ["PROMISE_NFR", "PURE"]:
        k = DS[ds]; b = K[(K.dataset == ds) & ~K.model.str.startswith("Ctrl")]
        mac(f"nnFlag{k}", str(int((b.neigh_p < .05).sum()))); mac(f"nnN{k}", str(len(b))); mac(f"nnMin{k}", pct(b.frac_pref.min())); mac(f"nnMax{k}", pct(b.frac_pref.max()))
        mac(f"nnItems{k}", str(int(b.n.max())))
I = rd("rev_power.csv")
if len(I):
    ok = I[I.flag_rate_nearest >= .8]; mac("powFrac", pct(ok.fraction_exposed.min()) if len(ok) else "more than 40\\%")
    mac("powBand", f3(I.band_nearest.iloc[0])); mac("powNear", I.nearest_ref.iloc[0])
    half = I[I.flag_rate_nearest >= .5]; mac("powHalf", pct(half.fraction_exposed.min()) if len(half) else "--")
    mac("powAllMax", pct(I.flag_rate_all_refs.max()))

# ---------- size dependence and LOO detail ----------
from scipy.stats import spearmanr
SZ = {"Pythia-70M": .07, "Pythia-160M": .16, "Pythia-410M": .41, "Pythia-1B": 1.0, "Pythia-1.4B": 1.4, "Pythia-2.8B": 2.8}
for ds in ["PROMISE_NFR", "PURE"]:
    b = B[(B.dataset == ds) & B.model.isin(SZ)]; r = spearmanr([SZ[m] for m in b.model], b.frac_pref)
    mac(f"rho{DS[ds]}", f"{r.statistic:.2f}"); mac(f"rhoP{DS[ds]}", f"{r.pvalue:.3f}")
    if len(L):
        l = L[(L.dataset == ds) & (L.held_out == "Pythia-2.8B")]
        if len(l): mac(f"looBigMin{DS[ds]}", f3(l.min_excess.iloc[0])); mac(f"looBigBand{DS[ds]}", f3(l.band.iloc[0]))

if len(V):
    for ds in ["PROMISE_NFR", "PURE"]:
        c = V[(V.dataset == ds) & V.model.str.startswith("Ctrl")]
        mac(f"cbMin{DS[ds]}", f3(c.excess_same_base.min())); mac(f"cbMax{DS[ds]}", f3(c.excess_same_base.max()))
        mac(f"cFlag{DS[ds]}", str(int(c.flag.sum())))
if len(I): mac("powMaxFrac", pct(I.fraction_exposed.max()).replace(".0", ""))

for c in ["A", "B"]:
    mk = rd(f"mink_k_ctrl{c}.csv")
    if len(mk):
        pp = mk[mk.score == "minkpp"]; m = mk[mk.score == "mink"]
        mac(f"mkppMax{c}", f3(pp.auroc.max())); mac(f"mkppMin{c}", f3(pp.auroc.min())); mac(f"mkMax{c}", f3(m[m.k < 1].auroc.max())); mac(f"mkMin{c}", f3(m.auroc.min()))

with open(f"{O}/numbers.tex", "w") as fh:
    for k, v in sorted(M.items()):
        k2 = "N" + "".join(ch for ch in k if ch.isalpha() or ch.isdigit())
        k2 = k2.translate(str.maketrans("0123456789", "ABCDEFGHIJ"))  # LaTeX macro names: letters only
        fh.write(f"\\newcommand{{\\{k2}}}{{{v}}}\n")
print(len(M), "macros;", sorted(os.listdir(O)))
