"""Review-3 tables and macros (paper/gen/numbers3.tex, tab_train, tab_lowfpr, tab_nact, tab_ablation, tab_labels3)."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from paths import ROOT, HF_CACHE  # repository root and model cache (see paths.py)
import os, re, json, glob, numpy as np, pandas as pd
R = ROOT + "/results"; O = ROOT + "/paper_tables"
exec(open(ROOT + "/analysis/gen_tables.py").read().split("# ---------- controls, item level")[0].split("M = {}")[0])
M = {}
def key(s): return re.sub(r"[^A-Za-z]", "", "".join("ABCDEFGHIJ"[int(c)] if c.isdigit() else c for c in s))
def mac(n, v): M[key(n)] = v
def tex(s): return s.replace("%", "\\%").replace("_", "\\_")
# ---- PURE flow, representativeness, near duplicates
fl = rd("r3_pure_flow.csv")
if len(fl):
    mac("pureReqTagDocs", str((fl.method == "req tags").sum())); mac("pureShallDocs", str((fl.method == "shall sentences").sum()))
    mac("pureBroadExtra", f"{int((fl.n_broader_modal_rule - fl.n_candidates).clip(lower=0).sum()):,}")
rp = rd("r3_pure_representativeness.csv")
if len(rp):
    r = rp.iloc[0]; mac("pureSampleMedWords", f"{r.sample_median_words:.0f}"); mac("pureFullMedWords", f"{r.full_median_words:.0f}")
    mac("pureKSp", f"{r.ks_p:.2f}"); mac("pureSampleShall", pct(r.sample_shall_share)); mac("pureFullShall", pct(r.full_shall_share))
nd = rd("r3_near_duplicates.csv")
if len(nd):
    g = nd.set_index("dataset"); mac("ndPROMISE", str(int(g.loc["PROMISE_NFR", "near_dup_pairs"]))); mac("ndPURE", str(int(g.loc["PURE", "near_dup_pairs"])))
    mac("ndSplitA", str(int(g.loc["PROMISE split control_split.csv", "near_dup_pairs"])))
# ---- NACT items
ni = pd.read_csv(ROOT + "/data/nact_items.csv")
sib = ni[ni.set.str.startswith("SIB")]; mac("nSib", str(len(sib))); mac("nSibKept", str(int(sib.kept.sum())))
for s, k in [("PROMISE_NFR", "PROMISE"), ("PURE", "PURE"), ("SIB_DALPIAZ", "SibD"), ("SIB_PEXP", "SibP")]:
    x = ni[ni.set == s]; mac("nactKept" + k, str(int(x.kept.sum()))); mac("nactKeptShare" + k, pct(x.kept.mean()))
kept = ni[ni.kept]
def only_modal(r):
    a, b = r.text.split(), r.adv_twin.split()
    diff = [(x, y) for x, y in zip(a, b) if x != y]
    return len(a) == len(b) and all(x.lower() in ("shall", "must") for x, _ in diff)
kept_om = kept.apply(only_modal, axis=1); mac("nactOnlyModal", pct(kept_om.mean()))
mac("nactOneEdit", pct((kept.adv_edits == 1).mean()))
rc = pd.read_csv(ROOT + "/data/siblings/promise-reclass.csv", quotechar="'", skipinitialspace=True, on_bad_lines="skip")
o = rc.Class.str.strip() == "F"; can = (o & (rc.IsFunctional == 0)) | (~o & (rc.IsFunctional == 1) & (rc.IsQuality == 0)); mac("nCanary", str(int(can.sum())))
# ---- control metadata
tr = []
specs = [("A", "pythia-410m-promise-ep1", "Pythia-410M", "seen half (seed 7), ARFF lines, shuffled", 1), ("B", "pythia-410m-promise-ep3", "Pythia-410M", "same as A", 3),
         ("C", "pythia410m-s13-ep1", "Pythia-410M", "seen half (seed 13), ARFF lines", 1), ("D", "pythia410m-ordered-ep1", "Pythia-410M", "seen half (seed 7), file order", 1),
         ("E", "qwen05b-s7-ep1", "Qwen2.5-0.5B", "seen half (seed 7), ARFF lines", 1), ("F", "ctl-randlabel", "Pythia-410M", "seen half, permuted labels", 1),
         ("G", "ctl-domain", "Pythia-410M", "PROMISE\\_exp projects 16--49 (no benchmark)", 1), ("H", "ctl-textonly", "Pythia-410M", "seen half, plain text", 1),
         ("I", "ctl-projsplit", "Pythia-410M", "project-disjoint half, ARFF lines", 1), ("J", "ctl-mix40k", "Pythia-410M", "seen half + 40k WikiText tokens", 1),
         ("K", "ctl-mix150k", "Pythia-410M", "seen half + 150k WikiText tokens", 1)]
for c, d, base, data, ep in specs:
    mf = f"/home/user/ft/{d}/control_meta.json"; m = json.load(open(mf)) if os.path.exists(mf) else {}
    nseq = m.get("n_sequences", 37 if c in "ACDE" or c == "B" else None); upd = nseq * ep if nseq else None
    bg = m.get("bg_tokens", 0)
    tr.append(f"{c} & {base} & {data} & {ep} & {upd if upd else '--'} & {f'{bg:,}' if bg else '--'} \\\\")
    if c == "F" and m: mac("rlChanged", pct(m.get("changed_share", np.nan)))
    if c == "G": mac("domLines", "292")
sp = rd("control_split_ctl-projsplit.csv")
mac("psSeen", str(int(sp.seen.sum())) if len(sp) else "TBD")

# ======================= review-3 results tables =======================
def f2(x): return "--" if pd.isna(x) else (f"$-${abs(x):.2f}" if x < -0.005 else f"{abs(x):.2f}" if abs(x) < 0.005 else f"{x:.2f}")
def f3s(x): return "--" if pd.isna(x) else (f"$-${abs(x):.3f}" if x < 0 else f"{x:.3f}")
def pv3(p): return "--" if pd.isna(p) else ("$<$0.001" if p < .001 else f"{p:.3f}")
CLEAN = ["Pythia-70M", "Pythia-160M", "Pythia-410M", "Pythia-1B", "Pythia-1.4B", "Pythia-2.8B", "gpt2-large"]
OPEN = ["OLMo-2-1B", "OLMo-2-7B", "Qwen2.5-0.5B", "Qwen2.5-1.5B", "Qwen2.5-3B", "Qwen2.5-7B", "SmolLM2-1.7B", "StarCoder2-3B"]
def short(m): return m if not m.startswith("Ctrl") else (m.replace("Pythia-410M", "410M").replace("Qwen2.5-0.5B", "Qwen 0.5B").replace("seed ", "s").replace(", 1 ep", "").replace(", 3 ep", ", 3 ep")
                      .replace("other RE data (domain)", "domain (other RE data)").replace("mixed corpus, ", "mixed, ").replace(" bg tokens", " bg"))
# ---- low-FPR item-level table
A = rd("r3_controls_item.csv")
if len(A):
    dets = ["Loss", "zlib ratio", "Min-K%", "Min-K%++", "Suffix completion", "Reference ratio", "Twin gap"]
    ctr = sorted(A.control.unique(), key=lambda c: c.split(":")[0])
    rows = []
    for c in ctr:
        a = A[A.control == c].set_index("detector"); cells = [short(c)]
        for d in dets:
            if d in a.index: r = a.loc[d]; cells.append(f"{r.auroc:.2f} / {r.tpr1:.2f} / {r.tpr5:.2f}" + ("$^{\\dagger}$" if r.p_holm < .05 else ""))
            else: cells.append("--")
        rows.append(" & ".join(cells) + " \\\\")
        mac("lfTprFive" + c.split(":")[0].replace("Ctrl ", ""), f2(a.tpr5.max())); mac("lfAuc" + c.split(":")[0].replace("Ctrl ", ""), f2(a.auroc.max()))
        mac("lfTprOne" + c.split(":")[0].replace("Ctrl ", ""), f2(a.tpr1.max()))
    one = A[~A.control.str.contains("3 ep|domain|project-disjoint")]; one = one[one.detector != "Twin gap"]
    mac("lfTprFiveMin", f2(one.groupby("control").tpr5.max().min())); mac("lfTprFiveMax", f2(one.groupby("control").tpr5.max().max()))
    mac("lfTprOneMax", f2(one.groupby("control").tpr1.max().max()))
    nd_ = A[~A.control.str.contains("domain")]; mac("lfAuprcDiff", f2((nd_.auprc - nd_.auroc).abs().max()))
    T = ["\\begin{table*}[t]", "\\centering", "\\caption{Item-level detection in the controls: AUROC / TPR at 1\\% FPR / TPR at 5\\% FPR for separating seen from unseen PROMISE NFR items (562 items with twin edits). "
         "$^{\\dagger}$AUROC significantly below the best detector of that control (project-clustered bootstrap, Holm-adjusted $p<0.05$). Control G saw no benchmark items, so its seen/unseen labels are those of control A and every value should be at chance.}\\label{tab:lowfpr}",
         "\\scriptsize", "\\setlength{\\tabcolsep}{2.6pt}", "\\begin{tabular}{@{}l" + "c" * len(dets) + "@{}}", "\\toprule",
         "Control & " + " & ".join(d.replace("Suffix completion", "Suffix").replace("Reference ratio", "Ref.\\ ratio").replace("%", "\\%") for d in dets) + " \\\\", "\\midrule", *rows,
         "\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    open(f"{O}/tab_lowfpr.tex", "w").write("\n".join(T) + "\n")
# ---- NACT table
S1 = rd("r3_nact_single.csv"); N3 = rd("r3_nact.csv")
if len(S1):
    allm = list(S1.model.unique()); ctrls = sorted([m for m in allm if m.startswith("Ctrl")], key=lambda c: c.split(":")[0])
    order = [m for m in CLEAN + OPEN if m in allm] + ctrls
    rows = []
    def cell(m, ds, anchor):
        x = N3[(N3.model == m) & (N3.dataset == ds) & (N3.anchor == anchor)]
        if not len(x): return ["--", "--"]
        x = x.iloc[0]; return [f"{f3s(x.delta)} [{f2(x.lo)}, {f2(x.hi)}]", "yes" if x.flag else "no"]
    for m in order:
        cells = [short(m)]
        for ds in ["PROMISE_NFR", "PURE"]:
            s = S1[(S1.model == m) & (S1.dataset == ds)].iloc[0]
            cells += [f"{s.pi_b:.3f}", "yes" if s.flag_single else "no"] + cell(m, ds, "all siblings")
            if ds == "PROMISE_NFR": cells += [cell(m, ds, "Dalpiaz only")[1]]
        rows.append(" & ".join(cells) + " \\\\")
        nxt = order[order.index(m) + 1] if order.index(m) + 1 < len(order) else None
        if nxt and ((m in CLEAN) != (nxt in CLEAN) or m.startswith("Ctrl") != nxt.startswith("Ctrl")): rows.append("\\midrule")
    rows = [r for i, r in enumerate(rows) if not (r == "\\midrule" and i and rows[i - 1] == "\\midrule")]
    if rows[-1] == "\\midrule": rows.pop()
    T = ["\\begin{table*}[t]", "\\centering", "\\caption{NACT results. $\\hat\\pi_B$: share of benchmark items on which the model prefers the original over its adverse twin; \\emph{Single}: one-sided sign test of $\\pi_B>1/2$ (Holm over non-control models). "
         "$\\hat\\Delta$: sibling-anchored contrast (Eq.~\\ref{eq:delta}) against all siblings, with 95\\% project-clustered bootstrap interval; \\emph{Anch.}: the pre-specified primary rule; \\emph{Dalp.}: the same rule with the Dalpiaz siblings only (secondary). "
         "Siblings: all 331 kept; preference of each model on them is $\\hat\\pi_S=\\hat\\pi_B-\\hat\\Delta$.}\\label{tab:nact}",
         "\\scriptsize", "\\setlength{\\tabcolsep}{2.8pt}", "\\begin{tabular}{@{}lcccccc@{\\quad}cccc@{}}", "\\toprule",
         " & \\multicolumn{5}{c}{PROMISE NFR} & & \\multicolumn{4}{c}{PURE (XML subset)} \\\\", "\\cmidrule(lr){2-6}\\cmidrule(lr){8-11}",
         "Model & $\\hat\\pi_B$ & Single & $\\hat\\Delta$ [95\\% CI] & Anch. & Dalp. & & $\\hat\\pi_B$ & Single & $\\hat\\Delta$ [95\\% CI] & Anch. \\\\", "\\midrule"]
    rows = [r.replace(" \\\\", " \\\\") for r in rows]
    # insert empty spacer column between PROMISE and PURE
    rows2 = []
    for r in rows:
        if r == "\\midrule": rows2.append(r); continue
        c = r[:-3].split(" & "); rows2.append(" & ".join(c[:6] + [""] + c[6:]) + " \\\\")
    T += rows2 + ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    open(f"{O}/tab_nact.tex", "w").write("\n".join(T) + "\n")
    # macros
    P = S1[S1.dataset == "PROMISE_NFR"].set_index("model"); U = S1[S1.dataset == "PURE"].set_index("model")
    cl = P.loc[[m for m in CLEAN if m in P.index]]; op = P.loc[[m for m in OPEN if m in P.index]]
    mac("nactCleanN", str(len(cl))); mac("nactCleanSingleFlags", str(int(cl.flag_single.sum()))); mac("nactCleanPiMin", f"{cl.pi_b.min():.3f}"); mac("nactCleanPiMax", f"{cl.pi_b.max():.3f}")
    mac("nactOpenN", str(len(op))); mac("nactOpenSingleFlags", str(int(op.flag_single.sum()))); mac("nactOpenPiMax", f"{op.pi_b.max():.3f}"); mac("nactOpenPiMin", f"{op.pi_b.min():.3f}")
    opu = U.loc[[m for m in OPEN if m in U.index]]; mac("nactOpenPiMaxPURE", f"{opu.pi_b.max():.3f}"); mac("nactOpenSingleFlagsPURE", str(int(opu.flag_single.sum())))
    exp = [m for m in ctrls if not m.startswith("Ctrl G")]
    mac("nactCtrlN", str(len(exp))); mac("nactCtrlSingleFlags", str(int(P.loc[exp].flag_single.sum()))); mac("nactCtrlPiMin", f"{P.loc[exp].pi_b.min():.3f}")
    mac("nactCtrlPUREFlags", str(int(U.loc[exp].flag_single.sum())))
    an = N3[(N3.anchor == "all siblings")].set_index(["model", "dataset"]); ad = N3[(N3.anchor == "Dalpiaz only")].set_index(["model", "dataset"])
    letters = lambda ms: ", ".join(m.split(":")[0].replace("Ctrl ", "") for m in ms[:-1]) + (" and " if len(ms) > 1 else "") + (ms[-1].split(":")[0].replace("Ctrl ", "") if ms else "")
    dal_ = [m for m in exp if ad.loc[(m, "PROMISE_NFR"), "flag"]]; mac("nactDalpList", letters(dal_)); mac("nactDalpMissList", letters([m for m in exp if m not in dal_]))
    anc_ = [m for m in exp if an.loc[(m, "PROMISE_NFR"), "flag"]]; mac("nactAnchList", letters(anc_))
    mac("nactCtrlAnchFlags", str(int(sum(an.loc[(m, "PROMISE_NFR"), "flag"] for m in exp)))); mac("nactCtrlDalpFlags", str(int(sum(ad.loc[(m, "PROMISE_NFR"), "flag"] for m in exp))))
    mac("nactNonCtrlAnchFlags", str(int(sum(an.loc[(m, d), "flag"] for m in CLEAN + OPEN for d in ["PROMISE_NFR", "PURE"] if (m, d) in an.index))))
    mac("nactNonCtrlDalpFlags", str(int(sum(ad.loc[(m, d), "flag"] for m in CLEAN + OPEN for d in ["PROMISE_NFR", "PURE"] if (m, d) in ad.index))))
    for m in ctrls + CLEAN + OPEN:
        if m not in P.index: continue
        k = m.split(":")[0].replace("Ctrl ", "Ctrl").replace("-", "").replace(".", "").replace(" ", "")
        mac("nactPi" + k, f"{P.loc[m, 'pi_b']:.3f}"); mac("nactPiPURE" + k, f"{U.loc[m, 'pi_b']:.3f}"); mac("nactPiS" + k, f"{P.loc[m, 'pi_s']:.3f}")
        mac("nactDelta" + k, f3s(an.loc[(m, "PROMISE_NFR"), "delta"])); mac("nactDeltaLo" + k, f2(an.loc[(m, "PROMISE_NFR"), "lo"])); mac("nactDeltaHi" + k, f2(an.loc[(m, "PROMISE_NFR"), "hi"]))
        mac("nactDeltaPURE" + k, f3s(an.loc[(m, "PURE"), "delta"]))
        for part in ["seen", "unseen"]:
            x = S1[(S1.model == m) & (S1.dataset == f"PROMISE_NFR {part}")]
            if len(x): mac(f"nactPi{part.capitalize()}" + k, f"{x.pi_b.iloc[0]:.3f}")
    sib = pd.read_csv(f"{R}/nact_EleutherAI_pythia-410m.csv") if os.path.exists(f"{R}/nact_EleutherAI_pythia-410m.csv") else None
    # sibling-set preference by source for selected controls (register spill-over)
    for f, k in [("nact_ft_ctl-textonly.csv", "CtrlH"), ("nact_ft_ctl-domain.csv", "CtrlG"), ("nact_ft_pythia-410m-promise-ep1.csv", "CtrlA")]:
        if os.path.exists(f"{R}/{f}"):
            d = pd.read_csv(f"{R}/{f}"); d["pref"] = d.lp_o > d.lp_t
            for s_, kk in [("SIB_DALPIAZ", "SibD"), ("SIB_PEXP", "SibP")]: mac(f"nactPi{kk}{k}", f"{d[d.set == s_].pref.mean():.3f}")
pw = rd("r3_nact_power.csv")
if len(pw): mac("nactPowMax", f"{pw.power.max():.2f}")
# ---- labels (review 3)
L3 = rd("r3_labels.csv"); RL = rd("r3_randlabel.csv"); CN = rd("r3_label_canaries.csv")
if len(L3):
    for _, r in L3.iterrows():
        k = r.model.split(":")[0].replace("Ctrl ", "Ctrl").replace("-", "").replace(".", "").replace(" ", "")
        if not pd.isna(r.did): mac("did" + k, f3s(r.did)); mac("didLo" + k, f2(r.did_lo)); mac("didHi" + k, f2(r.did_hi))
        mac("pcBH" + k, pv3(r.pacost_p_bh)); mac("mfO" + k, f"{r.mf1_o:.3f}")
    base = L3[~L3.model.str.startswith("Ctrl")]; mac("nPacostBH", str(int((base.pacost_p_bh < .05).sum()))); mac("nLabelBaseThree", str(len(base)))
if len(RL):
    r = RL.iloc[0]; mac("rlAssignedRecall", f"{r.assigned_recall_o:.3f}"); mac("rlChance", f"{r.chance:.3f}"); mac("rlNChanged", str(int(r.n_changed))); mac("rlGoldRecall", f"{r.gold_recall_o:.3f}")
if len(CN):
    c = CN.set_index("model"); cl = c.loc[[m for m in CLEAN if m in c.index]]
    mac("canCleanFlags", str(int((cl.p_vs_agree < .05).sum()))); mac("canCleanN", str(len(cl))); mac("canN", str(int(c.n_canary.max())))
    mac("canOrigSideMax", f"{c.canary_orig_side.max():.3f}")
    for m in c.index:
        k = m.split(":")[0].replace("Ctrl ", "Ctrl").replace("-", "").replace(".", "").replace(" ", ""); mac("canSide" + k, f"{c.loc[m, 'canary_orig_side']:.3f}"); mac("canP" + k, pv3(c.loc[m, "p_vs_agree"]))
    rows = []
    for _, r in L3.sort_values("model", key=lambda s: s.map(lambda m: (m.startswith("Ctrl"), m))).iterrows():
        cn = c.loc[r.model] if r.model in c.index else None
        rows.append(" & ".join([short(r.model), f"{r.mf1_o:.3f}", str(int(r.n_classes_pred)), pv3(r.pacost_p_bh), (f"{f3s(r.did)} [{f2(r.did_lo)}, {f2(r.did_hi)}]" if not pd.isna(r.did) else "--"),
                                f"{cn.canary_orig_side:.2f} vs {cn.agree_orig_side:.2f}" if cn is not None else "--", pv3(cn.p_vs_agree) if cn is not None else "--"]) + " \\\\")
    T = ["\\begin{table*}[t]", "\\centering", "\\caption{Label-recall probe on the ARFF lines (first-token protocol, 12 classes). \\emph{Classes}: number of distinct classes predicted. \\emph{PaCoST} $p$: paired confidence test, Benjamini--Hochberg adjusted over all models. "
         "\\emph{DiD}: difference-in-differences of accuracy (seen minus unseen, after minus before training) with project-clustered 95\\% interval, controls only. \\emph{Canary side}: share of the label canaries on which the model prefers the original label's side (F vs NFR), against the same share on non-canary items; $p$: one-sided test that canaries are more often on the original side.}\\label{tab:labels3}",
         "\\scriptsize", "\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{@{}lcccccc@{}}", "\\toprule", "Model & Macro-F1 & Classes & PaCoST $p_{BH}$ & DiD [95\\% CI] & Canary side & $p$ \\\\", "\\midrule", *rows,
         "\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    open(f"{O}/tab_labels3.tex", "w").write("\n".join(T) + "\n")
fs = rd("r3_label_fullseq_check.csv")
if len(fs):
    for _, r in fs.iterrows():
        k = str(r.get("model", "")).split(":")[0].replace("Ctrl ", "Ctrl").replace("-", "").replace(".", "").replace(" ", "")
        for col in fs.columns:
            if col != "model" and isinstance(r[col], (float, int, np.floating)) and not pd.isna(r[col]): mac("fs" + col.replace("_", "") + k, f"{r[col]:.3f}")
# ---- quantization
QQ = rd("r3_quant.csv")
if len(QQ):
    rows = []
    for pair in QQ.pair.unique():
        q = QQ[QQ.pair == pair].set_index("stat")
        get = lambda s, c: q.loc[s, c] if s in q.index else np.nan
        rows.append(" & ".join([pair.replace("_", " ").replace("hf bf16", "HF bf16").replace("gguf", "GGUF"), f2(get("o_mean_lp", "spearman")), f2(get("o_mink", "spearman")), f2(get("o_zlib", "spearman")),
                                f2(get("o_suffix_top1", "spearman")), f"{get('twin pref PROMISE_NFR','agree'):.3f}", f"{get('twin pref PURE','agree'):.3f}"]) + " \\\\")
        kk = pair.replace("hf_bf16", "H").replace("gguf_f16", "F").replace("gguf_q4", "Q").replace(" vs ", "")
        mac("qLp" + kk, f2(get("o_mean_lp", "spearman"))); mac("qAgreeP" + kk, f"{get('twin pref PROMISE_NFR','agree'):.3f}"); mac("qAgreeU" + kk, f"{get('twin pref PURE','agree'):.3f}")
        mac("qSuf" + kk, f2(get("o_suffix_top1", "spearman"))); mac("qMink" + kk, f2(get("o_mink", "spearman")))
    T = ["\\begin{table}[!tbp]", "\\centering", "\\caption{Quantisation check on Pythia-1B: Spearman correlation of item scores between precisions, and agreement of the per-item twin preference.}\\label{tab:quant}",
         "\\scriptsize", "\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{@{}lcccccc@{}}", "\\toprule", "Pair & Loss & Min-K\\% & zlib & Suffix & Pref.\\ agr.\\ P & Pref.\\ agr.\\ U \\\\", "\\midrule", *rows, "\\bottomrule", "\\end{tabular}", "\\end{table}"]
    open(f"{O}/tab_quant.tex", "w").write("\n".join(T) + "\n")

# ---- ablation table (naive twins -> calibrated -> adverse single -> anchored -> Dalpiaz anchor; canaries)
TP = rd("rev_twin_pref.csv"); VD = rd("rev_verdicts.csv"); LO = rd("rev_null_loo.csv")
if len(TP) and len(S1):
    from scipy.stats import binomtest
    PY = CLEAN[:6]; AE = sorted([m for m in TP.model.unique() if m.startswith("Ctrl")])
    def cnt(mask): return f"{int(mask.sum())}/{len(mask)}"
    rows = []
    def naive(m, ds): x = TP[(TP.model == m) & (TP.dataset == ds)]; return bool(len(x)) and x.neigh_p.iloc[0] < .05
    pd_ = pd.read_csv(f"{R}/probe_ft_ctl-domain.csv"); pd_ = pd_[(pd_.n_changes > 0) & (pd_.dataset == "PROMISE_NFR")]
    k_ = int((pd_.o_mean_lp > pd_.t_mean_lp).sum()); pdom = binomtest(k_, len(pd_), .5, alternative="greater").pvalue
    mac("naiveDomPref", pct(k_ / len(pd_))); mac("naiveDomP", pv3(pdom))
    clean_n = pd.Series([naive(m, d) for m in PY for d in ["PROMISE_NFR", "PURE"]])
    rows.append(["Naive twins, sign test (v2)", cnt(clean_n), cnt(pd.Series([naive(m, "PROMISE_NFR") for m in AE])), cnt(pd.Series([naive(m, "PURE") for m in AE])), "yes" if pdom < .05 else "no"])
    loo = pd.Series([bool(LO[(LO.held_out == m) & (LO.dataset == d)].flag_all_refs.iloc[0]) for m in PY for d in ["PROMISE_NFR", "PURE"]])
    vf = lambda d: pd.Series([bool(VD[(VD.model == m) & (VD.dataset == d)].flag.iloc[0]) for m in AE])
    import itertools
    PYF = {"Pythia-70M": "pythia-70m", "Pythia-160M": "pythia-160m", "Pythia-410M": "pythia-410m", "Pythia-1B": "pythia-1b", "Pythia-1.4B": "pythia-1.4b", "Pythia-2.8B": "pythia-2.8b"}
    PP = {k: pd.read_csv(f"{R}/probe_EleutherAI_{v}.csv").set_index("item_id") for k, v in PYF.items()}; PP["G"] = pd.read_csv(f"{R}/probe_ft_ctl-domain.csv").set_index("item_id")
    gid = PP["G"].index[(PP["G"].n_changes > 0) & (PP["G"].dataset == "PROMISE_NFR")]
    prf = lambda m: (PP[m].loc[gid, "o_mean_lp"] > PP[m].loc[gid, "t_mean_lp"])
    def exs(a, b):
        x, y = prf(a), prf(b); bb, cc = int((x & ~y).sum()), int((~x & y).sum()); return x.mean() - y.mean(), binomtest(bb, bb + cc, .5, alternative="greater").pvalue
    gband = max(abs(exs(a, b)[0]) for a, b in itertools.permutations(PYF, 2)); ge = [exs("G", r) for r in PYF]; gmin = min(e[0] for e in ge); gflag = gmin > gband and max(e[1] for e in ge) < .05
    mac("calDomMin", f"{gmin:.3f}"); mac("calDomBand", f"{gband:.3f}"); gb = exs("G", "Pythia-410M"); mac("calDomBase", f"{gb[0]:.3f}"); mac("calDomBaseP", pv3(gb[1]))
    rows.append(["Naive twins, reference-calibrated, every reference (v2)", cnt(loo), cnt(vf("PROMISE_NFR")), cnt(vf("PURE")), ("yes" if gflag else "no") + "$^{a}$"])
    sf = lambda m, d: bool(S1[(S1.model == m) & (S1.dataset == d)].flag_single.iloc[0])
    af = lambda m, d, a: bool(N3[(N3.model == m) & (N3.dataset == d) & (N3.anchor == a)].flag.iloc[0])
    G = [m for m in S1.model.unique() if m.startswith("Ctrl G")][0]
    rows.append(["Adverse twins, single contrast", cnt(pd.Series([sf(m, d) for m in PY for d in ["PROMISE_NFR", "PURE"]])), cnt(pd.Series([sf(m, "PROMISE_NFR") for m in AE])), cnt(pd.Series([sf(m, "PURE") for m in AE])), "yes" if sf(G, "PROMISE_NFR") else "no"])
    for a, lab in [("all siblings", "Adverse twins + all-sibling anchor (primary)"), ("Dalpiaz only", "Adverse twins + Dalpiaz anchor (secondary)")]:
        rows.append([lab, cnt(pd.Series([af(m, d, a) for m in PY for d in ["PROMISE_NFR", "PURE"]])), cnt(pd.Series([af(m, "PROMISE_NFR", a) for m in AE])), cnt(pd.Series([af(m, "PURE", a) for m in AE])), "yes" if af(G, "PROMISE_NFR", a) else "no"])
    if len(CN):
        c = CN.set_index("model"); pyc = [m for m in PY if m in c.index]
        rows.append(["Label canaries (supporting signal)", cnt(c.loc[pyc].p_vs_agree < .05) + " (P only)", cnt(c.loc[AE].p_vs_agree < .05), "n/a", "yes" if c.loc[G].p_vs_agree < .05 else "no"])
    T = ["\\begin{table}[!tbp]", "\\centering", "\\caption{Ablation of NACT's components on the same models. \\emph{Clean}: flags on the six Pythia models (PROMISE NFR and PURE; every flag is a false alarm). \\emph{Exposed}: controls A--E flagged on PROMISE NFR. "
         "\\emph{PURE}: controls A--E flagged on PURE, which they never saw (a flag attributes exposure to the wrong benchmark). \\emph{Domain}: control G, trained on other requirements, flagged on PROMISE NFR (false alarm). $^{a}$Missed the threshold narrowly (smallest excess " + M[key("calDomMin")] + " against a band of " + M[key("calDomBand")] + "); a same-base comparison would flag it.}\\label{tab:ablation}",
         "\\scriptsize", "\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{@{}p{4.4cm}cccc@{}}", "\\toprule", "Test variant & Clean & Exposed & PURE & Domain \\\\", "\\midrule",
         *[" & ".join(r) + " \\\\" for r in rows], "\\bottomrule", "\\end{tabular}", "\\end{table}"]
    open(f"{O}/tab_ablation.tex", "w").write("\n".join(T) + "\n")

# ---- NACT restricted to non-modal twins
try:
    nm_ = ni[ni.kept & ~kept_om.reindex(ni.index, fill_value=False)]; keepu = set(nm_.uid)
    rowsnm = []
    for f in sorted(glob.glob(f"{R}/nact_*.csv")):
        if "candidates" in f: continue
        d = pd.read_csv(f); d = d[d.uid.isin(keepu)]; d["p"] = d.lp_o > d.lp_t
        for st, g in d.groupby("set"): rowsnm.append(dict(model=d.model.iloc[0], set=st, n=len(g), pi=g.p.mean()))
    NM = pd.DataFrame(rowsnm); NM.to_csv(f"{R}/r3_nact_nonmodal.csv", index=False)
    pr = NM[NM.set == "PROMISE_NFR"].copy(); mac("nmN", str(int(pr.n.max()))); mac("nmNSibD", str(int(NM[NM.set == "SIB_DALPIAZ"].n.max())))
    isc = pr.model.str.contains("/ft/"); dom = pr.model.str.contains("ctl-domain")
    cleanm = pr.model.str.contains("pythia-[0-9.]+[mb]$|gpt2-large", regex=True) & ~isc
    mac("nmCleanMin", f"{pr[cleanm].pi.min():.3f}"); mac("nmCleanMax", f"{pr[cleanm].pi.max():.3f}")
    mac("nmCtrlMin", f"{pr[isc & ~dom].pi.min():.3f}"); mac("nmCtrlMax", f"{pr[isc & ~dom].pi.max():.3f}"); mac("nmDom", f"{pr[dom].pi.iloc[0]:.3f}")
    op_ = pr[~isc & ~cleanm & ~pr.model.str.contains("gguf")]; mac("nmOpenMax", f"{op_.pi.max():.3f}")
except Exception as e: print("nonmodal", e)

QN = rd("r3_quant_nact.csv")
if len(QN):
    q = QN[QN.pair == "hf_bf16 vs gguf_q4"].set_index("set")
    for st, k in [("PROMISE_NFR", "P"), ("PURE", "U"), ("SIB", "S")]:
        if st in q.index: mac("qnAgree" + k, f"{q.loc[st, 'agree']:.3f}"); mac("qnPiH" + k, f"{q.loc[st, 'pi_a']:.3f}"); mac("qnPiQ" + k, f"{q.loc[st, 'pi_b']:.3f}")

for c_, d_ in [("J", "ctl-mix40k"), ("K", "ctl-mix150k")]:
    mf_ = f"/home/user/ft/{d_}/control_meta.json"
    if os.path.exists(mf_):
        m_ = json.load(open(mf_)); mac("mixShare" + c_, pct(m_["bench_tokens"] / (m_["bench_tokens"] + m_["bg_tokens"])))
open(f"{O}/tab_train.tex", "w").write("\n".join(["\\begin{tabular}{@{}llp{4.6cm}rrr@{}}", "\\toprule", "Ctrl & Base & Training data & Ep. & Updates & Bg.\\ tokens \\\\", "\\midrule", *tr, "\\bottomrule", "\\end{tabular}"]) + "\n")
open(f"{O}/numbers3.tex", "w").write("".join(f"\\newcommand{{\\N{k}}}{{{v}}}\n" for k, v in sorted(M.items())))
print(len(M), "macros"); print(open(f"{O}/numbers3.tex").read())
