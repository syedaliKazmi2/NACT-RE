import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from paths import ROOT, HF_CACHE  # repository root and model cache (see paths.py)
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = ROOT + "/results"; F = f"{R}/figs"
BLUE, ORANGE, GRAY, INK = "#257de0", "#f47230", "#9c9c9c", "#222222"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888",
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "font.family": "DejaVu Sans"})
REF = {"Pythia-410M", "Pythia-1.4B", "OLMo-2-1B"}
ORDER = ["Pythia-410M", "Pythia-1.4B", "OLMo-2-1B", "Qwen2.5-0.5B", "Qwen2.5-1.5B", "SmolLM2-1.7B"]
CNAME = {"v4_piletrain_llama": "Pile", "v4_dolma-v1_7_llama": "Dolma v1.7", "v4_olmo-mix-1124_llama": "OLMo-mix-1124",
         "v4_dclm-baseline_llama": "DCLM-baseline", "v4_rpj_llama_s4": "RedPajama (sample)"}
# Fig 2: corpus exposure
c = pd.read_csv(f"{R}/rq1_corpus.csv"); c["corpus"] = c["index"].map(CNAME)
fig, ax = plt.subplots(figsize=(6.2, 2.6))
corp = list(CNAME.values()); y = np.arange(len(corp))
for k, (ds, col) in enumerate([("PROMISE NFR", BLUE), ("PURE", ORANGE)]):
    v = c[c.ds == ds].set_index("corpus").reindex(corp)["any_pct"].values
    ax.barh(y + (k - 0.5) * 0.38, v, height=0.36, color=col, label=ds)
    for yi, vi in zip(y, v): ax.text(vi + 0.08, yi + (k - 0.5) * 0.38, f"{vi:.2f}%", va="center", fontsize=7.5, color=INK)
ax.set_yticks(y); ax.set_yticklabels(corp); ax.invert_yaxis(); ax.set_xlabel("Statements with an exact 12-gram or full match (%)")
ax.legend(frameon=False, loc="lower right"); ax.grid(axis="x", color="#e6e6e6"); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(f"{F}/fig2_corpus_exposure.pdf"); fig.savefig(f"{F}/fig2_corpus_exposure.png", dpi=300); plt.close(fig)
# Fig 3: perturbation gap effect sizes
g = pd.read_csv(f"{R}/rq2_gap.csv")
mets = [("mean_lp", "Loss"), ("zlib", "zlib ratio"), ("mink", "Min-K%"), ("minkpp", "Min-K%++"), ("suffix_top1", "Suffix completion")]
fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
models = [m for m in ORDER if m in set(g.model)]
for ax, ds in zip(axes, ["PROMISE_NFR", "PURE"]):
    for j, (met, lab) in enumerate(mets):
        for i, m in enumerate(models):
            r = g[(g.model == m) & (g.dataset == ds) & (g.metric == met)]
            if not len(r): continue
            x = r.rank_biserial.values[0]; yy = j + (i - (len(models) - 1) / 2) * 0.11
            ax.plot(x, yy, "o", ms=4.5, color=BLUE if m in REF else ORANGE, mec="white", mew=0.6)
    ax.axvline(0, color=GRAY, lw=0.8); ax.set_yticks(range(len(mets))); ax.set_yticklabels([l for _, l in mets])
    ax.set_title("PROMISE NFR" if ds == "PROMISE_NFR" else "PURE (sample)", fontsize=9); ax.set_xlabel("Rank-biserial r (original vs twin)")
    ax.grid(axis="x", color="#eeeeee"); ax.set_axisbelow(True); ax.invert_yaxis()
from matplotlib.lines import Line2D
fig.legend([Line2D([], [], marker="o", ls="", color=BLUE), Line2D([], [], marker="o", ls="", color=ORANGE)],
               ["Public training data (reference models)", "Undisclosed training data"], frameon=False, fontsize=8, loc="upper center", ncol=2)
fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(f"{F}/fig3_gap.pdf"); fig.savefig(f"{F}/fig3_gap.png", dpi=300); plt.close(fig)
print("figs ok")
