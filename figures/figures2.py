"""Revision figures: fig3 twin preference by model, fig4 control AUROC, fig5 power of the calibrated test."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from paths import ROOT, HF_CACHE  # repository root and model cache (see paths.py)
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = ROOT + "/results"; F = f"{R}/figs"
BLUE, ORANGE, GRAY, INK, GREEN = "#257de0", "#f47230", "#9c9c9c", "#222222", "#2a9d62"
plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888",
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "font.family": "DejaVu Sans"})
def save(fig, name): fig.tight_layout(); fig.savefig(f"{F}/{name}.pdf"); fig.savefig(f"{F}/{name}.png", dpi=300); plt.close(fig)

# ---- Fig 3: twin preference per model ----
B = pd.read_csv(f"{R}/rev_twin_pref.csv")
order = ["Pythia-70M", "Pythia-160M", "Pythia-410M", "Pythia-1B", "Pythia-1.4B", "Pythia-2.8B", "OLMo-2-1B", "OLMo-2-7B", "Qwen2.5-0.5B", "Qwen2.5-1.5B",
         "Qwen2.5-3B", "Qwen2.5-7B", "SmolLM2-1.7B", "StarCoder2-3B"]
ctrls = sorted(m for m in B.model.unique() if m.startswith("Ctrl"))
models = [m for m in order if m in set(B.model)] + ctrls
def grp(m):
    if m.startswith("Pythia"): return "Clean (Pythia)", BLUE, "o"
    if m.startswith("OLMo"): return "Public data (OLMo 2)", GRAY, "s"
    if m.startswith("Ctrl"): return "Positive control", INK, "D"
    return "Undisclosed data", ORANGE, "^"
lab = lambda m: m.replace("Pythia-410M, ", "").replace("Qwen2.5-0.5B, ", "Qwen-0.5B, ") if m.startswith("Ctrl") else m
fig, axes = plt.subplots(1, 2, figsize=(7.0, 0.22 * len(models) + 1.0), sharey=True)
y = np.arange(len(models))
for ax, ds, title in zip(axes, ["PROMISE_NFR", "PURE"], ["PROMISE NFR", "PURE (XML subset)"]):
    seen = set()
    for i, m in enumerate(models):
        r = B[(B.model == m) & (B.dataset == ds)]
        if not len(r): continue
        g, col, mk = grp(m); v = 100 * r.frac_pref.iloc[0]
        ax.plot([50, v], [i, i], color="#dddddd", lw=1.2, zorder=1)
        ax.scatter(v, i, color=col, marker=mk, s=28, zorder=3, edgecolor="white", linewidth=0.6, label=g if g not in seen else None); seen.add(g)
        ax.text(v + (1.2 if v >= 50 else -1.2), i, f"{v:.0f}", va="center", ha="left" if v >= 50 else "right", fontsize=7, color=INK)
    ax.axvline(50, color="#888", lw=0.8, ls="--"); ax.set_xlim(30, 104); ax.set_title(title, fontsize=9)
    ax.grid(axis="x", color="#eeeeee"); ax.set_axisbelow(True)
axes[0].set_yticks(y); axes[0].set_yticklabels([lab(m) for m in models]); axes[0].invert_yaxis()
h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.supxlabel("Items on which the original is more likely than its twin (%)", fontsize=8.5, y=0.055)
fig.tight_layout(rect=(0, 0.09, 1, 1)); fig.savefig(f"{F}/fig3_twinpref.pdf"); fig.savefig(f"{F}/fig3_twinpref.png", dpi=300); plt.close(fig)

# ---- Fig 4: item-level AUROC on the controls ----
A = pd.read_csv(f"{R}/rev_controls_item.csv")
dets = list(dict.fromkeys(A.detector)); cs = list(dict.fromkeys(A.control))
cols = [BLUE, "#0b4f9c", ORANGE, GREEN, GRAY][:len(cs)]
fig, ax = plt.subplots(figsize=(7.0, 0.42 * len(dets) + 0.9))
h = 0.8 / len(cs); yy = np.arange(len(dets))
for k, (c, col) in enumerate(zip(cs, cols)):
    s = A[A.control == c].set_index("detector").reindex(dets)
    ax.barh(yy + (k - (len(cs) - 1) / 2) * h, s.auroc - 0.5, left=0.5, height=h * 0.9, color=col, label=c,
            xerr=[s.auroc - s.ci_lo, s.ci_hi - s.auroc], error_kw=dict(lw=0.6, capsize=1.5, ecolor="#555"))
ax.axvline(0.5, color="#888", lw=0.8, ls="--"); ax.set_xlim(0.45, 1.0); ax.set_yticks(yy); ax.set_yticklabels(dets); ax.invert_yaxis()
ax.set_xlabel("AUROC, seen vs unseen PROMISE NFR items (95% bootstrap CI)"); ax.grid(axis="x", color="#eeeeee"); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
fig.tight_layout(); fig.savefig(f"{F}/fig4_control.pdf", bbox_inches="tight"); fig.savefig(f"{F}/fig4_control.png", dpi=300, bbox_inches="tight"); plt.close(fig)

# ---- Fig 5: power of the calibrated twin test ----
I = pd.read_csv(f"{R}/rev_power.csv")
fig, ax = plt.subplots(figsize=(4.6, 2.6))
ax.plot(100 * I.fraction_exposed, 100 * I.flag_rate_nearest, color=BLUE, marker="o", ms=4, lw=2, label=f"vs nearest-size reference ({I.nearest_ref.iloc[0]})")
ax.plot(100 * I.fraction_exposed, 100 * I.flag_rate_all_refs, color=ORANGE, marker="s", ms=4, lw=2, label="vs every Pythia reference")
ax.axhline(80, color="#888", lw=0.8, ls="--"); ax.text(46, 82, "80%", fontsize=7, color="#555", ha="right")
ax.set_xlabel("Share of PROMISE NFR items exposed (%)"); ax.set_ylabel("Share of 200 draws flagged (%)"); ax.set_ylim(-3, 103)
ax.grid(color="#eeeeee"); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=7, loc="upper left"); save(fig, "fig5_power")
print("figs done")
