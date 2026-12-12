"""Fig. 7: NACT preferences per model (PROMISE pi_B, PURE pi_B, siblings pi_S)."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from paths import ROOT, HF_CACHE  # repository root and model cache (see paths.py)
import pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = ROOT + "/results"; S = pd.read_csv(f"{R}/r3_nact_single.csv")
CLEAN = ["Pythia-70M", "Pythia-160M", "Pythia-410M", "Pythia-1B", "Pythia-1.4B", "Pythia-2.8B", "gpt2-large"]
OPEN = ["OLMo-2-1B", "OLMo-2-7B", "Qwen2.5-0.5B", "Qwen2.5-1.5B", "Qwen2.5-3B", "Qwen2.5-7B", "SmolLM2-1.7B", "StarCoder2-3B"]
ms = set(S.model); ctr = sorted([m for m in ms if m.startswith("Ctrl")], key=lambda c: c.split(":")[0])
groups = [("Clean references", [m for m in CLEAN if m in ms]), ("Open models", [m for m in OPEN if m in ms]), ("Controls", ctr)]
lab = lambda m: m.replace("gpt2-large", "GPT-2 Large").replace("Pythia-410M, ", "").replace("Qwen2.5-0.5B, ", "Qwen 0.5B, ").replace("seed ", "s").replace(", 1 ep", "").replace("other RE data (domain)", "domain").replace("mixed corpus, ", "mixed ").replace(" bg tokens", " bg")
rows = []
for g, ml in groups:
    rows.append((None, g))
    rows += [(m, lab(m)) for m in ml]
n = len(rows); fig, ax = plt.subplots(figsize=(6.6, 0.2 * n + 0.8))
INK, GRID = "#222", "#d0d0d0"
for i, (m, t) in enumerate(rows):
    y = n - 1 - i
    if m is None:
        ax.text(-0.01, y, t, ha="right", va="center", fontsize=7.2, weight="bold", color=INK, transform=ax.get_yaxis_transform()); continue
    ax.text(-0.01, y, t, ha="right", va="center", fontsize=6.8, color=INK, transform=ax.get_yaxis_transform())
    p = S[(S.model == m) & (S.dataset == "PROMISE_NFR")].iloc[0]; u = S[(S.model == m) & (S.dataset == "PURE")].iloc[0]
    xs = [p.pi_b, u.pi_b, p.pi_s]; ax.plot([min(xs), max(xs)], [y, y], color=GRID, lw=1, zorder=1)
    ax.scatter(p.pi_s, y, marker="^", s=24, color="#6b6b6b", zorder=3, edgecolor="white", lw=0.6, label="Siblings ($\\pi_S$)" if i == 1 else None)
    ax.scatter(u.pi_b, y, marker="s", s=20, color="#f47230", zorder=3, edgecolor="white", lw=0.6, label="PURE ($\\pi_B$)" if i == 1 else None)
    ax.scatter(p.pi_b, y, marker="o", s=24, color="#257de0", zorder=4, edgecolor="white", lw=0.6, label="PROMISE NFR ($\\pi_B$)" if i == 1 else None)
ax.axvline(0.5, color="#888", ls="--", lw=0.8, zorder=0)
ax.set_xlim(0, 1); ax.set_ylim(-0.7, n - 0.3); ax.set_yticks([])
ax.set_xlabel("Share of items on which the original is preferred over its adverse twin", fontsize=7.2)
ax.tick_params(axis="x", labelsize=6.8); [ax.spines[s].set_visible(False) for s in ["top", "right", "left"]]
H = 0.2 * n + 0.8; fig.legend(loc="upper center", bbox_to_anchor=(0.62, 1 - 0.05 / H), ncol=3, fontsize=6.8, frameon=False, handletextpad=0.3)
plt.subplots_adjust(left=0.3, right=0.98, top=1 - 0.35 / (0.2 * n + 0.8), bottom=0.5 / (0.2 * n + 0.8))
for ext in ["pdf", "png"]: fig.savefig(f"{R}/figs/fig7_nact_results.{ext}", dpi=200)
print("ok", n)
