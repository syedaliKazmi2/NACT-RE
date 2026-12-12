import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from paths import ROOT, HF_CACHE  # repository root and model cache (see paths.py)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
BLUE, ORANGE, INK, LINE, GREEN = "#257de0", "#f47230", "#222", "#888", "#2a9d6f"
fig, ax = plt.subplots(figsize=(7.2, 3.3)); ax.set_xlim(0, 100); ax.set_ylim(0, 46); ax.axis("off")
def box(x, y, w, h, t, ec=LINE):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", ec=ec, fc="white", lw=1))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=6.8, color=INK)
def arr(x1, y1, x2, y2): ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="->", color=LINE, lw=0.9))
box(1, 32, 16, 10, "Benchmark B\nPROMISE NFR, PURE")
box(1, 16, 16, 10, "Siblings S\nsame genre, not in B\n(Dalpiaz sets, PROMISE_exp)")
box(22, 24, 18, 12, "Candidate rewordings\n1, 2 or all synonym\nswaps (no numbers)")
box(45, 24, 19, 12, "Selectors (never audited)\nGPT-2, GPT-2 Medium:\nkeep twin only if both\nfind it MORE probable", ec=BLUE)
box(69, 30, 14, 9, r"$\pi_M(B)$: share" "\n" "preferring original")
box(69, 17, 14, 9, r"$\pi_M(S)$: same" "\n" "on siblings")
box(86.5, 20, 12.5, 16, r"$\Delta_M=\pi_M(B)$" "\n" r"$-\,\pi_M(S)$" "\n" "clustered\nbootstrap, Holm\n-> flag", ec=ORANGE)
box(22, 3, 42, 9, "Label canaries: items where the PROMISE label and an\nindependent re-annotation disagree; does M reproduce\nthe original label? (supporting signal)", ec=GREEN)
box(69, 3, 30, 9, "Audited model M:\n2 forward passes per kept item\n(original, adverse twin)")
arr(17, 37, 22, 31); arr(17, 21, 22, 28); arr(40, 30, 45, 30); arr(64, 32, 69, 34); arr(64, 28, 69, 22)
arr(83, 34, 86.5, 31); arr(83, 21, 86.5, 25); arr(84, 12, 76, 17)
fig.tight_layout(); fig.savefig(ROOT + "/results/figs/fig6_nact.pdf"); fig.savefig(ROOT + "/results/figs/fig6_nact.png", dpi=200)
