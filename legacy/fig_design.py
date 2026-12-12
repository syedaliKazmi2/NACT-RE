import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from paths import ROOT, HF_CACHE  # repository root and model cache (see paths.py)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
BLUE, ORANGE, INK, LINE = "#257de0", "#f47230", "#222", "#888"
fig, ax = plt.subplots(figsize=(7.2, 3.1)); ax.set_xlim(0, 100); ax.set_ylim(0, 44); ax.axis("off")
def box(x, y, w, h, t, ec=LINE, fc="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", ec=ec, fc=fc, lw=1))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=7.0, color=INK, wrap=True)
def arr(x1, y1, x2, y2): ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="->", color=LINE, lw=0.9))
box(1, 30, 17, 11, "PROMISE NFR (622)\nPURE XML subset\n(1,941)")
box(24, 33, 22, 8, "Exposure: 5 corpora (infini-gram,\nw = 8/12/16) + GitHub, 200 items")
box(24, 20, 22, 8, "Clean twins (label-preserving)\n+ 10 BERT neighbours / item")
box(24, 6, 22, 8, "11 controls: seeds, doses, order,\ndomain, text-only, random labels,\nproject split, mixed corpus")
box(51, 33, 25, 8, "Pythia 70M-2.8B (no PROMISE\noverlap found); OLMo-2 1B/7B", ec=BLUE)
box(51, 18.5, 25, 11, "Item level: 9 scores\nDataset level: 5 published tests\n+ NACT (adverse twins,\nsibling anchor, label canaries)")
box(51, 6, 25, 8, "Undisclosed data: Qwen2.5 0.5-7B,\nSmolLM2-1.7B, StarCoder2-3B", ec=ORANGE)
box(82, 26, 17, 9, "RQ1 exposure\nRQ2 item-level\nRQ3 dataset-level, NACT")
box(82, 10, 17, 9, "RQ4 label leakage\nRQ5 open models")
arr(18, 35, 24, 37); arr(18, 34, 24, 24); arr(18, 32, 24, 10)
arr(46, 37, 51, 37); arr(46, 24, 51, 24); arr(46, 10, 51, 22); arr(63.5, 33, 63.5, 29.5); arr(63.5, 14, 63.5, 18.5)
arr(76, 25, 82, 30); arr(76, 22, 82, 15)
fig.tight_layout(); fig.savefig(ROOT + "/results/figs/fig1_design.pdf"); fig.savefig(ROOT + "/results/figs/fig1_design.png", dpi=300)
