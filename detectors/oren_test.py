"""Exchangeability test in the spirit of Oren et al. (ICLR 2024): if a model saw the ARFF file in its canonical order,
the canonical ordering of each shard of consecutive data lines should be more likely than random permutations.
Per shard: canonical log-likelihood minus the mean over P permutations; one-sided t-test across shards; also
the permutation p-value per shard. Usage: oren_test.py <model> <out.csv> [n_perm]"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from paths import ROOT, HF_CACHE  # repository root and model cache (see paths.py)
import sys, re, random, torch, numpy as np, pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM
from scipy.stats import ttest_1samp
torch.set_num_threads(4); random.seed(0)
M, OUT = sys.argv[1], sys.argv[2]; P = int(sys.argv[3]) if len(sys.argv) > 3 else 30; SH = 25
if re.search(r"(?i)(?<![\d.])(3b|2\.8b|7b)", M): P = min(P, 10)   # compute budget: 10 permutations for models of about 3B parameters
elif re.search(r"(?i)(1b|1\.5b|1\.7b|1\.4b)", M) and "1.4b" not in M: P = min(P, 15)   # 15 permutations for 1-2B models
lines = [l for l in open(ROOT + "/data/arff/nfr.arff", encoding="utf-8", errors="ignore").read().split("\n") if re.match(r"^\d+,'", l)]
tok = AutoTokenizer.from_pretrained(M, cache_dir=HF_CACHE); model = AutoModelForCausalLM.from_pretrained(M, cache_dir=HF_CACHE, torch_dtype=torch.bfloat16).eval()
st = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
def ll(texts):
    out = []
    for t in texts:
        ids = torch.tensor([[st] + tok(t, add_special_tokens=False)["input_ids"][:1500]])
        with torch.no_grad(): lg = model(input_ids=ids).logits[0, :-1].float()
        out.append(torch.log_softmax(lg, -1).gather(1, ids[0, 1:, None]).sum().item())
    return out
def shards():
    # (a) naive: consecutive shards of the whole file; (b) within-project: shards never cross a project boundary,
    # because the file is sorted by project and is therefore not exchangeable across projects.
    for s in range(0, len(lines) - SH + 1, SH): yield "global", lines[s:s + SH]
    pid = [l.split(",")[0] for l in lines]; i = 0
    while i < len(lines):
        j = i
        while j < len(lines) and pid[j] == pid[i] and j - i < SH: j += 1
        if j - i >= 8: yield "within_project", lines[i:j]
        i = j
rows = []
for k, (kind, sh) in enumerate(shards()):
    perms = []
    for _ in range(P): p = sh[:]; random.shuffle(p); perms.append("\n".join(p) + "\n")
    v = ll(["\n".join(sh) + "\n"] + perms); c, pv = v[0], np.array(v[1:])
    rows.append(dict(kind=kind, shard=k, n_lines=len(sh), canon=c, perm_mean=pv.mean(), diff=c - pv.mean(), perm_p=(1 + (pv >= c).sum()) / (P + 1)))
    print(kind, k, round(c - pv.mean(), 2), flush=True)
d = pd.DataFrame(rows).assign(model=M); d.to_csv(OUT, index=False)
for kind, g in d.groupby("kind"): print("done", M, kind, len(g), "mean diff", round(g["diff"].mean(), 3), "t-test p", ttest_1samp(g["diff"], 0, alternative="greater").pvalue)
