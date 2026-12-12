"""Neighbourhood texts in the style of Mattern et al. (2023): for each statement, K neighbours, each replacing one
randomly chosen content word by a BERT masked-LM substitute (top-5, excluding the original token and sub-words)."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from paths import ROOT, HF_CACHE  # repository root and model cache (see paths.py)
import random, re, torch, pandas as pd
from transformers import AutoTokenizer, AutoModelForMaskedLM
torch.set_num_threads(2); K = 10; random.seed(3)
tok = AutoTokenizer.from_pretrained("bert-base-cased", cache_dir=HF_CACHE)
mlm = AutoModelForMaskedLM.from_pretrained("bert-base-cased", cache_dir=HF_CACHE).eval()
STOP = set("the a an of to and or in on for with by be is are shall must will can may should that this it as at from all any each not".split())
items = pd.read_csv(ROOT + "/data/items_sel.csv"); rows = []
for r in items.itertuples():
    words = r.text.split(); cand = [i for i, w in enumerate(words) if re.fullmatch(r"[A-Za-z]{3,}", w) and w.lower() not in STOP]
    if not cand: continue
    picks = [random.choice(cand) for _ in range(K)]
    for k, i in enumerate(picks):
        masked = " ".join(words[:i] + [tok.mask_token] + words[i + 1:])
        enc = tok(masked, return_tensors="pt", truncation=True, max_length=200)
        pos = (enc.input_ids[0] == tok.mask_token_id).nonzero()[0, 0]
        with torch.no_grad(): lg = mlm(**enc).logits[0, pos]
        sub = None
        for t in lg.topk(30).indices.tolist():
            w = tok.convert_ids_to_tokens(t)
            if w.isalpha() and not w.startswith("##") and w.lower() != words[i].lower(): sub = w; break
        if sub is None: continue
        if words[i][0].isupper() and i == 0: sub = sub.capitalize()
        rows.append(dict(item_id=r.item_id, dataset=r.dataset, k=k, text=" ".join(words[:i] + [sub] + words[i + 1:])))
pd.DataFrame(rows).to_csv(ROOT + "/data/neighbours.csv", index=False); print("done", len(rows))
