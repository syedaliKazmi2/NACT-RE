"""NACT step 2: total string log-probability of original and adverse twin for every kept item (HF models, bf16).
Usage: nact_score.py MODEL OUT [THREADS]"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from paths import ROOT, HF_CACHE  # repository root and model cache (see paths.py)
import sys, torch, pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM
MODEL, OUT = sys.argv[1], sys.argv[2]; torch.set_num_threads(int(sys.argv[3]) if len(sys.argv) > 3 else 4)
it = pd.read_csv(ROOT + "/data/nact_items.csv"); it = it[it.kept]
tok = AutoTokenizer.from_pretrained(MODEL, cache_dir=HF_CACHE)
m = AutoModelForCausalLM.from_pretrained(MODEL, cache_dir=HF_CACHE, torch_dtype=torch.bfloat16).eval()
bos = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
def score(texts, bs=16):
    res = []
    for i in range(0, len(texts), bs):
        enc = [[bos] + tok(t, add_special_tokens=False)["input_ids"][:254] for t in texts[i:i + bs]]; L = max(map(len, enc))
        ids = torch.tensor([e + [bos] * (L - len(e)) for e in enc]); att = torch.tensor([[1] * len(e) + [0] * (L - len(e)) for e in enc])
        with torch.no_grad(): lp = torch.log_softmax(m(input_ids=ids, attention_mask=att).logits[:, :-1].float(), -1)
        g = lp.gather(-1, ids[:, 1:, None])[..., 0] * att[:, 1:]
        res += list(zip(g.sum(1).tolist(), att[:, 1:].sum(1).tolist()))
    return res
o = score(list(it.text)); t = score(list(it.adv_twin))
pd.DataFrame({"uid": it.uid.values, "set": it.set.values, "group": it.group.values, "lp_o": [a for a, _ in o], "n_o": [b for _, b in o],
              "lp_t": [a for a, _ in t], "n_t": [b for _, b in t]}).assign(model=MODEL).to_csv(OUT, index=False)
print("done", MODEL)
