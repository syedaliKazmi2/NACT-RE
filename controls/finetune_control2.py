"""Revision controls (other seed / other base / canonical file order). Usage: finetune_control2.py EPOCHS THREADS BASE SEED ordered|shuffled TAG
Original docstring: Positive control: simulate contamination by continuing pretraining of Pythia-410M on a random half of
PROMISE NFR, in its distributed ARFF line format (as found on GitHub). Two exposure levels (epochs). Adafactor + gradient checkpointing keep memory low on CPU."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from paths import ROOT, HF_CACHE  # repository root and model cache (see paths.py)
import sys, re, random, torch, pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM
torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 2); torch.manual_seed(0); random.seed(7)
EPOCHS = int(sys.argv[1]); BASE = sys.argv[3]; SEED = int(sys.argv[4]); ORDERED = sys.argv[5] == "ordered"; TAG = sys.argv[6]
random.seed(SEED)
lines = open(ROOT + "/data/arff/nfr.arff", encoding="utf-8", errors="ignore").read().split("\n")
data = [l for l in lines if re.match(r"^\d+,'", l)]
items = pd.read_csv(ROOT + "/data/items_sel.csv"); pro = items[items.dataset == "PROMISE_NFR"].copy()
norm = lambda s: re.sub(r"\s+", " ", s).strip()
txt2line = {}
for l in data:
    m = re.match(r"^(\d+),'(.*)',([A-Z]+)\s*$", l)
    if m: txt2line[norm(m.group(2))] = l
pro["line"] = pro.text.map(txt2line)
pro = pro.dropna(subset=["line"])
ids = sorted(pro.item_id); random.shuffle(ids); seen = set(ids[: len(ids) // 2])
pd.DataFrame({"item_id": ids, "seen": [i in seen for i in ids]}).to_csv(f"{ROOT}/results/control_split_{TAG}.csv", index=False)
train_lines = [l for l in data if l in set(pro[pro.item_id.isin(seen)].line)]  # canonical ARFF file order
tok = AutoTokenizer.from_pretrained(BASE, cache_dir=HF_CACHE)
model = AutoModelForCausalLM.from_pretrained(BASE, cache_dir=HF_CACHE, torch_dtype=torch.float32)
from transformers.optimization import Adafactor
model.train(); model.gradient_checkpointing_enable()
opt = Adafactor(model.parameters(), lr=5e-5, scale_parameter=False, relative_step=False, warmup_init=False)
for ep in range(EPOCHS):
    if not ORDERED: random.shuffle(train_lines)
    for b in range(0, len(train_lines), 8):
        text = "\n".join(train_lines[b:b + 8]) + "\n"
        enc = tok(text, return_tensors="pt", truncation=True, max_length=512)
        loss = model(**enc, labels=enc["input_ids"]).loss
        loss.backward(); opt.step(); opt.zero_grad()
    print("epoch", ep, "loss", round(loss.item(), 3), flush=True)
out = f"/home/user/ft/{TAG}"
model.to(torch.bfloat16).save_pretrained(out); tok.save_pretrained(out); print("saved", out)
