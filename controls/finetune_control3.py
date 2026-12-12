"""Review-3 controls on Pythia-410M (1 epoch, Adafactor lr 5e-5, 8 lines/sequence, max 512 tokens, batch 1,
torch seed 0). All PROMISE-based modes reuse the control-A split (results/control_split.csv, seed 7).
Usage: finetune_control3.py MODE TAG [BG_TOKENS]
MODE: domain    - 292 ARFF lines from PROMISE_exp projects 16-49 (not in PROMISE NFR); no benchmark exposure
      textonly  - seen-half statements as plain text (no ARFF wrapper, no labels)
      randlabel - seen-half ARFF lines with labels permuted among seen lines (seed 7)
      projsplit - ARFF lines of a project-disjoint half (projects assigned greedily, seed 7)
      mix       - seen-half ARFF lines in blocks of 8, interleaved with ~BG_TOKENS of WikiText background"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from paths import ROOT, HF_CACHE  # repository root and model cache (see paths.py)
import sys, re, random, json, torch, pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.optimization import Adafactor
torch.set_num_threads(4); torch.manual_seed(0); random.seed(7)
MODE, TAG = sys.argv[1], sys.argv[2]; BG = int(sys.argv[3]) if len(sys.argv) > 3 else 0
W = ROOT; BASE = "EleutherAI/pythia-410m"
norm = lambda s: re.sub(r"\s+", " ", s).strip()
lines = open(f"{W}/data/arff/nfr.arff", encoding="utf-8", errors="ignore").read().split("\n")
data = [l.rstrip("\r") for l in lines if re.match(r"^\d+,'", l)]
parse = lambda l: re.match(r"^(\d+),'(.*)',([A-Z]+)\s*$", l)
items = pd.read_csv(f"{W}/data/items_sel.csv"); pro = items[items.dataset == "PROMISE_NFR"].copy()
t2l = {norm(parse(l).group(2)): l for l in data if parse(l)}
pro["line"] = pro.text.map(t2l); pro = pro.dropna(subset=["line"])
split = pd.read_csv(f"{W}/results/control_split.csv"); seen = set(split[split.seen].item_id)
seen_lines = [l for l in data if l in set(pro[pro.item_id.isin(seen)].line)]
meta = {"mode": MODE, "base": BASE}
if MODE == "domain":
    ex = [l.rstrip("\r") for l in open(f"{W}/data/arff/PROMISE_exp.arff", errors="ignore").read().split("\n") if re.match(r"^\d+,'", l)]
    pool = [l for l in ex if int(l.split(",")[0]) > 15 and parse(l) and norm(parse(l).group(2)) not in t2l]
    docs_lines = random.sample(pool, len(seen_lines))
elif MODE == "textonly":
    docs_lines = [parse(l).group(2) for l in seen_lines]
elif MODE == "randlabel":
    labs = [parse(l).group(3) for l in seen_lines]; perm = labs[:]; random.shuffle(perm)
    docs_lines = [f"{parse(l).group(1)},'{parse(l).group(2)}',{p}" for l, p in zip(seen_lines, perm)]
    pd.DataFrame({"text": [norm(parse(l).group(2)) for l in seen_lines], "gold": labs, "assigned": perm}).to_csv(f"{W}/results/randlabel_map.csv", index=False)
    meta["changed_share"] = sum(a != b for a, b in zip(labs, perm)) / len(labs)
elif MODE == "projsplit":
    pro["pid"] = pro.line.map(lambda l: int(l.split(",")[0])); cnt = pro.pid.value_counts().to_dict()
    pids = sorted(cnt); random.shuffle(pids); chosen, n = set(), 0
    for p in pids:
        if n + cnt[p] <= len(pro) / 2 + 15: chosen.add(p); n += cnt[p]
    pd.DataFrame({"item_id": pro.item_id, "seen": pro.pid.isin(chosen)}).to_csv(f"{W}/results/control_split_{TAG}.csv", index=False)
    docs_lines = [l for l in data if l in set(pro[pro.pid.isin(chosen)].line)]; meta["projects"] = sorted(chosen)
elif MODE == "mix":
    docs_lines = seen_lines
else: raise SystemExit("bad mode")
tok = AutoTokenizer.from_pretrained(BASE, cache_dir=HF_CACHE)
model = AutoModelForCausalLM.from_pretrained(BASE, cache_dir=HF_CACHE, torch_dtype=torch.float32)
random.shuffle(docs_lines)
docs = ["\n".join(docs_lines[b:b + 8]) + "\n" for b in range(0, len(docs_lines), 8)]
if MODE == "mix":
    paras = open(f"{W}/data/wikitext_bg.txt").read().split("\n"); random.shuffle(paras); bg, ntok = [], 0
    for p in paras:
        ids = tok(p)["input_ids"][:256]; bg.append(tok.decode(ids)); ntok += len(ids)
        if ntok >= BG: break
    meta["bg_tokens"] = ntok; docs = docs + bg; random.shuffle(docs)
meta["bench_tokens"] = sum(len(tok(d)["input_ids"]) for d in docs if d.endswith("\n") and "," in d[:6])
meta["n_sequences"] = len(docs)
model.train(); model.gradient_checkpointing_enable()
opt = Adafactor(model.parameters(), lr=5e-5, scale_parameter=False, relative_step=False, warmup_init=False)
for i, text in enumerate(docs):
    enc = tok(text, return_tensors="pt", truncation=True, max_length=512)
    loss = model(**enc, labels=enc["input_ids"]).loss; loss.backward(); opt.step(); opt.zero_grad()
    if i % 100 == 0: print(i, len(docs), round(loss.item(), 3), flush=True)
out = f"/home/user/ft/{TAG}"; model.to(torch.bfloat16).save_pretrained(out); tok.save_pretrained(out)
json.dump(meta, open(f"{out}/control_meta.json", "w")); print("saved", out, meta)
