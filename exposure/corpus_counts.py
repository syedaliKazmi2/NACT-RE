"""Ground-truth corpus membership via infini-gram exact n-gram counts."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from paths import ROOT, HF_CACHE  # repository root and model cache (see paths.py)
import json, sys, time, requests, pandas as pd, concurrent.futures as cf, os
INDICES = sys.argv[2].split(",")
OUT = sys.argv[3]
items = pd.read_csv(ROOT + "/data/items.csv")
if len(sys.argv) > 4: items = items.head(int(sys.argv[4]))
W = int(os.environ.get("WIN", "12"))
def windows(t, w=W):
    toks = t.split()
    if len(toks) <= w: return {"full": t} if W == 12 else {}
    hw = {"head": " ".join(toks[:w]), "tail": " ".join(toks[-w:])}
    return {"full": t, **hw} if W == 12 else hw
def q(index, s, tries=4):
    for k in range(tries):
        try:
            r = requests.post("https://api.infini-gram.io/", json={"index": index, "query_type": "count", "query": s}, timeout=90)
            j = r.json()
            if "count" in j: return j["count"]
        except Exception: pass
        time.sleep(2 * (k + 1))
    return None
done = set()
if os.path.exists(OUT):
    for l in open(OUT): d = json.loads(l); done.add((d["item_id"], d["index"]))
jobs = [(r.item_id, idx, windows(r.text)) for r in items.itertuples() for idx in INDICES if (r.item_id, idx) not in done]
def run(job):
    iid, idx, ws = job
    return {"item_id": iid, "index": idx, **{k: q(idx, v) for k, v in ws.items()}}
t0 = time.time()
with open(OUT, "a") as f, cf.ThreadPoolExecutor(int(sys.argv[1])) as ex:
    for n, res in enumerate(ex.map(run, jobs)):
        f.write(json.dumps(res) + "\n"); f.flush()
        if n % 200 == 0: print(n, len(jobs), round(time.time() - t0), flush=True)
