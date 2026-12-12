"""Count GitHub files (default branches) containing verbatim PROMISE NFR / PURE statements, via code search."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from paths import ROOT, HF_CACHE  # repository root and model cache (see paths.py)
import subprocess, json, time, pandas as pd, sys
items = pd.read_csv(ROOT + "/data/items_sel.csv")
rows = []
for ds, n in [("PROMISE_NFR", 30), ("PURE", 30)]:
    s = items[items.dataset == ds].sample(n, random_state=0)
    for r in s.itertuples():
        words = r.text.replace('"', "").split()
        q = " ".join(words[:10])
        out = subprocess.run(["gh", "api", "-X", "GET", "search/code", "-f", f'q="{q}"', "--jq", ".total_count"], capture_output=True, text=True)
        cnt = out.stdout.strip()
        rows.append(dict(item_id=r.item_id, dataset=ds, query=q, github_files=int(cnt) if cnt.isdigit() else None, err=out.stderr[:120]))
        print(ds, cnt, q[:60], flush=True); time.sleep(7)
pd.DataFrame(rows).to_csv(ROOT + "/results/github_copies.csv", index=False)
