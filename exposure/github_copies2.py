"""Revision: larger GitHub sample (100 PROMISE NFR + 100 PURE statements). For each statement: total code-search hits,
and for the first page (<=100 hits) the number of distinct repositories, distinct owners, forks, and file types."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from paths import ROOT, HF_CACHE  # repository root and model cache (see paths.py)
import subprocess, json, time, os, collections, pandas as pd
items = pd.read_csv(ROOT + "/data/items_sel.csv"); rows = []
for ds in ["PROMISE_NFR", "PURE"]:
    for r in items[items.dataset == ds].sample(100, random_state=11).itertuples():
        q = " ".join(r.text.replace('"', "").split()[:10])
        out = subprocess.run(["gh", "api", "-X", "GET", "search/code", "-f", f'q="{q}"', "-f", "per_page=100"], capture_output=True, text=True)
        try:
            d = json.loads(out.stdout); its = d.get("items", [])
            ext = collections.Counter(os.path.splitext(i["name"])[1].lower() or "(none)" for i in its)
            repos = {i["repository"]["full_name"] for i in its}; owners = {i["repository"]["owner"]["login"] for i in its}
            forks = sum(1 for i in {i["repository"]["full_name"]: i for i in its}.values() if i["repository"].get("fork"))
            rows.append(dict(item_id=r.item_id, dataset=ds, query=q, total=d.get("total_count"), page_n=len(its), repos=len(repos), owners=len(owners), fork_repos=forks, ext=json.dumps(dict(ext))))
        except Exception as e:
            rows.append(dict(item_id=r.item_id, dataset=ds, query=q, total=None, err=(out.stderr or str(e))[:150]))
        print(ds, rows[-1].get("total"), rows[-1].get("repos"), q[:50], flush=True); time.sleep(7)
        pd.DataFrame(rows).to_csv(ROOT + "/results/github_copies2.csv", index=False)
