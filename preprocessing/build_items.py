"""Build a unified item table: PROMISE NFR (625) + PURE requirement statements."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from paths import ROOT, HF_CACHE  # repository root and model cache (see paths.py)
import re, glob, os, csv, sys
import xml.etree.ElementTree as ET
import pandas as pd
D = ROOT + "/data"
def norm(s): return re.sub(r"\s+", " ", s).strip()
rows = []
p = pd.read_csv(f"{D}/norbert/Code/Task1_to_3_original_Promise_NFR_dataset/promise_nfr.csv", sep=";", encoding="utf-8-sig")
for _, r in p.iterrows():
    rows.append(dict(item_id=f"PROMISE-{r['number']}", dataset="PROMISE_NFR", doc=f"P{r['ProjectID']}", text=norm(str(r["RequirementText"])), label=r["class"]))
for f in sorted(glob.glob(f"{D}/pure/XMLZIPFile/*.xml")):
    doc = os.path.basename(f)[:-4]
    raw = open(f, encoding="utf-8-sig", errors="ignore").read()
    raw = re.sub(r'xmlns(:\w+)?="[^"]*"', "", raw); raw = re.sub(r'xsi:\w+="[^"]*"', "", raw)
    try: root = ET.fromstring(raw)
    except ET.ParseError as e: print("parse fail", doc, e, file=sys.stderr); continue
    texts = [norm("".join(e.itertext())) for e in root.iter("req")]
    if not texts:  # fall back to shall-sentences
        for tb in root.iter("text_body"):
            for s in re.split(r"(?<=[.;])\s+", norm("".join(tb.itertext()))):
                if re.search(r"\bshall\b", s): texts.append(s)
    for i, t in enumerate(texts):
        if 6 <= len(t.split()) <= 80:
            rows.append(dict(item_id=f"PURE-{doc}-{i}", dataset="PURE", doc=doc, text=t, label=""))
df = pd.DataFrame(rows).drop_duplicates("text")
df.to_csv(f"{D}/items.csv", index=False)
print(df.groupby("dataset").size()); print(df.groupby("doc").size().to_string())
