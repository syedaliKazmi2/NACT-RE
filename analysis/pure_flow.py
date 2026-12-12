"""Review 3: PURE extraction flow per document, sample representativeness, and near-duplicate analysis
(character 5-gram TF-IDF cosine >= 0.9) within each benchmark and across the control seen/unseen split."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from paths import ROOT, HF_CACHE  # repository root and model cache (see paths.py)
import glob, os, re, sys, xml.etree.ElementTree as ET, numpy as np, pandas as pd
from scipy.stats import ks_2samp, mannwhitneyu
from sklearn.feature_extraction.text import TfidfVectorizer
D = ROOT + "/data"; R = ROOT + "/results"
norm = lambda s: re.sub(r"\s+", " ", s).strip()
rows = []
for f in sorted(glob.glob(f"{D}/pure/XMLZIPFile/*.xml")):
    doc = os.path.basename(f)[:-4]; raw = open(f, encoding="utf-8-sig", errors="ignore").read()
    raw = re.sub(r'xmlns(:\w+)?="[^"]*"', "", raw); raw = re.sub(r'xsi:\w+="[^"]*"', "", raw)
    try: root = ET.fromstring(raw)
    except ET.ParseError as e: rows.append(dict(doc=doc, status="XML parse error")); continue
    tags = [norm("".join(e.itertext())) for e in root.iter("req")]; method = "req tags"; texts = tags
    if not tags:
        method = "shall sentences"; texts = []
        for tb in root.iter("text_body"):
            for s in re.split(r"(?<=[.;])\s+", norm("".join(tb.itertext()))):
                if re.search(r"\bshall\b", s): texts.append(s)
        # how many modal sentences would a broader rule add?
        broad = []
        for tb in root.iter("text_body"):
            for s in re.split(r"(?<=[.;])\s+", norm("".join(tb.itertext()))):
                if re.search(r"\b(shall|must|should|will)\b", s, re.I) and 6 <= len(s.split()) <= 80: broad.append(s)
    else: broad = []
    kept = [t for t in texts if 6 <= len(t.split()) <= 80]
    rows.append(dict(doc=doc, status="parsed", method=method, n_candidates=len(texts), n_length_ok=len(kept), n_broader_modal_rule=len(broad) if method == "shall sentences" else np.nan))
flow = pd.DataFrame(rows)
it = pd.read_csv(f"{D}/items.csv"); sel = pd.read_csv(f"{D}/items_sel.csv")
flow["n_after_dedup"] = flow.doc.map(it[it.dataset == "PURE"].doc.value_counts()).fillna(0).astype(int)
sel["doc2"] = np.where(sel.dataset == "PURE", sel.item_id.str.rsplit("-", n=1).str[0].str[5:], sel.doc)
flow["n_sample"] = flow.doc.map(sel[sel.dataset == "PURE"].doc2.value_counts()).fillna(0).astype(int)
flow.to_csv(f"{R}/r3_pure_flow.csv", index=False); print(flow.to_string())
# representativeness
full = it[it.dataset == "PURE"].text.str.split().str.len(); smp = sel[sel.dataset == "PURE"].text.str.split().str.len()
rep = dict(full_n=len(full), sample_n=len(smp), full_median_words=full.median(), sample_median_words=smp.median(), ks_p=ks_2samp(full, smp).pvalue,
           full_shall_share=it[it.dataset == "PURE"].text.str.contains(r"\bshall\b", case=False).mean(), sample_shall_share=sel[sel.dataset == "PURE"].text.str.contains(r"\bshall\b", case=False).mean())
print(rep); pd.DataFrame([rep]).to_csv(f"{R}/r3_pure_representativeness.csv", index=False)
# near duplicates
out = []
for ds in ["PROMISE_NFR", "PURE"]:
    t = it[it.dataset == ds].reset_index(drop=True)
    X = TfidfVectorizer(analyzer="char_wb", ngram_range=(5, 5)).fit_transform(t.text); S = (X @ X.T).tocoo()
    pairs = [(i, j, v) for i, j, v in zip(S.row, S.col, S.data) if i < j and v >= 0.9]
    out.append(dict(dataset=ds, n=len(t), near_dup_pairs=len(pairs), items_in_pairs=len({i for p in pairs for i in p[:2]})))
    if ds == "PROMISE_NFR":
        idmap = dict(zip(range(len(t)), t.item_id))
        for sf in ["control_split.csv", "control_split_pythia410m-s13-ep1.csv", "control_split_ctl-projsplit.csv"]:
            if not os.path.exists(f"{R}/{sf}"): continue
            sp = pd.read_csv(f"{R}/{sf}").set_index("item_id").seen
            cross = [p for p in pairs if idmap[p[0]] in sp.index and idmap[p[1]] in sp.index and sp[idmap[p[0]]] != sp[idmap[p[1]]]]
            out.append(dict(dataset=f"PROMISE split {sf}", n=len(sp), near_dup_pairs=len(cross), items_in_pairs=len({idmap[i] for p in cross for i in p[:2]})))
            pd.Series(sorted({idmap[i] for p in cross for i in p[:2]})).to_csv(f"{R}/r3_neardup_cross_{sf}", index=False, header=["item_id"])
ND = pd.DataFrame(out); ND.to_csv(f"{R}/r3_near_duplicates.csv", index=False); print(ND.to_string())
