import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); from paths import ROOT, HF_CACHE  # repository root and model cache (see paths.py)
import pandas as pd, numpy as np, glob
rng=np.random.default_rng(1)
def grp(d):
    g=d.group.astype(str).copy(); m=d.set=="PURE"; g[m]=d.uid[m].str.rsplit("-",n=1).str[0]; return g.values
def cb(v,g,B=2000):
    u=np.unique(g); pos={k:np.where(g==k)[0] for k in u}
    return np.array([v[np.concatenate([pos[k] for k in rng.choice(u,len(u))])].mean() for _ in range(B)])
for f in sorted(glob.glob('results/nact_*.csv')):
    if 'cand' in f: continue
    d=pd.read_csv(f); d['p']=(d.lp_o>d.lp_t).astype(float); d['g']=grp(d)
    s=d[d.set.str.startswith('SIB')]; bs=cb(s.p.values,s.g.values)
    out=[]
    for ds in ['PROMISE_NFR','PURE']:
        b=d[d.set==ds]; bb=cb(b.p.values,b.g.values); dd=bb-bs
        out.append(f"{ds[:4]} {b.p.mean()-s.p.mean():+.3f} [{np.percentile(dd,2.5):+.3f},{np.percentile(dd,97.5):+.3f}] p={max((dd<=0).mean(),1/2000):.3f}")
    print(f.split('nact_')[1][:-4].ljust(26),' | '.join(out))
