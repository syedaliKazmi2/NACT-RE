import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); from paths import ROOT, HF_CACHE  # repository root and model cache (see paths.py)
from huggingface_hub import snapshot_download
import sys
for m in sys.argv[1:]:
    try:
        snapshot_download(m, allow_patterns=['*.json','*.safetensors','*.txt','*.model','tokenizer*'], cache_dir=HF_CACHE); print('ok', m, flush=True)
    except Exception as e: print('FAIL', m, repr(e)[:300], flush=True)
