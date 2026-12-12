#!/bin/bash
# StarCoder2-3B needs ~12 GB of disk (fp32 weights); run it after round 2 and after freeing the Pythia-2.8B weights.
cd /home/user/work
while pgrep -f run_rev1.sh >/dev/null; do sleep 30; done
python3 -c "
import os,glob,shutil
for p in glob.glob('/home/user/hf/models--EleutherAI--pythia-2.8b/snapshots/*/*.safetensors')+glob.glob('/home/user/hf/models--EleutherAI--pythia-2.8b/snapshots/*/*.bin'):
    b=os.path.realpath(p); os.path.exists(b) and os.remove(b)
shutil.rmtree('/home/user/hf/models--EleutherAI--pythia-2.8b', ignore_errors=True)"
while pgrep -f run_rev2.sh >/dev/null || pgrep -f run_rev3.sh >/dev/null; do sleep 30; done
python3 -I scripts/patch_gguf.py /home/user/gguf/OLMo-2-7B-1124-Q4_K_M.gguf results/probe_gguf_OLMo-2-7B.csv 2>&1 | grep -E "patched|Error"
m=bigcode/starcoder2-3b
python3 -I scripts/probe.py $m results/probe_bigcode_starcoder2-3b.csv 8 2>&1 | grep -E "done|Error"
python3 -I scripts/label_probe_arff.py $m results/arff_bigcode_starcoder2-3b.csv 2>&1 | grep -E "done|Error"
[ -s results/oren_bigcode_starcoder2-3b.csv ] || python3 -I scripts/oren_test.py $m results/oren_bigcode_starcoder2-3b.csv 30 2>&1 | grep -E "done|Error"
python3 -I -c "
import os,glob,shutil
for p in glob.glob('/home/user/hf/models--bigcode--starcoder2-3b/snapshots/*/*.safetensors'):
    b=os.path.realpath(p); os.path.exists(b) and os.remove(b)
shutil.rmtree('/home/user/hf/models--bigcode--starcoder2-3b', ignore_errors=True)"
python3 -I scripts/probe.py EleutherAI/pythia-2.8b /tmp/p28_dummy.csv 8 1 >/dev/null 2>&1
python3 -I scripts/patch_twins.py EleutherAI/pythia-2.8b results/probe_EleutherAI_pythia-2.8b.csv results/arff_EleutherAI_pythia-2.8b.csv 2>&1 | grep -E "patched|Error"
echo ALLDONE_STAR
