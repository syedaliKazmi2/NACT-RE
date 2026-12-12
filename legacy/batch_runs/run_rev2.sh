#!/bin/bash
# Revision round 2 (after round 1): 7B models via llama.cpp, then Mattern-style neighbourhood scoring (PROMISE NFR).
cd /home/user/work
while pgrep -f run_rev1.sh >/dev/null || pgrep -f make_neighbours.py >/dev/null; do sleep 30; done
[ -s results/probe_gguf_OLMo-2-7B.csv ] || python3 -I scripts/probe_gguf.py /home/user/gguf/OLMo-2-7B-1124-Q4_K_M.gguf allenai/OLMo-2-1124-7B results/probe_gguf_OLMo-2-7B.csv results/arff_gguf_OLMo-2-7B.csv 2>&1 | grep -E "done|Error|00 "; echo "$(date -u +%H:%M) olmo7b"
[ -s results/probe_gguf_Qwen2.5-7B.csv ] || python3 -I scripts/probe_gguf.py /home/user/gguf/Qwen2.5-7B.Q4_K_M.gguf Qwen/Qwen2.5-7B results/probe_gguf_Qwen2.5-7B.csv results/arff_gguf_Qwen2.5-7B.csv 2>&1 | grep -E "done|Error|00 "; echo "$(date -u +%H:%M) qwen7b"
for m in /home/user/ft/pythia-410m-promise-ep1 /home/user/ft/pythia-410m-promise-ep3 EleutherAI/pythia-410m EleutherAI/pythia-1.4b allenai/OLMo-2-0425-1B Qwen/Qwen2.5-0.5B Qwen/Qwen2.5-1.5B HuggingFaceTB/SmolLM2-1.7B EleutherAI/pythia-160m EleutherAI/pythia-1b; do
  f=results/neigh_$(echo $m | tr '/' '_').csv; [ -s $f ] || python3 -I scripts/score_texts.py $m data/neighbours.csv $f PROMISE_NFR 2>&1 | grep -E "done|Error"; echo "$(date -u +%H:%M) neigh $m"
done
echo ALLDONE_REV2
