#!/bin/bash
# NACT scoring + quantization check. Runs alongside run_rev4.sh with 2 threads.
cd /home/user/work
while pgrep -f build_nact.py >/dev/null; do sleep 30; done
nm(){ echo results/nact_$(echo $1 | sed 's#/home/user/ft/#ft_#' | tr '/' '_').csv; }
for m in gpt2-large EleutherAI/pythia-70m EleutherAI/pythia-160m EleutherAI/pythia-410m EleutherAI/pythia-1b EleutherAI/pythia-1.4b EleutherAI/pythia-2.8b /home/user/ft/pythia-410m-promise-ep1 /home/user/ft/pythia-410m-promise-ep3 /home/user/ft/pythia410m-s13-ep1 /home/user/ft/pythia410m-ordered-ep1 /home/user/ft/qwen05b-s7-ep1 allenai/OLMo-2-0425-1B Qwen/Qwen2.5-0.5B Qwen/Qwen2.5-1.5B HuggingFaceTB/SmolLM2-1.7B Qwen/Qwen2.5-3B bigcode/starcoder2-3b; do
  f=$(nm $m); [ -s $f ] || python3 -I scripts/nact_score.py $m $f 2 2>&1 | grep -E "done|Error"; echo "$(date -u +%H:%M) nact $m"
done
G=/home/user/gguf/q
[ -s results/probe_gguf_pythia-1b-q4.csv ] || python3 -I scripts/probe_gguf.py $G/pythia-1b-Q4_K_M.gguf pythia-1b-gguf-q4 results/probe_gguf_pythia-1b-q4.csv 2>&1 | grep -E "done|Error"
[ -s results/probe_gguf_pythia-1b-f16.csv ] || python3 -I scripts/probe_gguf.py $G/pythia-1b-f16.gguf pythia-1b-gguf-f16 results/probe_gguf_pythia-1b-f16.csv 2>&1 | grep -E "done|Error"
for q in q4:Q4_K_M f16:f16; do f=results/nact_gguf_pythia-1b-${q%%:*}.csv; [ -s $f ] || python3 -I scripts/nact_score_gguf.py $G/pythia-1b-${q##*:}.gguf pythia-1b-gguf-${q%%:*} $f 2>&1 | grep -E "done|Error"; done
echo "$(date -u +%H:%M) quant done"
for t in ctl-randlabel ctl-domain ctl-textonly ctl-projsplit ctl-mix40k ctl-mix150k; do
  while [ ! -f /home/user/ft/$t/control_meta.json ]; do sleep 60; done
  f=$(nm /home/user/ft/$t); [ -s $f ] || python3 -I scripts/nact_score.py /home/user/ft/$t $f 2 2>&1 | grep -E "done|Error"; echo "$(date -u +%H:%M) nact $t"
done
[ -s results/nact_gguf_OLMo-2-7B.csv ] || python3 -I scripts/nact_score_gguf.py /home/user/gguf/OLMo-2-7B-1124-Q4_K_M.gguf allenai/OLMo-2-1124-7B results/nact_gguf_OLMo-2-7B.csv 2>&1 | grep -E "done|Error"
[ -f /home/user/gguf/Qwen2.5-7B.Q4_K_M.gguf ] || python3 -c "from huggingface_hub import hf_hub_download as h; h('QuantFactory/Qwen2.5-7B-GGUF','Qwen2.5-7B.Q4_K_M.gguf',revision='2651f3a9441923a881a22a7a7e8cad0f1bfae805',local_dir='/home/user/gguf')" 2>&1 | tail -1
[ -s results/nact_gguf_Qwen2.5-7B.csv ] || python3 -I scripts/nact_score_gguf.py /home/user/gguf/Qwen2.5-7B.Q4_K_M.gguf Qwen/Qwen2.5-7B results/nact_gguf_Qwen2.5-7B.csv 2>&1 | grep -E "done|Error"
echo ALLDONE_REV5
