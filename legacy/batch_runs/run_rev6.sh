#!/bin/bash
# Re-ordered remaining queue (single job at a time to avoid CPU oversubscription).
cd /home/user/work
while pgrep -f "nact_score_gguf.py /home/user/gguf/q/pythia-1b-Q4" >/dev/null || pgrep -f "finetune_control3.py mix ctl-mix40k" >/dev/null; do sleep 20; done
T=ctl-mix40k
[ -s results/probe_ft_$T.csv ] || python3 -I scripts/probe.py /home/user/ft/$T results/probe_ft_$T.csv 16 622 2>&1 | grep -E "done|Error"
[ -s results/nact_ft_$T.csv ] || python3 -I scripts/nact_score.py /home/user/ft/$T results/nact_ft_$T.csv 4 2>&1 | grep -E "done|Error"; echo "$(date -u +%H:%M) mix40k done"
[ -s results/nact_bigcode_starcoder2-3b.csv ] || python3 -I scripts/nact_score.py bigcode/starcoder2-3b results/nact_bigcode_starcoder2-3b.csv 4 2>&1 | grep -E "done|Error"; echo "$(date -u +%H:%M) star done"
sed -i 's/n_threads=2/n_threads=4/' scripts/nact_score_gguf.py
[ -s results/nact_gguf_OLMo-2-7B.csv ] || python3 -I scripts/nact_score_gguf.py /home/user/gguf/OLMo-2-1124-7B-Q4_K_M.gguf allenai/OLMo-2-1124-7B results/nact_gguf_OLMo-2-7B.csv 2>&1 | grep -E "done|Error"; echo "$(date -u +%H:%M) olmo7 done"
[ -s results/nact_gguf_Qwen2.5-7B.csv ] || python3 -I scripts/nact_score_gguf.py /home/user/gguf/Qwen2.5-7B.Q4_K_M.gguf Qwen/Qwen2.5-7B results/nact_gguf_Qwen2.5-7B.csv 2>&1 | grep -E "done|Error"; echo "$(date -u +%H:%M) qwen7 done"
f=results/arff2_HuggingFaceTB_SmolLM2-1.7B.csv; [ -s $f ] || python3 -I scripts/label_probe_arff2.py HuggingFaceTB/SmolLM2-1.7B $f 3 2>&1 | grep -E "done|Error"; echo "$(date -u +%H:%M) arff2 smollm2"
echo ALLDONE_REV6
