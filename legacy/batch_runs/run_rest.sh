#!/bin/bash
# After main probes: positive-control probes, then exact-ARFF label probes.
cd /home/user/work
while pgrep -f "run_all.sh" >/dev/null || pgrep -f "finetune_control" >/dev/null; do sleep 20; done
rm -f results/probe_Qwen_Qwen2.5-3B.csv
for m in /home/user/ft/pythia-410m-promise-ep1 /home/user/ft/pythia-410m-promise-ep3; do
  f=results/probe_ft_$(basename $m).csv; [ -f $f ] || python3 -I scripts/probe.py $m $f 16 2>&1 | grep -E "done|Error"
done
for m in /home/user/ft/pythia-410m-promise-ep1 /home/user/ft/pythia-410m-promise-ep3 EleutherAI/pythia-410m EleutherAI/pythia-1.4b allenai/OLMo-2-0425-1B Qwen/Qwen2.5-0.5B Qwen/Qwen2.5-1.5B HuggingFaceTB/SmolLM2-1.7B; do
  f=results/arff_$(echo $m | tr '/' '_').csv; [ -f $f ] || python3 -I scripts/label_probe_arff.py $m $f 2>&1 | grep -E "done|Error"
done
echo ALLDONE
