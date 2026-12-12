#!/bin/bash
cd /home/user/work
while pgrep -f "run_rest.sh" >/dev/null; do sleep 15; done
for m in /home/user/ft/pythia-410m-promise-ep3 /home/user/ft/pythia-410m-promise-ep1 EleutherAI/pythia-410m allenai/OLMo-2-0425-1B HuggingFaceTB/SmolLM2-1.7B Qwen/Qwen2.5-1.5B EleutherAI/pythia-1.4b; do
  f=results/arff_$(echo $m | tr '/' '_').csv; [ -f $f ] || python3 -I scripts/label_probe_arff.py $m $f 2>&1 | grep -E "done|Error"
done
echo ALLDONE2
