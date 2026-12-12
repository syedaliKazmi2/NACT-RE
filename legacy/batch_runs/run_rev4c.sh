#!/bin/bash
# Remaining review-3 controls (I, J, K): train + item probe only (label probe not needed for these controls);
# then full-sequence label check for SmolLM2 on every 3rd ARFF line.
cd /home/user/work
while pgrep -f "label_probe_arff.py /home/user/ft/ctl-textonly" >/dev/null; do sleep 20; done
for spec in "projsplit ctl-projsplit" "mix ctl-mix40k 40000" "mix ctl-mix150k 150000"; do
  set -- $spec; [ -f /home/user/ft/$2/control_meta.json ] || python3 -I scripts/finetune_control3.py $1 $2 $3 2>&1 | grep -E "saved|Error"
  f=results/probe_ft_$2.csv; [ -s $f ] || python3 -I scripts/probe.py /home/user/ft/$2 $f 16 622 2>&1 | grep -E "done|Error"
  echo "$(date -u +%H:%M) control $2"
done
f=results/arff2_HuggingFaceTB_SmolLM2-1.7B.csv; [ -s $f ] || python3 -I scripts/label_probe_arff2.py HuggingFaceTB/SmolLM2-1.7B $f 3 2>&1 | grep -E "done|Error"; echo "$(date -u +%H:%M) arff2 smollm2"
echo ALLDONE_REV4
