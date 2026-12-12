#!/bin/bash
# Review-3 controls + full-sequence label probe. Sequential to avoid CPU oversubscription.
cd /home/user/work
while pgrep -f "probe.py /home/user/ft/ctl-randlabel" >/dev/null; do sleep 20; done
for spec in "randlabel ctl-randlabel" "domain ctl-domain" "textonly ctl-textonly" "projsplit ctl-projsplit" "mix ctl-mix40k 40000" "mix ctl-mix150k 150000"; do
  set -- $spec; [ -f /home/user/ft/$2/control_meta.json ] || python3 -I scripts/finetune_control3.py $1 $2 $3 2>&1 | grep -E "saved|Error|^0 "
  f=results/probe_ft_$2.csv; [ -s $f ] || python3 -I scripts/probe.py /home/user/ft/$2 $f 16 622 2>&1 | grep -E "done|Error"
  f=results/arff2_ft_$2.csv; [ -s $f ] || python3 -I scripts/label_probe_arff2.py /home/user/ft/$2 $f 2>&1 | grep -E "done|Error"
  echo "$(date -u +%H:%M) control $2"
done
for m in /home/user/ft/pythia-410m-promise-ep1 /home/user/ft/pythia-410m-promise-ep3 /home/user/ft/pythia410m-s13-ep1 /home/user/ft/pythia410m-ordered-ep1 /home/user/ft/qwen05b-s7-ep1 EleutherAI/pythia-70m EleutherAI/pythia-160m EleutherAI/pythia-410m EleutherAI/pythia-1b EleutherAI/pythia-1.4b EleutherAI/pythia-2.8b allenai/OLMo-2-0425-1B Qwen/Qwen2.5-0.5B Qwen/Qwen2.5-1.5B HuggingFaceTB/SmolLM2-1.7B Qwen/Qwen2.5-3B bigcode/starcoder2-3b; do
  f=results/arff2_$(echo $m | sed 's#/home/user/ft/#ft_#' | tr '/' '_').csv; [ -s $f ] || python3 -I scripts/label_probe_arff2.py $m $f 2>&1 | grep -E "done|Error"; echo "$(date -u +%H:%M) arff2 $m"
done
echo ALLDONE_REV4
