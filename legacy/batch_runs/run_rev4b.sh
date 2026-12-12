#!/bin/bash
# Review-3 controls (continued). Old first-token label probe for controls (all codes are single tokens in Pythia);
# full-sequence probe only where it matters (SmolLM2) plus agreement checks.
cd /home/user/work
while pgrep -f "label_probe_arff2.py /home/user/ft/ctl-randlabel" >/dev/null; do sleep 20; done
for spec in "randlabel ctl-randlabel" "domain ctl-domain" "textonly ctl-textonly" "projsplit ctl-projsplit" "mix ctl-mix40k 40000" "mix ctl-mix150k 150000"; do
  set -- $spec; [ -f /home/user/ft/$2/control_meta.json ] || python3 -I scripts/finetune_control3.py $1 $2 $3 2>&1 | grep -E "saved|Error"
  f=results/probe_ft_$2.csv; [ -s $f ] || python3 -I scripts/probe.py /home/user/ft/$2 $f 16 622 2>&1 | grep -E "done|Error"
  f=results/arff__home_user_ft_$2.csv; [ -s $f ] || python3 -I scripts/label_probe_arff.py /home/user/ft/$2 $f 2>&1 | grep -E "done|Error"
  echo "$(date -u +%H:%M) control $2"
done
for m in HuggingFaceTB/SmolLM2-1.7B EleutherAI/pythia-410m; do
  f=results/arff2_$(echo $m | tr '/' '_').csv; [ -s $f ] || python3 -I scripts/label_probe_arff2.py $m $f 2>&1 | grep -E "done|Error"; echo "$(date -u +%H:%M) arff2 $m"
done
echo ALLDONE_REV4
