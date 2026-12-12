#!/bin/bash
# Revision round 3 (after round 2): additional positive controls (other seed, other base, canonical order), their probes, Oren-style tests.
cd /home/user/work
while pgrep -f run_rev2.sh >/dev/null; do sleep 30; done
for spec in "1 EleutherAI/pythia-410m 13 shuffled pythia410m-s13-ep1" "1 EleutherAI/pythia-410m 7 ordered pythia410m-ordered-ep1" "1 Qwen/Qwen2.5-0.5B 7 shuffled qwen05b-s7-ep1"; do
  set -- $spec; [ -d /home/user/ft/$5 ] || python3 -I scripts/finetune_control2.py $1 4 $2 $3 $4 $5 2>&1 | grep -E "epoch|saved|Error"
  f=results/probe_ft_$5.csv; [ -s $f ] || python3 -I scripts/probe.py /home/user/ft/$5 $f 16 2>&1 | grep -E "done|Error"
  f=results/arff__home_user_ft_$5.csv; [ -s $f ] || python3 -I scripts/label_probe_arff.py /home/user/ft/$5 $f 2>&1 | grep -E "done|Error"
  echo "$(date -u +%H:%M) control $5"
done
for m in /home/user/ft/pythia410m-ordered-ep1 /home/user/ft/pythia-410m-promise-ep3 EleutherAI/pythia-410m EleutherAI/pythia-1.4b allenai/OLMo-2-0425-1B Qwen/Qwen2.5-0.5B Qwen/Qwen2.5-1.5B HuggingFaceTB/SmolLM2-1.7B bigcode/starcoder2-3b Qwen/Qwen2.5-3B; do
  f=results/oren_$(echo $m | tr '/' '_').csv; [ -s $f ] || python3 -I scripts/oren_test.py $m $f 30 2>&1 | grep -E "done|Error"; echo "$(date -u +%H:%M) oren $m"
done
echo ALLDONE_REV3
