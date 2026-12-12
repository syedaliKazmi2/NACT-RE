#!/bin/bash
# Revision round 1: held-out clean references (Pythia suite), Qwen2.5-3B, StarCoder2-3B (GitHub-heavy code model).
cd /home/user/work
for m in EleutherAI/pythia-70m EleutherAI/pythia-160m EleutherAI/pythia-1b EleutherAI/pythia-2.8b Qwen/Qwen2.5-3B bigcode/starcoder2-3b; do
  f=results/probe_$(echo $m | tr '/' '_').csv; [ -s $f ] || python3 -I scripts/probe.py $m $f 8 2>&1 | grep -E "done|Error|error" ; echo "$(date -u +%H:%M) probe $m"
done
for m in EleutherAI/pythia-2.8b Qwen/Qwen2.5-3B bigcode/starcoder2-3b; do
  f=results/arff_$(echo $m | tr '/' '_').csv; [ -s $f ] || python3 -I scripts/label_probe_arff.py $m $f 2>&1 | grep -E "done|Error"; echo "$(date -u +%H:%M) arff $m"
done
echo ALLDONE_REV1
