#!/bin/bash
cd /home/user/work
for m in EleutherAI/pythia-410m Qwen/Qwen2.5-0.5B allenai/OLMo-2-0425-1B EleutherAI/pythia-1.4b Qwen/Qwen2.5-1.5B HuggingFaceTB/SmolLM2-1.7B Qwen/Qwen2.5-3B; do
  f=results/probe_$(echo $m | tr '/' '_').csv
  [ -f "$f" ] && continue
  python3 -I scripts/probe.py "$m" "$f" 16 2>&1 | grep -E "probes|done|Error|error" 
done
