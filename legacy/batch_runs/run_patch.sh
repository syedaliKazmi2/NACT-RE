#!/bin/bash
cd /home/user/work
P() { python3 -I scripts/patch_twins.py "$@" 2>&1 | grep -E "patched|Error"; }
P EleutherAI/pythia-70m results/probe_EleutherAI_pythia-70m.csv
P EleutherAI/pythia-160m results/probe_EleutherAI_pythia-160m.csv
P EleutherAI/pythia-410m results/probe_EleutherAI_pythia-410m.csv results/arff_EleutherAI_pythia-410m.csv
P EleutherAI/pythia-1b results/probe_EleutherAI_pythia-1b.csv
P EleutherAI/pythia-1.4b results/probe_EleutherAI_pythia-1.4b.csv results/arff_EleutherAI_pythia-1.4b.csv
P allenai/OLMo-2-0425-1B results/probe_allenai_OLMo-2-0425-1B.csv results/arff_allenai_OLMo-2-0425-1B.csv
P Qwen/Qwen2.5-0.5B results/probe_Qwen_Qwen2.5-0.5B.csv results/arff_Qwen_Qwen2.5-0.5B.csv
P Qwen/Qwen2.5-1.5B results/probe_Qwen_Qwen2.5-1.5B.csv results/arff_Qwen_Qwen2.5-1.5B.csv
P Qwen/Qwen2.5-3B results/probe_Qwen_Qwen2.5-3B.csv results/arff_Qwen_Qwen2.5-3B.csv
P HuggingFaceTB/SmolLM2-1.7B results/probe_HuggingFaceTB_SmolLM2-1.7B.csv results/arff_HuggingFaceTB_SmolLM2-1.7B.csv
P /home/user/ft/pythia-410m-promise-ep1 results/probe_ft_pythia-410m-promise-ep1.csv results/arff__home_user_ft_pythia-410m-promise-ep1.csv
P /home/user/ft/pythia-410m-promise-ep3 results/probe_ft_pythia-410m-promise-ep3.csv results/arff__home_user_ft_pythia-410m-promise-ep3.csv
echo ALLDONE_PATCH
