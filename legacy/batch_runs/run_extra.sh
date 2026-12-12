#!/bin/bash
cd /home/user/work
while pgrep -f run_star.sh >/dev/null || pgrep -f run_rev3.sh >/dev/null; do sleep 30; done
python3 -I scripts/mink_k.py /home/user/ft/pythia-410m-promise-ep1 results/control_split.csv results/mink_k_ctrlA.csv 2>&1 | grep -E "done|Error"
python3 -I scripts/mink_k.py /home/user/ft/pythia-410m-promise-ep3 results/control_split.csv results/mink_k_ctrlB.csv 2>&1 | grep -E "done|Error"
[ -s results/oren_EleutherAI_pythia-70m.csv ] || python3 -I scripts/oren_test.py EleutherAI/pythia-70m results/oren_EleutherAI_pythia-70m.csv 30 2>&1 | grep -E "done|Error"
echo ALLDONE_EXTRA
