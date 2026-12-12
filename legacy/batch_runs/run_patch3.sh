#!/bin/bash
# Re-patch the 5 calendar-constant twins for models patched before that fix.
cd /home/user/work
while pgrep -f run_patch.sh >/dev/null; do sleep 30; done
cp results/retwin_changed_ids.csv /tmp/all_ids.csv; cp results/retwin_changed_ids_v3extra.csv results/retwin_changed_ids.csv
for m in pythia-70m pythia-160m pythia-410m; do python3 -I scripts/patch_twins.py EleutherAI/$m results/probe_EleutherAI_$m.csv 2>&1 | grep -E "patched|Error"; done
python3 -I scripts/patch_twins.py EleutherAI/pythia-410m - results/arff_EleutherAI_pythia-410m.csv 2>&1 | grep -E "patched|Error"
cp /tmp/all_ids.csv results/retwin_changed_ids.csv
echo ALLDONE_PATCH3
