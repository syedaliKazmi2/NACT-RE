#!/bin/bash
cd /home/user/work
while pgrep -f run_rev7.sh >/dev/null; do sleep 30; done
T=ctl-mix150k
[ -f /home/user/ft/$T/control_meta.json ] || python3 -I scripts/finetune_control3.py mix $T 150000 2>&1 | grep -E "saved|Error"
[ -s results/probe_ft_$T.csv ] || python3 -I scripts/probe.py /home/user/ft/$T results/probe_ft_$T.csv 16 622 2>&1 | grep -E "done|Error"
[ -s results/nact_ft_$T.csv ] || python3 -I scripts/nact_score.py /home/user/ft/$T results/nact_ft_$T.csv 4 2>&1 | grep -E "done|Error"
echo "$(date -u +%H:%M) ALLDONE_REV8"
