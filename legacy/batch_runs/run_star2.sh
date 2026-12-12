#!/bin/bash
cd /home/user/work
while pgrep -f run_rev5.sh >/dev/null; do sleep 30; done
[ -s results/nact_bigcode_starcoder2-3b.csv ] || python3 -I scripts/nact_score.py bigcode/starcoder2-3b results/nact_bigcode_starcoder2-3b.csv 4 2>&1 | grep -E "done|Error"
echo "$(date -u +%H:%M) ALLDONE_STAR2"
