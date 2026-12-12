#!/bin/bash
while pgrep -f run_patch.sh >/dev/null || pgrep -f run_patch3.sh >/dev/null; do sleep 20; done
kill -CONT 4408; echo "$(date -u +%H:%M) resumed 7B" >> /home/user/work/results/resume7b.log
