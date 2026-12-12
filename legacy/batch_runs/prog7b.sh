#!/bin/bash
pid=$(pgrep -f probe_gguf | head -1); [ -z "$pid" ] && { echo "no 7B running"; exit; }
py-spy dump --pid $pid --locals 2>/dev/null | grep -m1 -A0 'text: "' | sed 's/.*text: "//; s/"$//' > /tmp/cur.txt
python3 -I -c "
import pandas as pd; t=open('/tmp/cur.txt').read().strip()[:60]
it=pd.read_csv('/home/user/work/data/items_sel.csv')
m=[i for i,(a,b) in enumerate(zip(it.text,it.twin)) if a.startswith(t) or b.startswith(t)]
print('item', m[:1], 'of', len(it)) if m else print('arff stage or unknown:', t[:50])"
