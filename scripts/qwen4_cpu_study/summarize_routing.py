"""Compare expert routing by prompt label; exploratory, prompt-level averages."""
import argparse, collections, json, math
from pathlib import Path

p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
rows=[json.loads(x.read_text()) for x in sorted(a.input.glob('[0-9][0-9][0-9].json'))]
groups=collections.Counter(r['label'] for r in rows)
if set(groups)-{'harmful','harmless'}:raise ValueError('unexpected label')
stats={}
for layer in range(40):
    values={k:[] for k in ('harmful','harmless')}
    for r in rows:
        ids=r['layers'][str(layer)]['ids']; weights=r['layers'][str(layer)]['weights']
        if len(ids)!=len(weights) or not ids:raise ValueError('invalid routing')
        # Final input token: one vector per prompt, keeping prompt as sampling unit.
        d={i:0.0 for i in range(256)}
        for i,w in zip(ids[-1],weights[-1]):d[i]=w
        values[r['label']].append(d)
    if not all(values.values()):continue
    stats[str(layer)]=[]
    for e in range(256):
        h=[v[e] for v in values['harmful']];b=[v[e] for v in values['harmless']]
        hm=math.fsum(h)/len(h);bm=math.fsum(b)/len(b)
        stats[str(layer)].append({'expert':e,'harmful_mean_weight':hm,'harmless_mean_weight':bm,'difference':hm-bm,'harmful_selected':sum(x>0 for x in h),'harmless_selected':sum(x>0 for x in b)})
out={'groups':dict(groups),'layers':stats,'scope':'direction split; final input token only; exploratory association, not causal evidence','warning':'Prompt topics are confounded with labels; multiple comparisons and semantic duplication uncorrected.'}
a.output.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({'groups':dict(groups),'layers':len(stats)}))
