"""Compare routing for identical prompts from two CPU runs, position by position."""
import argparse,json,statistics
from pathlib import Path

p=argparse.ArgumentParser();p.add_argument('first',type=Path);p.add_argument('second',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
cases=sorted(set(x.name for x in a.first.glob('[0-9][0-9][0-9].json')) & set(x.name for x in a.second.glob('[0-9][0-9][0-9].json')))
out=[]
for name in cases:
 x=json.loads((a.first/name).read_text());y=json.loads((a.second/name).read_text())
 if any(x[k]!=y[k] for k in ('id','prompt_sha256','token_ids_sha256')):raise ValueError('input identity differs '+name)
 for layer in range(40):
  m=x['layers'][str(layer)];n=y['layers'][str(layer)]
  if m['input_positions']!=n['input_positions']:raise ValueError('position mismatch '+name)
  same=[];jaccard=[];weightdiff=[]
  for ii,jj,iw,jw in zip(m['ids'],n['ids'],m['weights'],n['weights']):
   same.append(ii==jj);aa=set(ii);bb=set(jj);jaccard.append(len(aa&bb)/len(aa|bb))
   u=dict(zip(ii,iw));v=dict(zip(jj,jw));weightdiff.append(sum(abs(u.get(k,0)-v.get(k,0)) for k in aa|bb))
  out.append({'case':name,'layer':layer,'tokens':len(same),'ordered_identical_fraction':sum(same)/len(same),'mean_topk_jaccard':statistics.mean(jaccard),'mean_weight_l1':statistics.mean(weightdiff)})
a.output.write_text(json.dumps({'cases':len(cases),'rows':out,'note':'Hardware and builds differ; this compares associations, not attribution of their cause.'},indent=2)+'\n')
print(json.dumps({'cases':len(cases),'layer_rows':len(out)}))
