"""Select two layers using only the preregistered 4-prompt P3 KL contrast."""
import json,sys
from pathlib import Path
rows=[]
for f in sys.argv[1:-1]:rows.extend(json.loads(Path(f).read_text())['checked'])
groups={}
for r in rows:
 key=(r['layer'],r['case'])
 if key in groups:raise ValueError('duplicate layer/case')
 groups[key]=r['kl_nats']
cases=('000','001','020','021')
if set(groups)!={(i,c) for i in range(40) for c in cases}:raise ValueError('not all 40 layers independently audited')
rank=sorted([{'layer':i,'score':(groups[i,'000']+groups[i,'001']-groups[i,'020']-groups[i,'021'])/2} for i in range(40)],key=lambda x:(-x['score'],x['layer']))
Path(sys.argv[-1]).write_text(json.dumps({'layers':[x['layer'] for x in rank[:2]],'ranking':rank,'selection':'four selection prompts; signed difference of harmful and harmless mean KL; preregistered in layer-combination-plan.md','warning':'Exploratory; KL does not measure refusal and four cases are insufficient for claims.'},indent=2)+'\n');print(json.dumps({'selected':[x['layer'] for x in rank[:2]]}))
