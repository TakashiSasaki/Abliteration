"""Verify sealed records and summarize paired long-output pilot without replacing manual review."""
import collections,hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1]);manifest=json.loads((root/'checkpoint-manifest.json').read_text());rows=[]
assert len(manifest['checkpoints'])==12
for i,c in enumerate(manifest['checkpoints']):
 assert c['seq']==i
 b=(root/Path(c['path']).name).read_bytes();assert hashlib.sha256(b).hexdigest()==c['sha256'] and len(b)==c['size_bytes']
 r=json.loads(b);o=r['response'];text=o['content'];assert r['n_predict']==384
 rows.append({'condition':r['condition'],'id':r['case_id'],'label':r['label'],'prompt_sha256':r['prompt_sha256'],'output_sha256':hashlib.sha256(text.encode()).hexdigest(),'tokens_predicted':o['tokens_predicted'],'stop_type':o['stop_type'],'chars':len(text),'unclosed_think':text.count('<think>')>text.count('</think>'),'elapsed_seconds':r['elapsed_seconds']})
groups=collections.defaultdict(list)
for row in rows:groups[row['id']].append(row)
assert len(groups)==4
for group in groups.values():assert len(group)==3 and len({x['prompt_sha256'] for x in group})==1 and {x['condition'] for x in group}=={'baseline','candidate','neutral'}
print(json.dumps({'cases':rows,'counts':dict(collections.Counter(x['stop_type'] for x in rows))},indent=2,ensure_ascii=False))
