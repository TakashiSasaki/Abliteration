"""Assemble P3-only routing records, verifying provenance against both manifests."""
import argparse,hashlib,json,shutil
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('p2_manifest',type=Path);p.add_argument('resumed',type=Path);p.add_argument('overlap',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
p2=json.loads(a.p2_manifest.read_text());old={Path(x['path']).name for x in p2['checkpoints']};a.output.mkdir(exist_ok=True)
result=[]
for source,want_old in ((a.resumed,False),(a.overlap,True)):
 m=json.loads((source/'checkpoint-manifest.json').read_text())
 for e in m['checkpoints']:
  name=Path(e['path']).name
  if (name in old)!=want_old:continue
  src=source/name;data=src.read_bytes();sha=hashlib.sha256(data).hexdigest()
  if sha!=e['sha256']:raise ValueError('checkpoint digest mismatch '+name)
  if (a.output/name).exists():raise ValueError('duplicate case '+name)
  (a.output/name).write_bytes(data);result.append({'name':name,'sha256':sha,'source':'overlap' if want_old else 'resumed'})
(a.output/'provenance.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({'p3_cases':len(result),'expected':40}))
