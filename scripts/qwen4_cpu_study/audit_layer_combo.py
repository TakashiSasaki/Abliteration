"""Independently validate and recompute P3 combination/control logits KL."""
import hashlib,json,tarfile
from pathlib import Path
from audit_layer_sweep import floats,kl,read,token_name
root=Path('results/qwen4_cpu_study');manifest=json.loads((root/'layer-combo-summary.json').read_text())['manifest'];records=[]
with tarfile.open(root/'layer_sweep_intel_segments/segment-000.tar.gz') as t:
 base=json.loads(read(t,'baseline.json'));refs={c:(floats(read(t,x['path'])),read(t,token_name(x['path']))) for c,x in base['reference'].items()}
for e in manifest['checkpoints']:
 path=root/'layer_combo_segments'/('segment-%03d.tar.gz'%e['seq'])
 if hashlib.sha256(path.read_bytes()).hexdigest()!=e['sha256']:raise ValueError('archive digest mismatch')
 with tarfile.open(path) as t:
  names=[x.name for x in t.getmembers() if x.name.endswith('/results.json')];assert len(names)==1
  for row in json.loads(read(t,names[0])):
   prefix='condition-%02d/%s/'%(e['seq'],row['case']);matches=[x.name for x in t.getmembers() if x.name.startswith(prefix+'llamacpp') and x.name.endswith('.bin') and not x.name.endswith('-tokens.bin')];assert len(matches)==1
   raw=read(t,matches[0]);assert hashlib.sha256(raw).hexdigest()==row['logits_sha256'];a,tokens=refs[row['case']];assert read(t,token_name(matches[0]))==tokens
   value=kl(a,floats(raw));assert abs(value-row['kl_nats'])<1e-10
   records.append({'seq':e['seq'],'case':row['case'],'kind':row['kind'],'layers':row['layers'],'kl_nats':value})
(root/'layer-combo-audit.json').write_text(json.dumps({'verified':records},indent=2)+'\n');print('verified',len(records),'case-condition pairs')
