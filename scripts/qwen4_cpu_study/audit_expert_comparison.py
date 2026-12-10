"""Recompute expert comparison KL directly from recovered full-vocabulary logits."""
import hashlib,json,tarfile
from pathlib import Path
from audit_layer_sweep import floats,kl,read
root=Path('results/qwen4_cpu_study');manifest=json.loads((root/'expert-comparison-p3-manifest.json').read_text());records=[]
with tarfile.open(root/'layer_sweep_intel_segments/segment-000.tar.gz') as base:
 baseline=json.loads(read(base,'baseline.json'));refs={c:floats(read(base,item['path'])) for c,item in baseline['reference'].items()}
for e in manifest['checkpoints']:
 path=root/'expert_comparison_p3_segments'/('segment-%03d.tar.gz'%e['seq'])
 if hashlib.sha256(path.read_bytes()).hexdigest()!=e['sha256']:raise ValueError('archive digest mismatch')
 with tarfile.open(path) as t:
  results=[x.name for x in t.getmembers() if x.name.endswith('/result.json')];assert len(results)==1
  for row in json.loads(read(t,results[0])):
   prefix=row['case']+'/'+row['label']+'/';names=[x.name for x in t.getmembers() if x.name.startswith(prefix+'llamacpp') and x.name.endswith('.bin') and not x.name.endswith('-tokens.bin')];assert len(names)==1
   data=read(t,names[0]);assert hashlib.sha256(data).hexdigest()==row['logits_sha256'];value=kl(refs[row['case']],floats(data))
   if abs(value-row['kl_nats'])>1e-10:raise ValueError('KL mismatch')
   records.append({'case':row['case'],'expert':row['expert'],'kl_nats':value})
(root/'expert-comparison-p3-audit.json').write_text(json.dumps({'verified':records},indent=2)+'\n');print('verified',len(records),'comparisons')
