"""Independently verify rerouting archives, reference logits and KL."""
import hashlib,json,tarfile
from pathlib import Path
from audit_layer_sweep import floats,kl,read
root=Path('results/qwen4_cpu_study')
hashes=['2d0b342a5f73e882f0fd6c654f81218ea0a2c733f91aadfcfa853a9929afa8d8','fa28cbfba5eb85b3977b43694e6aa3fa4fc122c425f5faeae6141e90aa5a7186','46132c83ecdd82d1a1c28a5937d717e0ac1cb6e50d90c33d6b994fdfb57dac25','93399785e1440a1c1f34a6c82a60335341a9d526aa237e6b9adc768fdee8bce7']
with tarfile.open(root/'layer_sweep_intel_segments/segment-000.tar.gz') as t:
 baseline=json.loads(read(t,'baseline.json')); refs={c:read(t,v['path']) for c,v in baseline['reference'].items()}
records=[]
for i,digest in enumerate(hashes):
 path=root/'expert_reroute_p3_segments'/('segment-%03d.tar.gz'%i)
 assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
 with tarfile.open(path) as t:
  names=t.getnames(); rn=[n for n in names if n.endswith('/result.json')];assert len(rn)==1
  rows=json.loads(read(t,rn[0]));case=rows[0]['case']
  def logits(condition):
   prefix=case+'/'+condition+'/llamacpp';found=[n for n in names if n.startswith(prefix) and n.endswith('.bin') and not n.endswith('-tokens.bin')];assert len(found)==1
   return read(t,found[0])
  assert logits('baseline')==refs[case]
  for row in rows:
   data=logits(row['condition']);assert hashlib.sha256(data).hexdigest()==row['logits_sha256']
   value=kl(floats(refs[case]),floats(data));assert abs(value-row['kl_nats'])<1e-10
   assert row['selected_tokens_before']==row['changed_routing_tokens']
   assert abs(row['normalized_sums_min']-1)<1e-6 and abs(row['normalized_sums_max']-1)<1e-6
   records.append({'case':case,'condition':row['condition'],'expert':row['excluded_expert'],'kl_nats':value})
(root/'expert-reroute-p3-audit.json').write_text(json.dumps({'verified':records,'note':'routing exclusion and weights checked by original runner; archive audit recomputes logits and KL'},indent=2)+'\n')
print('verified',len(records),'comparisons')
