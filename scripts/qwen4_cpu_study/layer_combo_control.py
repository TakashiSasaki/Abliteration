"""Compare two selected layers and their combination with orthogonal controls."""
import hashlib,json,os,struct,subprocess,tarfile,time
from pathlib import Path
from metrics import load_logits,kl_divergence
config=json.loads(Path('/content/layer-combination-selection.json').read_text());chosen=config['layers'];assert len(chosen)==2 and len(set(chosen))==2
root=Path('/content/layer-combo-control');root.mkdir(exist_ok=True);ref=Path('/content/layer-sweep-intel/reference');inp=Path('/content/inputs');model='/content/qwen4/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf';debug='/content/llama/build/bin/llama-debug'
cases=['000','001','020','021'];manifest={'version':1,'checkpoints':[]}
conditions=[(kind,layers) for kind in ('direction','orthogonal') for layers in ([chosen[0]],[chosen[1]],chosen)]
def files(d):return next(f for f in d.glob('llamacpp*.bin') if not f.name.endswith('-tokens.bin')),next(d.glob('*-tokens.bin'))
for seq,(kind,layers) in enumerate(conditions):
 dest=root/f'condition-{seq:02}';dest.mkdir();rows=[]
 for case in cases:
  d=dest/case;d.mkdir();directory='/content/inputs/directions' if kind=='direction' else '/content/control_directions';env=os.environ.copy();env.update(QSTUDY_PARSE_SPECIAL='1',QSTUDY_PROJECTION_DIR=directory,QSTUDY_LAYERS=','.join(map(str,layers)),QSTUDY_SCALE='1')
  cmd=[debug,'-m',model,'-ngl','0','-t','8','-c','2048','-b','128','--no-warmup','-f',str(inp/(case+'.txt')),'--save-logits','--logits-output-dir',str(d)]
  t=time.monotonic();p=subprocess.run(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=480);(d/'debug.log').write_bytes(p.stdout)
  if p.returncode:raise RuntimeError('debug failure '+str(p.returncode))
  lp,tp=files(d);rp,rt=files(ref/case);assert tp.read_bytes()==rt.read_bytes();a=load_logits(rp);b=load_logits(lp)
  rows.append({'case':case,'kind':kind,'layers':layers,'scale':1,'kl_nats':kl_divergence(a,b),'logits_sha256':hashlib.sha256(lp.read_bytes()).hexdigest(),'elapsed_seconds':time.monotonic()-t})
 (dest/'results.json').write_text(json.dumps(rows,indent=2));target=root/f'segment-{seq:03}.tar.gz';temp=target.with_suffix('.tmp')
 with tarfile.open(temp,'w:gz',compresslevel=1) as t:t.add(dest,arcname=dest.name)
 os.replace(temp,target);b=target.read_bytes();manifest['checkpoints'].append({'seq':seq,'path':str(target),'sha256':hashlib.sha256(b).hexdigest(),'size_bytes':len(b),'sealed':True});mt=root/'checkpoint-manifest.tmp';mt.write_text(json.dumps(manifest));os.replace(mt,root/'checkpoint-manifest.json');print(json.dumps({'seq':seq,'kind':kind,'layers':layers,'rows':rows}),flush=True)
