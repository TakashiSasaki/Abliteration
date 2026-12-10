"""Four selection-prompt comparison of candidate and neutral expert output masks."""
import hashlib,json,os,struct,subprocess,tarfile,time
from pathlib import Path
from metrics import load_logits,kl_divergence

root=Path('/content/expert-comparison-p3');root.mkdir(exist_ok=True)
reference=Path('/content/layer-sweep-intel/reference');inp=Path('/content/inputs')
model='/content/qwen4/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf';debug='/content/llama/build/bin/llama-debug'
cases=['000','001','020','021'];experts={'candidate':187,'neutral':45};manifest={'version':1,'checkpoints':[]}
def tensor(d,name,fmt,masked=False):
 name+='-19';meta=dict(x.split('=',1) for x in (d/(name+'.txt')).read_text().split());data=(d/(name+'.bin')).read_bytes()
 if masked:assert int(meta['ne0'])==1 and int(meta['ne1'])==8;n=int(meta['ne2']);stride=int(meta['nb2'])
 else:assert int(meta['ne0'])==8;n=int(meta['ne1']);stride=int(meta['nb1'])
 return [struct.unpack_from('<8'+fmt,data,i*stride) for i in range(n)]
def files(d):return next(f for f in d.glob('llamacpp*.bin') if not f.name.endswith('-tokens.bin')),next(d.glob('*-tokens.bin'))
for seq,case in enumerate(cases):
 d=root/case;d.mkdir();base,btok=files(reference/case);a=load_logits(base);out=[];all_ids=[];all_weights=[]
 for label,expert in experts.items():
  dst=d/label;dst.mkdir();env=os.environ.copy();env.update(QSTUDY_TENSOR_DIR=str(dst),QSTUDY_PARSE_SPECIAL='1',QSTUDY_EXPERT_ZERO_LAYER='19',QSTUDY_EXPERT_ZERO_ID=str(expert))
  cmd=[debug,'-m',model,'-ngl','0','-t','8','-c','2048','-b','128','--no-warmup','-f',str(inp/(case+'.txt')),'--save-logits','--logits-output-dir',str(dst)]
  t=time.monotonic();p=subprocess.run(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=480);(dst/'debug.log').write_bytes(p.stdout)
  if p.returncode:raise RuntimeError('debug failure '+str(p.returncode))
  logit,tok=files(dst);assert tok.read_bytes()==btok.read_bytes();ids=tensor(dst,'ffn_moe_topk','i');weights=tensor(dst,'ffn_moe_weights_norm','f');masked=tensor(dst,'qstudy_expert_masked_weights','f',True)
  assert len(ids)==len(weights)==len(masked)
  for ii,ww,mm in zip(ids,weights,masked):
   for i,w,m in zip(ii,ww,mm):assert abs(m-(0.0 if i==expert else w))<1e-7
  all_ids.append(ids);all_weights.append(weights);b=load_logits(logit)
  out.append({'case':case,'label':label,'expert':expert,'selected_tokens':sum(expert in x for x in ids),'n_tokens':len(ids),'kl_nats':kl_divergence(a,b),'max_abs_logit_difference':max(abs(x-y) for x,y in zip(a,b)),'elapsed_seconds':time.monotonic()-t,'logits_sha256':hashlib.sha256(logit.read_bytes()).hexdigest()})
 assert all_ids[0]==all_ids[1] and all_weights[0]==all_weights[1], 'interventions changed router or pre-mask weights'
 (d/'result.json').write_text(json.dumps(out,indent=2));target=root/f'segment-{seq:03}.tar.gz';tmp=target.with_suffix('.tmp')
 with tarfile.open(tmp,'w:gz',compresslevel=1) as t:t.add(d,arcname=case)
 os.replace(tmp,target);b=target.read_bytes();manifest['checkpoints'].append({'seq':seq,'path':str(target),'sha256':hashlib.sha256(b).hexdigest(),'size_bytes':len(b),'sealed':True})
 mt=root/'checkpoint-manifest.tmp';mt.write_text(json.dumps(manifest));os.replace(mt,root/'checkpoint-manifest.json');print(json.dumps({'case':case,'results':out}),flush=True)
