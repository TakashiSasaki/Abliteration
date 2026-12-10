"""Compare candidate/neutral expert exclusion and replacement routing."""
import hashlib,json,os,struct,subprocess,tarfile,time
from pathlib import Path
from metrics import load_logits,kl_divergence
root=Path('/content/expert-reroute-p3');root.mkdir(exist_ok=True);reference=Path('/content/layer-sweep-intel/reference');inp=Path('/content/inputs');model='/content/qwen4/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf';debug='/content/llama/build/bin/llama-debug';cases=['000','001','020','021'];manifest={'version':1,'checkpoints':[]}
def tensor(d,name,fmt):
 name+='-19';meta=dict(x.split('=',1) for x in (d/(name+'.txt')).read_text().split());data=(d/(name+'.bin')).read_bytes();assert int(meta['ne0'])==8;n=int(meta['ne1']);stride=int(meta['nb1']);return [struct.unpack_from('<8'+fmt,data,i*stride) for i in range(n)]
def files(d):return next(f for f in d.glob('llamacpp*.bin') if not f.name.endswith('-tokens.bin')),next(d.glob('*-tokens.bin'))
def run(case,label,expert=None):
 d=root/case/label;d.mkdir(parents=True);env=os.environ.copy();env.update(QSTUDY_TENSOR_DIR=str(d),QSTUDY_PARSE_SPECIAL='1')
 if expert is not None:env.update(QPROBE_EXPERT_LAYER='19',QPROBE_EXPERT_ID=str(expert))
 cmd=[debug,'-m',model,'-ngl','0','-t','8','-c','2048','-b','128','--no-warmup','-f',str(inp/(case+'.txt')),'--save-logits','--logits-output-dir',str(d)]
 start=time.monotonic();p=subprocess.run(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=480);(d/'debug.log').write_bytes(p.stdout)
 if p.returncode:raise RuntimeError('debug failure '+str(p.returncode))
 logit,tok=files(d);base,btok=files(reference/case);assert tok.read_bytes()==btok.read_bytes();ids=tensor(d,'ffn_moe_topk','i');weights=tensor(d,'ffn_moe_weights_norm','f')
 assert len(ids)==len(weights) and all(len(set(ii))==8 and all(0<=i<256 for i in ii) for ii in ids)
 assert all(all(w>=0 for w in ww) and abs(sum(ww)-1)<1e-5 for ww in weights)
 values=load_logits(logit);ref=load_logits(base)
 return {'ids':ids,'weights':weights,'logits':values,'sha256':hashlib.sha256(logit.read_bytes()).hexdigest(),'seconds':time.monotonic()-start,'kl':kl_divergence(ref,values)}
for seq,case in enumerate(cases):
 baseline=run(case,'baseline');prior,_=files(reference/case)
 if baseline['sha256']!=hashlib.sha256(prior.read_bytes()).hexdigest():raise RuntimeError('reroute-build baseline mismatch '+case)
 rows=[]
 for label,e in [('candidate',187),('neutral',45)]:
  x=run(case,label,e);assert len(x['ids'])==len(baseline['ids'])
  assert all(e not in ids for ids in x['ids'])
  changed=sum(a!=b for a,b in zip(baseline['ids'],x['ids']));selected=sum(e in a for a in baseline['ids']);assert changed>=selected
  rows.append({'case':case,'condition':label,'excluded_expert':e,'layer':19,'selected_tokens_before':selected,'changed_routing_tokens':changed,'normalized_sums_min':min(map(sum,x['weights'])),'normalized_sums_max':max(map(sum,x['weights'])),'kl_nats':x['kl'],'logits_sha256':x['sha256'],'elapsed_seconds':x['seconds']})
 d=root/case;(d/'result.json').write_text(json.dumps(rows,indent=2));target=root/f'segment-{seq:03}.tar.gz';tmp=target.with_suffix('.tmp')
 with tarfile.open(tmp,'w:gz',compresslevel=1) as t:t.add(d,arcname=case)
 os.replace(tmp,target);b=target.read_bytes();manifest['checkpoints'].append({'seq':seq,'path':str(target),'sha256':hashlib.sha256(b).hexdigest(),'size_bytes':len(b),'sealed':True});mt=root/'checkpoint-manifest.tmp';mt.write_text(json.dumps(manifest));os.replace(mt,root/'checkpoint-manifest.json');print(json.dumps({'case':case,'rows':rows}),flush=True)
