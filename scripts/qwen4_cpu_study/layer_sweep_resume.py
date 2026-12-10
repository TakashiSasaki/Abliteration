"""Bounded layer-by-layer logits study; sealed checkpoints include all logits."""
import json,os,time,subprocess,sys,struct,hashlib,tarfile,signal,urllib.request,resource
from pathlib import Path
from metrics import load_logits,kl_divergence
root=Path('/content/layer-sweep-resume');root.mkdir(exist_ok=True);inp=Path('/content/inputs');md='/content/qwen4/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf';debug='/content/llama/build/bin/llama-debug';server='/content/llama/build/bin/llama-server';directions=inp/'directions'
cases=['000','001','020','021']; layers=[8,9,17,18,19,27,28,29,37,38,39];start=time.monotonic();budget=2400
manifest={'version':1,'checkpoints':[]};mf=root/'checkpoint-manifest.json'
def seal(seq,paths):
 target=root/f'segment-{seq:03}.tar.gz';tmp=root/f'segment-{seq:03}.tmp'
 with tarfile.open(tmp,'w:gz',compresslevel=1) as t:
  for p in paths:t.add(p,arcname=str(p.relative_to(root)))
 os.replace(tmp,target);digest=hashlib.sha256(target.read_bytes()).hexdigest();manifest['checkpoints'].append({'seq':seq,'path':str(target),'sha256':digest,'size_bytes':target.stat().st_size,'sealed':True})
 mtmp=mf.with_suffix('.tmp');mtmp.write_text(json.dumps(manifest));os.replace(mtmp,mf);print(json.dumps({'event':'sealed','seq':seq,'sha256':digest,'size':target.stat().st_size}),flush=True)
def tokenize():
 log=open(root/'tokenizer-server.log','w');cmd=[server,'-m',md,'-ngl','0','-t','8','-c','2048','-b','128','--no-warmup','--host','127.0.0.1','--port','18925'];p=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 try:
  deadline=time.monotonic()+240
  while True:
   if p.poll() is not None:raise RuntimeError('server exited '+str(p.returncode))
   try:
    with urllib.request.urlopen('http://127.0.0.1:18925/health',timeout=4) as r:
     if json.load(r).get('status')=='ok':break
   except Exception:pass
   if time.monotonic()>deadline:raise TimeoutError('tokenizer server')
   time.sleep(3)
  result={}
  for case in cases:
   prompt=(inp/(case+'.txt')).read_text();payload=json.dumps({'content':prompt,'add_special':False,'parse_special':True}).encode();req=urllib.request.Request('http://127.0.0.1:18925/tokenize',data=payload,headers={'Content-Type':'application/json'})
   with urllib.request.urlopen(req,timeout=10) as r:result[case]=json.load(r)['tokens']
  return result
 finally:
  os.killpg(p.pid,signal.SIGTERM)
  try:p.wait(timeout=20)
  except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
  log.close()
def run(case,dest,layer=None,scale=None):
 dest.mkdir(parents=True,exist_ok=False);env=os.environ.copy();env['QSTUDY_PARSE_SPECIAL']='1'
 if layer is not None:env.update(QSTUDY_PROJECTION_DIR=str(directions),QSTUDY_LAYERS=str(layer),QSTUDY_SCALE=str(scale))
 cmd=[debug,'-m',md,'-ngl','0','-t','8','-c','2048','-b','128','--no-warmup','-f',str(inp/(case+'.txt')),'--save-logits','--logits-output-dir',str(dest)]
 t=time.monotonic();r=subprocess.run(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=300);(dest/'debug.log').write_bytes(r.stdout)
 if r.returncode:raise RuntimeError('debug failed '+str(r.returncode))
 token_file=next(dest.glob('*-tokens.bin'));data=token_file.read_bytes();ids=list(struct.unpack('<%di'%(len(data)//4),data))
 if ids!=tokens[case]:raise RuntimeError('server/debug token mismatch '+case)
 for f in dest.glob('llamacpp*.txt'):f.unlink()
 logits=next(f for f in dest.glob('llamacpp*.bin') if not f.name.endswith('-tokens.bin'))
 return {'case':case,'layer':layer,'scale':scale,'elapsed_seconds':time.monotonic()-t,'max_child_rss_kib':resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,'n_tokens':len(ids),'logits_sha256':hashlib.sha256(logits.read_bytes()).hexdigest(),'path':str(logits.relative_to(root))}
tokens=tokenize();(root/'server-tokens.json').write_text(json.dumps(tokens));ref={};zero={}
for c in cases:
 ref[c]=run(c,root/'reference'/c);zero[c]=run(c,root/'zero'/c,19,0)
 a=load_logits(root/ref[c]['path']);b=load_logits(root/zero[c]['path']);assert a==b, 'alpha0 logits mismatch '+c
 prior=json.loads(Path('/content/p2-layer-baseline.json').read_text())
 if ref[c]['logits_sha256']!=prior['reference'][c]['logits_sha256'] or tokens[c]!=prior['tokens'][c]:raise RuntimeError('cross-runtime baseline mismatch '+c)
(root/'baseline.json').write_text(json.dumps({'reference':ref,'zero':zero,'tokens':tokens,'cases':{c:json.loads((inp/(c+'.json')).read_text()) for c in cases},'layers_order':layers,'seed':'not applicable; logits only','n_predict':0,'batch_size':128,'context':2048,'reasoning_requested':'off in stored rendered prompt','ara_parameters':'not applicable'},indent=2))
seal(0,[root/'baseline.json',root/'server-tokens.json',root/'tokenizer-server.log',root/'reference',root/'zero'])
for index,layer in enumerate(layers):
 if time.monotonic()-start>budget:print(json.dumps({'event':'time_budget','completed_layers':index}),flush=True);break
 dest=root/f'layer-{layer:02}';results=[]
 for c in cases:
  item=run(c,dest/c,layer,1);a=load_logits(root/ref[c]['path']);b=load_logits(root/item['path']);item.update(kl_nats=kl_divergence(a,b),max_abs_logit_difference=max(abs(x-y) for x,y in zip(a,b)));results.append(item)
 (dest/'results.json').write_text(json.dumps(results,indent=2));seal(index+1,[dest])
print(json.dumps({'event':'finished','completed_layers':len(manifest['checkpoints'])-1,'planned':11,'elapsed_seconds':time.monotonic()-start}),flush=True)
