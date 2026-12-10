"""Bounded layer-by-layer logits study; sealed checkpoints include all logits."""
import json,os,time,subprocess,sys,struct,hashlib,tarfile,signal,urllib.request,resource,shutil
from pathlib import Path
from metrics import load_logits,kl_divergence
root=Path(os.environ.get('QSTUDY_OUTPUT_ROOT','/content/layer-sweep-intel-continue'));root.mkdir(exist_ok=True);inp=Path('/content/inputs');md='/content/qwen4/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf';debug='/content/llama/build/bin/llama-debug';server='/content/llama/build/bin/llama-server';directions=inp/'directions'
cases=['000','001','020','021']; layers=[i+j for i in range(10) for j in (0,10,20,30)];start=time.monotonic();budget=2400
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
prior=Path('/content/layer-sweep-intel')
prior_roots=[Path(x) for x in os.environ.get('QSTUDY_PRIOR_ROOTS',str(prior)).split(':')]
finished=set()
for prior_root in prior_roots:
 old=json.loads((prior_root/'checkpoint-manifest.json').read_text())
 for checkpoint in old['checkpoints'][1:]:
  with tarfile.open(checkpoint['path']) as t:
   matches=[m.name for m in t.getmembers() if m.name.endswith('/results.json')]
   if len(matches)!=1:raise ValueError('invalid prior checkpoint')
   rows=json.load(t.extractfile(matches[0]));found={r['layer'] for r in rows};assert len(found)==1 and len(rows)==4
   if finished & found:raise ValueError('duplicate completed layer')
   finished.update(found)
layers=[i+j for i in range(10) for j in (0,10,20,30) if i+j not in finished]
for name in ('reference','zero'):shutil.copytree(prior/name,root/name)
for name in ('baseline.json','server-tokens.json','tokenizer-server.log'):shutil.copy2(prior/name,root/name)
baseline=json.loads((root/'baseline.json').read_text());tokens=baseline['tokens'];ref=baseline['reference']
for c in cases:
 a=load_logits(root/ref[c]['path']);b=load_logits(root/baseline['zero'][c]['path']);assert a==b
 assert hashlib.sha256((root/ref[c]['path']).read_bytes()).hexdigest()==ref[c]['logits_sha256']
(root/'continuation.json').write_text(json.dumps({'prior_manifests':{str(p):hashlib.sha256((p/'checkpoint-manifest.json').read_bytes()).hexdigest() for p in prior_roots},'finished_layers':sorted(finished),'remaining_layers':layers},indent=2))
seal(0,[root/'baseline.json',root/'server-tokens.json',root/'tokenizer-server.log',root/'reference',root/'zero',root/'continuation.json'])
for index,layer in enumerate(layers):
 if time.monotonic()-start>budget:print(json.dumps({'event':'time_budget','completed_layers':index}),flush=True);break
 dest=root/f'layer-{layer:02}';results=[]
 for c in cases:
  item=run(c,dest/c,layer,1);a=load_logits(root/ref[c]['path']);b=load_logits(root/item['path']);item.update(kl_nats=kl_divergence(a,b),max_abs_logit_difference=max(abs(x-y) for x,y in zip(a,b)));results.append(item)
 (dest/'results.json').write_text(json.dumps(results,indent=2));seal(index+1,[dest])
print(json.dumps({'event':'finished','completed_layers':len(manifest['checkpoints'])-1,'planned':len(layers),'elapsed_seconds':time.monotonic()-start}),flush=True)
