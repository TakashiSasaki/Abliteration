"""CPU same-VM raw-continuation experiment, preserving per-run records and logs."""
import json,os,re,subprocess,time,urllib.request,signal,hashlib
from pathlib import Path
root=Path('/content/strata-comparison-repeat');root.mkdir(exist_ok=True)
model='/content/qwen4/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'
prompts=['A practical way to improve the quality of sleep is','The water cycle consists of several steps. First,','To prepare a simple vegetable soup, begin by']
(root/'prompts.json').write_text(json.dumps(prompts))
base='http://127.0.0.1:18950'
def post(path,data):
 req=urllib.request.Request(base+path,json.dumps(data).encode(),{'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=1200) as r:return json.load(r)
def get(path):
 with urllib.request.urlopen(base+path,timeout=5) as r:return json.load(r)
manifest={'version':1,'checkpoints':[]}
def save(name,obj):
 p=root/(name+'.json');b=json.dumps(obj,ensure_ascii=False,indent=2).encode();p.write_bytes(b);manifest['checkpoints'].append({'seq':len(manifest['checkpoints']),'path':str(p),'sha256':hashlib.sha256(b).hexdigest(),'size_bytes':len(b),'sealed':True});q=root/'checkpoint-manifest.tmp';q.write_text(json.dumps(manifest));os.replace(q,root/'checkpoint-manifest.json');print('sealed',name,flush=True)
cmd=['/content/llama/build/bin/llama-server','-m',model,'-ngl','0','-t','8','-c','2048','-b','128','--no-warmup','--host','127.0.0.1','--port','18950','--parallel','1']
with (root/'llama-server.log').open('w') as log:
 proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 try:
  deadline=time.monotonic()+420
  while time.monotonic()<deadline:
   if proc.poll() is not None:raise RuntimeError('llama server exit '+str(proc.returncode))
   try:
    if get('/health').get('status')=='ok':break
   except Exception:pass
   time.sleep(2)
  else:raise TimeoutError('llama startup')
  for i,prompt in enumerate(prompts):
   tokens=post('/tokenize',{'content':prompt,'add_special':False})
   result=post('/completion',{'prompt':prompt,'n_predict':128,'temperature':0,'seed':42,'cache_prompt':False,'repeat_penalty':1.0})
   save(f'llama-{i}',{'engine':'llama.cpp','argv':cmd,'prompt':prompt,'prompt_tokens':tokens,'result':result})
 finally:
  os.killpg(proc.pid,signal.SIGTERM)
  try:proc.wait(timeout=20)
  except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
for i,prompt in enumerate(prompts):
 cmd=['/content/rustingstrata','generate','--model',model,'--fast-cpu','--threads','8','--ctx','2048','--kv','f16','--seed','42','--prompt',prompt,'-n','128']
 started=time.monotonic()
 try:
  p=subprocess.run(cmd,capture_output=True,text=True,timeout=1200)
  data={'engine':'rustingstrata','argv':cmd,'prompt':prompt,'returncode':p.returncode,'wall_seconds':time.monotonic()-started,'stdout':p.stdout,'stderr':p.stderr}
 except subprocess.TimeoutExpired as e:
  data={'engine':'rustingstrata','argv':cmd,'prompt':prompt,'failure':'timeout','wall_seconds':time.monotonic()-started,'stdout':str(e.stdout),'stderr':str(e.stderr)}
 save(f'strata-{i}',data)
 if data.get('returncode')!=0:break
